"""Sample until accept: per-row attempt counts and per-stage aborts of a repeated attempt circuit.

An *attempt* is one shot of a compiled attempt circuit. Each detector is assigned a *stage* (or ``-1``: unchecked); an
attempt aborts at the smallest stage index with a fired detector, and an attempt with none fired is an ACCEPT (255).
For every requested row, :func:`sample_until_accept` draws attempts until the row's first accept and returns the number
of attempts and the aborts by stage. Every random bit comes from the program's own xtim sampler (one stream per call,
reseeded at fixed positions); nothing else is random.

    prog = xtim.attempts.compile(text, stage_of_detector, p_factor=1.0)   # -1 = unchecked detector
    res = xtim.attempts.sample_until_accept(prog, rows=4096, seed=7, min_round="auto")
    res.attempts   # int64[rows]: attempts per row (aborts + 1)
    res.aborts     # int64[rows, n_stages]: aborts per row and stage
    res.drawn      # engine shots drawn (consumed + discarded)
    res.calls      # engine sample() calls

**Acceptance proof.** :func:`compile` proves P(accept) > 0 on the same (text, p_factor) it compiles, or refuses with
:class:`XtimAttemptRefusal` ``ATTEMPT_ACCEPT_NOT_PROVABLE``:

1. every checked detector is deterministic in the noiseless circuit (``_xtim.detector_determinism``; a checked gauge
   detector refuses, two gauge detectors can be anti-correlated);
2. every noise line is recognised by xtim's noise grammar (``xtim._noise``: single channels, measurement flips
   including MXX/MYY/MZZ/MPP, Stim tags, E/ELSE chains), with ``scale_noise``'s bijectivity guard, and any other
   ``HEAD(args)`` line whose head is not a known parameterised non-noise instruction refuses (fail-closed);
3. no channel fires with probability 1: each channel's firing mass after ``p_factor``, computed the way the engine
   applies it (every categorical alternative times ``p_factor``; an E/ELSE chain is ONE categorical channel with
   outcome probabilities ``q_k = p_k * prod_{j<k} (1 - p_j)``, identity terms excluded), must be below
   ``1 - 1e-12`` (the parser's own probability-sum tolerance). A chain runs from its E/CORRELATED_ERROR line through
   its ELSE_CORRELATED_ERROR lines; blank and comment-only lines do not end it, every other line does (xtim's parser).

Then P(accept) >= P(no fault fires) = prod over channels of (1 - mass) > 0: with no fault every deterministic detector
reads its reference value 0 (the sampler reports reference-relative bits). So every :class:`AttemptProgram` carries the
proof, and :func:`sample_until_accept` ends almost surely; the expected number of shots is about rows / P(accept). A
tiny P(accept) means a long call, not an error.

**Round rule** (:func:`sample_until_accept`). The pending rows ``L_0`` are all rows, ascending. In round j:

* ``m_j = min_round`` (an int), or with ``min_round="auto"``: ``m_j = min(4096, ceil(24 (D_j + 2) / (A_j + 1)))`` in
  integer arithmetic, where ``D_j`` is the number of stream shots drawn before round j (discarded ones included) and
  ``A_j`` the number of rows that accepted before round j (consumed first accepts; an accept in a discarded tail is
  not counted);
* ``q_j = max(1, ceil(m_j / |L_j|))``; the round draws the next ``|L_j| q_j`` stream positions and row ``L_j[i]`` owns
  positions ``[c_j + i q_j, c_j + (i + 1) q_j)``;
* each row reads its owned shots in order up to and including its first accept; later shots are discarded (they count
  in ``drawn`` only). A row leaves L at its first accept; the call ends when L is empty. ``min_round=1`` gives
  ``drawn == attempts.sum()``.

Statistics: the owned blocks are fixed before they are read, the first accept is a stopping time, and ``m_j``, ``L_j``
depend only on shots already read, so every row reads an iid attempt sequence truncated at its first accept:
geometric attempt counts, the conditional abort-stage law, independent rows.

**Stream.** Stream position x lies in segment ``s = x >> 40`` (shot ``x - s 2^40`` of that segment). Segment 0 is
sampled with ``seed``, segment s >= 1 with :func:`segment_seed` ``(seed, s)``; a segment's first engine call passes
its seed, later calls continue it (``seed=None``). The boundaries do not depend on outcomes (no law change) and the
engine's 2^44 shots-per-seed limit is never reached. A round of at least 16 384 shots runs the engine on ``threads``
threads, every other round on 1; xtim's output is byte-identical for every thread count and every split into calls,
so the result is a pure function of (program, seed, rows, min_round).

**Byte contract.** Besides the engine stream (``xtim.ENGINE_VERSION``), the bytes of a call are fixed by the round
rule and the stream layout above, and these are frozen as part of the contract: the ``"auto"`` constants (24 and the
4096 cap), the ``m_j`` and ``q_j`` formulas, ascending row ownership, the first-accept consumption, the 2^40-shot
segments and :func:`segment_seed`. They are never retuned in place: a future change ships under a new ``min_round``
value (for example ``"auto2"``), so a given ``(program, seed, rows, min_round)`` keeps its bytes.

**Result fields by name.** :class:`UntilAccept` is a frozen dataclass read by name (``res.attempts``, ``res.aborts``,
``res.drawn``, ``res.calls``); it is not a tuple and does not unpack. New fields may be added in a minor release.

The public names are listed in ``__all__``; :func:`compile` is called as ``xtim.attempts.compile`` and is left out of
``__all__`` so that ``from xtim.attempts import *`` never shadows Python's builtin ``compile``.

**One call at a time per engine.** A call holds its program's engine for its duration: a nested call or a concurrent
call on the same engine object is refused by name (``ATTEMPT_REENTRY``). Other code using ``prog.sampler`` from
another thread during a call is not guarded (the engine is not thread-safe; see ``compile_twirl_sampler``).
"""
from __future__ import annotations

import hashlib
import operator
import re
import threading
import weakref
from dataclasses import dataclass

import numpy as np

from . import _xtim
from ._noise import _CHAIN_ARGS, _NOISE_ARGS, _NOISE_LINE
from .errors import XtimError

# ``compile`` is public (``xtim.attempts.compile``) but not star-exported: it would shadow the builtin ``compile``.
__all__ = ["ACCEPT", "AttemptProgram", "UntilAccept", "XtimAttemptRefusal", "sample_until_accept", "segment_seed"]

#: The stage code of an accepted attempt (no checked detector fired).
ACCEPT = 255

_SEGMENT_BITS = 40              # stream segment length 2^40 shots (engine limit: 2^44 cumulative shots per seed);
#                                 private: tests patch it to exercise segment boundaries, nothing else may change it
_THREADS_MIN_SHOTS = 16384      # rounds below this run the engine on one thread (per-call thread start-up dominates)
_AUTO_K = 24                    # "auto": m_j ~ 24 / P~_j ...
_AUTO_CAP = 4096                # ... capped at one noise block
_MASS_TOL = 1e-12               # a channel of firing mass >= 1 - _MASS_TOL refuses (the parser's sum tolerance)
_M64 = (1 << 64) - 1

# Parameterised instructions that are not noise (xtim's parser: stim_emit.cpp dispatch). A hand list: _xtim exposes no
# instruction table. A head missing here refuses (fail-closed); the converse test over the bundled examples pins it.
_NONNOISE_PARAM_HEADS = frozenset(("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "DECISION",
                                   "PAULI_EXPECTATION"))
_NOOP_NOISE_HEADS = frozenset(("I_ERROR", "II_ERROR"))       # identity-error placeholders: the parser emits nothing
_HEAD = re.compile(r"^\s*([A-Za-z_][A-Za-z_0-9]*)(\[[^\]]*\])?\(")


class XtimAttemptRefusal(XtimError, ValueError):
    """An :mod:`xtim.attempts` request refused BY NAME. ``code`` is the refusal name (the message's prefix):
    ``ATTEMPT_ACCEPT_NOT_PROVABLE``, ``ATTEMPT_STAGE_MAP``, ``ATTEMPT_IF_PARTITIONED``, ``ATTEMPT_NOT_A_PROGRAM``,
    ``ATTEMPT_SEED``, ``ATTEMPT_ARGUMENT`` or ``ATTEMPT_REENTRY``. A ValueError, so ``except ValueError`` callers keep
    working."""

    def __init__(self, code: str, detail: str):
        self.code = code
        super().__init__(f"{code}: {detail}")

    def __reduce__(self):
        return (_rebuild_refusal, (self.code, str(self)))


def _rebuild_refusal(code, message):
    e = XtimAttemptRefusal.__new__(XtimAttemptRefusal)
    e.code = code
    Exception.__init__(e, message)
    return e


@dataclass(frozen=True, eq=False)
class UntilAccept:
    """Result of :func:`sample_until_accept`: ``attempts`` int64[rows], ``aborts`` int64[rows, n_stages], ``drawn``
    (engine shots drawn, consumed and discarded) and ``calls`` (engine sample() calls), both Python ints.

    Read the fields by name; the result does not unpack and new fields may be added in a minor release. Equality is
    identity (compare the fields, e.g. with ``numpy.array_equal``)."""

    attempts: np.ndarray
    aborts: np.ndarray
    drawn: int
    calls: int


def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _M64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def segment_seed(seed: int, segment: int) -> int:
    """The engine seed of stream segment ``segment``: ``seed`` for segment 0, else
    ``splitmix64(seed ^ splitmix64(segment))`` (splitmix64: Steele, Lea, Flood 2014; the 64-bit finalizer of
    ``x + 0x9E3779B97F4A7C15``). A fixed function: the stream of a call never depends on anything else."""
    seed, segment = int(seed), int(segment)
    if segment == 0:
        return seed
    return _splitmix64(seed ^ _splitmix64(segment))


# ── the program ────────────────────────────────────────────────────────────────────────────────────────────────────

_PROGRAMS: "weakref.WeakKeyDictionary" = weakref.WeakKeyDictionary()   # every program compile() made
_LOCK = threading.Lock()
_ACTIVE: set = set()                                                     # id(engine) of the engines inside a call


class AttemptProgram:
    """A compiled attempt circuit with its stage map and its acceptance proof (made only by :func:`compile`).

    Read-only: ``sampler`` (the xtim engine sampler, byte-identical to ``compile_twirl_sampler(text,
    p_factor=p_factor, selfcheck=0, decisions=decisions)`` unwrapped to the engine object, reusable for other draws),
    ``stage_of_detector`` (a write-protected int64 copy), ``n_stages``, ``text_sha256``, ``p_factor``, ``decisions``.
    :meth:`classify` maps b8-packed detector rows to stages."""

    __slots__ = ("_sampler", "_stage", "_n_stages", "_text_sha256", "_p_factor", "_decisions", "_lut", "_monotone",
                 "_nbytes", "__weakref__")

    def __init__(self, *args, **kwargs):
        raise TypeError("AttemptProgram has no public constructor: use xtim.attempts.compile(text, stage_of_detector)")

    def __setattr__(self, name, value):
        raise AttributeError(f"AttemptProgram is read-only (cannot set {name!r})")

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def __reduce__(self):
        raise TypeError("an AttemptProgram cannot be pickled (its engine sampler cannot): compile it again")

    sampler = property(lambda self: self._sampler, doc="The engine sampler (``_xtim.TwirlSampler``).")
    stage_of_detector = property(
        lambda self: self._stage.view(),
        doc="int64[num_detectors] stage per detector, -1 unchecked: a read-only view of the program's private copy (its "
            "base is not writeable, so ``flags.writeable = True`` is refused).")
    n_stages = property(lambda self: self._n_stages,
                        doc="Number of stages = the width of ``aborts`` (compile's ``n_stages``, default max stage + "
                            "1; at most 255).")
    text_sha256 = property(lambda self: self._text_sha256, doc="sha256 hex digest of the compiled text (UTF-8).")
    p_factor = property(lambda self: self._p_factor, doc="The noise scale the program was compiled and proven at.")
    decisions = property(lambda self: self._decisions, doc="The compile's ``decisions`` flag.")

    def __repr__(self):
        return (f"AttemptProgram(n_detectors={self._stage.size}, n_stages={self._n_stages}, "
                f"p_factor={self._p_factor!r}, text_sha256={self._text_sha256[:12]}...)")

    def classify(self, dets_b8) -> np.ndarray:
        """uint8[n]: the first firing stage of each row of Stim b8-packed detectors (``sampler.sample()[0]``), ACCEPT
        (255) when no checked detector fired. A per-(byte, value) minimum-stage table; unchecked detectors and padding
        bits are ignored."""
        b8 = np.asarray(dets_b8)
        nb = self._nbytes
        if b8.ndim != 2 or b8.shape[1] < nb or b8.dtype != np.uint8:
            raise ValueError(f"AttemptProgram.classify: expected a uint8 (n, >= {nb}) b8-packed detector array, got "
                             f"{b8.dtype} {b8.shape}")
        return _classify(b8, self._lut, self._n_stages, self._monotone)


def _stage_lut(stage: np.ndarray, n_st: int) -> np.ndarray:
    """int16[ceil(n_det / 8), 256]: entry (j, v) = the smallest stage among the checked detectors whose bits are set
    in byte value v at byte j (little bit order: bit b is detector 8 j + b); n_st when none."""
    n_det = stage.size
    nb = (n_det + 7) // 8
    lut = np.full((nb, 256), n_st, np.int16)
    v = np.arange(256)
    for d in range(n_det):
        s = int(stage[d])
        if s < 0:
            continue
        j, b = divmod(d, 8)
        hit = ((v >> b) & 1).astype(bool)
        lut[j, hit] = np.minimum(lut[j, hit], s)
    return lut


def _classify(b8: np.ndarray, lut: np.ndarray, n_st: int, monotone: bool) -> np.ndarray:
    nb = lut.shape[0]
    n = b8.shape[0]
    if nb == 0 or n_st == 0 or n == 0:
        return np.full(n, ACCEPT, np.uint8)
    if monotone:            # every detector checked, stages nondecreasing: the first nonzero byte decides
        j = (b8[:, :nb] != 0).argmax(axis=1)
        best = lut[j, b8[np.arange(n), j]]
    else:
        best = lut[np.arange(nb)[None, :], b8[:, :nb]].min(axis=1)
    return np.where(best == n_st, ACCEPT, best).astype(np.uint8)


# ── the acceptance proof ───────────────────────────────────────────────────────────────────────────────────────────

def _determinism(text: str) -> dict:
    """``_xtim.detector_determinism(text)`` (a module hook so the refusal of an unavailable verdict is testable)."""
    return _xtim.detector_determinism(text)


def _not_provable(cause: str, k: "int | None" = None, line: "str | None" = None):
    where = "" if k is None else f", line {k}: {line.strip()}"
    return XtimAttemptRefusal("ATTEMPT_ACCEPT_NOT_PROVABLE", cause + where)


def _floats(s: str, k: int, line: str) -> list:
    try:
        return [float(a) for a in s.split(",")]
    except ValueError:
        raise _not_provable("an argument is not a decimal number", k, line) from None


def _has_targets(rest: str) -> bool:
    return bool(rest.split("#", 1)[0].strip())


def _channel_mass(head: str, args: list, f: float) -> float:
    """The firing mass of ONE channel instance of a single-channel noise line after p_factor f, as the engine applies
    it (twirl_alternatives_: each categorical alternative times f; measurement flips rec_flip * f)."""
    if head == "DEPOLARIZE1":
        return sum((args[0] / 3.0) * f for _ in range(3))
    if head == "DEPOLARIZE2":
        return sum((args[0] / 15.0) * f for _ in range(15))
    if head.startswith("PAULI_CHANNEL"):
        return sum(a * f for a in args)
    return args[0] * f                          # X/Y/Z_ERROR, measurement flip


def _prove_noise(text: str, f: float) -> None:
    lines = text.splitlines()
    n_noise = sum(1 for l in lines if _NOISE_LINE.match(l))
    n_parsed = 0
    chain = None                                   # [mass, rem, first line no, first line]

    def close():
        nonlocal chain
        if chain is not None and chain[0] >= 1.0 - _MASS_TOL:
            raise _not_provable(f"an E/ELSE_CORRELATED_ERROR chain fires with probability {chain[0]!r} >= 1 after "
                                f"p_factor {f!r} (the chain opens", chain[2], chain[3] + ")")
        chain = None

    for k, line in enumerate(lines, 1):
        if not line.split("#", 1)[0].strip():
            continue                               # blank / comment-only: does not end a chain (xtim's parser)
        m = _NOISE_ARGS.match(line)
        c = None if m else _CHAIN_ARGS.match(line)
        if c:
            n_parsed += 1
            kind = c.group(2).upper()
            if kind == "ELSE_CORRELATED_ERROR":
                if chain is None:
                    raise _not_provable("ELSE_CORRELATED_ERROR outside a chain", k, line)
            else:
                close()
                chain = [0.0, 1.0, k, line]
            p = _floats(c.group(4), k, line)
            if len(p) != 1:
                raise _not_provable("a chain term takes one probability", k, line)
            q = p[0] * chain[1]                    # corr_outcome_probs: q_t = p_t * prod_{j<t} (1 - p_j)
            chain[1] *= 1.0 - p[0]
            if _has_targets(line[c.end():]):       # an identity term is not an alternative (engine)
                chain[0] += q * f
            continue
        close()
        if m:
            n_parsed += 1
            head = m.group(2).upper()
            args = _floats(m.group(4), k, line)
            if not _has_targets(line[m.end():]):
                continue                           # zero targets: a no-op (parser)
            mass = _channel_mass(head, args, f)
            if mass >= 1.0 - _MASS_TOL:
                raise _not_provable(f"{head} fires with probability {mass!r} >= 1 after p_factor {f!r}", k, line)
            continue
        h = _HEAD.match(line)
        if h:
            head = h.group(1).upper()
            if head.startswith("HERALDED_"):
                raise _not_provable(f"heralded noise {head} is not supported", k, line)
            if _NOISE_LINE.match(line):
                raise _not_provable(f"the {head} line is not parsed by xtim's noise grammar", k, line)
            if head not in _NONNOISE_PARAM_HEADS and head not in _NOOP_NOISE_HEADS:
                raise _not_provable(f"unrecognised parameterised instruction {head}", k, line)
    close()
    if n_parsed != n_noise:
        raise _not_provable(f"noise grammar mismatch: {n_parsed} noise lines parsed but {n_noise} noise lines present")


def _prove_acceptance(text: str, stage: np.ndarray, p_factor: float, n_det: int) -> None:
    info = _determinism(text)
    if not info.get("ok") or info.get("rejected"):
        reason = info.get("error") or ("propagation-class reject" if info.get("rejected") else "unavailable")
        raise _not_provable(f"the detector determinism verdict is unavailable ({reason})")
    if int(info.get("num_detectors", n_det)) != n_det:
        raise _not_provable(f"detector determinism reports {info.get('num_detectors')} detectors, the sampler {n_det}")
    det = set(int(d) for d in info["deterministic_detectors"])
    gauge = [int(d) for d in np.flatnonzero(stage >= 0) if int(d) not in det]
    if gauge:
        raise _not_provable(f"checked detector(s) {gauge[:8]} are not deterministic in the noiseless circuit (gauge); "
                            "give them stage -1")
    _prove_noise(text, p_factor)


# ── compile ────────────────────────────────────────────────────────────────────────────────────────────────────────

def _stage_array(stage_of_detector) -> np.ndarray:
    a = np.asarray(stage_of_detector)
    if a.ndim != 1:
        raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", f"stage_of_detector must be 1-D, got shape {a.shape}")
    if a.size and (a.dtype == np.bool_ or not np.issubdtype(a.dtype, np.integer)):
        raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", f"stage_of_detector must hold integers, got dtype {a.dtype}")
    return a.astype(np.int64)


def _default_n_stages(stage: np.ndarray) -> int:
    return int(stage.max()) + 1 if stage.size and int(stage.max()) >= 0 else 0


def _make_program(engine, stage: np.ndarray, text: str, p_factor: float, decisions: bool,
                  n_stages: "int | None" = None) -> AttemptProgram:
    """Build and register a program on an engine (internal: :func:`compile` is the only caller outside tests)."""
    n_st = _default_n_stages(stage) if n_stages is None else int(n_stages)
    prog = object.__new__(AttemptProgram)
    st = stage.copy()
    st.flags.writeable = False
    for k, v in (("_sampler", engine), ("_stage", st), ("_n_stages", n_st),
                 ("_text_sha256", hashlib.sha256(text.encode("utf-8")).hexdigest()), ("_p_factor", p_factor),
                 ("_decisions", decisions), ("_lut", _stage_lut(st, n_st)),
                 ("_monotone", bool(st.size == 0 or (st.min() >= 0 and bool(np.all(np.diff(st) >= 0))))),
                 ("_nbytes", (st.size + 7) // 8)):
        object.__setattr__(prog, k, v)
    _PROGRAMS[prog] = True
    return prog


def compile(text: str, stage_of_detector, *, p_factor: float = 1.0, decisions: bool = True,  # noqa: A001
            n_stages: "int | None" = None) -> AttemptProgram:
    """Compile an attempt circuit with its stage map and prove P(accept) > 0, or refuse by name.

    Parameters
    ----------
    text:
        The attempt circuit (xtim circuit text). IF blocks are refused (``ATTEMPT_IF_PARTITIONED``).
    stage_of_detector:
        Integer per detector: its stage in ``[0, n_stages)``, or ``-1`` (unchecked: never aborts).
    n_stages:
        The number of stages, i.e. the column count of every ``aborts`` result (recorded on the program). ``None``
        (default): the largest stage + 1. An explicit value may exceed it (stages without a detector in this attempt
        get all-zero columns); at most 255.
    p_factor, decisions:
        As :func:`xtim.compile_twirl_sampler` (compiled with ``selfcheck=0``). The proof uses the same p_factor.

    Raises
    ------
    XtimAttemptRefusal
        ``ATTEMPT_STAGE_MAP`` (length, values, n_stages > 255), ``ATTEMPT_IF_PARTITIONED``, or
        ``ATTEMPT_ACCEPT_NOT_PROVABLE: <cause>[, line <k>: <line>]`` (module docstring, "Acceptance proof").
    ValueError, XtimTwirlRefusal
        The engine compile's own refusals.
    """
    from .twirl import PartitionedTwirlSampler, compile_twirl_sampler
    if not isinstance(text, str):
        raise TypeError(f"xtim.attempts.compile expects circuit text (str), got {type(text).__name__}")
    p_factor = float(p_factor)
    decisions = bool(decisions)
    stage = _stage_array(stage_of_detector)
    if stage.size and int(stage.min()) < -1:
        raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", f"stage values must be >= -1, got {int(stage.min())}")
    if stage.size and int(stage.max()) >= ACCEPT:
        raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", f"at most 255 stages (stage <= 254), got {int(stage.max())}")
    if n_stages is not None:
        if isinstance(n_stages, bool):
            raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", "n_stages must be an int, got a bool")
        try:
            n_stages = operator.index(n_stages)
        except TypeError:
            raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", f"n_stages must be an int, got {type(n_stages).__name__}") \
                from None
        if not _default_n_stages(stage) <= n_stages <= ACCEPT:
            raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", f"n_stages must be in [max stage + 1, 255] = "
                                     f"[{_default_n_stages(stage)}, 255], got {n_stages}")
    s = compile_twirl_sampler(text, p_factor=p_factor, selfcheck=0, decisions=decisions)
    if isinstance(s, PartitionedTwirlSampler):
        raise XtimAttemptRefusal("ATTEMPT_IF_PARTITIONED", "the attempt circuit has IF blocks on INPUT_BITS (a "
                                 "partitioned sampler has no single attempt stream)")
    engine = getattr(s, "_inner", s)
    n_det = int(engine.num_detectors)
    if stage.size != n_det:
        raise XtimAttemptRefusal("ATTEMPT_STAGE_MAP", f"stage_of_detector has {stage.size} entries, the circuit has "
                                 f"{n_det} detectors")
    _prove_acceptance(text, stage, p_factor, n_det)
    return _make_program(engine, stage, text, p_factor, decisions, n_stages)


# ── sample until accept ────────────────────────────────────────────────────────────────────────────────────────────

def _draw(engine, shots: int, seed, threads):
    """b8-packed detectors of the next ``shots`` shots of ``engine`` (seed int: reseed; None: continue)."""
    out = engine.sample(int(shots), seed, None, None, postselect=None, threads=threads)
    return out[0]


def _check_seed(seed) -> int:
    if seed is None:
        raise XtimAttemptRefusal("ATTEMPT_SEED", "seed=None is refused: every call opens its stream with an explicit "
                                 "seed (an int in [0, 2^64))")
    if isinstance(seed, bool):
        raise XtimAttemptRefusal("ATTEMPT_SEED", "seed must be an int in [0, 2^64), got a bool")
    try:
        seed = operator.index(seed)
    except TypeError:
        raise XtimAttemptRefusal("ATTEMPT_SEED", f"seed must be an int in [0, 2^64), got {type(seed).__name__}") \
            from None
    if not 0 <= seed <= _M64:
        raise XtimAttemptRefusal("ATTEMPT_SEED", f"seed must be in [0, 2^64), got {seed}")
    return seed


def _int_or_auto(name: str, v):
    """``"auto"``, or ``v`` as a Python int >= 1 (any integer type via operator.index; bool refused)."""
    if isinstance(v, str):
        if v == "auto":
            return v
    elif not isinstance(v, (bool, np.bool_)):
        try:
            i = operator.index(v)
        except TypeError:
            i = None
        if i is not None and i >= 1:
            return int(i)
    raise XtimAttemptRefusal("ATTEMPT_ARGUMENT", f"{name} must be an int >= 1 or 'auto', got {v!r}")


def sample_until_accept(prog: AttemptProgram, rows: int, seed: int, *, min_round=1, threads=1) -> UntilAccept:
    """Per row, the attempts until its first accept (module docstring: round rule, stream, statistics).

    Parameters
    ----------
    prog:
        An :class:`AttemptProgram` from :func:`compile` (anything else is refused, ``ATTEMPT_NOT_A_PROGRAM``).
    rows:
        Number of output rows (>= 0; 0 returns empty arrays without calling the engine).
    seed:
        int in [0, 2^64). ``None`` is refused (``ATTEMPT_SEED``).
    min_round:
        An int >= 1 (the round floor m_j) or ``"auto"`` (m_j = min(4096, ceil(24 (D_j + 2) / (A_j + 1))); its
        constants are part of the byte contract, module docstring). Note:
        ``"auto"`` starts at m_0 = 48 (a prior of P~ = 1/2, no pilot), so a call of very few rows draws at least 48
        shots: drawn / consumed can be large for tiny takes at high P(accept) (bounded by m H_m per call; the law is
        unaffected). Pass a small int for such takes.
    threads:
        Engine threads for rounds of at least 16 384 shots (an int >= 1, any integer type, or ``"auto"``; validated
        before any draw); smaller rounds run on one. The result does not depend on it.

    Returns
    -------
    UntilAccept(attempts int64[rows], aborts int64[rows, n_stages], drawn int, calls int)
        Fields read by name (not a tuple). ``attempts == aborts.sum(1) + 1``. The expected total is about rows / P(accept): a small P(accept) makes a
        long call, never an error (the program carries the proof that P(accept) > 0).
    """
    if type(prog) is not AttemptProgram or prog not in _PROGRAMS:
        raise XtimAttemptRefusal("ATTEMPT_NOT_A_PROGRAM", f"expected an AttemptProgram from xtim.attempts.compile, got "
                                 f"{type(prog).__name__}")
    seed = _check_seed(seed)
    if isinstance(rows, bool):
        raise XtimAttemptRefusal("ATTEMPT_ARGUMENT", "rows must be an int >= 0, got a bool")
    try:
        rows = operator.index(rows)
    except TypeError:
        raise XtimAttemptRefusal("ATTEMPT_ARGUMENT", f"rows must be an int >= 0, got {type(rows).__name__}") from None
    if rows < 0:
        raise XtimAttemptRefusal("ATTEMPT_ARGUMENT", f"rows must be >= 0, got {rows}")
    min_round = _int_or_auto("min_round", min_round)
    threads = _int_or_auto("threads", threads)       # a Python int (numpy integers too) or "auto", before any draw
    n_st = prog._n_stages
    if rows == 0:
        return UntilAccept(np.zeros(0, np.int64), np.zeros((0, n_st), np.int64), 0, 0)
    engine = prog._sampler
    key = id(engine)
    with _LOCK:
        if key in _ACTIVE:
            raise XtimAttemptRefusal("ATTEMPT_REENTRY", "this program's engine sampler is already inside a "
                                     "sample_until_accept call (nested, or concurrent from another thread)")
        _ACTIVE.add(key)
    try:
        return _run(prog, engine, rows, seed, min_round, threads, int(_SEGMENT_BITS))
    finally:
        with _LOCK:
            _ACTIVE.discard(key)


def _run(prog, engine, rows, seed, min_round, threads, seg_bits) -> UntilAccept:
    n_st = prog._n_stages
    seg_len = 1 << seg_bits
    attempts = np.zeros(rows, np.int64)
    aborts = np.zeros((rows, n_st), np.int64)
    pend = np.arange(rows, dtype=np.int64)
    drawn = 0                       # D: stream shots drawn so far (= the next stream position)
    accepted = 0                    # A: rows that accepted (consumed first accepts)
    calls = 0
    auto = isinstance(min_round, str)
    while pend.size:
        L = int(pend.size)
        m = min(_AUTO_CAP, -(-_AUTO_K * (drawn + 2) // (accepted + 1))) if auto else int(min_round)
        q = max(1, -(-m // L))
        n = L * q
        t = threads if n >= _THREADS_MIN_SHOTS else 1
        parts = []
        pos, end = drawn, drawn + n
        while pos < end:                            # split at segment boundaries
            s = pos >> seg_bits
            stop = min(end, (s + 1) * seg_len)
            sd = segment_seed(seed, s) if pos == s * seg_len else None
            parts.append(prog.classify(_draw(engine, stop - pos, sd, t)))
            calls += 1
            pos = stop
        st = (parts[0] if len(parts) == 1 else np.concatenate(parts)).reshape(L, q)
        acc = st == ACCEPT
        hit = acc.any(axis=1)
        k = np.where(hit, acc.argmax(axis=1) + 1, q)          # shots each row consumes this round
        attempts[pend] += k
        if n_st:
            ab = (np.arange(q)[None, :] < k[:, None]) & ~acc    # consumed aborts (stage < n_st)
            r, c = np.nonzero(ab)
            cnt = np.bincount(r * n_st + st[r, c].astype(np.int64), minlength=L * n_st).reshape(L, n_st)
            aborts[pend] += cnt
        drawn += n
        accepted += int(hit.sum())
        pend = pend[~hit]
    return UntilAccept(attempts, aborts, drawn, calls)
