"""The process-level framed bare-state memo (cpp/src/bare_state_memo.cpp, perf/dem-share-bare).

A compile (exact or twirl engine), a DEM export, detector_determinism and expectation_frame_check
on the same circuit all build the same bare state; the memo serves the later callers from the
first build. (exact-out T5: the exact engine is test API — it runs on xtim._xtim_testapi's OWN engine copy, whose
memo is separate from production's: an exact compile shares no build with the DEM / twirl / determinism paths, and
the counters below are read per copy.) Contract: a hit is byte-identical to a fresh build (XTIM_BARE_MEMO=verify rebuilds
and compares on EVERY hit — a difference raises), every emitted stream / DEM text is identical with
the memo on and off, the memo is bounded (count AND bytes) and lives OUTSIDE the state budget.
The levers are read once per process, so each case runs in a child interpreter.
"""
import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

import xtim
from xtim import _xtim
from xtim import _xtim_testapi  # noqa: F401  (every child imports it: absent -> this module skips, tests/conftest.py)
from _orig_examples import ORIG_EXAMPLES  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXAMPLES = sorted(n + ".stim" for n in ORIG_EXAMPLES)   # the original bundled examples (tests/data)
assert len(EXAMPLES) >= 8, EXAMPLES


def _child(code, env_extra=None, timeout=900):
    env = dict(os.environ)
    for k in ("XTIM_BARE_MEMO", "XTIM_BARE_MEMO_MB", "XTIM_BARE_MEMO_ENTRIES"):
        env.pop(k, None)
    env.update(env_extra or {})
    pre = textwrap.dedent(f"""
        import json, sys, warnings, tempfile
        warnings.simplefilter("ignore")
        import xtim
        from xtim import _xtim
        sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
        import _exact_engine as E                    # exact-out T5: the exact engine is test API (own engine copy)
        import _exact_reference
        from _exact_engine import exact_detector_sampler
        from xtim import _xtim_testapi as TA
        ROOT = {str(ROOT)!r}
        EXAMPLES = {EXAMPLES!r}
        def text_of(name):
            return open(f"{{ROOT}}/tests/data/{{name}}").read()
    """)
    out = subprocess.run([sys.executable, "-c", pre + textwrap.dedent(code)], env=env,
                         capture_output=True, text=True, timeout=timeout)
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1]), out.stderr


# Every consumer path on one circuit, in the order a user runs them: exact compile, DEM, DEM
# (approx), twirl compile, determinism, frame check, DEM again. Returns the streams/texts as hashes.
CONSUMERS = textwrap.dedent("""
    import hashlib, numpy as np
    def H(a):
        return hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:16]
    def leg(fn):
        try:
            return fn()
        except Exception as e:
            return "REFUSED " + type(e).__name__ + ": " + " ".join(str(e).split())[:200]
    def consume(text):
        c = xtim.Circuit(text)
        r = {}
        r["det_exact"] = leg(lambda: H(exact_detector_sampler(c, seed=3).sample(300)))
        r["dem"] = leg(lambda: hashlib.sha256(c.detector_error_model_text().encode()).hexdigest()[:16])
        r["dem_approx"] = leg(lambda: hashlib.sha256(
            c.detector_error_model_text(approximate_disjoint_errors=True).encode()).hexdigest()[:16])
        r["det_twirl"] = leg(lambda: H(c.compile_detector_sampler(seed=6).sample(1000)))
        r["det_twirl2"] = leg(lambda: H(c.compile_detector_sampler(seed=7).sample(1000)))
        r["determinism"] = leg(lambda: hashlib.sha256(
            json.dumps(_xtim.detector_determinism(text), sort_keys=True, default=str).encode()).hexdigest()[:16])
        r["dem2"] = leg(lambda: hashlib.sha256(c.detector_error_model_text().encode()).hexdigest()[:16])
        return r
""")


def _run_consumers(env_extra):
    code = CONSUMERS + textwrap.dedent("""
        res, stats, xstats = {}, {}, {}
        prev, xprev = _xtim.bare_state_memo_stats(), TA.bare_state_memo_stats()
        for name in EXAMPLES:
            res[name] = consume(text_of(name))
            cur, xcur = _xtim.bare_state_memo_stats(), TA.bare_state_memo_stats()
            stats[name] = {k: cur[k] - prev[k] for k in ("hits", "misses", "stores")}
            xstats[name] = {k: xcur[k] - xprev[k] for k in ("hits", "misses", "stores")}
            prev, xprev = cur, xcur
        print(json.dumps(dict(res=res, stats=stats, xstats=xstats, final=_xtim.bare_state_memo_stats(),
                              xfinal=TA.bare_state_memo_stats())))
    """)
    return _child(code, env_extra)


def test_verify_mode_every_hit_rebuilt_and_identical():
    """XTIM_BARE_MEMO=verify: every memo hit is followed by a fresh build and a field-by-field
    (bit-level coefficient) comparison that raises on any difference. Over the bundled examples
    and every consumer path no hit differs, and hits do occur (the DEM after a compile)."""
    out, err = _run_consumers({"XTIM_BARE_MEMO": "verify"})
    assert out["final"]["verify"] is True and out["final"]["enabled"] is True
    assert out["xfinal"]["verify"] is True and out["xfinal"]["enabled"] is True
    # per circuit, per engine copy: the first path misses, every later path hits. Production (DEM, DEM approx, twirl
    # compile, determinism, DEM again): ch_cultivation's DEM refuses before the build, so only the twirl compile
    # (miss) + determinism (hit) build; the `_rate` examples share their gate stream with the `_faithful` ones
    # (noise-only difference) and hit from the start. The test-API copy serves the one exact compile per circuit.
    # Per-circuit production counts, EXACT (rs-audit E3 / REVIEW-A M3: equality, so a change in which route a consumer
    # takes is caught): 1 miss (the first build) + 4 hits (DEM approx, twirl x2, determinism, DEM again after the
    # first DEM's miss: one of the 5 later legs is the miss's own). cultivation_d5 (diagonal, writer-diagonal, no
    # PAULI_EXPECTATION) runs DEM and detector_determinism algebraically with zero bare-state builds: only the two twirl
    # compiles build (1 miss + 1 hit). ch_cultivation and code_switching_faithful 5 hits (their DEM and determinism
    # build too: CH; gauge columns, whose determinism values are the bare state's Born sums, rs-audit E4).
    # code_switching_rate shares code_switching_faithful's gate stream (noise-only difference): 6 hits, no miss.
    want = {"ch_cultivation.stim": (5, 1, 1), "code_switching_faithful.stim": (5, 1, 1),
            "code_switching_rate.stim": (6, 0, 0), "cultivation_d5.stim": (1, 1, 1)}
    for name, s in out["stats"].items():
        assert (s["hits"], s["misses"], s["stores"]) == want.get(name, (4, 1, 1)), (name, s)
    xwant = {"code_switching_rate.stim": (1, 0, 0)}     # the test-API copy: the one exact compile per circuit
    for name, s in out["xstats"].items():
        assert (s["hits"], s["misses"], s["stores"]) == xwant.get(name, (0, 1, 1)), (name, s)
    assert "memo verify" not in err


def test_cultivation_d5_dem_and_determinism_build_no_bare_state():
    """rs-audit E3 / REVIEW-A M3: the algebraic plain-DEM route and the algebraic determinism make zero bare-state
    builds on cultivation_d5 (a memo miss or hit would mean a build was asked for)."""
    out, _ = _child("""
        text = text_of("cultivation_d5.stim")
        c = xtim.Circuit(text)
        _xtim.bare_state_memo_reset_stats()
        c.detector_error_model_text()
        _xtim.detector_determinism(text)
        st = dict(_xtim.bare_state_memo_stats())
        print(json.dumps(st))
    """)
    assert out["misses"] == 0 and out["hits"] == 0 and out["skipped"] == 0, out


def test_streams_identical_with_memo_on_and_off():
    """The memo changes no bytes: DEM texts, detector streams (exact + twirl engines), determinism
    dicts are identical between XTIM_BARE_MEMO=0 (every call builds fresh) and the default."""
    off, _ = _run_consumers({"XTIM_BARE_MEMO": "0"})
    on, _ = _run_consumers({})
    assert off["final"]["enabled"] is False and off["final"]["hits"] == 0
    assert off["final"]["bypassed"] > 0 and off["final"]["entries"] == 0
    assert on["final"]["hits"] > 0
    assert off["res"] == on["res"]


def test_twirl_compile_then_dem_hits():
    """The twirl engine's compile (compile_detector_sampler default) and a DEM export after it
    share one build; a second DEM hits again; a compile after a DEM hits."""
    out, _ = _child(textwrap.dedent("""
        text = text_of("cultivation_d3_faithful.stim")
        c = xtim.Circuit(text)
        _xtim.bare_state_memo_reset_stats()
        s = c.compile_detector_sampler(seed=1)
        a = dict(_xtim.bare_state_memo_stats())
        c.detector_error_model_text(approximate_disjoint_errors=True)
        b = dict(_xtim.bare_state_memo_stats())
        c.detector_error_model_text(approximate_disjoint_errors=True)
        d = dict(_xtim.bare_state_memo_stats())
        s2 = c.compile_detector_sampler(seed=2)
        e = dict(_xtim.bare_state_memo_stats())
        print(json.dumps(dict(a=a, b=b, d=d, e=e)))
    """))
    assert out["a"]["stores"] == 1 and out["a"]["hits"] == 0
    assert out["b"]["hits"] == 1 and out["b"]["stores"] == 1
    assert out["d"]["hits"] == 2
    assert out["e"]["hits"] == 3 and out["e"]["entries"] == 1


def test_bounds_entries_and_bytes():
    """XTIM_BARE_MEMO_ENTRIES=1 keeps at most one entry (LRU eviction); XTIM_BARE_MEMO_MB=0 stores
    nothing (every build skipped, zero bytes held) and still serves every call correctly."""
    code = CONSUMERS + textwrap.dedent("""
        res = {n: consume(text_of(n)) for n in EXAMPLES[:4]}
        print(json.dumps(dict(res=res, stats=_xtim.bare_state_memo_stats())))
    """)
    one, _ = _child(code, {"XTIM_BARE_MEMO_ENTRIES": "1"})
    assert one["stats"]["cap_entries"] == 1
    # EXAMPLES[:4] hold 3 distinct gate streams (code_switching_rate == _faithful up to noise)
    assert one["stats"]["entries"] == 1 and one["stats"]["stores"] == 3, one["stats"]
    assert one["stats"]["evictions"] == 2, one["stats"]
    zero, _ = _child(code, {"XTIM_BARE_MEMO_MB": "0"})
    assert zero["stats"]["cap_bytes"] == 0
    assert zero["stats"]["entries"] == 0 and zero["stats"]["bytes"] == 0
    assert zero["stats"]["stores"] == 0 and zero["stats"]["skipped"] > 0 and zero["stats"]["hits"] == 0
    off, _ = _child(code, {"XTIM_BARE_MEMO": "0"})
    assert one["res"] == zero["res"] == off["res"]


def test_memo_is_outside_the_state_budget():
    """A held memo entry is not chi-scaled state storage: after a compile + DEM (entry held) and
    dropping every Python object, live_state_bytes() is back to its baseline (the 3.1.10 contract)
    while the memo still holds the entry."""
    out, _ = _child(textwrap.dedent("""
        import gc
        text = text_of("cultivation_d3_faithful.stim")
        gc.collect(); E.release_thread_state_scratch()
        live0 = E.live_state_bytes()
        c = xtim.Circuit(text)
        s = exact_detector_sampler(c, seed=3); s.sample(50)
        c.detector_error_model_text(approximate_disjoint_errors=True)
        c.detector_error_model_text(approximate_disjoint_errors=True)
        peak = E.live_state_bytes()
        del s, c
        gc.collect(); E.release_thread_state_scratch()
        st = _xtim.bare_state_memo_stats()
        print(json.dumps(dict(live0=live0, peak=peak, end=E.live_state_bytes(), st=st)))
    """))
    assert out["peak"] > out["live0"]
    assert out["end"] == out["live0"], out
    assert out["st"]["entries"] >= 1 and out["st"]["bytes"] > 0 and out["st"]["hits"] >= 1


def test_default_caps_and_stats_surface():
    st = _xtim.bare_state_memo_stats()
    for k in ("hits", "misses", "stores", "skipped", "evictions", "bypassed", "entries", "bytes",
              "cap_entries", "cap_bytes", "cap_entry_bytes", "enabled", "verify"):
        assert k in st
    if "XTIM_BARE_MEMO_ENTRIES" not in os.environ:
        assert st["cap_entries"] == 8
    if "XTIM_BARE_MEMO_MB" not in os.environ:
        assert st["cap_bytes"] == 256 << 20
    if "XTIM_BARE_MEMO_ENTRY_MB" not in os.environ:
        assert st["cap_entry_bytes"] == 16 << 20
    assert st["bytes"] <= st["cap_bytes"] and st["entries"] <= st["cap_entries"]


def test_large_chi_state_is_never_captured():
    """A state over the per-entry cap (default 16 MiB; a chi = 2^20 BH state is ~97 MB) is skipped
    before any copy: a cold compile_detector_sampler on it costs the build, holds nothing, and a second
    compile rebuilds (never a hit). With the cap raised the same state is stored and hit. Meanwhile
    diagonal detector_error_model_text() exports algebraically with zero bare-state builds."""
    qs = " ".join(map(str, range(20)))
    bh20 = f"RX {qs}\nT {qs}\nCX 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19\nMX {qs}\n"
    out, _ = _child(textwrap.dedent(f"""
        c = xtim.Circuit({bh20!r})
        _xtim.bare_state_memo_reset_stats()
        c.detector_error_model_text()
        dem_st = dict(_xtim.bare_state_memo_stats())
        c.compile_detector_sampler(seed=1)
        a = dict(_xtim.bare_state_memo_stats())
        c.compile_detector_sampler(seed=2)
        b = dict(_xtim.bare_state_memo_stats())
        _xtim.bare_state_memo_set_entry_cap(1 << 30)
        c.compile_detector_sampler(seed=3)
        c.compile_detector_sampler(seed=4)
        d = dict(_xtim.bare_state_memo_stats())
        print(json.dumps(dict(dem_st=dem_st, a=a, b=b, d=d)))
    """))
    assert out["dem_st"]["misses"] == 0 and out["dem_st"]["hits"] == 0 and out["dem_st"]["skipped"] == 0, out["dem_st"]
    assert out["a"]["skipped"] == 1 and out["a"]["entries"] == 0 and out["a"]["bytes"] == 0, out["a"]
    assert out["b"]["skipped"] == 2 and out["b"]["hits"] == 0 and out["b"]["misses"] == 2, out["b"]
    assert out["d"]["stores"] == 1 and out["d"]["hits"] == 1, out["d"]
    assert out["d"]["bytes"] > 64 << 20


@pytest.mark.parametrize("var,value", [("XTIM_BARE_MEMO", "bogus"), ("XTIM_BARE_MEMO", "trace"),
                                       ("XTIM_BARE_MEMO_MB", "12x"), ("XTIM_BARE_MEMO_ENTRIES", "-1"),
                                       ("XTIM_BARE_MEMO_ENTRY_MB", "")])
def test_malformed_lever_is_refused_by_name(var, value):
    """S7 fold (#2): a malformed lever value is a NAMED refusal (ValueError naming the variable and the value) on the
    first memo use — no stderr line, no silent default; the trace mode is gone (``trace`` is refused). An EMPTY value
    is "unset" (the default), as before."""
    env = dict(os.environ)
    for k in ("XTIM_BARE_MEMO", "XTIM_BARE_MEMO_MB", "XTIM_BARE_MEMO_ENTRIES", "XTIM_BARE_MEMO_ENTRY_MB"):
        env.pop(k, None)
    env[var] = value
    code = textwrap.dedent("""
        import json, xtim
        from xtim import _xtim
        out = {}
        for leg, fn in (("stats", _xtim.bare_state_memo_stats),
                        ("dem", lambda: xtim.Circuit("R 0\\nX_ERROR(0.1) 0\\nM 0\\nDETECTOR rec[-1]\\n")
                                             .detector_error_model_text())):
            try:
                fn(); out[leg] = "ok"
            except ValueError as e:
                out[leg] = "ValueError: " + str(e)
        print(json.dumps(out))
    """)
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-4000:]
    got = json.loads(proc.stdout.strip().splitlines()[-1])
    if value == "":
        assert got == {"stats": "ok", "dem": "ok"}
    else:
        for leg in ("stats", "dem"):
            assert got[leg].startswith("ValueError: ") and f"{var}='{value}'" in got[leg], got
    assert "[xtim]" not in proc.stderr and "bare-state memo" not in proc.stderr, proc.stderr
