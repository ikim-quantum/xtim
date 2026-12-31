"""xtim 5.0 — Pure-Rust extended detector error model (xdem 3) compiler, sampler, and decoder toolkit.

Quick start:

    import xtim

    c = xtim.Circuit(stim_text)
    model = c.compile_xdem()                       # FactoredXdem (xdem 3)
    sampler = model.sampler()                      # XdemSampler (auto backend)
    dets, obs = sampler.sample(1_000_000, seed=1)  # Stim b8-packed uint8 NumPy arrays
    ps = sampler.sample(1_000_000, seed=1, postselect="all")
"""
from __future__ import annotations

import math
import os
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from . import _xtim
from ._xtim import (
    CausalModel,
    CausalShot,
    FactoredXdem,
    PsSampleResult,
    Query,
    Scorer,
    SparseMwpm,
    XdemSampler,
    XtimDemError,
    XtimError,
    XtimParseError,
    XtimXdemError,
    canonical_report,
    compile_xdem1_text,
    compile_xdem3,
    detector_determinism,
    output_state,
    resolve_branches,
)

if TYPE_CHECKING:
    from ._xtim import Backend, DeterminismReport, OutputStateReport

__version__: str = _xtim.__version__

__all__ = [
    "__version__",
    "Circuit",
    "FactoredXdem",
    "Scorer",
    "XdemSampler",
    "PsSampleResult",
    "CausalModel",
    "CausalShot",
    "Query",
    "SparseMwpm",
    "XtimError",
    "XtimParseError",
    "XtimXdemError",
    "XtimDemError",
    "compile_xdem3",
    "compile_xdem1_text",
    "detector_determinism",
    "canonical_report",
    "output_state",
    "resolve_branches",
]


class _UnsetType:
    def __repr__(self) -> str:
        return "<default>"


_UNSET: Any = _UnsetType()


def _disjoint_threshold(approximate_disjoint_errors: bool | float) -> float:
    if isinstance(approximate_disjoint_errors, bool):
        return 1.0 if approximate_disjoint_errors else 0.0
    t = float(approximate_disjoint_errors)
    if not (0.0 <= t <= 1.0):
        raise ValueError(f"approximate_disjoint_errors must be bool or float in [0, 1], got {t!r}")
    return t


def _clifford_cutoff(cutoff: int | float | None) -> int:
    if cutoff is None or (isinstance(cutoff, float) and math.isinf(cutoff) and cutoff > 0):
        return -1
    if isinstance(cutoff, bool) or not isinstance(cutoff, int) or cutoff < 0:
        raise ValueError(f"clifford_cutoff must be None, math.inf, or a non-negative int, got {cutoff!r}")
    return cutoff


class Circuit:
    """A Stim-superset circuit supporting Clifford + T / CS / CCZ / CCX / CH gates.

    Accepts a Stim-format circuit string (or any object whose ``str()`` is a Stim circuit,
    such as ``stim.Circuit``). To load from disk, use ``Circuit.from_file(path)``.
    """

    def __init__(self, text: str) -> None:
        if isinstance(text, os.PathLike):
            raise TypeError("Circuit() takes Stim circuit text, not a file path; use Circuit.from_file(path)")
        if not isinstance(text, str):
            text = str(text)
        self._text = text
        self._num_qubits, self._num_detectors, self._num_observables = _xtim.parse_circuit_info(text)

    @classmethod
    def from_file(cls, path: str | os.PathLike[str]) -> Circuit:
        """Load a Stim-superset circuit from a UTF-8 file at ``path``."""
        return cls(Path(path).read_text(encoding="utf-8"))

    @property
    def text(self) -> str:
        """Source Stim-superset circuit text."""
        return self._text

    @property
    def num_qubits(self) -> int:
        """Number of user qubits referenced by the circuit."""
        return self._num_qubits

    @property
    def num_detectors(self) -> int:
        """Number of ``DETECTOR`` annotations in the circuit."""
        return self._num_detectors

    @property
    def num_observables(self) -> int:
        """Number of ``OBSERVABLE_INCLUDE`` indices in the circuit."""
        return self._num_observables

    def compile_xdem(
        self,
        *,
        handles: bool = False,
        approximate_disjoint_errors: bool | float = False,
    ) -> FactoredXdem:
        """Compile directly to a factored ``xdem 3`` model (``FactoredXdem``)."""
        return compile_xdem3(
            self._text,
            handles=handles,
            approximate_disjoint_errors=_disjoint_threshold(approximate_disjoint_errors),
        )

    def compile_sampler(
        self,
        *,
        backend: Backend = "auto",
        shots_hint: int = 0,
        approximate_disjoint_errors: bool | float = False,
    ) -> XdemSampler:
        """Compile to ``xdem 3`` and build an ``XdemSampler`` without text round-tripping."""
        model = self.compile_xdem(approximate_disjoint_errors=approximate_disjoint_errors)
        return model.sampler(backend=backend, shots_hint=shots_hint)

    def compile_causal_model(
        self,
        *,
        handles: bool = True,
        approximate_disjoint_errors: bool | float = False,
    ) -> CausalModel:
        """Compile to a causal step-by-step ``CausalModel`` (``handles=True`` by default for feedback)."""
        return CausalModel.compile(
            self._text,
            handles=handles,
            approximate_disjoint_errors=_disjoint_threshold(approximate_disjoint_errors),
        )

    def detector_error_model_text(
        self,
        *,
        format: Literal["xdem3", "xdem", "xdem1", "stim"] = "xdem3",
        handles: bool = False,
        approximate_disjoint_errors: bool | float = False,
        decompose_errors: bool = False,
        ignore_decomposition_failures: bool = False,
        drop_gauge_observables: bool = False,
        clifford_cutoff: int | float | None = _UNSET,
        erasure: bool = False,
        require_canonical: bool = False,
    ) -> str:
        """Export the circuit as canonical ``xdem 3`` text (default), flat ``xdem 1`` (``format="xdem1"``),
        or a plain Stim DEM (``format="stim"``)."""
        approx = _disjoint_threshold(approximate_disjoint_errors)
        if format in ("xdem3", "xdem", "xdem1"):
            bad = []
            if decompose_errors:
                bad.append("decompose_errors")
            if ignore_decomposition_failures:
                bad.append("ignore_decomposition_failures")
            if drop_gauge_observables:
                bad.append("drop_gauge_observables")
            if erasure:
                bad.append("erasure")
            if clifford_cutoff is not _UNSET:
                bad.append("clifford_cutoff")
            if bad:
                raise ValueError(
                    f"format={format!r} does not accept Stim-DEM-only option(s): {', '.join(bad)}"
                )
        if format in ("xdem3", "xdem"):
            if require_canonical:
                raise ValueError("format='xdem3' does not accept require_canonical (use format='xdem1')")
            return self.compile_xdem(
                handles=handles,
                approximate_disjoint_errors=approx,
            ).to_text()
        if format == "xdem1":
            if handles:
                raise ValueError("format='xdem1' does not accept handles=True (use format='xdem3')")
            return compile_xdem1_text(
                self._text,
                approximate_disjoint_errors=approx,
                require_canonical=require_canonical,
            )
        if format == "stim":
            if handles:
                raise ValueError("format='stim' does not accept handles=True")
            cutoff_val = 2 if clifford_cutoff is _UNSET else _clifford_cutoff(clifford_cutoff)
            r = _xtim.export_dem_py(
                self._text,
                approximate_disjoint_errors=approx,
                decompose_errors=decompose_errors,
                ignore_decomposition_failures=ignore_decomposition_failures,
                drop_gauge_observables=drop_gauge_observables,
                clifford_cutoff=cutoff_val,
                erasure=erasure,
                require_canonical=require_canonical,
            )
            dropped = float(r.get("clifford_dropped_mass", 0.0))
            if dropped > 0.0:
                warnings.warn(
                    f"Stim DEM export dropped {dropped:.6g} probability mass from non-Clifford channels "
                    f"above clifford_cutoff={cutoff_val}; pass clifford_cutoff=None for exact expansion "
                    f"or erasure=True.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return r["dem"]
        raise ValueError(f"unknown format {format!r}; expected 'xdem3', 'xdem', 'xdem1', or 'stim'")

    def detector_error_model(
        self,
        *,
        approximate_disjoint_errors: bool | float = False,
        decompose_errors: bool = False,
        ignore_decomposition_failures: bool = False,
        drop_gauge_observables: bool = False,
        clifford_cutoff: int | float | None = 2,
        erasure: bool = False,
    ) -> Any:
        """Export a plain ``stim.DetectorErrorModel`` (requires optional ``stim``)."""
        try:
            import stim
        except ImportError:
            raise ImportError(
                "Circuit.detector_error_model() requires 'stim' (install with: pip install 'xtim[decode]')"
            ) from None

        text = self.detector_error_model_text(
            format="stim",
            approximate_disjoint_errors=approximate_disjoint_errors,
            decompose_errors=decompose_errors,
            ignore_decomposition_failures=ignore_decomposition_failures,
            drop_gauge_observables=drop_gauge_observables,
            clifford_cutoff=clifford_cutoff,
            erasure=erasure,
        )
        return stim.DetectorErrorModel(text)

    def detector_determinism(self) -> DeterminismReport:
        """Partition detectors and observables into deterministic vs. gauge sets algebraically."""
        return detector_determinism(self._text)

    def canonical_report(self) -> tuple[bool, str | None]:
        """Check canonical single-stage form, returning ``(is_canonical, reason_or_none)``."""
        return canonical_report(self._text)

    def output_state(
        self,
        qubits: Sequence[int] | None = None,
        *,
        check_only: bool = False,
    ) -> OutputStateReport:
        """Algebraically inspect the noiseless output state on ``qubits`` (or inferred output qubits)."""
        return output_state(self._text, qubits=qubits, check_only=check_only)

    def resolve_branches(self, bits: Sequence[int | bool]) -> Circuit:
        """Resolve ``IF`` branch blocks using decision ``bits``, returning a branch-free ``Circuit``."""
        return Circuit(resolve_branches(self._text, bits))

    def __str__(self) -> str:
        return self._text

    def __repr__(self) -> str:
        return (
            f"Circuit(qubits={self._num_qubits}, detectors={self._num_detectors}, "
            f"observables={self._num_observables})"
        )
