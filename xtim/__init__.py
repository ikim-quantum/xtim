"""xtim — a Stim-superset simulator for magic-state preparation.

    import xtim
    sampler = xtim.compile_twirl_sampler(text)          # the circuit declares OUTPUT_QUBITS, frames closed
    buf = sampler.sample_barrier(10**6, seed=7)          # each shot keeps its exact output state
    dets = buf.dets()                                    # Stim b8-packed detection events
    F = xtim.RecordFidelity(sampler).evaluate(buf)       # exact per-shot fidelity of the output register

    dets, obs = sampler.sample(10**6, seed=7)            # detectors / observables only
    dem = xtim.Circuit(text).detector_error_model(approximate_disjoint_errors=True)   # a stim.DetectorErrorModel

A circuit or request outside the model is refused by name (``XtimTwirlRefusal``, ``XtimFidelityRefusal``);
nothing is silently approximated. See README.md.
"""
from __future__ import annotations

# Single source of truth for the version is pyproject.toml's [project] version: read back from the installed
# package metadata, or, in a source tree where xtim is not pip-installed, from the tree's own pyproject.toml with a
# "+dev" marker. No version literal lives here.
def _version() -> str:
    try:
        from importlib.metadata import version

        return version("xtim")
    except Exception:  # not installed (source checkout)
        pass
    try:
        import pathlib
        import tomllib

        pp = pathlib.Path(__file__).resolve().parent.parent / "pyproject.toml"
        project = tomllib.loads(pp.read_text())["project"]
        if project.get("name") == "xtim":
            return f"{project['version']}+dev"
    except Exception:  # no readable pyproject.toml beside the package
        pass
    return "0+unknown"


__version__ = _version()
del _version  # don't leak the helper into the public namespace

from ._xtim import ENGINE_VERSION, NOISELESS_PREFIX_CONTRACT  # noqa: E402
from ._xtim import live_state_bytes, state_budget_bytes  # noqa: E402
from .circuit import (  # noqa: E402
    Circuit,
    DemWithReject,
    PostselectFault,
    TwirlDetectorSampler,
)
from ._noise import scale_noise  # noqa: E402
from .ler import PostselectedLER, postselected_logical_error_rate  # noqa: E402
from .examples import example_path, list_examples, load_example  # noqa: E402
from .errors import (  # noqa: E402
    XtimCapacityError,
    XtimDemError,
    XtimXdemError,
    XtimGpuError,
    XtimError,
    XtimInvariantError,
    XtimParseError,
    XtimPerformanceWarning,
    XtimVerificationWarning,
    XtimCorrectnessWarning,
    XtimDemWarning,
    XtimWarning,
    XtimRejectError,
    XtimStimMissingError,
    XtimTwirlRefusal,
    XtimFidelityRefusal,
    TwirlClass,
)
from .fidelity_helpers import extract_frame  # noqa: E402
# The state route (the default output scoring; unreleased): exact per-shot fidelity of a retained
# OUTPUT_QUBITS state with a target, in the bare state's shared stabilizer frame. The module
# path xtim.record_fidelity keeps working; these are the discoverable names.
from .record_fidelity import RecordFidelity, correction_from_observables  # noqa: E402
# Output-state helpers (docs/usage.md "Output state"): the noiseless output state on qubits the caller names.
from .output_helpers import OutputState, output_candidates, output_is_deterministic, output_state  # noqa: E402
# Port v3: declared-consumption segment surface (facade over existing samplers).
# Import as xtim.port and expose the two nouns + two verbs at the top level.
from . import port  # noqa: E402
from .port import Consume, compile as compile_segment, Segment, Result  # noqa: E402
# Engine-level twirl surface (the record/barrier/decision sampler generation +
# port-contract state objects). This is the public API consumed by adaptq's
# M2b/M3 validation suite; the orchestration layer (feedback/stage_api/tier/...)
# lives in the monorepo and is deliberately NOT part of the standalone package.
# xdem route (docs/xdem.md): file-only sampling of detector_error_model_text(format="xdem") with decoder feedback.
from . import xdem  # noqa: E402
from .xdem import XdemSampler, score_plain  # noqa: E402
# Sample until accept (docs: xtim/attempts.py): per-row attempts and per-stage aborts of a repeated attempt circuit.
from . import attempts  # noqa: E402
from .twirl import (  # noqa: E402
    compile_twirl_sampler,
    compile_twirl_sampler_from_ideal_state,
    bare_state_of,
    input_state_of,
)

__all__ = [
    "__version__",
    "ENGINE_VERSION",
    "NOISELESS_PREFIX_CONTRACT",
    # Port v3
    "port",
    "Consume",
    "compile_segment",
    "Segment",
    "Result",
    # sample until accept
    "attempts",
    "Circuit",
    "DemWithReject",
    "PostselectFault",
    "TwirlDetectorSampler",
    "PostselectedLER",
    "postselected_logical_error_rate",
    "scale_noise",
    "load_example",
    "example_path",
    "list_examples",
    "XtimCapacityError",
    "XtimDemError",
    "XtimXdemError",
    "XtimGpuError",
    "XtimError",
    "XtimInvariantError",
    "XtimParseError",
    "XtimPerformanceWarning",
    "XtimVerificationWarning",
    "XtimCorrectnessWarning",
    "XtimDemWarning",
    "XtimWarning",
    "XtimRejectError",
    "XtimStimMissingError",
    "XtimTwirlRefusal",
    "XtimFidelityRefusal",
    "TwirlClass",
    "live_state_bytes",
    "state_budget_bytes",
    "compile_twirl_sampler",
    "compile_twirl_sampler_from_ideal_state",
    "bare_state_of",
    "input_state_of",
    "extract_frame",
    # xdem route
    "XdemSampler",
    "score_plain",
    # state route
    "RecordFidelity",
    "correction_from_observables",
    # output-state helpers
    "OutputState",
    "output_candidates",
    "output_is_deterministic",
    "output_state",
]


def __dir__() -> list[str]:
    # Keep tab-completion / dir(xtim) to the public surface, hiding the submodules and
    # the `annotations` future-import binding.
    return list(__all__)
