"""The non-determinism hint names the magic-readout case (user feedback 2026-12-04, item 6; docs/xdem.md §8).

Converting an S circuit to T naively leaves the logical readout measuring a Pauli of a T-rotated state: Pauli feedback
cannot fix that; undoing the T layer noiselessly before the logical MPP does.
"""
import pytest
import xtim
from xtim.errors import XtimDemError

S_VERSION = "RX 0\nZ_ERROR(0.01) 0\nS 0\nS_DAG 0\nMPP X0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
T_NAIVE = "RX 0\nZ_ERROR(0.01) 0\nT 0\nMPP X0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"            # <X> = 1/sqrt2
T_FIXED = "RX 0\nZ_ERROR(0.01) 0\nT 0\nT_DAG 0\nMPP X0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"   # the T layer undone


@pytest.mark.parametrize("fmt", ["xdem", "stim"])
def test_magic_readout_is_named_first(fmt):
    xtim.Circuit(S_VERSION).detector_error_model_text(format=fmt)
    with pytest.raises(XtimDemError) as ei:
        xtim.Circuit(T_NAIVE).detector_error_model_text(format=fmt)
    h = ei.value.hint
    assert "0.707107" in h and "signature of a magic-state readout" in h, h
    assert "undo the non-Clifford layer noiselessly" in h and "T_DAG" in h, h
    if "Pauli feedback that corrects" in h:                                  # the hint with the target list
        assert h.index("magic-state readout") < h.index("Pauli feedback that corrects"), h
    xtim.Circuit(T_FIXED).detector_error_model_text(format=fmt)              # the fix the hint names exports


@pytest.mark.parametrize("fmt", ["xdem", "stim"])
def test_a_later_fractional_target_still_leads(fmt):
    """review fix: every refused target is scanned. D0 is a byproduct (<X0> = 0, named by the engine message), D1 a
    magic readout (<X2> = 1/sqrt2): the magic case leads and names D1"""
    c = ("RX 0\nR 1\nCX 0 1\nM 1\nRX 2\nZ_ERROR(0.01) 0 2\nT 2\nMX 0\nDETECTOR rec[-1]\nMX 2\nDETECTOR rec[-1]\n")
    with pytest.raises(XtimDemError) as ei:
        xtim.Circuit(c).detector_error_model_text(format=fmt)
    e = ei.value
    assert e.nondeterministic == ["D0", "D1"] and len(e.nondeterministic_expectations) == 2, (e.nondeterministic,)
    assert abs(e.nondeterministic_expectations[0]) < 1e-6 and abs(abs(e.nondeterministic_expectations[1]) - 0.5 ** 0.5) < 1e-6
    h = e.hint
    assert "of D1 (neither 0 nor +-1) is the signature of a magic-state readout" in h, h
    assert h.index("magic-state readout") < h.index("Pauli feedback that corrects"), h
    import pickle
    assert pickle.loads(pickle.dumps(e)).nondeterministic_expectations == e.nondeterministic_expectations


def test_sign_unknown_over_capacity():
    """review-2 fix: with the noiseless reference over capacity (XTIM_MAX_STATE_BYTES=1, read once per process: a
    subprocess) the engine prints +-|<P>|; the error then reports nondeterministic_sign_known False, and the hint prints
    the magnitude with +- too, never a definite sign"""
    import os
    import pathlib
    import subprocess
    import sys
    root = pathlib.Path(__file__).resolve().parent.parent
    code = ("import xtim, pickle\n"
            f"c = {T_NAIVE!r}\n"
            "try:\n"
            "    xtim.Circuit(c).detector_error_model_text(format='xdem')\n"
            "except xtim.XtimDemError as e:\n"
            "    f = pickle.loads(pickle.dumps(e))\n"
            "    print('SIGN', e.nondeterministic_sign_known, f.nondeterministic_sign_known)\n"
            "    print('EXP', [round(abs(x), 6) for x in e.nondeterministic_expectations])\n"
            "    print('MSG', e.engine_message)\n"
            "    print('HINT', e.hint)\n")
    env = dict(os.environ, XTIM_MAX_STATE_BYTES="1", PYTHONPATH=str(root))
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    o = out.stdout
    assert "SIGN False False" in o and "EXP [0.707107]" in o, o
    assert "+-0.707107" in o.split("MSG", 1)[1].split("\n", 1)[0], o
    assert "The noiseless expectation +-0.707107 of L0" in o, o
    # uncapped (this process): the sign is known
    with pytest.raises(XtimDemError) as ei:
        xtim.Circuit(T_NAIVE).detector_error_model_text(format="xdem")
    assert ei.value.nondeterministic_sign_known is True


def test_a_byproduct_readout_keeps_the_feedback_advice_first():
    """expectation 0 (a measured byproduct): the Pauli-feedback advice leads; the magic case is still mentioned"""
    c = "RX 0\nR 1\nCX 0 1\nM 1\nZ_ERROR(0.01) 0\nT 0\nT_DAG 0\nMX 0\nDETECTOR rec[-1]\n"   # <X0> = 0
    with pytest.raises(XtimDemError) as ei:
        xtim.Circuit(c).detector_error_model_text(format="xdem")
    h = ei.value.hint
    assert "signature of a magic-state readout" not in h, h
    assert "add the Pauli feedback" in h and "undo the non-Clifford layer noiselessly" in h, h
