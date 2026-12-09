"""rs-audit C1 (REVIEW-A C1): output_state / output_state_check describe the NOISELESS state, so noise must never
change the verdict. aedf8c5 (4.4.0) analysed the noisy circuit's twirl-sampler normalization: where noise made its
feedback hoist fire, the hoisted form gave a wrong verdict, e.g. `R 0; R 1; X_ERROR(0.01) 1; T 1; MY 1;
CX rec[-1] 0` on qubit 0 was "deterministic" (q0 ends as |m>, m the random MY outcome) while the noiseless circuit
was (correctly) not. a57ed8d's noiseless normalization fixes it; these tests pin the fix.
tests/data/output_noise_verdict_c1.json: six of the 39 circuits of the reviewer's 2000 whose aedf8c5 verdict flipped
with noise (four wrong True, one wrong False, one wrong refusal kind), with the noiseless verdict."""
import json
from pathlib import Path

import pytest

from xtim import _xtim

MINIMAL = "R 0\nR 1\nX_ERROR(0.01) 1\nT 1\nMY 1\nCX rec[-1] 0\n"
CASES = json.loads((Path(__file__).parent / "data" / "output_noise_verdict_c1.json").read_text())


@pytest.mark.parametrize("text", [MINIMAL, MINIMAL.replace("X_ERROR(0.01) 1\n", "")], ids=["noisy", "noiseless"])
def test_minimal_feedback_after_t_is_not_deterministic(text):
    ok, why = _xtim.output_state_check(text, [0])
    assert ok is False and why.startswith("RF_OUTPUT_NOT_DETERMINISTIC"), why
    with pytest.raises(ValueError, match="RF_OUTPUT_NOT_DETERMINISTIC"):
        _xtim.output_state(text, [0])


@pytest.mark.parametrize("p", ["0.01", "0.2", "0.5"])
@pytest.mark.parametrize("channel", ["X_ERROR", "Z_ERROR", "DEPOLARIZE1"])
def test_noise_does_not_change_the_minimal_verdict(channel, p):
    text = MINIMAL.replace("X_ERROR(0.01) 1", f"{channel}({p}) 1") + f"{channel}({p}) 0\n"
    assert _xtim.output_state_check(text, [0]) == _xtim.output_state_check(MINIMAL.replace("X_ERROR(0.01) 1\n", ""), [0])


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_noisy_verdict_equals_noiseless_verdict(case):
    want = case["deterministic"]
    assert case["aedf8c5_noisy"] != want            # the case is one aedf8c5 got wrong
    for text in (case["noisy"], case["clean"]):
        if want == "ERR":
            with pytest.raises(ValueError):
                _xtim.output_state_check(text, case["qubits"])
        else:
            ok, why = _xtim.output_state_check(text, case["qubits"])
            assert ok is want, why
