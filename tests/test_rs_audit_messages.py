"""rs-audit E5: error / refusal messages.

- REVIEW-A I1: output_state's RF_OUTPUT_NOT_DETERMINISTIC named measured qubits as "unmeasured qubits" (a measured
  qubit's own wire stays live after the deferral copies its outcome; a witness on it is fixed by that record). The
  list is now correct; code_switching_faithful's message is aedf8c5's text again (aedf8c5 analysed the hoisted noisy
  form there, which happened to list the right qubits).
- REVIEW-A M1: expectation_frames' refusal names unresolved generators by index (g#k) in aedf8c5's basis again
  (tests/data/frame_refusal_numbering_aedf8c5.json: four of the reviewer's 320 renumbered circuits, aedf8c5 results).
- GATES §2: the plain-DEM support-cap refusal counts the detectors the fault actually randomizes (bt27: 15, bt81: 36;
  aedf8c5 printed 16 / 38, counting every detector fed by a randomized read). Evidence: the exact engine's law of the
  named fault (tests/_exact_forced.py) randomizes exactly 15 / 36 detectors over 20 / 38 fair-coin directions."""
import json
import os
from pathlib import Path

import pytest

import xtim
from xtim import _xtim

DATA = Path(__file__).parent / "data"
EX = Path(xtim.__file__).parent / "_examples"

CSF_AEDF8C5 = (
    "RF_OUTPUT_NOT_DETERMINISTIC: the noiseless state of qubits [15, 16, 17] is not pure and fixed independently of "
    "the measurement outcomes. Undetermined output directions (Paulis on your qubits): [X15*X16, X16*X17, Z15*Z16, "
    "Z16*Z17]. They are fixed by the outcomes of measurements [16, 18, 19, 20, 21] (0-based record indices, in "
    "circuit order) and the unmeasured qubits [q18, q19, q20, q21]: close the frame with Pauli feedback from those "
    "records onto the output (CX rec[-k] q, CZ rec[-k] q or CY rec[-k] q), as for a deterministic Stim detector, or "
    "measure the entangled qubits.")


def test_code_switching_faithful_output_message_is_aedf8c5s():
    ok, why = _xtim.output_state_check((EX / "code_switching_faithful.stim").read_text(), [15, 16, 17])
    assert not ok and why == CSF_AEDF8C5


# os100 of the reviewer's random set: q1 is measured (record 1) and its outcome is fed back; aedf8c5 and a531731 both
# called it an unmeasured qubit.
OS100 = ("R 0\nRX 1\nR 2\nRX 3\nDEPOLARIZE1(0.05) 1\nCX 2 0\nS 2\nDEPOLARIZE1(0.05) 1\nDEPOLARIZE1(0.05) 3\nT_DAG 0\n"
         "CX 3 0\nCX 2 3\nT 3\nMY 2\nM 1\nCZ rec[-1] 3\n")


@pytest.mark.parametrize("noisy", [True, False])
def test_measured_qubit_is_not_called_unmeasured(noisy):
    text = OS100 if noisy else "\n".join(l for l in OS100.splitlines() if not l.startswith("DEPOLARIZE")) + "\n"
    ok, why = _xtim.output_state_check(text, [0, 3])
    assert not ok
    assert "unmeasured" not in why, why
    assert "They are fixed by the outcomes of measurements [1] (0-based record indices, in circuit order):" in why


FRAMES = json.loads((DATA / "frame_refusal_numbering_aedf8c5.json").read_text())


@pytest.mark.parametrize("case", FRAMES, ids=[c["name"] for c in FRAMES])
def test_frame_refusal_generator_ids_are_aedf8c5s(case):
    r = _xtim.expectation_frames(case["text"])
    want = case["frames"]
    assert r["refusal"] == want["refusal"]
    assert [list(x) for x in r["required"]] == want["required"]
    assert list(r["column_ok"]) == want["column_ok"] and r["all_ok"] == want["all_ok"]


_EXT = os.environ.get("XTIM_EXTERNAL_CIRCUITS")


@pytest.mark.skipif(not _EXT or not os.path.exists(os.path.join(_EXT or "", "bt27_scored_p1e-3.stim")),
                    reason="needs XTIM_EXTERNAL_CIRCUITS/bt27_scored_p1e-3.stim")
def test_bt27_support_cap_refusal_counts_randomized_detectors():
    text = open(os.path.join(_EXT, "bt27_scored_p1e-3.stim")).read()
    with pytest.raises(Exception) as ei:
        xtim.Circuit(text).detector_error_model_text()
    assert "randomizes 15 detector(s) (and 6 other DEM target(s)) over a support of dimension v = 20" in str(ei.value)
