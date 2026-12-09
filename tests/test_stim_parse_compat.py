"""rs-audit P1 (REVIEW-B I1 / M3, GATES p3): the string_view stim parser (2423419) must read every input as aedf8c5
(4.4.0 base) read it. This file passes on the aedf8c5 build unchanged (the same DEMs, the same refusal texts).

- `REPEAT 5{` (no space before the brace; stim accepts it) is REPEAT 5.
- `IF d[-0] {` / `IF d[+0] {` are bit 0 (aedf8c5 read the bit with std::stoll).
- `H -0`, `M -0`, `MPP Z-0` are qubit 0 (std::stoi); `-1` stays refused.
- `\\v` and `\\f` separate targets (istringstream >>).
- `INPUT_BITS p -3` / `p 0` / `p -0` say "width must be positive" (std::stoll)."""
import pytest

import xtim
from xtim import _xtim
from xtim.errors import XtimParseError

# two qubits, a noisy layer `{line}` and a deterministic readout
_MEM = "R 0 1\n{line}\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n"


def _dem(text: str) -> str:
    return xtim.Circuit(text).detector_error_model_text()


def test_repeat_brace_without_space():
    spaced = "R 0\nREPEAT 5 {\nX_ERROR(0.125) 0\nM 0\nDETECTOR rec[-1]\n}\n"
    for hdr in ("REPEAT 5{", "repeat 5{", "REPEAT +5{", "REPEAT\t5{", "REPEAT 05{"):
        assert _dem(spaced.replace("REPEAT 5 {", hdr)) == _dem(spaced), hdr


@pytest.mark.parametrize("hdr", ["REPEAT 0{", "REPEAT -5{", "REPEAT x{", "REPEAT 5x{", "REPEAT 5{x", "REPEAT 5",
                                 "REPEAT 99999999999999999999 {"])
def test_repeat_malformed_headers_stay_refused(hdr):
    with pytest.raises(XtimParseError, match="malformed REPEAT"):
        xtim.Circuit(f"R 0\n{hdr}\nM 0\n}}\n")


IF_X = "INPUT_BITS d 1\nR 0\nIF d[0] {\nX 0\n}\nM 0\n"


@pytest.mark.parametrize("bit", ["-0", "+0", "00", "-00"])
def test_if_bit_signed_zero_is_bit_zero(bit):
    assert _xtim.if_driving_bits(IF_X.replace("d[0]", f"d[{bit}]")) == [(0, 0)]


@pytest.mark.parametrize("bit", ["-1", "x", "", "1x"])
def test_if_bit_malformed_stays_refused(bit):
    with pytest.raises(XtimParseError, match="malformed IF"):
        xtim.Circuit(IF_X.replace("d[0]", f"d[{bit}]"))


@pytest.mark.parametrize("line,same", [
    ("X_ERROR(0.25) -0 1", "X_ERROR(0.25) 0 1"), ("X_ERROR(0.25) +0 1", "X_ERROR(0.25) 0 1"),
    ("H -0\nX_ERROR(0.25) 1\nH 0", "H 0\nX_ERROR(0.25) 1\nH 0"),
    ("X_ERROR(0.25) 0\v1", "X_ERROR(0.25) 0 1"), ("X_ERROR(0.25) 0\f1", "X_ERROR(0.25) 0 1"),
    ("MPP(0.25) Z-0", "MPP(0.25) Z0"), ("MPP(0.25) Z1*Z-0", "MPP(0.25) Z1*Z0")])
def test_signed_zero_and_vertical_space_targets(line, same):
    assert _dem(_MEM.format(line=line)) == _dem(_MEM.format(line=same))


def test_measure_minus_zero_is_qubit_zero():
    assert _dem("R 0\nX_ERROR(0.25) 0\nM -0\nDETECTOR rec[-1]\n") == _dem("R 0\nX_ERROR(0.25) 0\nM 0\nDETECTOR rec[-1]\n")


@pytest.mark.parametrize("line", ["H -1", "M -1", "H 1x", "H 2147483648"])
def test_bad_qubit_targets_stay_refused(line):
    with pytest.raises(XtimParseError, match="bad qubit target"):
        xtim.Circuit(_MEM.format(line=line))


@pytest.mark.parametrize("w", ["-3", "0", "-0"])
def test_input_bits_nonpositive_width_text(w):
    with pytest.raises(XtimParseError, match="INPUT_BITS: width must be positive"):
        xtim.Circuit(f"INPUT_BITS p {w}\nR 0\nM 0\n")


@pytest.mark.parametrize("w", ["x", "3x", "99999999999999999999"])
def test_input_bits_invalid_width_text(w):
    with pytest.raises(XtimParseError, match="INPUT_BITS: invalid width"):
        xtim.Circuit(f"INPUT_BITS p {w}\nR 0\nM 0\n")


# rs-audit P2 (REVIEW-B I3; a fix, not aedf8c5 behaviour): an IF bit index past INT_MAX was truncated to int
# (`d[4294967296]` conditioned on bit 0, a silently wrong circuit). It is refused by name, as every out-of-range bit.
@pytest.mark.parametrize("bit", ["1", "2147483647", "2147483648", "4294967296", "4294967297", "9223372036854775807"])
def test_if_bit_out_of_range_refused_by_name(bit):
    with pytest.raises(XtimParseError, match=r"IF: bit index out of range"):
        xtim.Circuit(IF_X.replace("d[0]", f"d[{bit}]"))
    with pytest.raises(ValueError):
        _xtim.if_driving_bits(IF_X.replace("d[0]", f"d[{bit}]"))
