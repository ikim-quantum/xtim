"""xdem provenance (user feedback 2026-12-04, item 2): detector_error_model_text(format="xdem", provenance=True).

Off (the default) the export is the unchanged call. On, the text is the same file plus `# provenance` comments that
map each error line to the circuit fault locations (channel alternatives, readout flips) it carries, read from the
writer's atom map (the census of the reference route; tests/test_xdem_oracle_configs.py checks that map's physics
against the exact engine).
"""
from pathlib import Path

import numpy as np
import pytest
import xtim
from xtim.xdem import read_provenance

ROOT = Path(__file__).resolve().parent.parent
EX422 = (ROOT / "tests" / "data" / "xdem" / "circuits" / "ex422_obs.stim").read_text()


def _strip(text):
    return "".join(l for l in text.splitlines(keepends=True) if not l.startswith("# provenance "))


@pytest.mark.parametrize("name", ["ex422_obs", "cultivation_d3_faithful", "distillation_15_1_3_gatenoise",
                                  "ch_cultivation", "rm15rep", "toy2obs"])
def test_same_file_plus_comments(name):
    c = (ROOT / "examples" / "xdem" / f"{name}.stim").read_text()
    off = xtim.Circuit(c).detector_error_model_text(format="xdem")
    on = xtim.Circuit(c).detector_error_model_text(format="xdem", provenance=True)
    assert off == (ROOT / "examples" / "xdem" / f"{name}.xdem").read_text()
    if not off.startswith("xdem 1"):
        assert on == off                                   # a conventional output carries no provenance
        return
    assert on != off and _strip(on) == off                 # the same file, plus the comment block at the end
    assert on.startswith(off)
    a, b = xtim.XdemSampler(off), xtim.XdemSampler(on)
    da, sa = a.sample(3000, seed=4)
    db, sb = b.sample(3000, seed=4)
    assert np.array_equal(da, db) and np.array_equal(sa.obs, sb.obs)   # comments change no sample
    prov = read_provenance(on)
    lines = [k for k in prov if k is not None]
    assert lines and all(0 <= k < a.num_lines for k in lines)
    assert len(lines) == a.num_lines                       # every line of these files carries an alternative


def test_ex422_locations():
    """the [[4,2,2]] worked circuit: three faults X, Z, Y on qubit 1 (source lines 21-23), one line each"""
    on = xtim.Circuit(EX422).detector_error_model_text(format="xdem", provenance=True)
    prov = read_provenance(on)
    got = {k: [(d["instruction"], d["qubits"], d["pauli"], d["source_line"], d["p"]) for d in v]
           for k, v in prov.items()}
    assert got == {0: [("X_ERROR", (1,), "X", 21, 0.001)], 1: [("Z_ERROR", (1,), "Z", 22, 0.001)],
                   2: [("Y_ERROR", (1,), "Y", 23, 0.001)]}, got


def test_matches_the_writer_atom_map():
    """the block is the writer's atom map (test API xdem_atom_lines), alternative for alternative"""
    ta = pytest.importorskip("xtim._xtim_testapi")
    from xtim._exact_scope import explicit_exact
    for name in ("cultivation_d3_faithful", "distillation_15_1_3_gatenoise", "rm15rep"):
        c = (ROOT / "examples" / "xdem" / f"{name}.stim").read_text()
        on = xtim.Circuit(c).detector_error_model_text(format="xdem", provenance=True)
        prov = read_provenance(on)
        with explicit_exact():                             # the export is explicit (J-b1)
            atoms = ta.xdem_atom_lines(c)
        flat = sorted((k if k is not None else -1, d["p"], d["pauli"] if d["kind"] == "noise" else "rec",
                       d["record"] if d["kind"] == "readout" else -1) for k, v in prov.items() for d in v)
        ref = sorted((a["line"], a["p"], a["addr"][1] if a["site"] >= 0 else "rec",
                      a["addr"][1] if a["site"] < 0 else -1) for a in atoms)
        assert flat == ref


def test_repeat_steps_are_distinct():
    c = "RX 0\nREPEAT 3 {\n    T 0\n    X_ERROR(0.01) 0\n    T_DAG 0\n}\nMX 0\nDETECTOR rec[-1]\n"
    on = xtim.Circuit(c).detector_error_model_text(format="xdem", provenance=True)
    assert on.startswith("xdem 1")
    locs = [d for v in read_provenance(on).values() for d in v]
    x = [d for d in locs if d["instruction"] == "X_ERROR" and d["source_line"] == 4]
    assert len(x) == 3 and len({d["step"] for d in x}) == 3     # one per REPEAT iteration, told apart by step


def test_capacity_refusal_names_provenance():
    """review fix: under a tight state budget the default export succeeds and provenance=True (the reference route,
    which builds the bare state) raises XtimCapacityError saying so. The budget lever is read once per process."""
    import os
    import subprocess
    import sys
    code = ("import xtim, sys\n"
            "c = open(sys.argv[1]).read()\n"
            "xtim.Circuit(c).detector_error_model_text(format='xdem')\n"
            "try:\n"
            "    xtim.Circuit(c).detector_error_model_text(format='xdem', provenance=True)\n"
            "except xtim.XtimCapacityError as e:\n"
            "    print('REFUSED', e)\n")
    path = ROOT / "examples" / "xdem" / "cultivation_d3_faithful.stim"
    env = dict(os.environ, XTIM_MAX_STATE_BYTES="1", PYTHONPATH=str(ROOT))
    out = subprocess.run([sys.executable, "-c", code, str(path)], cwd=ROOT, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "REFUSED" in out.stdout and "provenance=True runs the xdem writer's reference route" in out.stdout, out.stdout
    assert "export without provenance=True" in out.stdout


def test_option_checks():
    with pytest.raises(ValueError, match="provenance"):
        xtim.Circuit(EX422).detector_error_model_text(provenance=True)
    with pytest.raises(ValueError, match="provenance"):
        xtim.Circuit(EX422).detector_error_model_text(format="xdem", provenance=1)
    assert read_provenance(xtim.Circuit(EX422).detector_error_model_text(format="xdem")) == {}
