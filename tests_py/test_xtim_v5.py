"""End-to-end Python test suite for xtim v5.0 (PyO3 + xdem 3)."""
from __future__ import annotations

import math
import numpy as np
import pytest
import xtim


T_CIRCUIT = """
RX 0
T 0
DEPOLARIZE1(0.01) 0
T_DAG 0
MX 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""

CCZ_CIRCUIT = """
H 0 1 2 3
DEPOLARIZE1(0.02) 0 1 2 3
CCZ 0 1 2
T 3
CX 0 3
DEPOLARIZE2(0.03) 0 3
CX 0 3
T_DAG 3
CCZ 0 1 2
H 0 1 2 3
M 0 1 2 3
DETECTOR rec[-4]
DETECTOR rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
OBSERVABLE_INCLUDE(1) rec[-1]
"""


def test_version_and_t_exact_ler():
    assert xtim.__version__ == "5.0.0"
    c = xtim.Circuit(T_CIRCUIT)
    assert c.num_qubits == 1
    assert c.num_detectors == 0
    assert c.num_observables == 1

    model = c.compile_xdem()
    assert model.num_detectors == 0
    assert model.num_observables == 1
    assert model.num_lines >= 1

    # Round-trip text and binary caches.
    txt = model.to_text()
    assert txt.startswith("xdem 3")
    m_txt = xtim.FactoredXdem.from_text(txt)
    m_bin = xtim.FactoredXdem.from_bytes(model.to_bytes())
    assert m_txt.num_lines == model.num_lines
    assert m_bin.num_lines == model.num_lines

    # Exact LER for DEPOLARIZE1(p) between T and T_DAG on |+>:
    # X error (p/3) flips obs with prob 1/2, Y error (p/3) flips obs with prob 1/2,
    # Z error (p/3) flips obs with prob 1 -> total = (2/3) * p = 0.006666...
    sampler = model.sampler()
    dets, obs = sampler.sample(200_000, seed=7, threads=2)
    assert dets.shape == (200_000, 0)
    assert obs.shape == (200_000, 1)
    flips = np.unpackbits(obs, axis=1, bitorder="little")[:, 0]
    ler = float(flips.mean())
    expected = 2.0 / 3.0 * 0.01
    assert abs(ler - expected) < 5 * math.sqrt(expected * (1 - expected) / 200_000)


def test_ccz_postselect_and_backends():
    c = xtim.Circuit(CCZ_CIRCUIT)
    model = c.compile_xdem()
    model.validate(flat=True, r2b=True)

    refs = {}
    for backend in ("auto", "flat", "bitsliced", "sparse"):
        s = model.sampler(backend=backend)
        dets1, obs1 = s.sample(40_000, seed=123, threads=1)
        dets4, obs4 = s.sample(40_000, seed=123, threads=4)
        assert np.array_equal(dets1, dets4)
        assert np.array_equal(obs1, obs4)

        ps1 = s.sample(40_000, seed=456, threads=1, postselect="all")
        ps4 = s.sample(40_000, seed=456, threads=4, postselect=[True, True])
        assert ps1.passed == ps4.passed
        assert ps1.early == ps4.early
        assert np.array_equal(ps1.dets, ps4.dets)
        assert np.array_equal(ps1.obs, ps4.obs)
        assert np.all(ps1.dets == 0)
        refs[backend] = ps1.acceptance_rate

    for b in ("flat", "bitsliced", "sparse"):
        assert abs(refs[b] - refs["flat"]) < 0.02


def test_causal_query_and_short_compose():
    cm = xtim.CausalModel.compile(CCZ_CIRCUIT, handles=False)
    assert cm.num_detectors == 2
    assert cm.num_observables == 2

    q = cm.query()
    lines, _ = cm.sample_noise(12345)
    flips_s, eta_s = q.compose_sparse(lines)
    flips_sh, eta_sh = q.compose_short(lines)
    assert flips_s == flips_sh
    law = q.law_sparse(lines)
    assert "rank" in law and "offset" in law and "coins" in law

    # Pure-CCZ circuit enables short_gates + short_legs.
    pure_ccz = """
    H 0 1 2
    DEPOLARIZE1(0.02) 0 1 2
    CCZ 0 1 2
    DEPOLARIZE2(0.02) 0 1
    CCZ 0 1 2
    H 0 1 2
    M 0 1 2
    DETECTOR rec[-3]
    OBSERVABLE_INCLUDE(0) rec[-2]
    OBSERVABLE_INCLUDE(1) rec[-1]
    """
    cm_ccz = xtim.CausalModel.compile(pure_ccz, handles=False)
    q_ccz = cm_ccz.query()
    assert q_ccz.short_gates == 2
    ccz_lines, _ = cm_ccz.sample_noise(777)
    assert isinstance(q_ccz.short_legs(ccz_lines), list)

    shot = cm.shot(lines, seed=99)
    shot.advance(2)
    probs = shot.observables_target_probabilities(
        [[False, False], [True, False], [False, True], [True, True]]
    )
    assert abs(sum(probs) - 1.0) < 1e-12
    p0 = shot.observables_zero_probability()
    assert abs(p0 - probs[0]) < 1e-12


def test_v1_and_stim_dem_and_mwpm():
    c = xtim.Circuit(CCZ_CIRCUIT)
    det = c.detector_determinism()
    assert det["gauge_detectors"] == []
    assert det["gauge_observables"] == []

    v1_text = c.detector_error_model_text(format="xdem1")
    s_v1 = xtim.XdemSampler(v1_text)
    assert not s_v1.is_v3
    d1, o1 = s_v1.sample(1000, seed=5)
    assert d1.shape == (1000, 1) and o1.shape == (1000, 1)

    stim_dem_text = c.detector_error_model_text(format="stim")
    assert "error(" in stim_dem_text

    # SparseMwpm smoke test (chain of 3 nodes with boundary at 0 and 2)
    g = xtim.SparseMwpm.from_edges(
        3,
        [(0, None, 10), (0, 1, 10), (1, 2, 10), (2, None, 10)],
    )
    edges, w = g.decode_edges([0, 2])
    assert w == 20
    assert len(edges) == 2


def test_errors_raise_typed_exceptions():
    with pytest.raises(xtim.XtimParseError):
        xtim.Circuit("NOT_A_GATE 0\n")
    with pytest.raises(ValueError):
        xtim.Circuit(CCZ_CIRCUIT).compile_xdem().sampler(backend="nope")
    with pytest.raises(ValueError):
        xtim.Circuit(CCZ_CIRCUIT).detector_error_model_text(
            format="xdem3", decompose_errors=True
        )
    with pytest.raises(xtim.XtimParseError):
        xtim.Circuit("aé 0\n")


def test_audit_regressions_python_api(tmp_path):
    import gc

    pure_ccz = """
    H 0 1 2
    DEPOLARIZE1(0.03) 0 1 2
    CCZ 0 1 2
    DEPOLARIZE2(0.03) 0 1
    CCZ 0 1 2
    H 0 1 2
    M 0 1 2
    DETECTOR rec[-3]
    OBSERVABLE_INCLUDE(0) rec[-2]
    OBSERVABLE_INCLUDE(1) rec[-1]
    """
    c = xtim.Circuit(pure_ccz)
    model = c.compile_xdem()

    # 1. FactoredXdem.query() & causal_model() preserve gates + pure_ccz and share model safely.
    q = model.query()
    assert q.short_gates == 2
    cm = model.causal_model()
    lines, _ = cm.sample_noise(42)
    assert isinstance(q.short_legs(lines), list)

    # 2. Lifetime safety: deleting CausalModel leaves CausalShot and Query alive and valid.
    shot = cm.shot(lines, seed=7)
    del cm
    gc.collect()
    shot.advance(1)
    probs = shot.observables_target_probabilities(
        [[False, False], [True, False], [False, True], [True, True]]
    )
    assert abs(sum(probs) - 1.0) < 1e-12
    assert isinstance(q.compose_short(lines), tuple)

    # 3. OOB line IDs and overflowing shot counts raise clean Python exceptions.
    with pytest.raises(ValueError):
        q.short_legs([999_999])
    with pytest.raises(ValueError):
        shot.toggle_lines([999_999])
    sampler = model.sampler()
    with pytest.raises((OverflowError, MemoryError)):
        sampler.sample(10**16, seed=1)
    with pytest.raises(OverflowError):
        sampler.sample(1 << 63, seed=1)

    # 4. PsSampleResult supports 2-tuple unpacking `(dets, obs) = ps` matching `sample()`.
    ps = sampler.sample(2000, seed=9, postselect="all")
    ps_dets, ps_obs = ps
    assert ps_dets.shape[0] == ps.passed and ps_obs.shape[0] == ps.passed

    # 5. Reusable Scorer matches FactoredXdem.score with both uint8 and bool dets.
    scorer = model.scorer()
    det_u8 = np.zeros((1,), dtype=np.uint8)
    det_bool = np.zeros((1,), dtype=bool)
    for corr in ("none", "r2b", "optimal"):
        r_ref = model.score([0], [0], det_u8, correction=corr)
        r_u8 = scorer.score([0], [0], det_u8, correction=corr)
        r_b = scorer.score([0], [0], det_bool, correction=corr)
        assert r_ref["score"] == r_u8["score"] == r_b["score"] == 1.0
        assert r_ref["action"] == r_u8["action"] == r_b["action"]

    # 6. PathLike support in FactoredXdem.save/load.
    p_bin = tmp_path / "model.xdem3b"
    model.save(p_bin)
    loaded = xtim.FactoredXdem.load(p_bin)
    assert loaded.num_lines == model.num_lines
    s_file = loaded.sampler()
    assert s_file.is_v3

    # 7. SparseMwpm: decode_batch works and live mutation methods are not exposed in Python.
    g = xtim.SparseMwpm.from_edges(
        3,
        [(0, None, 10), (0, 1, 10), (1, 2, 10), (2, None, 10)],
    )
    assert not hasattr(g, "set_edge")
    assert not hasattr(g, "edge_w")
    packed = np.array([[0b101], [0b010], [0b000]], dtype=np.uint8)
    edge_lists, weights = g.decode_batch(packed)
    assert weights == [20, 20, 0]
    assert len(edge_lists) == 3
    # Overrides still work cleanly in Python.
    _, w_ov = g.decode_edges([0, 2], overrides=[(1, 1), (2, 1)])
    assert w_ov == 2
    _, w_after = g.decode_edges([0, 2])
    assert w_after == 20


def test_readme_quickstart_snippets():
    circuit = """
RX 0
T 0
DEPOLARIZE1(0.01) 0
T_DAG 0
MX 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""
    c = xtim.Circuit(circuit)
    model = c.compile_xdem()
    sampler = model.sampler()
    dets, obs = sampler.sample(10_000, seed=1)
    flips = np.unpackbits(obs, axis=1, bitorder="little")[:, 0]
    assert 0.0 <= float(flips.mean()) <= 0.05

    ps = sampler.sample(10_000, seed=1, postselect="all")
    assert ps.passed == 10_000 and ps.attempts == 10_000 and ps.acceptance_rate == 1.0

    cm = c.compile_causal_model(handles=True)
    lines, _ = cm.sample_noise(1)
    shot = cm.shot(lines, seed=1)
    shot.advance(cm.num_detectors)
    p_zero = shot.observables_zero_probability()
    assert 0.0 <= p_zero <= 1.0

    q = cm.query()
    flips_q, eta_q = q.compose_sparse(lines)
    law_q = q.law_sparse(lines)
    assert isinstance(flips_q, list) and isinstance(eta_q, list) and "rank" in law_q


def test_examples_run_cleanly():
    import subprocess
    import sys
    from pathlib import Path

    examples_dir = Path(__file__).resolve().parent.parent / "examples"
    scripts = sorted(examples_dir.glob("*.py"))
    assert len(scripts) >= 3, f"expected example scripts in {examples_dir}"
    for script in scripts:
        proc = subprocess.run(
            [sys.executable, "-P", str(script)],
            cwd="/tmp",
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"{script.name} failed (rc={proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
        assert proc.stdout.strip(), f"{script.name} produced empty stdout"


def test_benchmark_script_runs_on_examples():
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    bench_script = repo_root / "benchmarks" / "bench_xtim.py"
    examples_dir = repo_root / "examples"
    proc = subprocess.run(
        [
            sys.executable,
            "-P",
            str(bench_script),
            str(examples_dir),
            "--shots",
            "2000",
            "--repeats",
            "1",
        ],
        cwd="/tmp",
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"bench_xtim.py failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    table_lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("| ")]
    expected_stims = sorted(examples_dir.glob("*.stim"))
    assert len(table_lines) >= 2 + len(expected_stims)
    assert "| circuit |" in table_lines[0]
    for stim_file in expected_stims:
        assert f"`{stim_file.stem}`" in proc.stdout


def test_public_api_docstrings_and_stubs():
    import ast
    from pathlib import Path

    repo_root = Path(__file__).resolve().parent.parent
    pyi_path = repo_root / "python" / "xtim" / "_xtim.pyi"
    init_path = repo_root / "python" / "xtim" / "__init__.py"

    def _top_level_names(path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        names: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(node.name)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                names.add(node.target.id)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
        return names

    stub_and_init_names = _top_level_names(pyi_path) | _top_level_names(init_path)

    # Installed package must also ship PEP 561 stub and py.typed marker.
    installed_pkg = Path(xtim.__file__).resolve().parent
    assert (installed_pkg / "_xtim.pyi").is_file()
    assert (installed_pkg / "py.typed").is_file()

    for name in xtim.__all__:
        assert name in stub_and_init_names, f"{name!r} missing from _xtim.pyi / __init__.py"
        if name == "__version__":
            continue
        obj = getattr(xtim, name)
        doc = getattr(obj, "__doc__", None)
        assert isinstance(doc, str) and doc.strip(), f"xtim.{name} has empty docstring"


def test_python_ux_polish_and_edge_cases(tmp_path):
    from pathlib import Path

    # PathLike guards and informative errors.
    with pytest.raises(TypeError, match="from_file"):
        xtim.Circuit(Path("/tmp/not_text.stim"))
    with pytest.raises(TypeError, match=r"FactoredXdem\.load"):
        xtim.XdemSampler(Path("/tmp/not_model.xdem3"))
    with pytest.raises(FileNotFoundError):
        xtim.FactoredXdem.load(tmp_path / "missing.xdem3b")

    # bytearray support, clean reprs, and NumPy 2D targets.
    c = xtim.Circuit(T_CIRCUIT)
    model = c.compile_xdem()
    s_ba = xtim.XdemSampler(bytearray(model.to_bytes()))
    assert s_ba.is_v3
    assert "FactoredXdem(" in repr(model)
    assert "Scorer(" in repr(model.scorer())
    assert "XdemSampler(" in repr(s_ba)

    cm = c.compile_causal_model(handles=False)
    shot = cm.shot([], seed=1)
    shot.advance(cm.num_detectors)
    assert "CausalModel(" in repr(cm)
    assert "CausalShot(" in repr(shot)
    assert "Query(" in repr(cm.query())
    probs_bool = shot.observables_target_probabilities(np.array([[False], [True]], dtype=bool))
    probs_u8 = shot.observables_target_probabilities(np.array([[0], [1]], dtype=np.uint8))
    assert probs_bool == probs_u8 == [1.0, 0.0]

    g = xtim.SparseMwpm.from_edges(2, [(0, 1, 5)])
    assert "SparseMwpm(" in repr(g)
