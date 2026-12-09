"""rs-audit T1 (owner ruling 2026-12-09: "Unrequested threading should be fixed, as per our rule").

`XdemSampler(text)` / `XdemSampler.from_file(...)` (full and sampler_only loaders) start no thread unless the caller
asks with `threads=` (> 1). A second process polls the loader process's /proc/<pid>/task while it loads a 720 KiB
extended xdem text over and over: with the default it never sees an extra thread; with threads=4 (the control, so
the probe is known to see the parse's workers) it does. The loaded samplers are the same at every `threads`."""
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

import xtim

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="polls /proc/<pid>/task (Linux)")


def _edge_xdem(n: int) -> str:
    # tests/cpp test_xdem_sampler.cpp make_edge_xdem(n, rot=true): a canonical extended file (the fast parse path)
    out = [f"xdem 1 detectors 3 observables 1 gauge 3 hidden 0 tc {n}",
           "axis Q0 img D0 gauge g0", "axis Q1 img D1 L0 gauge g1", "axis Q2 img D2 gauge g2"]
    ps = ("0.001", "0.002", "0.0005")
    for i in range(n):
        s = f"error({ps[i % 3]}) D{i % 3}"
        if i % 4 == 0:
            s += " L0"
        if i % 2 == 0:
            s += " x Q2"
        if i % 3 == 1:
            s += " rot +Q0"
            if i % 6 == 1:
                s += " -Q1"
        if i % 7 == 0:
            s += " late -Q1"
        out.append(s)
    return "\n".join(out) + "\n"


@pytest.fixture(scope="module")
def big_xdem(tmp_path_factory):
    text = _edge_xdem(30000)
    assert len(text) >= 512 * 1024          # >= 256 KiB body (parse chunks) and >= 512 KiB (sampler_only chunks)
    p = tmp_path_factory.mktemp("t1") / "edge.xdem"
    p.write_text(text)
    return p


_CHILD = textwrap.dedent("""
    import os, sys, time
    import xtim
    assert os.path.realpath(xtim.__file__) == os.environ["XTIM_TEST_PKG"], (xtim.__file__, os.environ["XTIM_TEST_PKG"])
    path, mode, th, secs = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    kw = {} if th == "default" else {"threads": int(th)}
    text = open(path).read()
    xtim.XdemSampler(text)                  # warm-up: imports and lazy state settle before the baseline
    print("ready", flush=True)
    sys.stdin.readline()
    t = time.time()
    n = 0
    while time.time() - t < secs:
        if mode == "text":
            xtim.XdemSampler(text, **kw)
        else:
            xtim.XdemSampler.from_file(path, sampler_only=True, **kw)
        n += 1
    print("done", n, flush=True)
""")


def _peak_extra_threads(path, mode: str, th: str, secs: float = 1.5) -> int:
    # rs-audit 13: the child imports the package under test (this process's xtim), whatever its cwd / sys.path
    root = str(Path(xtim.__file__).resolve().parents[1])
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               XTIM_TEST_PKG=str(Path(xtim.__file__).resolve()))
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    p = subprocess.Popen([sys.executable, "-c", _CHILD, str(path), mode, th, str(secs)], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, text=True, env=env, cwd=root)
    try:
        assert p.stdout.readline().strip() == "ready"
        task = f"/proc/{p.pid}/task"
        base = len(os.listdir(task))
        p.stdin.write("go\n")
        p.stdin.flush()
        peak = base
        t = time.time()
        while time.time() - t < secs + 0.2:
            try:
                peak = max(peak, len(os.listdir(task)))
            except FileNotFoundError:
                break
        out = p.stdout.readline()
        assert out.startswith("done"), out
        return peak - base
    finally:
        p.kill()
        p.wait()


@pytest.mark.parametrize("mode", ["text", "sampler_only"])
def test_default_load_starts_no_thread(big_xdem, mode):
    assert _peak_extra_threads(big_xdem, mode, "default") == 0
    assert _peak_extra_threads(big_xdem, mode, "1") == 0


@pytest.mark.parametrize("mode", ["text", "sampler_only"])
def test_threads_asked_for_are_seen_by_the_probe(big_xdem, mode):
    # the control: the probe sees the loader's workers when they are asked for
    assert _peak_extra_threads(big_xdem, mode, "4") > 0


def test_threads_change_no_byte(big_xdem):
    text = big_xdem.read_text()
    ref = None
    for s in (xtim.XdemSampler(text), xtim.XdemSampler(text, threads=4),
              xtim.XdemSampler.from_file(big_xdem, threads=3),
              xtim.XdemSampler.from_file(big_xdem, sampler_only=True),
              xtim.XdemSampler.from_file(big_xdem, sampler_only=True, threads=4)):
        d, st = s.sample(3000, seed=11)
        got = (s.num_lines, s.num_axes, d.tobytes(), st.obs.tobytes(), np.asarray(st.cspace).tobytes())
        if ref is None:
            ref = got
        assert got == ref


@pytest.mark.parametrize("bad", [0, -1])
def test_threads_validated(big_xdem, bad):
    with pytest.raises(ValueError, match="threads"):
        xtim.XdemSampler("xdem 1 detectors 1 observables 0 gauge 0 hidden 0 tc 0\n", threads=bad)
    with pytest.raises(ValueError, match="threads"):
        xtim.XdemSampler.from_file(big_xdem, sampler_only=True, threads=bad)
