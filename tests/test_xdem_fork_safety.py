"""rs-audit T2 (REVIEW-C I1): a sampler that ran a threads > 1 call owns a WorkerPool; a child made by os.fork()
has none of its workers. The child must be able to call threads > 1 again (fresh workers, the same bytes) and to
destroy the sampler, and so must the parent. Each scenario runs in its own interpreter under a timeout, so a
deadlock fails the test instead of hanging the run."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import xtim

# rs-audit 13: the child imports the package under test (this process's xtim), whatever its cwd / sys.path
PKG_ROOT = str(Path(xtim.__file__).resolve().parents[1])


def _child_env():
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               XTIM_TEST_PKG=str(Path(xtim.__file__).resolve()))
    env["PYTHONPATH"] = PKG_ROOT + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


pytestmark = pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "darwin",
                                reason="os.fork (Linux; macOS fork-without-exec is not supported by its runtime)")

XDEM = Path(__file__).resolve().parents[1] / "examples" / "xdem" / "cultivation_d5.xdem"

_SCRIPT = textwrap.dedent("""
    import hashlib, os, signal, sys
    import numpy as np
    import xtim
    assert os.path.realpath(xtim.__file__) == os.environ["XTIM_TEST_PKG"], (xtim.__file__, os.environ["XTIM_TEST_PKG"])
    signal.alarm(100)                            # a deadlocked parent dies (default SIGALRM action) ...
    scenario = sys.argv[2]
    s = xtim.XdemSampler(open(sys.argv[1]).read())
    def h(*a):
        m = hashlib.sha256()
        for x in a:
            m.update(np.ascontiguousarray(x).tobytes())
        return m.hexdigest()
    def run():
        d, st = s.sample(8 * 1024, seed=5, threads=4)
        d2, st2 = s.sample(8 * 1024, seed=6, threads=4, fired=True)
        off, ids = st2.fired
        sc = s.score(st2, lines=(off, ids), correction="r2b", threads=4)
        return h(d, st.obs, d2, st2.obs, off, ids, sc)
    ref = run()                                   # the parent's pool now holds 3 parked workers
    pid = os.fork()
    if pid == 0:
        signal.alarm(60)                          # ... and so does a deadlocked child (alarms are not inherited)
        try:
            if scenario == "call":
                ok = run() == ref                 # threads > 1 in the child: fresh workers, the same bytes
            else:
                ok = True                         # no call: only the destructor below
            del globals()["s"]                    # ~WorkerPool in the child
            os._exit(0 if ok else 3)
        except BaseException:
            os._exit(4)
    _, status = os.waitpid(pid, 0)
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, status
    assert run() == ref                           # the parent's own pool still works after the fork
    del s
    print("OK", flush=True)
""")


@pytest.mark.parametrize("scenario", ["call", "destroy_only"])
def test_fork_after_threaded_call_does_not_deadlock(scenario):
    try:
        r = subprocess.run([sys.executable, "-c", _SCRIPT, str(XDEM), scenario], capture_output=True, text=True,
                           timeout=120, env=_child_env(), cwd=PKG_ROOT)
    except subprocess.TimeoutExpired:
        pytest.fail(f"fork scenario {scenario!r} deadlocked (no exit within 120 s)")
    assert r.returncode == 0 and r.stdout.strip().endswith("OK"), (r.returncode, r.stdout[-2000:], r.stderr[-2000:])
