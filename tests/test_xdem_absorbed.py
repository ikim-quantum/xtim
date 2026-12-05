"""The absorbed no-effect mass in the xdem header (user feedback 2026-12-04, item 3; docs/xdem.md §2).

An extended export's second line is `# xdem absorbed faults=<N> mass=<sum p>`: the fault events dropped for having
no effect. A comment: the format stays `xdem 1`, every reader skips it, and the file samples as without it.
"""
import re
from pathlib import Path

import numpy as np
import xtim

ROOT = Path(__file__).resolve().parent.parent
EX422 = (ROOT / "tests" / "data" / "xdem" / "circuits" / "ex422_obs.stim").read_text()
LINE = re.compile(r"^# xdem absorbed faults=(\d+) mass=(\S+)$")


def absorbed(text):
    first, second = text.splitlines()[:2]
    assert first.startswith("xdem 1 ")
    m = LINE.match(second)
    assert m, second
    return int(m.group(1)), float(m.group(2))


def test_every_extended_example_carries_the_line():
    n = 0
    for f in sorted((ROOT / "examples" / "xdem").glob("*.xdem")):
        t = f.read_text()
        if t.startswith("xdem 1"):
            absorbed(t)
            n += 1
        else:
            assert "# xdem absorbed" not in t                  # a conventional output: stim's text, unchanged
    assert n >= 10


def test_a_no_effect_fault_adds_exactly_its_probability():
    """Z on a qubit reset to |0> and never touched again does nothing: one more absorbed fault, mass + p, every
    other line unchanged; on a qubit in |+> read by no target, X Y Z all do nothing"""
    base = xtim.Circuit(EX422).detector_error_model_text(format="xdem")
    n0, m0 = absorbed(base)
    assert n0 == 0 and m0 == 0.0                           # the worked circuit's three faults all have lines
    more = xtim.Circuit("R 9\nZ_ERROR(0.0123) 9\n" + EX422).detector_error_model_text(format="xdem")
    n1, m1 = absorbed(more)
    assert n1 == n0 + 1 and abs((m1 - m0) - 0.0123) < 1e-15
    strip = lambda t: [l for l in t.splitlines() if not l.startswith("# xdem absorbed")]   # noqa: E731
    assert strip(more) == strip(base)
    dep = xtim.Circuit("R 9\nDEPOLARIZE1(0.03) 9\n" + EX422).detector_error_model_text(format="xdem")
    n2, m2 = absorbed(dep)
    assert n2 == n0 + 3 and abs((m2 - m0) - 0.03) < 1e-15 and strip(dep) == strip(base)
    # an M(p) whose record no detector or observable reads
    flip = xtim.Circuit(EX422 + "M(0.004) 9\n").detector_error_model_text(format="xdem")
    n3, m3 = absorbed(flip)
    assert n3 == n0 + 1 and abs((m3 - m0) - 0.004) < 1e-15 and strip(flip) == strip(base)


def test_line_is_a_comment_to_every_reader():
    text = xtim.Circuit(EX422).detector_error_model_text(format="xdem")
    stripped = "".join(l for l in text.splitlines(keepends=True) if not l.startswith("#"))
    a, b = xtim.XdemSampler(text), xtim.XdemSampler(stripped)
    da, sa = a.sample(2000, seed=3)
    db, sb = b.sample(2000, seed=3)
    assert np.array_equal(da, db) and np.array_equal(sa.obs, sb.obs) and np.array_equal(sa.cspace, sb.cspace)


def test_both_routes_write_the_same_line():
    import pytest
    ta = pytest.importorskip("xtim._xtim_testapi")
    for name in ("cultivation_d3_faithful", "ex422_obs", "rm15rep", "distillation_15_1_3_gatenoise"):
        c = (ROOT / "examples" / "xdem" / f"{name}.stim").read_text()
        lean, oracle = ta.xdem_export_route(c, "lean"), ta.xdem_export_route(c, "oracle")
        assert lean["dem"] == oracle["dem"] and "# xdem absorbed faults=" in lean["dem"]
