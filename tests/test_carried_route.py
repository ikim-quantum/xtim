"""TwirlSampler.carried_route (read-only): how an ideal-state sampler placed its carried state ("inject" | "compose";
None for a sampler compiled from text). spec3 a1-guarantee REPORT "Tests to add", xtim (a)(b)(c):

(a) an inject-route consumer gets the same verdict from |0>, |1>, |+>, |T>, H|T>, a Bell pair with an uncarried wire
    and >= 50 cultivation group states (accepted and sampled every time; a text-level refusal refuses every time);
(b) the compose route's carried-axis refusal is state-dependent (consumer H;T: |T>, X|T>, Z|T> refused, H|T> and the
    stabilizer states accepted), and the route itself is a property of the consumer text;
(c) resets on port wires never refuse (inject route).
"""
import warnings

import numpy as np
import pytest

import xtim
from xtim.errors import TwirlClass, XtimTwirlRefusal
from xtim.twirl import _InputState

pytestmark = pytest.mark.filterwarnings("ignore")

ONE = {
    "|0>": "R 0\nOUTPUT_QUBITS out 0\n",
    "|1>": "R 0\nX 0\nOUTPUT_QUBITS out 0\n",
    "|+>": "R 0\nH 0\nOUTPUT_QUBITS out 0\n",
    "|T>": "R 0\nH 0\nT 0\nOUTPUT_QUBITS out 0\n",
    "H|T>": "R 0\nH 0\nT 0\nH 0\nOUTPUT_QUBITS out 0\n",
    "X|T>": "R 0\nH 0\nT 0\nX 0\nOUTPUT_QUBITS out 0\n",
    "Z|T>": "R 0\nH 0\nT 0\nZ 0\nOUTPUT_QUBITS out 0\n",
}


def _states():
    out = {k: xtim.input_state_of(v) for k, v in ONE.items()}
    # a Bell pair between the carried wire and an uncarried one (no port check: the bare state with a wire map)
    wires = xtim.input_state_of("R 0 1\nOUTPUT_QUBITS out 0\n").carried_wires
    out["bell(port,uncarried)"] = _InputState(xtim.bare_state_of("R 0 1\nH 1\nCX 1 0\nOUTPUT_QUBITS out 0\n"), wires)
    return out


def _route(s):
    return getattr(s, "_inner", s).carried_route


def _verdict(text, st):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s = xtim.compile_twirl_sampler_from_ideal_state(text, ideal_state=st, selfcheck=0)
        getattr(s, "_inner", s).sample(16, 1)
        return ("ok", _route(s))
    except (ValueError, RuntimeError) as e:
        return (type(e).__name__, str(e).split(":")[0])


INJECT_1 = {   # no non-Clifford gate on a port wire or a wire joined to one
    "clifford": "INPUT_QUBITS in 0\nH 0\nS 0\nX_ERROR(0.01) 0\nM 0\nDETECTOR rec[-1]\n",
    "fresh_t": "INPUT_QUBITS in 0\nH 0\nR 1\nH 1\nT 1\nH 1\nM 1\nM 0\n",
    "det_obs_decision": "INPUT_QUBITS in 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\nDECISION(0) rec[-1]\n",
}


def test_plain_sampler_has_no_route():
    s = xtim.compile_twirl_sampler("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\n", selfcheck=0)
    assert s.carried_route is None
    d = xtim.compile_twirl_sampler("R 0\nM 0\nDETECTOR rec[-1]\nDECISION(0) rec[-1]\n", selfcheck=0)
    assert d.carried_route is None                                  # through the DECISION wrapper
    with pytest.raises(AttributeError):
        s.carried_route = "inject"


@pytest.mark.parametrize("name", sorted(INJECT_1))
def test_a_inject_route_same_verdict_for_every_state(name):
    got = {k: _verdict(INJECT_1[name], st) for k, st in _states().items()}
    assert set(got.values()) == {("ok", "inject")}, got


def test_a_inject_route_text_refusal_for_every_state():
    """A text-level refusal on the inject route (port count != carried wires) refuses every state alike."""
    got = {k: _verdict("INPUT_QUBITS in 0 1\nM 0 1\n", st) for k, st in _states().items()}
    assert len(set(got.values())) == 1 and next(iter(got.values()))[0] != "ok", got


def test_a_inject_route_cultivation_group_states():
    """>= 50 distinct record groups of cultivation_d3_rate's barrier (its post-barrier output states, accepted or
    not) and its ideal state: an inject-route consumer compiles and samples from every one."""
    text = xtim.load_example("cultivation_d3_rate").text
    p = xtim.compile_twirl_sampler(text, selfcheck=0)
    p = getattr(p, "_inner", p)
    wires = list(p.output_wires())
    k = len(wires)
    ports = " ".join(map(str, range(k)))
    cons = (f"INPUT_QUBITS in {ports}\nCX 0 1\nH 2\nS 3\nR {k}\nH {k}\nT {k}\nH {k}\nX_ERROR(0.01) 0 {k}\n"
            f"M {k}\nM {ports}\nDETECTOR rec[-1]\n")
    buf = p.sample_barrier(3000, 5)
    gid = np.asarray(buf.record_group_ids())
    first = {}
    for i, g in enumerate(gid.tolist()):
        first.setdefault(g, i)
    assert len(first) >= 50
    verdicts = {_verdict(cons, xtim.input_state_of(text))}
    for g, i in list(first.items())[:60]:
        verdicts.add(_verdict(cons, _InputState(buf.materialize(i), wires)))
    assert verdicts == {("ok", "inject")}, verdicts


HT = "INPUT_QUBITS in 0\nH 0\nT 0\nH 0\nM 0\n"


def test_b_compose_route_is_state_dependent():
    got = {k: _verdict(HT, st) for k, st in _states().items() if k != "bell(port,uncarried)"}
    for k in ("|0>", "|1>", "|+>", "H|T>"):
        assert got[k] == ("ok", "compose"), (k, got[k])
    for k in ("|T>", "X|T>", "Z|T>"):
        with pytest.raises(XtimTwirlRefusal) as e:
            xtim.compile_twirl_sampler_from_ideal_state(HT, ideal_state=xtim.input_state_of(ONE[k]), selfcheck=0)
        assert e.value.twirl_class is TwirlClass.LAW_LIMITATION_CARRIED_AXIS and e.value.sub_reason == "carried_free_x"


def test_b_route_is_a_property_of_the_consumer_text():
    for cons, want in ((HT, "compose"), ("INPUT_QUBITS in 0\nT 0\nH 0\nM 0\n", "compose"),
                       ("INPUT_QUBITS in 0\nR 1\nCX 0 1\nT 1\nH 1\nM 0 1\n", "compose"),    # tainted fresh wire
                       (INJECT_1["fresh_t"], "inject")):
        routes = {v[1] for v in (_verdict(cons, xtim.input_state_of(ONE[k])) for k in ("|0>", "|+>", "H|T>"))
                  if v[0] == "ok"}
        assert routes == {want}, (cons, routes)


RESETS = {
    "reset_first": "INPUT_QUBITS in 0\nR 0\nH 0\nM 0\n",
    "meas_reset_reuse": "INPUT_QUBITS in 0\nM 0\nR 0\nH 0\nM 0\n",
    "cx_then_reset": "INPUT_QUBITS in 0\nR 1\nCX 0 1\nR 0\nM 0 1\n",
    "mr": "INPUT_QUBITS in 0\nMR 0\nM 0\n",
    "rx": "INPUT_QUBITS in 0\nRX 0\nMX 0\nDETECTOR rec[-1]\n",
}


@pytest.mark.parametrize("name", sorted(RESETS))
def test_c_resets_on_ports_never_refuse(name):
    got = {k: _verdict(RESETS[name], st) for k, st in _states().items()}
    assert set(got.values()) == {("ok", "inject")}, got
