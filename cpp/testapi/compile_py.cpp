// Compile stage (2026-10-24) test API (not a public interface): the oracles behind the construction-speed
// changes. tests/test_compile_speed.py drives them.
//   _push_table_oracle_mismatches(): the frame-push table (inverted search) vs try_push's brute force, all 1152
//     inputs (F-G).
//   _propagation_walk_oracle(text, normalized): the propagation table's support-skipping walk vs the unskipped
//     walks (propagate_atom; the PPR retry's gate-by-gate loop), atom for atom (F-F); the early-stopping class
//     check vs the full table (F-D); the general-free table vs the default one (F-A); the sparse-CZ tables vs the
//     dense ones (czrows); the walk's support is a superset of the walked operator's wires (M1 H1).
//   _walk_supports(text): the dense table's atoms' support wires (M1 H1: only the wires the operator was left on).
//   _feedback_oracle(text): feedback_crosses_nonclifford vs its forward-scan oracle, and build_feedback_plan (the
//     probe-only table) vs build_feedback_plan_full_table (every noise atom), field for field, both deferrals (M1 H6).
//   _f4_route_diff(text, old): detector_determinism, expectation_frame_check and export_dem (plain / decomposed) with
//     the F4 oracle seams named in `old` ('a' class check, 'b' feedback plan, 'c' walk index) on vs all off, every
//     result field compared (doubles bitwise). _walk_index_diff(text, normalized): every table build variant with
//     the dense walk index vs the per-wire smaller form. _feedback_plan_route_diff(text): the plan's sparse route vs
//     its dense route (and the full-table oracle), both deferrals. _walk_index_report(text, normalized).
//   _f5_determinism_diff(text): detector_determinism with the dense per-channel reads (F5 seam) vs the prefetched
//     sweep, every result field compared (doubles bitwise).
//   _defer_oracle_diff(text, diagonal_copy, strip): defer_measurements vs its per-Measure forward-scan oracle
//     (Stage 1 T2; tests/test_deferral_liveness.py).
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <functional>
#include <cstring>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>

#include "qeccore/clifford_frames.hpp"
#include "qeccore/coherentize_feedback.hpp"
#include "qeccore/deferral.hpp"
#include "qeccore/dem_export.hpp"          // F4 route seams
#include "qeccore/feedback.hpp"
#include "qeccore/normal_form.hpp"          // g_parity_form_general_completion (F2 test seam)
#include "qeccore/normalize.hpp"
#include "qeccore/ppr_residual.hpp"
#include "qeccore/propagation_table.hpp"
#include "qeccore/stim_parse.hpp"

namespace py = pybind11;
using namespace qeccore;

namespace {

bool same_dpc(const DiagPauliClifford& x, const DiagPauliClifford& y) {
    return x.n == y.n && x.gamma.is_zero == y.gamma.is_zero && x.gamma.scale == y.gamma.scale &&
           x.gamma.z8 == y.gamma.z8 && x.a == y.a && x.v == y.v && x.B.dim() == y.B.dim() &&
           x.B.words() == y.B.words() && x.B.data_ == y.B.data_;
}
bool same_pauli(const Pauli& x, const Pauli& y) { return x.x == y.x && x.z == y.z && x.phase == y.phase; }
bool same_tableau(const CliffordTableau& x, const CliffordTableau& y) {
    if (x.n != y.n) return false;
    for (int q = 0; q < x.n; ++q)
        if (!same_pauli(x.Xrow[(size_t)q], y.Xrow[(size_t)q]) || !same_pauli(x.Zrow[(size_t)q], y.Zrow[(size_t)q]))
            return false;
    return true;
}
bool same_ppr(const PprResidual& x, const PprResidual& y) {
    if (x.n != y.n || !same_pauli(x.pauli, y.pauli) || x.rots.size() != y.rots.size()) return false;
    for (size_t i = 0; i < x.rots.size(); ++i)
        if (!same_pauli(x.rots[i].first, y.rots[i].first) || x.rots[i].second != y.rots[i].second) return false;
    return true;
}
bool same_atom(const PropAtom& x, const PropAtom& y) {
    if (x.present != y.present || x.rejected != y.rejected || x.reject_gate_index != y.reject_gate_index ||
        !same_dpc(x.c_prop(), y.c_prop()) || (x.general == nullptr) != (y.general == nullptr) ||
        (x.ppr == nullptr) != (y.ppr == nullptr))
        return false;
    if (x.general && !same_tableau(*x.general, *y.general)) return false;
    if (x.ppr && !same_ppr(*x.ppr, *y.ppr)) return false;
    return true;
}
bool same_table(const PropagationTable& x, const PropagationTable& y) {
    if (x.n != y.n || x.all_in_class != y.all_in_class || x.has_general != y.has_general ||
        x.locations.size() != y.locations.size() || x.rejects.size() != y.rejects.size())
        return false;
    for (size_t i = 0; i < x.rejects.size(); ++i) {
        const RejectInfo &a = x.rejects[i], &b = y.rejects[i];
        if (a.location_index != b.location_index || a.qubit != b.qubit || a.basis != b.basis ||
            a.reject_gate_index != b.reject_gate_index)
            return false;
    }
    for (size_t i = 0; i < x.locations.size(); ++i) {
        const LocationEntry &a = x.locations[i], &b = y.locations[i];
        if (a.stream_index != b.stream_index || a.qubits != b.qubits || a.x_atom.size() != b.x_atom.size() ||
            a.z_atom.size() != b.z_atom.size())
            return false;
        for (size_t j = 0; j < a.x_atom.size(); ++j) if (!same_atom(a.x_atom[j], b.x_atom[j])) return false;
        for (size_t j = 0; j < a.z_atom.size(); ++j) if (!same_atom(a.z_atom[j], b.z_atom[j])) return false;
    }
    return true;
}

// czrows: a sparse-CZ table (sparse_cz) against the dense one built the same way: every atom is in the sparse form
// with its dense rows freed, and rehydrates (dense_c_prop) to the dense atom bit for bit; the rest of the table is
// unchanged, and reading c_prop() of a sparse atom throws (F2). Returns the number of mismatching atoms (a table-level mismatch counts as one).
long sparse_mismatches(const PropagationTable& sp, const PropagationTable& dn) {
    if (sp.n != dn.n || sp.all_in_class != dn.all_in_class || sp.has_general != dn.has_general ||
        sp.locations.size() != dn.locations.size() || sp.rejects.size() != dn.rejects.size())
        return 1;
    long bad = 0;
    for (size_t i = 0; i < sp.locations.size(); ++i) {
        const LocationEntry &a = sp.locations[i], &b = dn.locations[i];
        if (a.stream_index != b.stream_index || a.qubits != b.qubits || a.x_atom.size() != b.x_atom.size() ||
            a.z_atom.size() != b.z_atom.size()) { ++bad; continue; }
        for (int bx = 0; bx < 2; ++bx)
            for (size_t j = 0; j < (bx ? a.x_atom : a.z_atom).size(); ++j) {
                const PropAtom& s = (bx ? a.x_atom : a.z_atom)[j];
                const PropAtom& d = (bx ? b.x_atom : b.z_atom)[j];
                PropAtom r = d;                       // the dense atom with the sparse one's rehydrated c_prop
                r.c_prop_mut() = dense_c_prop(s);
                if (!s.cz_sparse() || !s.cz_rows_freed() || s.cz_words() != d.c_prop().B.words() || !same_atom(r, d) || s.present != d.present ||
                    (s.ppr == nullptr) != (d.ppr == nullptr) || (s.general == nullptr) != (d.general == nullptr))
                    ++bad;
                bool loud = false;                    // F2: a direct read of a sparse atom's operator throws
                try { (void)s.c_prop(); } catch (const std::logic_error&) { loud = true; }
                if (!loud) ++bad;
            }
    }
    return bad;
}

// The PPR retry's walk as 3.2.0 ran it: every Gate instruction after `from`, in order.
PprResidual ppr_unskipped(const Circuit& circ, int from, bool seedX, int q, bool& ok, int& reject_k) {
    PprResidual R = seedX ? ppr_seed_x(circ.n, q) : ppr_seed_z(circ.n, q);
    ok = true;
    reject_k = -1;
    for (int k = from + 1; k < (int)circ.stream.size() && ok; ++k) {
        const Instr& ins = circ.stream[(size_t)k];
        if (ins.kind != Instr::Kind::Gate) continue;
        ok = R.propagate(ins.gate, ins.targets);
        if (!ok) reject_k = k;
    }
    return R;
}

// TEST ORACLE (Stage 1 T2): defer_measurements (one backward liveness pass) vs the pre-Stage-1 per-Measure
// forward scan, on the parsed circuit (`strip`: after strip_feedback). Compares the outcome (the thrown error's
// type and message, or the deferred stream instruction by instruction, n, and the whole DeferralMap).
// Returns (first_diff or '', deferred n or -1 on refusal, seconds new, seconds oracle, refusal text or '').
std::string instr_first_diff(const Instr& a, const Instr& b) {
    if (a.kind != b.kind) return "kind";
    if (a.gate != b.gate || a.targets != b.targets) return "gate/targets";
    if (a.channel != b.channel || a.qubits != b.qubits) return "channel/qubits";
    if (a.probs.size() != b.probs.size() ||
        (!a.probs.empty() && std::memcmp(a.probs.data(), b.probs.data(), a.probs.size() * sizeof(double)) != 0))
        return "probs";
    if (a.basis != b.basis) return "basis";
    if (a.obs.size() != b.obs.size()) return "obs";
    for (size_t i = 0; i < a.obs.size(); ++i)
        if (a.obs[i].qubit != b.obs[i].qubit || a.obs[i].p != b.obs[i].p) return "obs";
    if (a.obs_frame != b.obs_frame || a.control_rec_offset != b.control_rec_offset) return "obs_frame/control";
    if (a.invert != b.invert || std::memcmp(&a.readout_flip_p, &b.readout_flip_p, sizeof(double)) != 0)
        return "invert/readout_flip_p";
    if (a.cond_port != b.cond_port || a.cond_bit != b.cond_bit || a.cond_value != b.cond_value) return "cond";
    if (a.origin != b.origin || a.origin_index != b.origin_index || a.frame_prov != b.frame_prov) return "origin";
    if (a.corr != b.corr) return "corr";
    return "";
}

py::tuple py_defer_oracle_diff(const std::string& text, bool diagonal_copy, bool strip) {
    std::string diff, err, refusal;
    int n = -1;
    double t_new = 0, t_old = 0;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            err = "parse failed";
        } else {
            const Circuit in = strip ? strip_feedback(ps.circuit) : ps.circuit;
            struct Run { Circuit c; DeferralMap map; std::string error; };
            auto run = [&](bool oracle, double& secs) {
                Run r;
                const auto t0 = std::chrono::steady_clock::now();
                try {
                    r.c = oracle ? defer_measurements_bruteforce_liveness(in, &r.map, diagonal_copy)
                                 : defer_measurements(in, &r.map, diagonal_copy);
                } catch (const std::invalid_argument& e) { r.error = std::string("invalid_argument: ") + e.what();
                } catch (const std::runtime_error& e) { r.error = std::string("runtime_error: ") + e.what();
                } catch (const std::exception& e) { r.error = std::string("exception: ") + e.what(); }
                secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                return r;
            };
            const Run a = run(false, t_new), b = run(true, t_old);
            refusal = a.error;
            if (a.error != b.error) diff = "refusal: [" + a.error + "] vs oracle [" + b.error + "]";
            else if (a.error.empty()) {
                n = a.c.n;
                if (a.c.n != b.c.n) diff = "n";
                else if (a.c.stream.size() != b.c.stream.size()) diff = "stream length";
                else {
                    for (size_t i = 0; i < a.c.stream.size() && diff.empty(); ++i) {
                        const std::string d = instr_first_diff(a.c.stream[i], b.c.stream[i]);
                        if (!d.empty()) diff = "stream[" + std::to_string(i) + "] " + d;
                    }
                }
                if (diff.empty()) {
                    if (a.map.final_wire != b.map.final_wire) diff = "map.final_wire";
                    else if (a.map.terminal_reads != b.map.terminal_reads) diff = "map.terminal_reads";
                    else if (a.map.wire_origin.size() != b.map.wire_origin.size()) diff = "map.wire_origin size";
                    else
                        for (size_t i = 0; i < a.map.wire_origin.size(); ++i) {
                            const WireOrigin &x = a.map.wire_origin[i], &y = b.map.wire_origin[i];
                            if (x.kind != y.kind || x.wire != y.wire || x.record != y.record) {
                                diff = "map.wire_origin[" + std::to_string(i) + "]";
                                break;
                            }
                        }
                }
            }
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    return py::make_tuple(diff, n, t_new, t_old, refusal);
}

}  // namespace

// czrows F1 teeth: sparsify_cz's check against corrupted dense layers. For up to `limit` atoms of the dense table with
// a materialized CZ layer: the clean copy must sparsify (and rehydrate exactly); a lower-triangle-only bit, a diagonal
// bit and (when n % 64 != 0) a padding bit must each make sparsify_cz throw before freeing the rows.
py::dict sparsify_teeth(const Circuit& c, int limit) {
    const PropagationTable T = build_propagation_table(c, true, AtomSet::AnyPauli);
    long atoms = 0, cases = 0, thrown = 0, clean_ok = 0;
    for (const LocationEntry& L : T.locations)
        for (const auto* v : {&L.x_atom, &L.z_atom})
            for (const PropAtom& A : *v) {
                if (atoms >= limit || A.c_prop().B.words() == 0) continue;
                ++atoms;
                const int k = A.c_prop().B.dim(), w = A.c_prop().B.words();
                PropAtom clean = A;
                sparsify_cz(clean);
                if (same_dpc(dense_c_prop(clean), A.c_prop())) ++clean_ok;
                auto expect_throw = [&](int row, int col) {
                    PropAtom bad = A;
                    bad.c_prop_mut().B.data_[(size_t)row * (size_t)w + (size_t)(col >> 6)] ^= 1ULL << (col & 63);
                    ++cases;
                    try { sparsify_cz(bad); } catch (const std::logic_error&) { ++thrown; }
                };
                if (k >= 2) expect_throw(k - 1, 0);           // lower-triangle only (row k-1, col 0)
                expect_throw(0, 0);                            // diagonal
                if (k % 64) expect_throw(0, w * 64 - 1);       // padding
            }
    // threads L1: cz_pairs() on a DENSE atom throws std::logic_error (never a silent empty pair list); the sparse
    // copy of the same atom reads its pairs.
    long dense_reads = 0, dense_thrown = 0;
    for (const LocationEntry& L : T.locations)
        for (const auto* v : {&L.x_atom, &L.z_atom})
            for (const PropAtom& A : *v) {
                if (dense_reads >= limit) break;
                ++dense_reads;
                try { (void)A.cz_pairs(); } catch (const std::logic_error&) { ++dense_thrown; }
            }
    return py::dict(py::arg("atoms") = atoms, py::arg("cases") = cases, py::arg("thrown") = thrown,
                    py::arg("clean_ok") = clean_ok, py::arg("dense_reads") = dense_reads,
                    py::arg("dense_thrown") = dense_thrown);
}

// The circuit the twirl sampler builds its table on (the twirl_front.hpp preset: deferred, coherentized); a circuit
// whose feedback it rejects throws ValueError.
Circuit twirl_normalized(const Circuit& in, const char* who) {
    NormalizePolicy pol;
    pol.coherentize = true;
    pol.coherentize_all = true;
    pol.defer = true;
    pol.want_map = true;
    pol.feedback = NormalizePolicy::Feedback::Reject;
    pol.hoist_feedback_on_class_exit = true;
    pol.zero_noise_transparent = true;
    NormalizeResult nr = normalize(in, pol);
    if (nr.feedback_rejected) throw std::invalid_argument(std::string(who) + ": feedback rejected");
    return std::move(nr.normalized);
}

// lean L1: a sparse-a/v table (sparse_cz + sparse_av: the twirl sampler's build) against the dense one built the same
// way. Every atom is in the sparse form (av_sparse, the dense vectors and the support freed: prop_a / prop_v / support
// throw — F2), its lists are ascending with a in 1..3, and it rehydrates (dense_c_prop) to the dense atom byte for
// byte; present / rejected / ppr agree. Returns (atoms, mismatches, list entries).
py::dict sparse_av_check(const Circuit& c) {
    long atoms = 0, bad = 0, a_entries = 0, v_entries = 0;
    for (int anyp = 0; anyp < 2; ++anyp) {
        const AtomSet as = anyp ? AtomSet::AnyPauli : AtomSet::ChannelSupport;
        const PropagationTable S = build_propagation_table(c, true, as, /*build_general=*/false, /*sparse_cz=*/true,
                                                           /*sparse_av=*/true);
        const PropagationTable D = build_propagation_table(c, true, as, /*build_general=*/false);
        if (S.n != D.n || S.all_in_class != D.all_in_class || S.has_general != D.has_general ||
            S.locations.size() != D.locations.size()) { ++bad; continue; }
        for (size_t i = 0; i < S.locations.size(); ++i) {
            const LocationEntry &a = S.locations[i], &b = D.locations[i];
            if (a.stream_index != b.stream_index || a.qubits != b.qubits || a.x_atom.size() != b.x_atom.size() ||
                a.z_atom.size() != b.z_atom.size()) { ++bad; continue; }
            for (int bx = 0; bx < 2; ++bx)
                for (size_t j = 0; j < (bx ? a.x_atom : a.z_atom).size(); ++j) {
                    const PropAtom& s = (bx ? a.x_atom : a.z_atom)[j];
                    const PropAtom& d = (bx ? b.x_atom : b.z_atom)[j];
                    ++atoms;
                    PropAtom r = d;                       // the dense atom with the sparse one's rehydrated operator
                    r.c_prop_mut() = dense_c_prop(s);
                    bool ok = s.av_sparse() && s.cz_sparse() && same_atom(r, d) && s.present == d.present &&
                              (s.ppr == nullptr) == (d.ppr == nullptr);
                    int last = -1;
                    for (const auto& e : s.sparse_a()) { ok = ok && e.first > last && e.second >= 1 && e.second <= 3; last = e.first; }
                    last = -1;
                    for (int q : s.sparse_v()) { ok = ok && q > last; last = q; }
                    a_entries += (long)s.sparse_a().size();
                    v_entries += (long)s.sparse_v().size();
                    int loud = 0;                         // F2: the dense readers of a sparse atom throw
                    try { (void)s.prop_a(); } catch (const std::logic_error&) { ++loud; }
                    try { (void)s.prop_v(); } catch (const std::logic_error&) { ++loud; }
                    try { (void)s.support(); } catch (const std::logic_error&) { ++loud; }
                    try { (void)s.c_prop(); } catch (const std::logic_error&) { ++loud; }
                    try { (void)d.sparse_a(); } catch (const std::logic_error&) { ++loud; }   // and the list readers of a dense one
                    try { (void)d.sparse_v(); } catch (const std::logic_error&) { ++loud; }
                    if (loud != 6) ok = false;
                    if (!ok) ++bad;
                }
        }
    }
    return py::dict(py::arg("atoms") = atoms, py::arg("mismatches") = bad, py::arg("a_entries") = a_entries,
                    py::arg("v_entries") = v_entries);
}

// lean L1 F1 teeth: sparsify_av's check against corrupted dense vectors. For up to `limit` present atoms of the dense
// table: the clean copy must sparsify and rehydrate exactly; an a byte outside Z4 (4, and 5 = 1 mod 4) and a v byte
// outside GF(2) (2) must each make sparsify_av throw before freeing the vectors.
py::dict sparsify_av_teeth(const Circuit& c, int limit) {
    const PropagationTable T = build_propagation_table(c, true, AtomSet::AnyPauli, /*build_general=*/false);
    long atoms = 0, cases = 0, thrown = 0, clean_ok = 0;
    for (const LocationEntry& L : T.locations)
        for (const auto* v : {&L.x_atom, &L.z_atom})
            for (const PropAtom& A : *v) {
                if (atoms >= limit || !A.present || A.c_prop().n == 0) continue;
                ++atoms;
                PropAtom clean = A;
                sparsify_av(clean);
                sparsify_av(clean);                       // idempotent
                if (clean.av_sparse() && same_dpc(dense_c_prop(clean), A.c_prop())) ++clean_ok;
                auto expect_throw = [&](bool in_a, int q, uint8_t val) {
                    PropAtom bad = A;
                    (in_a ? bad.c_prop_mut().a : bad.c_prop_mut().v)[(size_t)q] = val;
                    ++cases;
                    try { sparsify_av(bad); } catch (const std::logic_error&) { ++thrown; }
                };
                const int q = A.c_prop().n - 1;
                expect_throw(true, q, 4);
                expect_throw(true, 0, 5);
                expect_throw(false, q, 2);
            }
    return py::dict(py::arg("atoms") = atoms, py::arg("cases") = cases, py::arg("thrown") = thrown,
                    py::arg("clean_ok") = clean_ok);
}

// M1 H1: wires of the support bitset; and whether it covers every wire the operator acts on (a / v / B row).
std::vector<int> support_wires(const PropAtom& A) {
    std::vector<int> out;
    const std::vector<uint64_t>& s = A.support();
    for (size_t w = 0; w < s.size(); ++w)
        for (uint64_t b = s[w]; b; b &= b - 1) out.push_back((int)(w * 64) + __builtin_ctzll(b));
    return out;
}
bool support_covers(const PropAtom& A) {
    const DiagPauliClifford& D = A.c_prop();
    const std::vector<uint64_t>& s = A.support();
    for (int q = 0; q < D.n; ++q) {
        bool acts = D.a[(size_t)q] || D.v[(size_t)q];
        for (int w = 0; w < D.B.words() && !acts; ++w) acts = D.B.row(q)[w] != 0;
        if (acts && !((s[(size_t)(q >> 6)] >> (q & 63)) & 1)) return false;
    }
    return true;
}

bool same_plan(const FeedbackPlan& x, const FeedbackPlan& y) {
    if (x.ok != y.ok || x.has_feedback != y.has_feedback || x.error != y.error || x.reject_op != y.reject_op ||
        x.reject_kind != y.reject_kind || x.reject_gate_index != y.reject_gate_index || x.MW != y.MW ||
        x.EW != y.EW || x.reads != y.reads || x.ops.size() != y.ops.size())
        return false;
    for (size_t i = 0; i < x.ops.size(); ++i) {
        const FeedbackOp &a = x.ops[i], &b = y.ops[i];
        if (a.control_record != b.control_record || a.mflips != b.mflips || a.esign != b.esign ||
            a.xwires != b.xwires || a.zwires != b.zwires)
            return false;
    }
    return true;
}

py::dict feedback_oracle(const Circuit& user) {
    const std::vector<bool> cr = feedback_crosses_nonclifford(user);
    const std::vector<bool> cb = feedback_crosses_nonclifford_bruteforce(user);
    long crossing = 0;
    for (bool b : cb) crossing += b;
    const Circuit coherent = coherentize_classically_controlled_feedback(user);
    int M = 0, O = 0;
    for (const Instr& ins : coherent.stream) {
        if (ins.kind == Instr::Kind::Measure) ++M;
        else if (ins.kind == Instr::Kind::Observable) ++O;
    }
    long plans = 0, plan_bad = 0, rejected = 0, ops = 0;
    for (int dc = 0; dc < 2; ++dc) {
        FeedbackPlanOptions opt;
        opt.diagonal_copy = dc == 1;
        const FeedbackPlan a = build_feedback_plan(coherent, M, O, opt);
        const FeedbackPlan b = build_feedback_plan_full_table(coherent, M, O, opt);
        ++plans;
        if (!same_plan(a, b)) ++plan_bad;
        rejected += !b.ok;
        ops += (long)b.ops.size();
    }
    return py::dict(py::arg("feedbacks") = (long)cb.size(), py::arg("crossing") = crossing,
                    py::arg("cross_mismatch") = cr != cb, py::arg("plans") = plans,
                    py::arg("plan_mismatches") = plan_bad, py::arg("rejected") = rejected, py::arg("ops") = ops);
}

// ── F4 oracles ─────────────────────────────────────────────────────────────────────────────────────────────────────
struct F4Seams {                                   // sets the named oracle seams for one scope, restores all on exit
    bool a0, b0, c0;
    explicit F4Seams(const std::string& old)
        : a0(g_determinism_dense_class_check), b0(g_feedback_plan_dense_route), c0(g_walk_dense_index) {
        for (char ch : old)
            if (ch != 'a' && ch != 'b' && ch != 'c') throw std::invalid_argument("F4 seams: unknown piece '" + std::string(1, ch) + "'");
        g_determinism_dense_class_check = old.find('a') != std::string::npos;
        g_feedback_plan_dense_route = old.find('b') != std::string::npos;
        g_walk_dense_index = old.find('c') != std::string::npos;
    }
    ~F4Seams() { g_determinism_dense_class_check = a0; g_feedback_plan_dense_route = b0; g_walk_dense_index = c0; }
};
std::string bits_of(double v) { uint64_t u; std::memcpy(&u, &v, 8); return std::to_string(u); }
std::string canon_doubles(const std::vector<double>& v) { std::string o; for (double x : v) o += bits_of(x) + ","; return o; }
template <class T> std::string canon_ints(const std::vector<T>& v) { std::string o; for (auto x : v) o += std::to_string((long long)x) + ","; return o; }
std::string canon_errors(const std::vector<ParseError>& e) { std::string o; for (const auto& x : e) o += std::to_string(x.line) + ":" + x.message + ";"; return o; }
std::string canon_det(const DeterminismResult& r) {
    return "ok=" + std::to_string(r.ok) + "|pe=" + canon_errors(r.parse_errors) + "|rej=" + std::to_string(r.rejected) +
           "|rgi=" + std::to_string(r.reject_gate_index) + "|err=" + r.error + "|D=" + std::to_string(r.num_detectors) +
           "|O=" + std::to_string(r.num_observables) + "|dd=" + canon_ints(r.deterministic_detectors) +
           "|gd=" + canon_ints(r.gauge_detectors) + "|do=" + canon_ints(r.deterministic_observables) +
           "|go=" + canon_ints(r.gauge_observables) + "|dp=" + canon_doubles(r.detector_parity) +
           "|op=" + canon_doubles(r.observable_parity);
}
std::string canon_frames(const FrameCheckResult& r) {
    std::string o = "ok=" + std::to_string(r.ok) + "|pe=" + canon_errors(r.parse_errors) + "|rej=" + std::to_string(r.rejected) +
                    "|rgi=" + std::to_string(r.reject_gate_index) + "|err=" + r.error + "|R=" + std::to_string(r.num_columns);
    for (const auto& v : r.required) o += "|req=" + canon_ints(v);
    for (const auto& v : r.declared) o += "|dec=" + canon_ints(v);
    return o + "|sol=" + canon_ints(r.solvable) + "|cok=" + canon_ints(r.column_ok) + "|all=" + std::to_string(r.all_ok) +
           "|ref=" + r.refusal;
}
std::string canon_dem(const DemExportResult& r) {
    std::string o = "ok=" + std::to_string(r.ok) + "|dem=" + r.dem + "|pe=" + canon_errors(r.parse_errors) +
                    "|rej=" + std::to_string(r.rejected) + "|rgi=" + std::to_string(r.reject_gate_index) + "|err=" + r.error +
                    "|dobs=" + canon_ints(r.dropped_observables) + "|rdet=" + canon_ints(r.reject_detectors) + "|nd=";
    for (const auto& t : r.nondeterministic_targets) o += t + ";";
    o += "|ps=";
    for (const auto& f : r.postselect_faults) o += canon_ints(f.first) + "@" + bits_of(f.second) + ";";
    o += "|dec=";
    for (const auto& c : r.dropped_expectation_columns) o += std::to_string(c.first) + ":" + c.second + ";";
    return o + "|cf=" + std::to_string(r.clifford_faults) + "|cm=" + bits_of(r.clifford_dropped_mass);
}
template <class F> std::string guarded(F&& f) {
    try { return f(); } catch (const std::exception& e) { return std::string("EXC ") + e.what(); }
}
std::vector<std::pair<std::string, std::string>> f4_results(const std::string& text) {
    return {{"detector_determinism", guarded([&] { return canon_det(detector_determinism(text)); })},
            {"expectation_frame_check", guarded([&] { return canon_frames(expectation_frame_check(text)); })},
            {"export_dem", guarded([&] { return canon_dem(export_dem(text)); })},
            {"export_dem(decompose)", guarded([&] { return canon_dem(export_dem(text, true, true, true)); })}};
}
std::string f4_route_diff(const std::string& text, const std::string& old) {
    std::vector<std::pair<std::string, std::string>> o, nw;
    { F4Seams s(old); o = f4_results(text); }
    { F4Seams s(""); nw = f4_results(text); }
    for (size_t i = 0; i < o.size(); ++i)
        if (o[i].second != nw[i].second) {
            size_t k = 0;
            while (k < o[i].second.size() && k < nw[i].second.size() && o[i].second[k] == nw[i].second[k]) ++k;
            const size_t from = k > 40 ? k - 40 : 0;
            return o[i].first + " differs at char " + std::to_string(k) + ": old '" + o[i].second.substr(from, 120) +
                   "' new '" + nw[i].second.substr(from, 120) + "'";
        }
    return "";
}
// F5: detector_determinism with the dense per-channel reads (seam on) vs the prefetched sweep, every field.
std::string f5_determinism_diff(const std::string& text) {
    struct Seam {
        bool v0 = g_determinism_dense_reads;
        explicit Seam(bool on) { g_determinism_dense_reads = on; }
        ~Seam() { g_determinism_dense_reads = v0; }
    };
    std::string o, nw;
    { Seam s(true); o = guarded([&] { return canon_det(detector_determinism(text)); }); }
    { Seam s(false); nw = guarded([&] { return canon_det(detector_determinism(text)); }); }
    if (o == nw) return "";
    size_t k = 0;
    while (k < o.size() && k < nw.size() && o[k] == nw[k]) ++k;
    const size_t from = k > 40 ? k - 40 : 0;
    return "detector_determinism differs at char " + std::to_string(k) + ": old '" + o.substr(from, 120) + "' new '" +
           nw.substr(from, 120) + "'";
}

// X7 M1: the dd8cb2f dense FeedbackFold (M x MW words, ctrl copied per op), kept here as the hybrid fold's oracle.
struct DenseFoldOracle {
    int M = 0, MW = 0;
    std::vector<uint64_t> rows;
    std::vector<std::vector<uint64_t>> ctrl;
    void build(const FeedbackPlan& plan, int num_records) {
        M = num_records;
        MW = (M + 63) / 64;
        rows.assign((size_t)M * (size_t)MW, 0);
        for (int j = 0; j < M; ++j) rows[(size_t)j * MW + (size_t)(j >> 6)] |= 1ull << (j & 63);
        ctrl.assign(plan.ops.size(), std::vector<uint64_t>((size_t)MW, 0));
        for (size_t i = 0; i < plan.ops.size(); ++i) {
            const FeedbackOp& op = plan.ops[i];
            const int c = op.control_record;
            std::copy(rows.begin() + (long)((size_t)c * MW), rows.begin() + (long)((size_t)(c + 1) * MW), ctrl[i].begin());
            for (int w = 0; w < MW && w < (int)op.mflips.size(); ++w)
                for (uint64_t b = op.mflips[(size_t)w]; b; b &= b - 1) {
                    const int j = w * 64 + __builtin_ctzll(b);
                    if (j >= M) continue;
                    for (int u = 0; u < MW; ++u) rows[(size_t)j * MW + (size_t)u] ^= ctrl[i][(size_t)u];
                }
        }
    }
    static std::vector<int> bits(const std::vector<uint64_t>& m) {
        std::vector<int> out;
        for (size_t w = 0; w < m.size(); ++w)
            for (uint64_t b = m[w]; b; b &= b - 1) out.push_back((int)(w * 64) + __builtin_ctzll(b));
        return out;
    }
    std::vector<int> fold(const std::vector<int>& recs) const {
        for (int idx : recs) if (idx < 0 || idx >= M) return recs;
        std::vector<uint64_t> m((size_t)MW, 0);
        for (int idx : recs) for (int w = 0; w < MW; ++w) m[(size_t)w] ^= rows[(size_t)idx * MW + (size_t)w];
        return bits(m);
    }
    std::vector<int> ctrl_sum(const std::vector<char>& sel) const {
        std::vector<uint64_t> m((size_t)MW, 0);
        for (size_t i = 0; i < sel.size(); ++i) if (sel[i]) for (int w = 0; w < MW; ++w) m[(size_t)w] ^= ctrl[i][(size_t)w];
        return bits(m);
    }
};

// The hybrid FeedbackFold (at the default switch and forced all-dense / all-sparse / switch at 1 and 3) vs the dense
// oracle, on the circuit's own feedback plan: every single record, `queries` random record sets (duplicates and
// out-of-range ids included) and `queries` random op selections for ctrl_sum.
py::dict feedback_fold_oracle(const std::string& text, int queries, unsigned seed) {
    ParsedStim ps = parse_stim_circuit(text);
    if (!ps.ok()) throw std::invalid_argument("_feedback_fold_oracle: parse failed");
    const Circuit coherent = coherentize_classically_controlled_feedback(ps.circuit);
    int M = 0, O = 0;
    for (const Instr& ins : coherent.stream) {
        if (ins.kind == Instr::Kind::Measure) ++M;
        else if (ins.kind == Instr::Kind::Observable) ++O;
    }
    const FeedbackPlan plan = build_feedback_plan(coherent, M, O);
    py::dict out;
    out["M"] = M;
    out["ok"] = plan.ok;
    out["ops"] = (long)plan.ops.size();
    if (!plan.ok || !plan.has_feedback) { out["mismatches"] = 0L; out["checks"] = 0L; return out; }
    DenseFoldOracle ref;
    ref.build(plan, M);
    struct SeamGuard { int v0 = g_feedback_fold_dense_after; ~SeamGuard() { g_feedback_fold_dense_after = v0; } } guard;
    long mismatches = 0, checks = 0;
    py::list dense_rows, snaps;
    for (int sw : {-1, 0, 1, 3, 1 << 30}) {
        g_feedback_fold_dense_after = sw;
        FeedbackFold f;
        f.build(plan, M);
        dense_rows.append(f.dense_rows());
        snaps.append(f.snapshots());
        std::mt19937 rng(seed);
        for (int j = 0; j < M; ++j) { ++checks; mismatches += f.fold({j}) != ref.fold({j}); }
        for (int q = 0; q < queries; ++q) {
            std::vector<int> recs;
            const int k = (int)(rng() % 9);
            for (int t = 0; t < k; ++t) recs.push_back((int)(rng() % (unsigned)M));
            if (k && rng() % 5 == 0) recs.push_back(recs[0]);              // a duplicate cancels
            if (rng() % 40 == 0) recs.push_back(M + (int)(rng() % 3));      // out of range: returned unchanged
            ++checks;
            mismatches += f.fold(recs) != ref.fold(recs);
            std::vector<char> sel(plan.ops.size(), 0);
            for (auto& s : sel) s = (char)(rng() % 3 == 0);
            ++checks;
            mismatches += f.ctrl_sum(sel.size(), [&](size_t i) { return sel[i] != 0; }) != ref.ctrl_sum(sel);
        }
    }
    out["mismatches"] = mismatches;
    out["checks"] = checks;
    out["dense_rows"] = dense_rows;
    out["snapshots"] = snaps;
    return out;
}

// (c): two tables built the same way (dense or sparse forms), atom for atom through dense_c_prop (both forms).
bool same_table_any(const PropagationTable& o, const PropagationTable& nw) {
    bool same = o.n == nw.n && o.all_in_class == nw.all_in_class && o.has_general == nw.has_general &&
                o.locations.size() == nw.locations.size() && o.rejects.size() == nw.rejects.size();
    for (size_t i = 0; same && i < o.rejects.size(); ++i)
        same = o.rejects[i].location_index == nw.rejects[i].location_index && o.rejects[i].qubit == nw.rejects[i].qubit &&
               o.rejects[i].basis == nw.rejects[i].basis && o.rejects[i].reject_gate_index == nw.rejects[i].reject_gate_index;
    for (size_t i = 0; same && i < o.locations.size(); ++i) {
        same = o.locations[i].stream_index == nw.locations[i].stream_index && o.locations[i].qubits == nw.locations[i].qubits;
        for (int bx = 0; same && bx < 2; ++bx) {
            const auto& A = bx ? o.locations[i].x_atom : o.locations[i].z_atom;
            const auto& B = bx ? nw.locations[i].x_atom : nw.locations[i].z_atom;
            same = A.size() == B.size();
            for (size_t j = 0; same && j < A.size(); ++j) {
                const PropAtom &x = A[j], &y = B[j];
                same = x.present == y.present && x.rejected == y.rejected && x.reject_gate_index == y.reject_gate_index &&
                       x.cz_sparse() == y.cz_sparse() && x.av_sparse() == y.av_sparse() &&
                       same_dpc(dense_c_prop(x), dense_c_prop(y)) && (x.ppr == nullptr) == (y.ppr == nullptr) &&
                       (!x.ppr || same_ppr(*x.ppr, *y.ppr)) && (x.general == nullptr) == (y.general == nullptr) &&
                       (!x.general || same_tableau(*x.general, *y.general));
                if (same && x.cz_sparse()) same = x.cz_words() == y.cz_words();
                if (same && !x.av_sparse()) same = x.support() == y.support();
            }
        }
    }
    return same;
}

// (c): every table build variant over `c`, dense index vs the smaller form; returns the number of mismatching builds.
py::dict walk_index_diff(const Circuit& c) {
    long tables = 0, bad = 0;
    std::vector<char> only(c.stream.size(), 0);
    for (size_t p = 0; p < c.stream.size(); p += 2) only[p] = 1;   // every other instruction (its Noise ones count)
    using Build = std::function<PropagationTable()>;
    std::vector<Build> builds = {
        [&] { return build_propagation_table(c); },
        [&] { return build_propagation_table(c, true); },
        [&] { return build_propagation_table(c, true, AtomSet::AnyPauli); },
        [&] { return build_propagation_table(c, false, AtomSet::AnyPauli, false); },
        [&] { return build_propagation_table_only(c, only); }};
    for (int ppr = 0; ppr < 2; ++ppr)
        for (int sav = 0; sav < 2; ++sav)
            builds.push_back([&, ppr, sav] { return build_propagation_table(c, ppr, AtomSet::ChannelSupport, false, true, sav); });
    for (int sparse = 0; sparse < 2; ++sparse)   // the early-stopping class check; empty table = refused
        builds.push_back([&, sparse] { auto t = build_propagation_table_if_in_class(c, sparse); return t ? *t : PropagationTable{}; });
    long refused = 0;
    for (const Build& b : builds) {
        PropagationTable o, nw;
        // Each route's exception is caught and compared by type-erased message: both routes must refuse alike, or
        // build tables that agree (a new-route-only throw is a mismatch, never a skip).
        std::string eo, en;
        { F4Seams s("c"); try { o = b(); } catch (const std::exception& e) { eo = std::string("EXC ") + e.what(); } }
        { F4Seams s(""); try { nw = b(); } catch (const std::exception& e) { en = std::string("EXC ") + e.what(); } }
        ++tables;
        if (eo != en) ++bad;
        else if (!eo.empty()) ++refused;
        else if (!same_table_any(o, nw)) ++bad;
    }
    return py::dict(py::arg("tables") = tables, py::arg("mismatches") = bad, py::arg("refused") = refused);
}

py::dict feedback_plan_route_diff(const Circuit& user) {
    const Circuit coherent = coherentize_classically_controlled_feedback(user);
    int M = 0, O = 0;
    for (const Instr& ins : coherent.stream) {
        if (ins.kind == Instr::Kind::Measure) ++M;
        else if (ins.kind == Instr::Kind::Observable) ++O;
    }
    long plans = 0, bad = 0, rejected = 0, ops = 0;
    for (int dc = 0; dc < 2; ++dc) {
        FeedbackPlanOptions opt;
        opt.diagonal_copy = dc == 1;
        FeedbackPlan o, nw, full;
        std::string eo, en, ef;                    // each route's exception (a new-route-only throw is a mismatch)
        { F4Seams s("bc"); try { o = build_feedback_plan(coherent, M, O, opt); } catch (const std::exception& e) { eo = std::string("EXC ") + e.what(); } }
        { F4Seams s(""); try { nw = build_feedback_plan(coherent, M, O, opt); } catch (const std::exception& e) { en = std::string("EXC ") + e.what(); }
                         try { full = build_feedback_plan_full_table(coherent, M, O, opt); } catch (const std::exception& e) { ef = std::string("EXC ") + e.what(); } }
        ++plans;
        if (eo != en || ef != en) { ++bad; continue; }
        if (!en.empty()) { ++rejected; continue; }  // all three routes refused alike
        if (!same_plan(o, nw) || !same_plan(full, nw)) ++bad;
        rejected += !nw.ok;
        ops += (long)nw.ops.size();
    }
    return py::dict(py::arg("plans") = plans, py::arg("mismatches") = bad, py::arg("rejected") = rejected, py::arg("ops") = ops);
}

Circuit f4_circuit(const std::string& text, bool normalized, const char* who) {
    ParsedStim ps = parse_stim_circuit(text);
    if (!ps.ok()) throw std::invalid_argument(std::string(who) + ": parse failed");
    if (!normalized) return ps.circuit;
    NormalizePolicy pol;                           // detector_determinism's deferred consumer circuit
    pol.feedback = NormalizePolicy::Feedback::KeepCoherent;
    pol.defer = true;
    pol.want_map = false;
    return normalize(ps.circuit, pol).normalized;
}

void register_compile(py::module_& m) {
    m.def("parity_form_general_completion", [](bool on) { g_parity_form_general_completion = on; }, py::arg("on"),
          "F2 TEST SEAM: build_parity_form completes the magic layer's Lagrangian by the pre-F2 general walk (k = n) "
          "instead of the ker(X) completion (k = rank of the terms' X-parts); the bare-state memo is bypassed while on. "
          "The oracle route of tests/test_f2_completion.py.");
    m.def("_sparse_av_mismatches",
          [](const std::string& text, bool normalized) {
              ParsedStim ps = parse_stim_circuit(text);
              if (!ps.ok()) throw std::invalid_argument("_sparse_av_mismatches: parse failed");
              return sparse_av_check(normalized ? twirl_normalized(ps.circuit, "_sparse_av_mismatches") : ps.circuit);
          },
          py::arg("text"), py::arg("normalized") = false,
          "lean L1 TEST API: the sparse-a/v propagation table (the twirl sampler's) vs the dense one, atom for atom "
          "(normalized: on the twirl sampler's deferred circuit, where the Clifford-suffix sweep serves the atoms).");
    m.def("_sparsify_av_teeth",
          [](const std::string& text, int limit) {
              ParsedStim ps = parse_stim_circuit(text);
              if (!ps.ok()) throw std::invalid_argument("_sparsify_av_teeth: parse failed");
              return sparsify_av_teeth(ps.circuit, limit);
          },
          py::arg("text"), py::arg("limit") = 50,
          "lean L1 TEST API (F1): sparsify_av's dense-vector check against corrupted a / v bytes.");
    m.def("_sparsify_cz_teeth",
          [](const std::string& text, int limit) {
              ParsedStim ps = parse_stim_circuit(text);
              if (!ps.ok()) throw std::invalid_argument("_sparsify_cz_teeth: parse failed");
              return sparsify_teeth(ps.circuit, limit);
          },
          py::arg("text"), py::arg("limit") = 50,
          "czrows TEST API (F1): sparsify_cz's dense-row check against corrupted CZ layers.");
    m.def("_push_table_oracle_mismatches", []() { return push_table_oracle_mismatches(); },
          "Compile stage TEST API (F-G): frame-push table entries differing from the brute-force search.");
    m.def("_propagation_walk_oracle",
          [](const std::string& text, bool normalized) {
              ParsedStim ps = parse_stim_circuit(text);
              if (!ps.ok()) throw std::invalid_argument("_propagation_walk_oracle: parse failed");
              const Circuit c = normalized ? twirl_normalized(ps.circuit, "_propagation_walk_oracle") : ps.circuit;
              long atoms = 0, atom_bad = 0, ppr_atoms = 0, ppr_bad = 0, rejected = 0, support_bad = 0;
              // F-F: every atom (AnyPauli builds them all) vs propagate_atom; PPR retries vs the unskipped loop.
              const PropagationTable T = build_propagation_table(c, false, AtomSet::AnyPauli);
              const PropagationTable P = build_propagation_table(c, true, AtomSet::AnyPauli);
              const PropagationTable Pn = build_propagation_table(c, true, AtomSet::AnyPauli, /*build_general=*/false);
              for (size_t li = 0; li < T.locations.size(); ++li) {
                  const LocationEntry& L = T.locations[li];
                  for (size_t qi = 0; qi < L.qubits.size(); ++qi)
                      for (int bx = 1; bx >= 0; --bx) {
                          const int q = L.qubits[qi];
                          const PropAtom& t = bx ? L.x_atom[qi] : L.z_atom[qi];
                          const PropResult o = propagate_atom(
                              c, L.stream_index, bx ? DiagPauliClifford::X(c.n, q) : DiagPauliClifford::Z(c.n, q));
                          ++atoms;
                          if (t.rejected != o.rejected || t.reject_gate_index != o.reject_gate_index ||
                              !same_dpc(t.c_prop(), o.c_prop()))
                              ++atom_bad;
                          if (!support_covers(t)) ++support_bad;   // M1 H1: the tight support still covers the operator
                          if (!o.rejected) continue;
                          ++rejected;
                          bool ok = false;
                          int rk = -1;
                          const PprResidual R = ppr_unskipped(c, L.stream_index, bx == 1, q, ok, rk);
                          const PropAtom& pa = bx ? P.locations[li].x_atom[qi] : P.locations[li].z_atom[qi];
                          const PropAtom& pn = bx ? Pn.locations[li].x_atom[qi] : Pn.locations[li].z_atom[qi];
                          ++ppr_atoms;
                          bool good = pa.rejected == !ok && pa.reject_gate_index == (ok ? -1 : rk) &&
                                      same_dpc(pa.c_prop(), o.c_prop());
                          if (good && ok)
                              good = pa.ppr && same_ppr(*pa.ppr, R) && pa.general &&
                                     same_tableau(*pa.general, R.to_error_tableau());
                          if (good && !ok) good = !pa.ppr && !pa.general;
                          // F-A: the general-free table is the default one minus the tableaux
                          good = good && pn.general == nullptr && pn.rejected == pa.rejected &&
                                 pn.reject_gate_index == pa.reject_gate_index && (pn.ppr == nullptr) == (pa.ppr == nullptr) &&
                                 (!pn.ppr || same_ppr(*pn.ppr, *pa.ppr));
                          if (!good) ++ppr_bad;
                      }
              }
              // F-D: the early-stopping class check vs the full table (ChannelSupport, no PPR retry).
              const PropagationTable F = build_propagation_table(c);
              const std::optional<PropagationTable> E = build_propagation_table_if_in_class(c);
              const bool class_ok = E.has_value() == F.all_in_class && (!E || same_table(*E, F));
              // czrows: the sparse-CZ builds (the twirl sampler's table; normalize's class_table) vs the dense ones.
              const PropagationTable Ps = build_propagation_table(c, true, AtomSet::AnyPauli, /*build_general=*/true,
                                                                  /*sparse_cz=*/true);
              long sparse_bad = sparse_mismatches(Ps, P), sparse_pairs = 0;
              for (const LocationEntry& L : Ps.locations)
                  for (const auto* atoms : {&L.x_atom, &L.z_atom})
                      for (const PropAtom& A : *atoms) sparse_pairs += (long)A.cz_pairs().size();
              sparse_bad += sparse_mismatches(
                  build_propagation_table(c, true, AtomSet::ChannelSupport, /*build_general=*/false, /*sparse_cz=*/true),
                  build_propagation_table(c, true, AtomSet::ChannelSupport, /*build_general=*/false));
              const std::optional<PropagationTable> Es = build_propagation_table_if_in_class(c, /*sparse_cz=*/true);
              if (Es.has_value() != E.has_value()) ++sparse_bad;
              else if (E) sparse_bad += sparse_mismatches(*Es, *E);
              return py::dict(py::arg("n") = c.n, py::arg("atoms") = atoms, py::arg("atom_mismatches") = atom_bad,
                              py::arg("rejected_atoms") = rejected, py::arg("ppr_atoms") = ppr_atoms,
                              py::arg("ppr_mismatches") = ppr_bad, py::arg("in_class") = F.all_in_class,
                              py::arg("class_check_agrees") = class_ok, py::arg("sparse_mismatches") = sparse_bad,
                              py::arg("sparse_pairs") = sparse_pairs, py::arg("support_misses") = support_bad,
                              py::arg("has_general") = P.has_general && Pn.has_general == P.has_general);
          },
          py::arg("text"), py::arg("normalized") = true,
          "Compile stage TEST API (F-F/F-D/F-A): the propagation table's walk vs the unskipped walks.");
    m.def("_walk_supports",
          [](const std::string& text) {
              ParsedStim ps = parse_stim_circuit(text);
              if (!ps.ok()) throw std::invalid_argument("_walk_supports: parse failed");
              const PropagationTable T = build_propagation_table(ps.circuit, false, AtomSet::AnyPauli);
              py::list out;                       // per location: [(x support, z support) per qubit]
              for (const LocationEntry& L : T.locations) {
                  py::list loc;
                  for (size_t qi = 0; qi < L.qubits.size(); ++qi)
                      loc.append(py::make_tuple(support_wires(L.x_atom[qi]), support_wires(L.z_atom[qi])));
                  out.append(loc);
              }
              return out;
          },
          py::arg("text"), "M1 H1 TEST API: the dense AnyPauli table's per-atom support wires.");
    m.def("_feedback_oracle",
          [](const std::string& text) {
              ParsedStim ps = parse_stim_circuit(text);
              if (!ps.ok()) throw std::invalid_argument("_feedback_oracle: parse failed");
              return feedback_oracle(ps.circuit);
          },
          py::arg("text"),
          "M1 H6 TEST API: the feedback-crossing pass and the probe-only feedback plan vs their oracles.");
    m.def("_defer_oracle_diff", &py_defer_oracle_diff, py::arg("circuit_text"),
          py::arg("diagonal_copy") = false, py::arg("strip") = false,
          "TEST ORACLE: (diff, n, seconds, oracle_seconds, refusal) — diff is '' iff defer_measurements (one backward "
          "liveness pass) equals the per-Measure forward-scan oracle: same refusal (type and message), or the "
          "same deferred stream, n and DeferralMap. n is -1 and refusal the error ('type: message') on a refusal. "
          "`strip` runs strip_feedback first.");
    m.def("_f4_route_diff", &f4_route_diff, py::arg("text"), py::arg("old") = "abc",
          "F4 TEST API: '' iff detector_determinism, expectation_frame_check and export_dem (plain, decomposed) give the "
          "same result, every field (doubles bitwise, exceptions by message), with the oracle seams named in `old` "
          "('a' dense class check, 'b' dense feedback-plan route, 'c' dense walk index) on as with all off.");
    m.def("_f5_determinism_diff", &f5_determinism_diff, py::arg("text"),
          "F5 TEST API: '' iff detector_determinism gives the same result, every field (doubles bitwise, exceptions by "
          "message), with the dense per-channel reads (g_determinism_dense_reads, the oracle) as with the prefetched "
          "sweep.");
    m.def("_feedback_fold_oracle", &feedback_fold_oracle, py::arg("text"), py::arg("queries") = 200,
          py::arg("seed") = 1u,
          "X7 M1 TEST API: the hybrid FeedbackFold (default switch, all dense, all sparse, switch at 1 and 3) vs the "
          "dd8cb2f dense fold kept as oracle: fold of every record and of random sets, ctrl_sum of random op selections. "
          "Returns M, ok, ops, checks, mismatches, dense_rows and snapshots per switch.");
    m.def("_walk_index_diff",
          [](const std::string& text, bool normalized) { return walk_index_diff(f4_circuit(text, normalized, "_walk_index_diff")); },
          py::arg("text"), py::arg("normalized") = false,
          "F4 (c) TEST API: every propagation-table build variant with the dense walk index vs the per-wire smaller form.");
    m.def("_feedback_plan_route_diff",
          [](const std::string& text) {
              ParsedStim ps = parse_stim_circuit(text);
              if (!ps.ok()) throw std::invalid_argument("_feedback_plan_route_diff: parse failed");
              return feedback_plan_route_diff(ps.circuit);
          },
          py::arg("text"), "F4 (b) TEST API: the feedback plan's sparse route vs its dense route and the full-table oracle.");
    m.def("_walk_index_report",
          [](const std::string& text, bool normalized) {
              const WalkIndexReport r = walk_index_report(f4_circuit(text, normalized, "_walk_index_report"));
              return py::dict(py::arg("n") = r.n, py::arg("gates") = r.gates, py::arg("words") = r.words,
                              py::arg("list_wires") = r.list_wires, py::arg("bitset_wires") = r.bitset_wires,
                              py::arg("bytes") = r.bytes, py::arg("dense_bytes") = r.dense_bytes,
                              py::arg("rule_violations") = r.rule_violations);
          },
          py::arg("text"), py::arg("normalized") = false, "F4 (c) TEST API: the walk index's forms and bytes.");
}
