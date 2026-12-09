#include "qeccore/feedback.hpp"
#include <cstddef>
#include "qeccore/deferral.hpp"
#include "qeccore/propagation_table.hpp"
#include "qeccore/pauli.hpp"
#include <algorithm>
#include <cassert>
#include <iterator>
#include <stdexcept>

namespace qeccore {

bool g_feedback_plan_dense_route = false;   // F4 (b) TEST SEAM (feedback.hpp)

Circuit strip_feedback(const Circuit& user) {
    Circuit out;
    out.n = user.n;
    out.stream.reserve(user.stream.size());
    for (const Instr& ins : user.stream)
        if (ins.kind != Instr::Kind::ControlledPauli) out.stream.push_back(ins);
    return out;
}

namespace {

// The probe circuit: each ControlledPauli is replaced by a deterministic single-qubit Pauli
// noise location (X/Y/Z_ERROR p=1) on its target wire, with a recorded order index. Every other
// instruction is copied verbatim. A ControlledPauli is a liveness-"use"-free instruction (a
// Gate/Measure/Observable triggers liveness, a Noise does not), so the probe deferral has the
// SAME abandoned/live decisions, fresh-wire allocation, and terminal-read order as the bare
// (feedback-removed) circuit — the resolved record indices line up 1:1.
// Each probe is identified by its ORDINAL among all Noise instructions in the probe circuit.
// Deferral copies Noise instructions through in their original relative order (it only moves
// Measures to the end and inserts measurement gadgets — it never reorders Noise among itself),
// so the deferred stream's Noise instructions line up 1:1 with the probe circuit's Noise ordinals.
// We carry each probe's noise-ordinal to find it there (deferred stream indices shift, so an
// index match is unreliable).
struct Probe { int noise_ordinal; PauliBasis pauli; };

Circuit make_probe_circuit(const Circuit& user, std::vector<Probe>& probes) {
    Circuit out;
    out.n = user.n;
    out.stream.reserve(user.stream.size());
    int noise_ord = 0;
    for (const Instr& ins : user.stream) {
        if (ins.kind == Instr::Kind::Noise) { out.stream.push_back(ins); ++noise_ord; continue; }
        if (ins.kind != Instr::Kind::ControlledPauli) { out.stream.push_back(ins); continue; }
        Instr nz;
        nz.kind = Instr::Kind::Noise;
        nz.channel = ins.basis == PauliBasis::X ? NoiseChannel::X_ERROR
                   : ins.basis == PauliBasis::Y ? NoiseChannel::Y_ERROR
                   :                              NoiseChannel::Z_ERROR;
        nz.probs = {1.0};
        nz.qubits = ins.qubits;                 // the target qubit (wire-remapped by deferral)
        probes.push_back({noise_ord++, ins.basis});
        out.stream.push_back(std::move(nz));
    }
    return out;
}

// F4 (b): step 4 of build_plan over the probes' SPARSE atoms (the probe table built with sparse_cz / sparse_av), the
// same plan as the dense step field for field. Each probe's end-of-circuit operator D is the dense route's
// identity.then(X atom) [.then(Z atom)] (X first, Z second; a Y probe composes both), computed on the atoms' lists:
// v = v1 ^ v2, B = B1 ^ B2 (the pair sets' symmetric difference), a_j = a1_j + a2_j·(1 - 2·v1_j) + 2·(B2·v1)_j mod 4
// (DiagPauliClifford::then without gamma, which the plan never reads) — nonzero only on the atoms' wires. Then, over
// the support of the resulting Pauli P only: the refusal (an odd a or a nonempty CZ layer: the same op, kind,
// gate index and message), xwires / zwires (ascending), mflips (the reads on P's wires; no read elsewhere
// anticommutes), esign (the symplectic parities, zero off P's support) and the causality guard (a flipped record at
// or before the control). O(Σ |atom| + |P|·(reads per wire + #observables) + MW) per probe instead of O(n + M).
void build_ops_sparse(FeedbackPlan& plan, const PropagationTable& table, const std::vector<Probe>& probes,
                      const std::vector<int>& loc_of, const std::vector<int>& control_record,
                      const std::vector<Pauli>& obsP, int n) {
    const int M = (int)plan.reads.size();
    std::vector<int> read_off((size_t)n + 1, 0), read_ids((size_t)M);   // the reads on each wire, ascending
    for (const auto& r : plan.reads) ++read_off[(size_t)r.second + 1];
    for (int q = 0; q < n; ++q) read_off[(size_t)q + 1] += read_off[(size_t)q];
    {
        std::vector<int> fill(read_off.begin(), read_off.end() - 1);
        for (int j = 0; j < M; ++j) read_ids[(size_t)fill[(size_t)plan.reads[(size_t)j].second]++] = j;
    }
    std::vector<uint8_t> sa((size_t)n, 0), sv((size_t)n, 0), seen((size_t)n, 0), b2v1((size_t)n, 0);
    std::vector<int> touched;                      // the wires a / v may be nonzero on (each once, via `seen`)
    std::vector<std::pair<int, int>> B, Bnext;     // the composed CZ layer's pairs (j < l), ascending
    auto touch = [&](int q) { if (!seen[(size_t)q]) { seen[(size_t)q] = 1; touched.push_back(q); } };
    for (size_t i = 0; i < probes.size(); ++i) {
        const Probe& pr = probes[i];
        assert(loc_of[i] >= 0 && loc_of[i] < (int)table.locations.size() &&
               "probe location out of range of the propagation table");
        const LocationEntry* loc = &table.locations[(size_t)loc_of[i]];
        assert(loc->qubits.size() == 1 && "probe location not single-qubit");
        for (int q : touched) { sa[(size_t)q] = 0; sv[(size_t)q] = 0; seen[(size_t)q] = 0; }
        touched.clear();
        B.clear();
        auto then = [&](const PropAtom& A) {       // D <- D.then(A)
            const std::vector<std::pair<int, int>>& B2 = A.cz_pairs();
            std::vector<int> bt;                    // (B2·v1)_j over the pairs' wires
            for (const auto& [j, l] : B2) {
                if (sv[(size_t)l]) { b2v1[(size_t)j] ^= 1; bt.push_back(j); }
                if (sv[(size_t)j]) { b2v1[(size_t)l] ^= 1; bt.push_back(l); }
            }
            for (const auto& [q, aq] : A.sparse_a()) touch(q);
            for (int q : A.sparse_v()) touch(q);
            for (int q : bt) touch(q);
            // a_j += a2_j·(1 - 2·v1_j) + 2·b2v1_j  (v1 = the current v, before the X translation is added)
            for (const auto& [q, aq] : A.sparse_a()) {
                const int t = (int)sa[(size_t)q] + (int)aq * (1 - 2 * (int)sv[(size_t)q]);
                sa[(size_t)q] = (uint8_t)(((t % 4) + 4) % 4);
            }
            for (int q : bt)
                if (b2v1[(size_t)q]) { sa[(size_t)q] = (uint8_t)((sa[(size_t)q] + 2) & 3); b2v1[(size_t)q] = 0; }
            for (int q : A.sparse_v()) sv[(size_t)q] ^= 1;
            Bnext.clear();
            std::set_symmetric_difference(B.begin(), B.end(), B2.begin(), B2.end(), std::back_inserter(Bnext));
            B.swap(Bnext);
        };
        if (pr.pauli == PauliBasis::X || pr.pauli == PauliBasis::Y) then(loc->atom(0, PauliBasis::X, "feedback probe"));
        if (pr.pauli == PauliBasis::Z || pr.pauli == PauliBasis::Y) then(loc->atom(0, PauliBasis::Z, "feedback probe"));
        bool non_pauli_byproduct = !B.empty();      // CZ arm
        for (int q : touched) if (sa[(size_t)q] & 1) non_pauli_byproduct = true;   // odd S-power
        if (non_pauli_byproduct) {
            plan.ok = false;
            plan.reject_op = (int)i;
            plan.reject_kind = 'C';
            plan.reject_gate_index = loc->stream_index;
            plan.error = "classically-controlled Pauli feedback crosses a non-Clifford gate but "
                         "reached the sign-relabel: the byproduct propagates to a non-Pauli Clifford "
                         "(odd S-power or CZ arm). This should have been coherentized upstream; "
                         "refusing rather than silently approximating.";
            return;                                 // the ops resolved so far stay, as on the dense route
        }
        std::sort(touched.begin(), touched.end());
        FeedbackOp op;
        op.control_record = control_record[i];
        op.mflips.assign(plan.MW, 0);
        op.esign.assign((obsP.size() + 63) / 64, 0);
        for (int q : touched) {
            const int px = sv[(size_t)q] ? 1 : 0, pz = (sa[(size_t)q] >> 1) & 1;   // a is even here: a = 2 -> Z
            if (px) op.xwires.push_back(q);
            if (pz) op.zwires.push_back(q);
            if (!px && !pz) continue;
            // P flips a terminal read iff it anticommutes with the read's Pauli: X read: P.z; Y: P.x ^ P.z; Z: P.x.
            for (int k = read_off[(size_t)q]; k < read_off[(size_t)q + 1]; ++k) {
                const int j = read_ids[(size_t)k];
                const int b = plan.reads[(size_t)j].first;
                const int anti = b == 0 ? pz : b == 1 ? (px ^ pz) : px;
                if (anti) op.mflips[(size_t)(j >> 6)] ^= 1ull << (j & 63);
            }
        }
        for (size_t r = 0; r < obsP.size(); ++r) {   // symp(P, A_r) over P's support
            int par = 0;
            for (int q : touched) {
                const int px = sv[(size_t)q] ? 1 : 0, pz = (sa[(size_t)q] >> 1) & 1;
                const int ax = obsP[r].xbit(q) ? 1 : 0, az = obsP[r].zbit(q) ? 1 : 0;
                par ^= (px & az) ^ (pz & ax);
            }
            if (par) op.esign[r >> 6] |= 1ull << (r & 63);
        }
        // Causality / triangularity guard: no flipped record at or before the control record.
        const int lim = std::min(op.control_record, M - 1);
        bool acausal = false;
        for (int w = 0; lim >= 0 && w <= (lim >> 6) && !acausal; ++w) {
            uint64_t m = op.mflips[(size_t)w];
            if (w == (lim >> 6) && (lim & 63) != 63) m &= (2ull << (lim & 63)) - 1;
            acausal = m != 0;
        }
        if (acausal) {
            plan.ok = false;
            plan.reject_op = (int)i;
            plan.reject_kind = 'A';
            plan.reject_gate_index = loc->stream_index;
            plan.error = "acausal classically-controlled Pauli feedback: a controlled-Pauli "
                         "flips a record at or before its own control record";
            return;
        }
        plan.ops.push_back(std::move(op));
    }
}

FeedbackPlan build_plan(const Circuit& user, int num_records, int num_observables, const FeedbackPlanOptions& opt,
                        bool full_table) {
    FeedbackPlan plan;
    plan.MW = (num_records + 63) / 64;
    if (!circuit_has_feedback(user)) return plan;        // ok=true, has_feedback=false: dead pass
    // Only NON-crossing feedback (a Pauli byproduct) survives coherentization as a ControlledPauli;
    // coherentize_classically_controlled_feedback rewrites every feedback whose byproduct crosses a
    // non-Clifford gate into coherent gates upstream. The sign-relabel below thus only ever sees
    // Pauli-byproduct feedback (the non_pauli_byproduct guard is a defensive safety, not expected to
    // fire). The primary circuit-rejection criterion remains the !all_in_class propagation check.
    plan.has_feedback = true;

    // 1. Resolve each controlled-Pauli's rec[-k] control to an ABSOLUTE record index (the user
    //    circuit preserves measurement record order through deferral, so the absolute index = the
    //    packed-record index). Done on the USER stream by counting measurements.
    std::vector<int> control_record;     // one per ControlledPauli, in stream order
    {
        int meas = 0;
        for (const Instr& ins : user.stream) {
            if (ins.kind == Instr::Kind::Measure) { ++meas; continue; }
            if (ins.kind != Instr::Kind::ControlledPauli) continue;
            const int abs = meas - ins.control_rec_offset;   // rec[-k] = k-th record before here
            control_record.push_back(abs);
        }
    }

    // 2. Build the probe circuit, defer it, and propagate each probe Pauli to end-of-circuit.
    std::vector<Probe> probes;
    Circuit probe = make_probe_circuit(user, probes);
    // The probe shares the consumer's wire layout only if it is deferred the same way (DEM export's
    // diagonal-copy fallback).
    Circuit deferred = opt.diagonal_copy ? defer_measurements(probe, nullptr, true) : defer_measurements(probe);
    // Only the PROBES are this plan's business: the table is built over the probe locations alone
    // (build_propagation_table_only; location i = probe i). The probe circuit is deferred but NOT Hadamard-eliminated
    // (its reads must line up with the bare pipeline's records), so a USER noise atom would meet an explicit H that
    // the consumer's normalized stream folds away (`H q; DEPOLARIZE1 q; M q` -> MX q): its class membership is decided
    // by the consumer's own propagation table on that normalized stream, never here. full_table (the test oracle):
    // the table over every Noise instruction of `deferred`, the user's included, as before M1.
    std::vector<int> loc_of(probes.size());       // probe -> its location in the table
    PropagationTable table;                       // ppr_retry OFF (feedback plan: diagonal class only; sampler opts in separately)
    // F4 (b): the probe table in the sparse a/v + CZ forms, each probe's operator read over its support (step 4's
    // sparse branch). The dense route (g_feedback_plan_dense_route, and the full-table oracle) is the pre-F4 code.
    const bool dense = full_table || g_feedback_plan_dense_route;
    if (full_table) {
        for (size_t pi = 0; pi < probes.size(); ++pi) loc_of[pi] = probes[pi].noise_ordinal;
        table = build_propagation_table(deferred);
    } else {
        std::vector<char> only(deferred.stream.size(), 0);
        int noise_ord = 0;
        size_t next_probe = 0;
        for (size_t p = 0; p < deferred.stream.size() && next_probe < probes.size(); ++p) {
            if (deferred.stream[p].kind != Instr::Kind::Noise) continue;
            if (probes[next_probe].noise_ordinal == noise_ord++) { only[p] = 1; ++next_probe; }
        }
        for (size_t pi = 0; pi < probes.size(); ++pi) loc_of[pi] = (int)pi;
        table = build_propagation_table_only(deferred, only, /*sparse=*/!dense);
    }
    const RejectInfo* probe_reject = nullptr;
    for (const RejectInfo& r : table.rejects) {
        for (size_t pi = 0; pi < probes.size(); ++pi)
            if (table.locations[(size_t)loc_of[pi]].stream_index == r.location_index) {
                probe_reject = &r;
                plan.reject_op = (int)pi;
                break;
            }
        if (probe_reject) break;
    }
    if (probe_reject) {
        plan.reject_kind = 'C';
        plan.ok = false;
        plan.reject_gate_index = probe_reject->reject_gate_index;
        plan.error = "classically-controlled Pauli leaves the simulable (diagonal+Pauli) class "
                     "after propagation";
        return plan;
    }

    // 3. The deferred terminal reads (record order) and the observable Paulis: the targets of the
    //    relabel. Terminal reads are the trailing Measure instructions (record index == position).
    struct TRead { int pauli; int qubit; };      // pauli 0:X 1:Y 2:Z
    std::vector<TRead> ms;
    std::vector<Pauli> obsP;
    for (const Instr& ins : deferred.stream) {
        if (ins.kind == Instr::Kind::Measure) {
            const int pidx = ins.basis == PauliBasis::X ? 0 : ins.basis == PauliBasis::Y ? 1 : 2;
            ms.push_back({pidx, ins.qubits[0]});
        } else if (ins.kind == Instr::Kind::Observable) {
            Pauli P(deferred.n);
            int ny = 0;
            for (const PauliTerm& t : ins.obs) {
                if (t.p == PauliBasis::X) P.setx(t.qubit);
                else if (t.p == PauliBasis::Y) { P.setx(t.qubit); P.setz(t.qubit); ++ny; }
                else P.setz(t.qubit);
            }
            P.phase = ny & 3;
            obsP.push_back(std::move(P));
        }
    }
    // Record count must match the bare pipeline's (1:1 alignment is the whole point).
    assert((int)ms.size() == num_records && "feedback: probe record count != bare record count");
    assert((int)obsP.size() == num_observables && "feedback: probe observable count mismatch");
    (void)num_observables;
    plan.EW = (int)((obsP.size() + 63) / 64);
    for (const TRead& t : ms) plan.reads.push_back({t.pauli, t.qubit});
    if (!dense) {
        build_ops_sparse(plan, table, probes, loc_of, control_record, obsP, deferred.n);
        return plan;
    }

    // 4. Per probe: the end-of-circuit error D (its atom in the table). The X^V part flips a
    //    terminal read iff that read has Z content (Y/Z basis) on a V-qubit (an X read commutes
    //    with X); the S-power part rotates a non-Z read's basis (X<->Y) which also flips that
    //    read's outcome when the rotation carries a sign. `esign` bit r = D's X^V anticommutes
    //    with observable r's Pauli (parity of V over r's Z support) — the same εᵢ mechanism the
    //    sampler already uses for noise. (D's diagonal commutes with every observable's read,
    //    contributing no expectation sign; for a single-qubit seed Pauli the propagated D's
    //    interaction with the terminal reads is captured by V plus the per-wire S-power.)
    for (size_t i = 0; i < probes.size(); ++i) {
        const Probe& pr = probes[i];
        assert(loc_of[i] >= 0 && loc_of[i] < (int)table.locations.size() &&
               "probe location out of range of the propagation table");
        const LocationEntry* loc = &table.locations[(size_t)loc_of[i]];
        assert(loc->qubits.size() == 1 && "probe location not single-qubit");
        DiagPauliClifford D = DiagPauliClifford::identity(deferred.n);
        if (pr.pauli == PauliBasis::X || pr.pauli == PauliBasis::Y) D = D.then(loc->atom(0, PauliBasis::X, "feedback probe").c_prop());
        if (pr.pauli == PauliBasis::Z || pr.pauli == PauliBasis::Y) D = D.then(loc->atom(0, PauliBasis::Z, "feedback probe").c_prop());
        // A pure-Pauli seed crossing only Clifford gates propagates to a pure Pauli P (no CZ layer):
        // x[q] = v[q], z[q] = (a[q]>>1)&1 (a∈{0,2}; a=2 -> Z, with v -> Y). But a controlled-Pauli
        // that crosses a NON-Clifford gate (e.g. a transversal T) propagates to a non-Pauli Clifford:
        // an ODD S-power (a[q] odd) and/or a CZ arm (B nonempty). Feedback whose own cone crosses one is
        // COHERENTIZED upstream (feedback_crosses_nonclifford), but that predicate scans the USER stream,
        // where a feedback is no gate: a residual op whose Pauli reaches the control of a coherentized
        // feedback is carried into the non-Clifford gate by that coherent gate and lands here. REACHABLE,
        // then: the sign-flip model (mflips / esign) assumes a Pauli byproduct (a non-Pauli one would
        // ROTATE <X̄> toward <Ȳ> rather than flip a sign), so the plan refuses (consumers name it).
        bool non_pauli_byproduct = false;
        for (int q = 0; q < deferred.n && !non_pauli_byproduct; ++q)
            if (D.a[q] & 1) non_pauli_byproduct = true;  // odd S-power
        for (int bi = 0; bi < D.B.dim() && !non_pauli_byproduct; ++bi) {
            const uint64_t* brow = D.B.row(bi);
            for (int bw = 0; bw < D.B.words(); ++bw)
                if (brow[bw]) { non_pauli_byproduct = true; break; }  // CZ arm
        }
        if (non_pauli_byproduct) {
            plan.ok = false;
            plan.reject_op = (int)i;
            plan.reject_kind = 'C';
            plan.reject_gate_index = loc->stream_index;
            plan.error = "classically-controlled Pauli feedback crosses a non-Clifford gate but "
                         "reached the sign-relabel: the byproduct propagates to a non-Pauli Clifford "
                         "(odd S-power or CZ arm). This should have been coherentized upstream; "
                         "refusing rather than silently approximating.";
            return plan;
        }
        Pauli P(deferred.n);
        for (int q = 0; q < deferred.n; ++q) {
            if (D.v[q]) P.setx(q);
            if ((D.a[q] >> 1) & 1) P.setz(q);  // a is even here (guarded above): a=2 -> Z
        }

        FeedbackOp op;
        op.control_record = control_record[i];
        op.mflips.assign(plan.MW, 0);
        op.esign.assign((obsP.size() + 63) / 64, 0);
        for (int q = 0; q < deferred.n; ++q) {
            if (P.xbit(q)) op.xwires.push_back(q);
            if (P.zbit(q)) op.zwires.push_back(q);
        }
        // P flips a terminal read iff P ANTICOMMUTES with that read's Pauli (symplectic form):
        //   X read: P.z;  Y read: P.x ^ P.z;  Z read: P.x.
        for (int j = 0; j < (int)ms.size(); ++j) {
            const int q = ms[j].qubit;
            const int px = P.xbit(q) ? 1 : 0, pz = P.zbit(q) ? 1 : 0;
            const int anti = ms[j].pauli == 0 ? pz : ms[j].pauli == 1 ? (px ^ pz) : px;
            if (anti) op.mflips[j >> 6] ^= 1ull << (j & 63);
        }
        // P contributes a SIGN to expectation r iff P anticommutes with observable r's Pauli A:
        //   symp(P, A) = parity over q of (P.x & A.z) ^ (P.z & A.x).
        for (size_t r = 0; r < obsP.size(); ++r) {
            int par = 0;
            for (int q = 0; q < deferred.n; ++q) {
                const int ax = obsP[r].xbit(q) ? 1 : 0, az = obsP[r].zbit(q) ? 1 : 0;
                const int px = P.xbit(q) ? 1 : 0, pz = P.zbit(q) ? 1 : 0;
                par ^= (px & az) ^ (pz & ax);
            }
            if (par) op.esign[r >> 6] |= 1ull << (r & 63);
        }
        // Causality / triangularity guard: the control record must PRECEDE every record this op
        // flips (a Pauli can only flip a LATER measurement). A violation is an acausal/cyclic
        // feedback (malformed) — reject loudly rather than relabel incorrectly.
        for (int j = 0; j <= op.control_record && j < (int)ms.size(); ++j)
            if ((op.mflips[j >> 6] >> (j & 63)) & 1) {
                plan.ok = false;
                plan.reject_op = (int)i;
                plan.reject_kind = 'A';
                plan.reject_gate_index = loc->stream_index;
                plan.error = "acausal classically-controlled Pauli feedback: a controlled-Pauli "
                             "flips a record at or before its own control record";
                return plan;
            }
        plan.ops.push_back(std::move(op));
    }
    return plan;
}

}  // namespace

FeedbackPlan build_feedback_plan(const Circuit& user, int num_records, int num_observables,
                                 const FeedbackPlanOptions& opt) {
    return build_plan(user, num_records, num_observables, opt, /*full_table=*/false);
}

FeedbackPlan build_feedback_plan_full_table(const Circuit& user, int num_records, int num_observables,
                                            const FeedbackPlanOptions& opt) {
    return build_plan(user, num_records, num_observables, opt, /*full_table=*/true);
}

int g_feedback_fold_dense_after = -1;   // TEST SEAM (feedback.hpp)

void FeedbackFold::build(const FeedbackPlan& plan, int num_records) {
    M = num_records;
    MW = (M + 63) / 64;                              // the plan's mflips words read (bits >= M skipped, as before)
    dense_after = g_feedback_fold_dense_after >= 0 ? g_feedback_fold_dense_after : MW;
    extra.assign((size_t)M, Row{});
    ctrl_row.assign(plan.ops.size(), -1);
    ctrl_snap.assign(plan.ops.size(), -1);
    snaps.clear();
    acc.assign((size_t)MW, 0);
    mark.assign((size_t)MW, 0);
    dirty.clear();
    all_dirty = false;
    std::vector<uint8_t> read((size_t)M, 0);         // row j was read as some op's control since it last changed
    std::vector<int> tmp;                            // the sparse XOR's output (capacity reused)
    auto to_dense = [&](Row& e) {
        e.bits.assign((size_t)MW, 0);
        for (int x : e.sp) e.bits[(size_t)(x >> 6)] ^= 1ull << (x & 63);
        std::vector<int>().swap(e.sp);
    };
    for (size_t i = 0; i < plan.ops.size(); ++i) {
        const FeedbackOp& op = plan.ops[i];
        const int c = op.control_record;
        if (c < 0 || c >= M) throw std::logic_error("FeedbackFold: control record out of range (engine bug)");
        ctrl_row[i] = c;                             // ctrl[i] = row c now = {c} XOR extra[c]
        read[(size_t)c] = 1;
        for (int w = 0; w < MW && w < (int)op.mflips.size(); ++w)
            for (uint64_t b = op.mflips[(size_t)w]; b; b &= b - 1) {
                const int j = w * 64 + __builtin_ctzll(b);
                if (j >= M) continue;
                if (read[(size_t)j]) {               // a row some op already read changes (not in a causal plan, whose
                    for (size_t k = 0; k <= i; ++k)  // flips all follow its controls): keep those readers' value
                        if (ctrl_row[k] == j && ctrl_snap[k] < 0) {
                            snaps.push_back(extra[(size_t)j]);
                            ctrl_snap[k] = (int)snaps.size() - 1;
                        }
                    read[(size_t)j] = 0;
                }
                // row j ^= row c  <=>  extra[j] ^= {c} XOR extra[c]
                Row& e = extra[(size_t)j];
                if (j == c) {                        // row c ^= row c = 0  <=>  extra[c] = {c}
                    e = Row{};
                    e.sp.push_back(c);
                    if (dense_after < 1) to_dense(e);
                    continue;
                }
                const Row& s = extra[(size_t)c];
                if (e.bits.empty() && !s.bits.empty()) to_dense(e);   // a dense source makes the result dense
                if (!e.bits.empty()) {
                    e.bits[(size_t)(c >> 6)] ^= 1ull << (c & 63);
                    if (!s.bits.empty()) {
                        for (int u = 0; u < MW; ++u) e.bits[(size_t)u] ^= s.bits[(size_t)u];
                    } else {
                        for (int x : s.sp) e.bits[(size_t)(x >> 6)] ^= 1ull << (x & 63);
                    }
                    continue;
                }
                tmp.clear();
                std::set_symmetric_difference(e.sp.begin(), e.sp.end(), s.sp.begin(), s.sp.end(), std::back_inserter(tmp));
                {
                    auto it = std::lower_bound(tmp.begin(), tmp.end(), c);
                    if (it != tmp.end() && *it == c) tmp.erase(it); else tmp.insert(it, c);
                }
                if ((int)tmp.size() > dense_after) {
                    e.sp.swap(tmp);
                    to_dense(e);                     // frees the list
                } else {
                    e.sp.assign(tmp.begin(), tmp.end());   // exact-size growth: capacity <= the largest size held
                }
            }
    }
}

int FeedbackFold::dense_rows() const {
    int n = 0;
    for (const Row& r : extra) n += !r.bits.empty();
    return n;
}

size_t FeedbackFold::row_bytes() const {
    size_t b = 0;
    for (const Row& r : extra) b += r.sp.capacity() * sizeof(int) + r.bits.capacity() * sizeof(uint64_t);
    for (const Row& r : snaps) b += r.sp.capacity() * sizeof(int) + r.bits.capacity() * sizeof(uint64_t);
    return b;
}

void FeedbackFold::acc_begin() const {
    if ((int)acc.size() != MW) { acc.assign((size_t)MW, 0); mark.assign((size_t)MW, 0); }
    dirty.clear();
    all_dirty = false;
}

void FeedbackFold::acc_flip(int x) const {
    const size_t w = (size_t)(x >> 6);
    acc[w] ^= 1ull << (x & 63);
    if (!mark[w]) { mark[w] = 1; dirty.push_back((int)w); }
}

void FeedbackFold::acc_xor(const Row& r) const {
    if (!r.bits.empty()) {
        for (int u = 0; u < MW; ++u) acc[(size_t)u] ^= r.bits[(size_t)u];
        all_dirty = true;
    } else {
        for (int x : r.sp) acc_flip(x);
    }
}

void FeedbackFold::acc_ctrl(size_t i) const {
    const int c = ctrl_row[i];
    acc_flip(c);
    acc_xor(ctrl_snap[i] >= 0 ? snaps[(size_t)ctrl_snap[i]] : extra[(size_t)c]);
}

std::vector<int> FeedbackFold::acc_end() const {
    std::vector<int> out;
    auto take = [&](size_t w) {
        for (uint64_t b = acc[w]; b; b &= b - 1) out.push_back((int)(w * 64) + __builtin_ctzll(b));
        acc[w] = 0;
        mark[w] = 0;
    };
    if (all_dirty) {
        for (size_t w = 0; w < (size_t)MW; ++w) take(w);
    } else {
        std::sort(dirty.begin(), dirty.end());
        for (int w : dirty) take((size_t)w);
    }
    dirty.clear();
    all_dirty = false;
    return out;
}

std::vector<int> FeedbackFold::fold(const std::vector<int>& recs) const {
    for (int idx : recs)
        if (idx < 0 || idx >= M) return recs;
    acc_begin();
    for (int idx : recs) {
        acc_flip(idx);
        acc_xor(extra[(size_t)idx]);
    }
    return acc_end();
}

}  // namespace qeccore
