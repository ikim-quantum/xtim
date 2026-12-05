#pragma once
#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "qeccore/circuit_ir.hpp"

namespace qeccore {

// ---------------------------------------------------------------------------------------------
// Classically-controlled Pauli feedback (Stim's `CX/CY/CZ rec[-k] q`), handled EXACTLY as a
// post-sampling triangular record/expectation relabel — never on the state-evolution hot loop.
//
// Why exact: a Pauli applied before a measurement only flips that measurement's outcome (iff it
// anticommutes) / an expectation's sign — never a Born probability. So we sample the records
// feedback-FREE (the existing pipeline, full speed) and XOR in the implied flips. Pure Pauli
// algebra, state-independent: exact even with magic in the circuit. This is the standard frame
// argument and exactly what Stim does for `CZ rec[-1] 0`.
//
// VALIDITY LIMIT: the frame argument holds only while the byproduct stays a PAULI. A controlled-Pauli
// that crosses a NON-Clifford gate (e.g. a transversal T between the control and the end) propagates
// to a non-Pauli Clifford — an odd S-power / CZ arm — which ROTATES an expectation (<X̄>↔<Ȳ>) rather
// than flipping its sign. The sign-flip model is then invalid, so build_feedback_plan REFUSES loudly
// (ok=false) rather than silently approximate. (Same honest-gate stance as the DEM exporter's
// ±1-expressibility gate.)
//
// Each controlled-Pauli is propagated (as if an error atom seeded at its position) through the
// SUBSEQUENT circuit to the end, giving its end-of-circuit terminal-record-flip mask `mflips`
// and per-expectation anticommute mask `esign`. Its `rec[-k]` control resolves to an ABSOLUTE
// measurement-record index. Causality ⇒ the control record precedes every flipped record ⇒ the
// relabel is TRIANGULAR (one forward pass, controlled-Paulis in record/stream order).
// ---------------------------------------------------------------------------------------------

// One resolved controlled-Pauli, ready for the per-shot relabel.
struct FeedbackOp {
    int control_record = -1;             // absolute packed-record index of the rec[-k] control
    std::vector<uint64_t> mflips;        // MW words: terminal records this op flips when fired
    std::vector<uint64_t> esign;         // EW words (EW = ceil(#PAULI_EXPECTATION / 64)): bit r = this op
                                         // anticommutes with observable r's Pauli
    // The op's end-of-circuit Pauli P_j on the deferred wires (the probe deferral's layout, which is the
    // stripped consumer's): its X-support (sorted). DEM export (option OC) reads it: the X-support decides the
    // per-fault correction Q_j.
    std::vector<int> xwires;
    std::vector<int> zwires;             // its Z-support (sorted), same frame
};

// The precomputed feedback relabel plan. `ops` is in circuit (== record) order — the order the
// triangular forward pass consumes them. `has_feedback` is false for every feedback-free
// circuit (the relabel pass is then dead code: byte-identical streams, same speed).
struct FeedbackPlan {
    bool has_feedback = false;
    bool ok = true;                      // false iff the feedback could not be resolved
    int  reject_gate_index = -1;         // set when !ok (a controlled-Pauli left the prop class)
    int  reject_op = -1;                 // when !ok: the refused controlled-Pauli's ordinal (stream order)
    char reject_kind = 0;                // when !ok: 'C' its byproduct left the Pauli class, 'A' acausal
    std::string error;                   // human-readable reason when !ok
    std::vector<FeedbackOp> ops;
    int MW = 0;                          // flip-mask words (= ceil(num_records / 64))
    int EW = 0;                          // expectation-sign words (= ceil(#PAULI_EXPECTATION / 64))
    // The probe deferral's terminal reads, record order: (basis 0 X / 1 Y / 2 Z, wire). A consumer whose
    // eliminate_hadamards folded a read wire's last single-qubit Clifford into the read basis sees that wire's
    // end-of-circuit frame rotated by it (xwires / zwires are in the probe's frame).
    std::vector<std::pair<int, int>> reads;
};

// Options of build_feedback_plan (the defaults: the sampler preset, cpp/src/sampler.cpp, and detector_determinism).
struct FeedbackPlanOptions {
    // Defer the probe with the diagonal copy (DEM export's class fallback deferred the consumer that way:
    // the probe must share its wire layout).
    bool diagonal_copy = false;
};

// The bare circuit = the user circuit with every ControlledPauli REMOVED. Fed to the existing
// pipeline unchanged (deferral / propagation / bare state / cascade — all feedback-free).
Circuit strip_feedback(const Circuit& user);

// Build the feedback relabel plan for `user`. Internally: a PROBE circuit (each controlled-Pauli
// replaced by a deterministic single-qubit Pauli noise location) is deferred + propagated with
// the existing machinery; each probe location's end-of-circuit atom yields `mflips`/`esign`. The
// probe and bare deferrals share an identical wire layout + terminal-read order (a ControlledPauli
// is a "use"-free instruction in both), so the resolved absolute record indices line up 1:1 with
// the bare pipeline's packed records. Returns has_feedback=false (and ok=true) when `user` has no
// feedback. Rejects (ok=false) if a controlled-Pauli's byproduct leaves the Pauli class (crosses a
// non-Clifford gate: odd S-power or CZ arm) or if the feedback is acausal.
FeedbackPlan build_feedback_plan(const Circuit& user, int num_records, int num_observables,
                                 const FeedbackPlanOptions& opt = FeedbackPlanOptions{});

// F4 (b) TEST SEAM: true = build_feedback_plan takes the pre-F4 route (the probe table's atoms dense, each probe's
// operator composed as a dense DiagPauliClifford and every per-probe mask built by a scan of all wires / reads)
// instead of reading the sparse atoms over their support. The same plan field for field; the oracle route of
// tests/test_f4_determinism_routes.py. Process-global, not thread-safe: tests only.
extern bool g_feedback_plan_dense_route;

// TEST ORACLE: the same plan with the probe circuit's propagation table built over EVERY Noise instruction (the
// user's noise atoms too, as before M1) instead of the probes alone. Must equal build_feedback_plan on every input.
FeedbackPlan build_feedback_plan_full_table(const Circuit& user, int num_records, int num_observables,
                                            const FeedbackPlanOptions& opt = FeedbackPlanOptions{});

// The feedback relabel as GF(2) record functionals (demfb T1). The reported records y' are a unitriangular
// image of the raw (feedback-stripped) records y: ops in record order apply y'[mflips_j] ^= y'[c_j]. Row j is
// reported record j as a parity of raw records; ctrl[i] is op i's control value at its own time (later ops
// never flip an earlier control: causality). A reported record set S reads the raw set XOR_{j in S} row j
// (the transpose of the sampler's forward pass); expectation r's feedback sign is the raw functional
// XOR_{i: esign_i bit r} ctrl[i].
// X7 (hybrid rows). Row j is held as e_j XOR extra[j]. extra[j] is SPARSE (a sorted, duplicate-free index list;
// empty, i.e. no heap, for a record no op flips) while it has at most `dense_after` entries, and DENSE (MW words)
// beyond. The switch is at |extra| > MW (= ceil(M/64)) entries: a list is stored at exact capacity, so it holds at
// most 4·MW bytes, half the 8·MW-byte bitset (and the dd8cb2f row), and its merge (<= 2·MW + 1 ints) costs about what
// the dense row's MW-word XOR costs; a row therefore never costs more bytes than the dense dd8cb2f row plus its fixed
// 48-byte header (a bitset switch at 2·MW would tie the bytes but make each merge ~2x the word XOR). ctrl[i] is NOT copied: it is row c_i read at op i's time, and no later op changes that row in a
// causal plan (a feedback flips only records measured after it); if one does, the row is snapshotted for the ops
// that read it before it changes. fold / ctrl_sum XOR rows into one reusable M-bit accumulator (dirty-word list),
// no sort. The same GF(2) sets as the dense form, so every output is unchanged. fold / ctrl_sum use the mutable
// accumulator: one FeedbackFold is not to be read from two threads at once (every caller builds its own).
// TEST SEAM: g_feedback_fold_dense_after >= 0 overrides the switch point (0 = every touched row dense, a huge value =
// every row sparse); -1 = the default (MW). Read at build time.
extern int g_feedback_fold_dense_after;

struct FeedbackFold {
    int M = 0, MW = 0;
    // Build from `plan` (ops in record order).
    void build(const FeedbackPlan& plan, int num_records);
    // Reported record set -> raw record set (sorted, duplicates cancel). Out-of-range indices: `recs` is
    // returned unchanged (the caller's own range check then refuses on the original set).
    std::vector<int> fold(const std::vector<int>& recs) const;
    // XOR of ctrl[i] over the ops selected by `sel(i)` -> sorted raw record set.
    template <class Sel> std::vector<int> ctrl_sum(size_t n_ops, Sel sel) const {
        acc_begin();
        for (size_t i = 0; i < n_ops; ++i)
            if (sel(i)) acc_ctrl(i);
        return acc_end();
    }
    // Test API: rows held dense / sparse, snapshots taken, heap bytes of the rows (not the accumulator).
    int dense_rows() const;
    int snapshots() const { return (int)snaps.size(); }
    size_t row_bytes() const;

  private:
    struct Row {
        std::vector<int> sp;            // sparse form (sorted), used while bits is empty
        std::vector<uint64_t> bits;     // dense form (MW words) once switched
    };
    int dense_after = 0;
    std::vector<Row> extra;             // per record
    std::vector<int> ctrl_row;          // per op: the row it reads (its control record)
    std::vector<int> ctrl_snap;         // per op: index into snaps when that row changed after the op read it, else -1
    std::vector<Row> snaps;
    mutable std::vector<uint64_t> acc;  // the accumulator (MW words), all zero between calls
    mutable std::vector<uint8_t> mark;  // per word: listed in `dirty`
    mutable std::vector<int> dirty;
    mutable bool all_dirty = false;
    void acc_begin() const;
    void acc_flip(int x) const;
    void acc_xor(const Row& r) const;
    void acc_ctrl(size_t i) const;
    std::vector<int> acc_end() const;
};

}  // namespace qeccore
