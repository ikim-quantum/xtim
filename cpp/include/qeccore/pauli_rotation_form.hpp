#pragma once
// =============================================================================
// Pauli-rotation normal form  U = C · T   (T applied FIRST / input, C SECOND /
// output).  Part of the parity-native bare-state pipeline driven by `build_bare_state_parity` (normal_form.cpp).
//
//        U = global_phase · C · ( Π_{i=0..|T|-1} rot(coeff_i, P_i) )
//
//   where  rot(c, P) = cos(πc/8) I + i sin(πc/8) P = exp(i (π/8) c P),
//   T[0] is applied FIRST (acts on |0>) and T.back() LAST (just before C).
//
//   * T : an ORDERED list of (signed Hermitian Pauli P, int coeff) entries in
//         the |0> frame.  Each entry denotes exp(i (π/8) coeff · P).  A `Y` site
//         carries the i of the Hermitian representative (phase ∈ {0,1}); the sign
//         of a conjugated generator is folded into `coeff` (mod 16).  Entries
//         with ODD coeff are genuine magic; EVEN-coeff entries are Clifford and
//         are kept in T purely for materialization (they do NOT participate in
//         the accept/reject decision).
//   * C : an ordered list of Clifford gates (X,Y,Z,S,SDG,H,CX,CZ).  cliffords[0]
//         is applied FIRST among the Cliffords, cliffords.back() LAST.  C as a
//         whole is applied AFTER all of T.
//   * global_phase : a tracked std::complex<double> for exactness.
//
// Build algorithm (CANONICAL "fold-to-completion, then test"): process gates in
// FORWARD order.  A Clifford g is appended to C (g·(C·T) = (g... no: it acts
// last, so C := C·g).  A non-Clifford diagonal gate is expanded to π/8 Z-string
// generators; each is conjugated into the |0> frame (P = C⁻¹ · Zstring · C) and
// FOLDED into the ORDERED T-list from the output (back) end toward the input
// (front) end — combining coeffs on an equal Pauli, sliding past commuting
// entries, and STOPPING (inserting) at the first anticommuting entry.  No
// rejection happens during folding.
//
// The SINGLE accept/reject decision is made at the END: collect the surviving
// ODD-coeff entries; if they mutually commute -> ACCEPT, else -> reject.
// =============================================================================
#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "qeccore/circuit_ir.hpp"
#include "qeccore/pauli.hpp"

namespace qeccore {

// CliffGate (the single canonical definition: {kind; targets}) lives in circuit_ir.hpp,
// included above. In the C-layer it is applied-after-T; targets sized to arity.

// The U = C·T normal form of a circuit's unitary.
struct PauliRotationForm {
    int n = 0;

    // T-layer: ORDERED list. T[0] applied FIRST (on |0>), T.back() LAST.
    // The Pauli stored is the signed Hermitian representative (phase ∈ {0,1}
    // for the Hermitian i^{#Y}; the +/- sign of the rotation is folded into
    // `coeff`).  coeff is reduced mod 16 and never 0 (zero entries are erased).
    struct Entry {
        Pauli pauli;  // Hermitian representative (phase ∈ {0,1})
        int coeff;    // in (0,16)
    };
    std::vector<Entry> terms;

    // C-layer: ordered Clifford gates. cliffords[0] applied FIRST, back() LAST.
    std::vector<CliffGate> cliffords;

    std::complex<double> global_phase{1.0, 0.0};

    // rejection bookkeeping. Set only by the END-of-circuit commute test.
    bool rejected = false;
    int reject_gate_index = -1;     // >=0: out-of-class gate at this deferred index on rejection; -1 otherwise
    std::string reject_reason;
    // Non-commuting-magic rejection only: the two anticommuting magic terms (deferred-space
    // Paulis, the ones `reject_reason` prints) so a consumer can render them in user terms.
    std::vector<Pauli> reject_terms;
};

// Canonical key for a Pauli IGNORING phase: x words || z words, serialized.
std::string pauli_key(const Pauli& p);

// How a magic generator is conjugated into the |0> frame, P = C⁻¹ Q C (build_pauli_rotation_form):
//   Sparse — PRODUCTION (F3): the incrementally synced frame of the 2n images C⁻¹X_qC / C⁻¹Z_qC held as sparse
//            rows (dense per row only where the row's sparse bytes exceed the dense row's; the exact size
//            comparison), O(Σ image weights) memory;
//   Dense  — the pre-F3 frame, the same images as 2n dense n-bit Paulis (N²/2 bytes), kept verbatim as an ORACLE
//            (test seam);
//   Walk   — the 3.1.8 per-gate backward walk over the whole Clifford list per generator, the ORACLE of both.
// The images are unique operators (i^phase X^x Z^z), so the three routes produce the same bytes.
enum class RotationFrameRoute { Sparse, Dense, Walk };

// TEST-ONLY: the sparse frame's rows at the end of a build (every row is held one way or the other).
struct RotationFrameRows {
    int n = 0;
    bool synced = false;          // false: no magic generator needed the frame (nothing was built)
    size_t rows_dense = 0;        // rows held as dense Paulis (the rule: 4·weight > 16·ceil(n/64))
    size_t rows_sparse = 0;
    size_t row_bytes = 0;         // Σ per row of the payload held: 4·weight (sparse) or 16·ceil(n/64) (dense)
    size_t capacity_bytes = 0;    // what the rows' vectors allocate (== row_bytes: the rows are right-sized)
    size_t header_bytes = 0;      // the Row array (64 B per row) + the out-of-line Pauli of every dense row
    size_t dense_bytes = 0;       // what the dense frame holds for the same n: 2n · 16·ceil(n/64)
    size_t rule_violations = 0;   // rows whose representation disagrees with the rule (always 0)
    size_t weight_sum = 0;
    size_t weight_max = 0;
};

// TEST-ONLY cross-check record (see build_pauli_rotation_form's `check`).
struct RotationFormCheck {
    long terms_checked = 0;   // generators conjugated into the |0> frame
    long frame_terms = 0;     // ... of which resolved by the route's frame (not the walk fallback)
    std::string first_diff;   // "" iff every image of the route == the other frame's (and, with_walk, the walk's)
    bool with_walk = true;    // also compare every image with the per-gate walk (O(terms · |C| · n): small circuits)
    bool rows_only = false;   // only count terms and report the rows: no other frame is synced (the production footprint)
    RotationFrameRows rows;   // the sparse frame's rows at the end of the build
};

// Build the U = C·T form from a circuit. Processes Gate instructions in order;
// non-Gate instructions are ignored (unitary-only form). Folds magic generators
// without rejecting; the single accept/reject test runs at the end.
//
// `route` (TEST ONLY unless Sparse): which conjugation serves the build (above). `check` (TEST ONLY): when non-null,
// every generator is conjugated by the route AND the other frame (and the walk, `with_walk`) and compared term by
// term, bits AND phase (the route's image is the one folded); the first mismatch is recorded, and the sparse frame's
// rows are reported. Production callers pass neither.
PauliRotationForm build_pauli_rotation_form(const Circuit& circuit,
                                            RotationFrameRoute route = RotationFrameRoute::Sparse,
                                            RotationFormCheck* check = nullptr);

// J-b1 P5 (plan r3.1 item 5 / ruling on the P0-P1 report, "even-Clifford ladder gap"): settle EVERY even (Clifford)
// entry of an ACCEPTED form into the front of C, sign-exact, so that `terms` keeps only the odd (magic) entries.
// Rightmost even first: E = exp(i t π/4 E) moves to the output end of T, conjugating each later entry P to
// G† P G (anticommuting P: t ≡ 1 → -i·E·P, t ≡ 3 → +i·E·P, t ≡ 2 → -P, t ≡ 0 → P; the sign folds into coeff);
// G itself is synthesized (C'† · CX ladder · S-power · CX ladder · C', via diagonalize_commuting_layer) and
// PREPENDED to `cliffords`, its e^{i t π/4} into global_phase. The unitary is unchanged exactly. Used only by the
// bare build (build_parity_form, every caller) when the ladder-gap guard fires.
void settle_even_entries(PauliRotationForm& f);

}  // namespace qeccore
