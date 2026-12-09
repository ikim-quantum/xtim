#pragma once
#include <complex>
#include <optional>
#include <string>
#include <vector>
#include "qeccore/circuit_ir.hpp"
#include "qeccore/canonical_stab_sum.hpp"
#include "qeccore/framed_superposition.hpp"
#include "qeccore/parity_assemble.hpp"
#include "qeccore/parity_support.hpp"
#include "qeccore/pauli_rotation_form.hpp"

namespace qeccore {

// The parity-native (C-4) bare-state build result.
struct BareState {
    CanonicalStabSum state;         // valid iff !rejected
    bool rejected = true;           // default-constructed = invalid; build_bare_state clears it
    int  reject_gate_index = -1;    // >=0: out-of-class gate at this deferred index; -1: non-gate
                                    //      reject (non-commuting magic) — see reject_reason
    std::string reject_reason;      // human-readable cause (empty when !rejected)
    std::vector<Pauli> reject_terms;   // non-commuting magic: the two anticommuting terms (deferred space)
    int  chi = 0;
    BareState() : state(0) {}
};

// The bare build's exact intermediate (Steps 1-4 of build_bare_state_parity):
//   U|0> = global_phase · (output_clifford) · diag(ps->columns) · |ps->support>,   |ps->support> = (cprime_dagger)|0>,
// magic columns FastTODD-reduced and phase-faithful. Rejected exactly when build_bare_state_parity(deferred, ...) is,
// with the same reject fields. Not memoised. Read by analyze_output (output_state.hpp).
struct ParityForm {
    bool rejected = true;
    int reject_gate_index = -1;
    std::string reject_reason;
    std::vector<Pauli> reject_terms;
    std::optional<ParitySupport> ps;
    std::vector<CliffGate> cprime_dagger;
    std::vector<CliffGate> output_clifford;
    std::complex<double> global_phase{1.0, 0.0};
};
ParityForm build_parity_form(const Circuit& deferred);

// FastTODD + symbolic mod-8 even-residue reduction directly on parity column lists (d free vars).
void fast_todd_reduce_column_lists(std::vector<std::vector<uint64_t>>& columns,
                                   std::vector<int>& coeffs, int d);

// PARITY-NATIVE (C-4) bare-state build — the GradedPoly-free pipeline (and the SOLE build path):
//   build_pauli_rotation_form (U = C·T, single commuting magic layer; rejects non-commuting magic)
//   -> diagonalize_commuting_layer (C', Z-strings)
//   -> restrict_to_support (GF(2) parity columns over d free vars + constant phase)
//   -> FastTODD residue-project / reduce / map-back on the magic columns (T-count minimization)
//   -> assemble_from_parities (CanonicalStabSum at χ = 2^rank, output Clifford C·C').
// Accepts the H-on-magic class (a body-Hadamard on a magic wire).  Returns a rejected BareState
// (reject_gate_index = the rotation-form reject index) on non-commuting magic.
// path != coset_family builds with a TEST ORACLE construction (AssemblePath::coset_rays = 3.1.8,
// ray_oracle = 3.1.7); the result is byte-identical to the default path.  `trace`: tests only.
// The ladder settle (J-b1 P5; fix/ladder-settle: EVERY caller): when the ladder-gap guard fires (an accepted form
// whose EVEN (Clifford) entries still anticommute with other entries), the even entries are settled into C
// sign-exactly (settle_even_entries; the unitary is unchanged) and the check re-runs once; only a pair still
// anticommuting after that refuses, "rotation-form terms anticommute (even-Clifford ladder gap)". The settle runs
// ONLY where the guard would have refused, so every circuit accepted without it builds byte for byte as before.
// It acts on the noiseless unitary form only: the noisy-circuit rules (TermResidual's fault-aware merge, the
// propagation class, the non-commuting-magic check) are separate and unchanged.
BareState build_bare_state_parity(const Circuit& deferred,
                                  AssemblePath path = AssemblePath::coset_family,
                                  CanonicalStabSum::CosetTrace* trace = nullptr);

// Norm guard run on every parity-native build (throws BareStateInvariantError unless Σ|c|² = 1 to
// 1e-6).  Exposed for tests; build_bare_state_parity calls it unconditionally.
void verify_bare_state_norm(const CanonicalStabSum& s, int chi);

// TEST-ONLY seam: when non-null, build_bare_state_parity calls it on the assembled state right
// before verify_bare_state_norm (lets a C++ test corrupt the state and prove the guard fires).
extern void (*g_bare_state_test_hook)(CanonicalStabSum&);

// TEST-ONLY seam (F2): when true, build_parity_form completes the magic layer's Lagrangian by the pre-F2 general
// walk (diagonalize_commuting_layer with prefer_z = false: H on every wire, k = n) instead of the ker(X) completion
// (k = ρ) — the oracle route of tests/test_f2_completion.py (sampled bytes of random Clifford+T circuits, both
// routes). The bare-state memo is bypassed while it is on (a memoised state of the other route would hide a
// difference). Production never sets it.
extern bool g_parity_form_general_completion;

// Public bare-state entry point.  A thin wrapper over build_bare_state_parity (the legacy GradedPoly
// path + its QEC_LEGACY_BARE_STATE opt-out were deleted in C4-Int 6).
BareState build_bare_state(const Circuit& circ);

// Lean bare-state result: mirrors BareState but holds a FramedSuperposition (the affine anchor dropped).
struct FramedBareState {
    FramedSuperposition state{0};             // valid iff !rejected
    bool rejected = true;
    int  reject_gate_index = -1;
    std::string reject_reason;
    std::vector<Pauli> reject_terms;
    int  chi = 0;
};

// Lean bare-state sourcing: call build_bare_state, and on success project the CanonicalStabSum to a
// FramedSuperposition via FramedSuperposition::from_css (the conversion point). BYTE-IDENTICAL to
// FramedSuperposition::from_css(build_bare_state(circ).state), with rejected/reject_*/chi propagated. Does
// NOT modify build_bare_state itself. MEMOISED process-wide on the build's exact read set (n + the
// Gate instructions in stream order) — bare_state_memo.hpp: a compile, a DEM export, a second DEM,
// a determinism / frame check on the same deferred gate stream reuse one build; the fresh builder
// is build_bare_state_framed_uncached there. Every consumer (sampler compile, twirl compile, DEM
// export, detector_determinism, expectation_frame_check, reference reconstruction) calls THIS.
FramedBareState build_bare_state_framed(const Circuit& circ);


// TEST-ONLY instrumentation: incremented by fast_todd_reduce_columns each time the recovered
// even (Clifford) FastTODD residue g is NON-TRIVIAL (i.e. at least one even parity column was
// emitted).  Lets the parity-build tests assert that the cubic-magic stress cases actually
// exercised the phase-faithful recovery path.  Not load-bearing for any production behaviour.
extern long g_even_residue_recovered_count;

// TEST-ONLY instrumentation: incremented by fast_todd_reduce_columns each time the recovered
// even residue g carries a DEG-2 (CZ) monomial — i.e. the deg-2 even-residue reconstruction
// branch (4·t_j·t_k split into three even parity columns) fired.  Lets the parity-build tests
// assert that the deg-2 CZ-residue reconstruction is actually exercised at χ≥2.
extern long g_even_residue_deg2_count;

}  // namespace qeccore
