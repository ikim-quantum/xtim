#pragma once
// =============================================================================
// Simultaneous Clifford diagonalization of the commuting magic layer.
//
// Given the (mutually commuting) magic terms of a PauliRotationForm —
//     T = Π_k exp(i (π/8) c_k P_k)        (the P_k pairwise commute)
// produce a Clifford C' and a set of pure-Z Paulis D_k such that
//     C'† P_k C' = D_k           for every k,
// hence
//     C' · ( Π_k exp(i (π/8) c_k D_k) ) · C'†  ==  T.
//
// This is "option (a)": ANY valid symplectic diagonalization is returned. The
// sign that Clifford conjugation may attach to a Pauli (C'† P_k C' = ± Z-string)
// is folded into the term's coeff (mod 16), so every emitted ZTerm.zstring is a
// SIGNLESS (phase ∈ {0,2}) pure-Z Pauli and the rotation angle carries the sign.
//
// Part of the parity-native bare-state pipeline driven by `build_bare_state_parity` (normal_form.cpp). Reuses qeccore::Pauli,
// CliffordTableau, and the pauli_rotation_form CliffGate type.
//
// Materialization contract (the cprime gate list):
//   cprime[0] is applied FIRST, cprime.back() LAST, so as a unitary
//       C' = cprime.back() · … · cprime[1] · cprime[0].
//   Materialize  C' · (Π_k rot(coeff_k, D_k)) · C'†  to reproduce T.
// =============================================================================
#include <vector>

#include "qeccore/pauli.hpp"
#include "qeccore/pauli_rotation_form.hpp"  // CliffGate, PauliRotationForm::Entry

namespace qeccore {

struct DiagResult {
    // C' as an ordered Clifford gate list (same CliffGate as pauli_rotation_form:
    // {GateKind kind; std::vector<int> targets}). cprime[0] applied FIRST.
    std::vector<CliffGate> cprime;

    struct ZTerm {
        Pauli zstring;  // pure Z: NO x-bits; phase ∈ {0,2} (signless), sign folded into coeff
        int coeff;      // rotation coeff (mod 16); carries the conjugation sign
    };
    std::vector<ZTerm> tz;
};

// Diagonalize a mutually-commuting magic layer (the PauliRotationForm terms) into
// pure-Z rotations. Asserts the input Paulis pairwise commute. n = qubit count.
//
// prefer_z (F2): complete the Lagrangian by the Z-strings that commute with the terms (complete_lagrangian_z below),
// so the support |ψ⟩ = C'†|0⟩ carries a free variable only where the magic layer forces one — k = ρ, the rank of the
// terms' X-parts — instead of H on every wire (k = n). build_parity_form passes true; the default (false) is the
// general completion the carried-compose route's frame layout is pinned to.
DiagResult diagonalize_commuting_layer(
    const std::vector<PauliRotationForm::Entry>& terms, int n, bool prefer_z = false);

// The Lagrangian completions of Step 1b, exposed for the tests (cpp/tests/test_lagrangian_completion.cpp,
// test_disentangle_sparse.cpp). gens: a GF(2)-independent, mutually commuting set (Step 1a's output).
//   complete_lagrangian_z: L = V + (Z ∩ V^⊥) — the gens as given, then the ker(X) Z-strings z_f, ascending in the
//     free column f (sparse rows). Isotropic and of dimension n by construction (the comment in the source has the
//     count); the stabilizer state of L has exactly ρ = rank of the gens' X-parts free variables, the minimum over all
//     completions. O(n·r + r²·n/64) in total (the per-column scans of the r RREF rows, at most r pivot
//     eliminations over r rows of n/64 words), nothing of size n².
//   complete_lagrangian_general: the pre-F2 greedy walk over the null space of the symplectic duals, x-columns first
//     (k = n on single-qubit X terms). Kept for compose_carried_bare (tests/test_carried_compose_frame_pin.py pins its
//     layout) and as the oracle route of the sampled bytes under the Z completion.
std::vector<SparsePauli> complete_lagrangian_z(const std::vector<Pauli>& gens, int n);
std::vector<Pauli> complete_lagrangian_general(const std::vector<Pauli>& gens, int n);

}  // namespace qeccore
