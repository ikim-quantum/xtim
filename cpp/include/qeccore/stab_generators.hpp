#pragma once
#include <vector>
#include "qeccore/pauli.hpp"
#include "qeccore/stab_state.hpp"
namespace qeccore {
struct PreparedAffine;   // stab_overlap.hpp
std::vector<Pauli> stabilizer_generators(const StabState& s);
// S2-T3: the same generators (bits, phases, order) stored by support — the compact bare-state build reads the
// isolated Z_q rows and the support split off them without an n-word row per generator.
// F1: `keep`, when given, receives the PreparedAffine of the state's R (G_θ R = I_k, im R = ker H_θ) that the pinning
// built and would otherwise drop — the coset-family spot check solves against it (one RREF of R, paid once).
std::vector<SparsePauli> stabilizer_generators_sparse(const StabState& s, PreparedAffine* keep = nullptr);
}
