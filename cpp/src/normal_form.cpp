#include "qeccore/normal_form.hpp"
#include "qeccore/bare_state_memo.hpp"      // build_bare_state_framed_uncached (the memo wraps it)
#include <cstddef>
#include "qeccore/pauli_rotation_form.hpp"   // build_pauli_rotation_form (U = C·T)
#include "qeccore/pauli_diagonalize.hpp"     // diagonalize_commuting_layer
#include "qeccore/parity_support.hpp"        // restrict_to_support
#include "qeccore/parity_assemble.hpp"       // assemble_from_parities
#include "qeccore/fast_todd.hpp"             // fast_todd_reduce
#include "qeccore/residue_projection.hpp"    // Projector / moebius
#include "qeccore/bare_state_errors.hpp"     // BareStateInvariantError
#include <cmath>
#include <string>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <cstdlib>

namespace qeccore {

// TEST-ONLY: count of phase-faithful recoveries that emitted a non-trivial even (Clifford) residue.
long g_even_residue_recovered_count = 0;
// TEST-ONLY: count of recoveries whose even residue carried a DEG-2 (CZ) monomial (the deg-2
// even-residue reconstruction branch — 4·t_j·t_k split into three even parity columns — fired).
long g_even_residue_deg2_count = 0;

// Dagger a cprime gate list: reverse order, invert each gate (S<->SDG; H,X,Y,Z,CX,CZ self-inverse).
static std::vector<CliffGate> dagger_cliff_list(const std::vector<CliffGate>& gs) {
    std::vector<CliffGate> out;
    out.reserve(gs.size());
    for (auto it = gs.rbegin(); it != gs.rend(); ++it) {
        CliffGate g = *it;
        if (g.kind == GateKind::S) g.kind = GateKind::SDG;
        else if (g.kind == GateKind::SDG) g.kind = GateKind::S;
        out.push_back(g);
    }
    return out;
}

// FastTODD residue-project -> reduce -> map-back on the genuine-magic (odd-coeff) parity columns.
// Operates over the ParitySupport columns (the GradedPoly todd_condition_block path it once mirrored
// was deleted in C4-Int 6):
//   (1) combine equal columns (coeffs mod 16), keep the genuine magic (odd, non-constant, c≠8) — the
//       assembler's notion of magic — and build a Projector over those distinct directions, so the
//       residue rank r is the TRUE magic rank (not the raw column count that would blow up FastTODD);
//   (2) project the magic directions to r-bit residue masks (uint32 for r <= 30, word vectors
//       above — 3.1.8; before it r > 30 skipped the reduction and χ stayed at the raw rank) and
//       FastTODD-reduce them, then reconstruct each reduced mask to a d-wide Row;
//   (3) REPLACE the magic columns with the reduced set — this brings χ down from the raw column rank
//       to 2^rank(reduced) and makes χ FEASIBLE (e.g. bgk_1513_x4 20-dim raw → rank 4; cube_ccz 4 → 3).
// Phase: a reduced direction that MATCHES an input direction (residue mask among the projections)
// carries that input's exact combined coeff; a FastTODD-INTRODUCED direction is an odd T-parity at
// coeff +1.  FastTODD's mod-8 Clifford bookkeeping is intentionally dropped, so an introduced
// direction whose true sign/grade is set by a CUBIC reduction (deep-triorthogonal cultivation_d5
// family) is NOT recovered from the degree-1 columns — those cases are caught by the differential
// firewall (overlap < 1, χ still correct) and reported as the cutover blocker, never silently wrong.
// Transversal-T, CS, CCZ (incl. cube_ccz) and the H-on-magic class all reduce phase-faithfully here.
void fast_todd_reduce_column_lists(std::vector<std::vector<uint64_t>>& columns,
                                   std::vector<int>& coeffs, int d) {
    const int dwords = (d + 63) / 64;
    if (d == 0 || columns.empty()) return;

    // Combine equal columns (coeffs add mod 16) and keep only the GENUINE-MAGIC residue — the odd
    // survivors after dropping coeff 0/8 (constant on every coset) and even (Clifford) columns. This
    // is exactly the assembler's notion of magic; building the span over these distinct directions
    // keeps the residue rank r == the true magic rank (NOT the raw, possibly larger, column count —
    // which would blow up fast_todd_reduce's O(2^r) residue work).
    std::map<std::vector<uint64_t>, int> comb;
    for (size_t k = 0; k < columns.size(); ++k) {
        std::vector<uint64_t> col = columns[k];
        if ((int)col.size() < dwords) col.resize(dwords, 0);
        comb[col] += coeffs[k];
    }
    Projector P; P.words = dwords;
    std::map<std::vector<uint64_t>, int> magic_coeff;   // distinct magic direction -> its combined coeff
    for (auto& kv : comb) {
        int c = ((kv.second % 16) + 16) % 16;
        if (c == 0 || c == 8 || (c % 2 == 0)) continue;   // identity / global / Clifford
        bool zero = true; for (auto w : kv.first) if (w) { zero = false; break; }
        if (zero) continue;                          // constant column ⇒ global phase, not magic
        Row rr = kv.first;
        P.extend(rr);
        magic_coeff[kv.first] = c;
    }
    const int r = P.r();
    if (r == 0) return;                             // no magic

    // Project the distinct magic directions into the r-bit residue space and run FastTODD.  The
    // reduced set `red` has the MINIMAL T-count; its span can be SMALLER than r (BH: rank(red) = k
    // = r - 3 — the lost directions are carried by the even residue g below), and χ = 2^rank(red).
    // Residue masks are uint32 for r <= 30 (the historical path, unchanged) and word vectors above
    // (3.1.8: the old r > 30 guard skipped the reduction and left χ at the raw rank — bt27: 2^33).
    // Each column is handed on as its residue SUPPORT (sorted set-bit indices).
    std::vector<ResidueColumn> f_cols, fp_cols;        // f = Σ_in (-c_in)·p, f' = Σ_red (+1)·p
    if (r <= 30) {
        std::vector<uint32_t> proj;
        proj.reserve(magic_coeff.size());
        for (auto& kv : magic_coeff) proj.push_back(P.project(kv.first));
        std::vector<uint32_t> red = fast_todd_reduce(proj, r);
        auto on_of = [r](uint32_t m) { std::vector<int> on; for (int i = 0; i < r; ++i) if ((m >> i) & 1u) on.push_back(i); return on; };
        size_t t = 0;
        for (auto& kv : magic_coeff) f_cols.push_back({on_of(proj[t++]), -kv.second});
        for (uint32_t m : red) if (m) fp_cols.push_back({on_of(m), 1});
    } else {
        std::vector<WideCol> proj;
        proj.reserve(magic_coeff.size());
        for (auto& kv : magic_coeff) proj.push_back(P.project_wide(kv.first));
        std::vector<WideCol> red = fast_todd_reduce_wide(proj, r);
        auto on_of = [r](const WideCol& m) { std::vector<int> on; for (int i = 0; i < r; ++i) if ((m[(size_t)(i >> 6)] >> (i & 63)) & 1ull) on.push_back(i); return on; };
        size_t t = 0;
        for (auto& kv : magic_coeff) f_cols.push_back({on_of(proj[t++]), -kv.second});
        for (const WideCol& m : red) { std::vector<int> on = on_of(m); if (!on.empty()) fp_cols.push_back({std::move(on), 1}); }
    }

    // ── PHASE-FAITHFUL rebuild: reduced ODD T-set + recovered EVEN (Clifford) residue ──────────────
    // FastTODD reduces the magic DIRECTIONS only: it sees each input as a coeff-1 T (its proper()/
    // tohpe() work mod-2 on the masks), and DROPS the even-graded (Clifford) remainder of the
    // reduction — including (a) the mod-8 Clifford residue of a genuinely CUBIC reduction
    // (cultivation_d5) and (b) the even part of any input whose coeff ≠ 1 (mod 8).  We RECOVER that
    // remainder over the rank-r residue and fold it back as even (Clifford) parity columns, so the
    // assembled state's total phase is f' + g = f EXACTLY (phase-faithful).
    //
    // Convention (all in the column relphase: a column (mask m, coeff c mod 16) contributes the
    // per-residue-point phase ζ16^{c·(-1)^{m·x}}, whose RELATIVE-phase ζ8 content is (-c)·p_m(x)
    // with p_m(x)=popcount(m&x)&1):
    //   • f(x)  = Σ_input (-c_in)·p_{m_in}(x)            (the TRUE magic phase poly over the residue)
    //   • f'(x) = Σ_{m∈red} (+1)·p_m(x)                  (each reduced direction as a coeff-1 T)
    //   • g(x)  = f(x) − f'(x)  (mod 8)                  (the Clifford remainder — PROVABLY even-graded:
    //        f = Σ_in(+1)p_m + Σ_in(-c_in−1)p_m, the 2nd sum is even-coeff⇒Clifford, and
    //        Σ_in(+1)p_m = Σ_proj(+1)p_m ≡ Σ_red(+1)p_m (mod Clifford) by FastTODD's span theorem).
    // A reduced direction representing a coeff-1 T is the column (m, 7): -7 ≡ 1 (mod 8) ⇒ ζ8 +1·p.
    //
    // g's monomial expansion is computed SYMBOLICALLY (even_residue_symbolic: the exact mod-8
    // identity p_m = Σ_S (−2)^{|S|−1} x^S, |S| <= 3), polynomial in r.  The pre-3.1.8 dense 2^r
    // tables + Möbius transform (exponential in r: 3·2^r bytes) survive as the test ORACLE
    // even_residue_dense; test_fast_todd_wide pins symbolic == dense, monomial for monomial.
    EvenResidue g = even_residue_symbolic(r, f_cols, fp_cols);
    // g MUST be even-graded (its odd/T part is zero) — otherwise the FastTODD reduction or this
    // reconstruction is wrong.  Fail-LOUD (std::logic_error) rather than silently mis-build.
    if (!g.ok) {
        size_t s = 0;
        for (int i : g.bad_on) if (i < 64) s |= (size_t)1 << i;
        char buf[96];
        std::snprintf(buf, sizeof buf, "(monomial 0x%zx deg=%d coeff=%d)", s, g.bad_deg, g.bad_coeff);
        throw std::logic_error(std::string("fast_todd_reduce_columns: recovered residue g is NOT even-graded ") +
                               buf + " — reduction/recovery model is wrong (engine bug)");
    }
    if (!g.mono.empty()) ++g_even_residue_recovered_count;   // TEST-ONLY: non-trivial even residue

    std::vector<std::vector<uint64_t>> new_cols;
    std::vector<int> new_coeffs;
    // (1) reduced ODD columns: each a coeff-1 T ⇒ column coeff 7 (ζ8 +1·p).
    for (const ResidueColumn& m : fp_cols) {
        std::vector<uint64_t> dir = P.reconstruct_bits(m.on);
        bool nz = false; for (auto w : dir) if (w) { nz = true; break; }
        if (!nz) continue;
        new_cols.push_back(std::move(dir));
        new_coeffs.push_back(7);
    }
    // (2) recovered EVEN (Clifford) residue g, emitted as even parity columns the assembler folds.
    //   • deg-1 monomial {j}, coeff a (∈{2,4,6}): one even column (mask e_j, coeff c) with -c ≡ a
    //     (mod 8) ⇒ c = (8−a) mod 8 (even). Its ζ8 relphase a·t_j matches.
    //   • deg-2 monomial {j,k}, coeff 4 (= CZ = ζ8^{4 t_j t_k}): use 4·t_j·t_k = 2 t_j + 2 t_k −
    //     2(t_j⊕t_k) (mod 8) ⇒ THREE even columns on residue masks e_j, e_k, e_j⊕e_k.
    auto emit_even = [&](const std::vector<int>& on, int a8) {   // even ζ8 relphase a8·p_on
        a8 = ((a8 % 8) + 8) % 8;
        if (a8 == 0) return;
        int c16 = ((8 - a8) % 8 + 8) % 8;                  // column coeff: -c16 ≡ a8 (mod 8)
        std::vector<uint64_t> dir = P.reconstruct_bits(on);
        bool nz = false; for (auto w : dir) if (w) { nz = true; break; }
        if (!nz) return;                                   // constant ⇒ pure global phase, drop
        new_cols.push_back(std::move(dir));
        new_coeffs.push_back(c16);
    };
    for (const EvenMonomial& mo : g.mono) {               // ascending residue-mask order
        if (mo.lo < 0) {
            emit_even({mo.hi}, mo.a);                      // a ∈ {2,4,6}
        } else {                                           // deg == 2, a == 4 (CZ); guarded above
            ++g_even_residue_deg2_count;                   // TEST-ONLY: deg-2 (CZ) residue branch fired
            const int j = mo.lo, k = mo.hi;                // j = lower bit, k = higher bit
            emit_even({j}, 2);
            emit_even({k}, 2);
            emit_even({j, k}, 6);                          // −2 ≡ 6 (mod 8)
        }
    }
    // Carry over the EVEN (Clifford) / constant columns of the ORIGINAL support (untouched by the
    // magic reduction): assemble_from_parities folds them exactly.
    for (auto& kv : comb) {
        int c = ((kv.second % 16) + 16) % 16;
        if (c == 0) continue;                          // identity
        bool zero = true; for (auto w : kv.first) if (w) { zero = false; break; }
        if (c % 2 == 1 && !zero && c != 8) continue;   // genuine magic — replaced via the reduced set
        new_cols.push_back(kv.first);
        new_coeffs.push_back(c);
    }
    columns = std::move(new_cols);
    coeffs = std::move(new_coeffs);
}

static void fast_todd_reduce_columns(ParitySupport& ps) {
    fast_todd_reduce_column_lists(ps.columns, ps.coeffs, ps.support.k_);
}

// TEST-ONLY seam (nullptr in production): called on the assembled state just before the norm
// guard, so a C++ test can corrupt it and prove the guard fires on the real build path.
void (*g_bare_state_test_hook)(CanonicalStabSum&) = nullptr;
bool g_parity_form_general_completion = false;

void verify_bare_state_norm(const CanonicalStabSum& s, int chi) {
    // Branches carry pairwise-distinct sign patterns over the free generators, so they are
    // ORTHONORMAL and ‖ψ‖² = Σ_σ |c_σ|² exactly (up to rounding).  Any valid bare state has norm 1;
    // a truncated / mis-assembled one (the 3.1.7 r > 30 wrap: norm² = 2^-32) must never be sampled.
    double nrm2 = 0.0;
    for (const auto& br : s.branches) nrm2 += std::norm(br.c);
    if (!(std::fabs(nrm2 - 1.0) <= 1e-6)) {
        char buf[64];
        std::snprintf(buf, sizeof buf, "%.17g", nrm2);
        throw BareStateInvariantError(
            std::string("bare state is not normalised: sum |c|^2 = ") + buf + " over chi = " +
            std::to_string(chi) + " branches (must be 1) — refusing to sample a wrong state");
    }
}

ParityForm build_parity_form(const Circuit& deferred) {
    // the parity-native assembler builds at the TRUE magic rank chi; the propagation-class
    // check (build_pauli_rotation_form) is the SOLE rejection.
    const int n = deferred.n;
    ParityForm out;   // default-constructed = rejected

    // Step 1: U = C·T (single commuting magic layer). Out-of-class or non-commuting magic ⇒ reject.
    PauliRotationForm f = build_pauli_rotation_form(deferred);
    if (f.rejected) {
        out.reject_gate_index = f.reject_gate_index;   // >=0 out-of-class; -1 non-commuting magic
        out.reject_reason = f.reject_reason;
        out.reject_terms = f.reject_terms;
        return out;
    }

    // Step 2: diagonalize the commuting magic layer (odd AND even commute when the form accepts —
    // verified across the engine fixtures; even-coeff terms carry Clifford content that restrict/
    // assemble fold, so they must NOT be dropped).  C' (cprime), Z-strings tz.
    //
    // Guard: build_pauli_rotation_form's settlement test verifies odd-odd commutation AFTER
    // settling even entries, but even-coeff entries in f.terms may still anticommute with adjacent
    // entries in rare CH+Clifford sequences. Catch this gap here and reject gracefully instead of
    // letting diagonalize_commuting_layer's assert fire.
    // J-b1 P5 / fix/ladder-settle: on the FIRST anticommuting pair (only there: a form whose entries all commute never
    // reaches it, so every circuit accepted without the settle builds byte for byte as before) the even entries are
    // settled into C sign-exactly (settle_even_entries; the unitary is unchanged) and the check re-runs once; a pair
    // still anticommuting after the settle is the refusal. Every caller (plain + family) takes it.
#if !defined(XTIM_MUTATE_NC_NOFOLD) && !defined(XTIM_MUTATE_INJ_NOSETTLE)
    bool settle_ladder = true;
#else
    bool settle_ladder = false;                  // mutation builds only: the pre-settle refusal
#endif
    for (int _i = 0; _i < (int)f.terms.size(); ++_i)
        for (int _j = _i + 1; _j < (int)f.terms.size(); ++_j)
            if (!Pauli::commute(f.terms[_i].pauli, f.terms[_j].pauli)) {
                if (settle_ladder) {             // settle the evens into C, then re-check (once)
                    settle_even_entries(f);
                    settle_ladder = false;
                    _i = -1;
                    break;
                }
                out.reject_gate_index = -1;
                out.reject_reason = "rotation-form terms anticommute (even-Clifford ladder gap)";
                return out;
            }
    // An empty layer (a Clifford circuit, or magic that cancels after merging, e.g. T T_DAG) needs no
    // diagonalization: C' = I and no Z-term, so the support below is |0^n> with no free variable and the frame is
    // the circuit's Clifford alone. The general completion of diagonalize_commuting_layer would instead complete the
    // empty Lagrangian by X_q and emit H_q on every wire (support |+>^n, rotated back by n gates in the output
    // Clifford: O(n^2) work and n free variables through the whole build); the ker(X) completion taken below
    // (prefer_z, F2) gives exactly this special case on an empty layer (L = {Z_q}, no gate) and, on a non-empty one,
    // a support with k = rank of the terms' X-parts free variables instead of k = n — the deferred circuit's size
    // then enters the bare-state build only linearly. The general completion stays the default of the other callers:
    // compose_carried_bare's frame layout depends on it (tests/test_carried_compose_frame_pin.py); the test seam
    // g_parity_form_general_completion takes it here too (the oracle route of the sampled bytes).
    DiagResult diag;
    if (!f.terms.empty()) diag = diagonalize_commuting_layer(f.terms, n, /*prefer_z=*/!g_parity_form_general_completion);

    // Step 3: restrict to the support |psi> = C'†|0>; magic parity columns over d free vars + const phase.
    out.cprime_dagger = dagger_cliff_list(diag.cprime);
    out.ps.emplace(restrict_to_support(out.cprime_dagger, diag.tz, n));

    // Step 4: FastTODD residue-project -> reduce -> map-back over the magic columns (T-count min;
    // no-op for transversal-T; any rank r). χ = 2^rank(reduced) <= 2^r.
    fast_todd_reduce_columns(*out.ps);

    // Step 5's list: output Clifford = C · C' (C' applied first, then C). As an output list [0]=FIRST:
    // [cprime gates ..., f.cliffords ...] — both already in [0]-first order.
    out.output_clifford = diag.cprime;
    out.output_clifford.insert(out.output_clifford.end(), f.cliffords.begin(), f.cliffords.end());
    // The form's tracked ζ16 scalar of U = global_phase·C·T (applied by build_bare_state_parity).
    out.global_phase = f.global_phase;
    out.rejected = false;
    return out;
}

BareState build_bare_state_parity(const Circuit& deferred, AssemblePath path,
                                  CanonicalStabSum::CosetTrace* trace) {
    const int n = deferred.n;
    BareState out;   // default-constructed = rejected

    // Steps 1-4 (build_parity_form): rotation form, ladder guard, diagonalize, restrict, FastTODD.
    ParityForm pf = build_parity_form(deferred);
    if (pf.rejected) {
        out.rejected = true;
        out.reject_gate_index = pf.reject_gate_index;
        out.reject_reason = pf.reject_reason;
        out.reject_terms = pf.reject_terms;
        return out;
    }

    // Step 5: assemble at output Clifford C · C'.
    ParityBareState bs = assemble_from_parities(*pf.ps, pf.output_clifford, n, path, trace);

    // Inject the form's tracked global phase (e^{iπ/8} accumulators from T/CS/CCZ). The parity
    // assembler already folds ps.global_phase_mult8; pf.global_phase is the SEPARATE ζ16 scalar of
    // U = global_phase·C·T. It multiplies every branch coefficient equally (an exact global phase).
    {
        std::complex<double> gp = pf.global_phase;
        double mag = std::abs(gp);
        if (mag > 1e-300) gp /= mag;             // normalize to unit modulus (guard fp drift)
        for (auto& br : bs.state.branches) br.c *= gp;
    }
    if (g_bare_state_test_hook) g_bare_state_test_hook(bs.state);
    verify_bare_state_norm(bs.state, bs.chi);

    out.state = std::move(bs.state);
    out.chi = bs.chi;
    out.rejected = false;
    return out;
}

BareState build_bare_state(const Circuit& circ) {
    // The PARITY-NATIVE build is the SOLE bare-state path (the legacy GradedPoly sweep/substitute/
    // assemble path + its QEC_LEGACY_BARE_STATE opt-out were deleted in C4-Int 6).
    return build_bare_state_parity(circ);
}

FramedBareState build_bare_state_framed_uncached(const Circuit& circ) {
    // Source the bare state through the SAME (CSS) builder, then project to a FramedSuperposition at the
    // shared conversion point. build_bare_state is UNCHANGED — ref_compile / the twirl injection
    // pre-bake keep consuming its CanonicalStabSum return. The projection is the only added step, so
    // the lean state is byte-identical to FramedSuperposition::from_css(build_bare_state(circ).state).
    // build_bare_state_framed (bare_state_memo.cpp) is this builder memoised on its read set.
    BareState bs = build_bare_state(circ);
    FramedBareState out;
    out.rejected = bs.rejected;
    out.reject_gate_index = bs.reject_gate_index;
    out.reject_reason = bs.reject_reason;
    out.reject_terms = bs.reject_terms;
    out.chi = bs.chi;
    if (!bs.rejected) out.state = FramedSuperposition::from_css(std::move(bs.state));
    return out;
}

}  // namespace qeccore
