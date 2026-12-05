// test_lagrangian_completion.cpp — F2 (A): the ker(X) completion of the magic layer's Lagrangian.
//
// complete_lagrangian_z(gens, n) must return L = V + (Z ∩ V^⊥): n rows, mutually commuting, GF(2)-independent, the
// gens first (unchanged), then pure Z-strings (phase 0), so that diagonalize_commuting_layer(terms, n, prefer_z = true)
// builds a support |ψ⟩ = C'†|0⟩ with EXACTLY ρ := rank of the terms' X-parts free variables — the minimum over every
// completion (today's general completion gives k = n on single-qubit X terms: H on every wire). Checked on random
// commuting term sets with Y/Z content and dependencies (products of a random tableau's stabilizer rows), on the
// corpus circuits' rotation forms (directories on the command line) through the production build_parity_form, and
// with a size tripwire (the completion and the diagonalization are O(n·r), never O(n²)).
#include "check.hpp"

#include <chrono>
#include <cstdio>
#include <dirent.h>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "qeccore/clifford_tableau.hpp"
#include "qeccore/normal_form.hpp"
#include "qeccore/normalize.hpp"
#include "qeccore/parity_support.hpp"
#include "qeccore/pauli_diagonalize.hpp"
#include "qeccore/pauli_rotation_form.hpp"
#include "qeccore/stim_parse.hpp"

using namespace qeccore;

namespace {

std::mt19937_64 g_rng(0xF2A0C0DEull);
int rnd(int lo, int hi) { return (int)(lo + (int)(g_rng() % (uint64_t)(hi - lo + 1))); }

// ---- GF(2) tools on (x || z) vectors ----
std::vector<uint64_t> xz_vec(const Pauli& P) {
    std::vector<uint64_t> v(P.x.begin(), P.x.end());
    v.insert(v.end(), P.z.begin(), P.z.end());
    return v;
}
std::vector<uint64_t> x_vec(const Pauli& P) { return std::vector<uint64_t>(P.x.begin(), P.x.end()); }

int gf2_rank(std::vector<std::vector<uint64_t>> rows) {
    int rank = 0;
    const size_t W = rows.empty() ? 0 : rows[0].size();
    for (size_t col = 0; col < 64 * W && rank < (int)rows.size(); ++col) {
        int sel = -1;
        for (int i = rank; i < (int)rows.size(); ++i)
            if ((rows[(size_t)i][col >> 6] >> (col & 63)) & 1ull) { sel = i; break; }
        if (sel < 0) continue;
        std::swap(rows[(size_t)sel], rows[(size_t)rank]);
        for (int i = 0; i < (int)rows.size(); ++i)
            if (i != rank && ((rows[(size_t)i][col >> 6] >> (col & 63)) & 1ull))
                for (size_t w = 0; w < W; ++w) rows[(size_t)i][w] ^= rows[(size_t)rank][w];
        ++rank;
    }
    return rank;
}

// Step 1a of diagonalize_commuting_layer: the maximal independent subset, in order.
std::vector<Pauli> independent_subset(const std::vector<PauliRotationForm::Entry>& terms) {
    std::vector<Pauli> gens;
    std::vector<std::vector<uint64_t>> acc;
    for (const auto& t : terms) {
        acc.push_back(xz_vec(t.pauli));
        if (gf2_rank(acc) == (int)acc.size()) gens.push_back(t.pauli);
        else acc.pop_back();
    }
    return gens;
}

int x_rank(const std::vector<Pauli>& gens) {
    std::vector<std::vector<uint64_t>> rows;
    for (const Pauli& g : gens) rows.push_back(x_vec(g));
    return gf2_rank(rows);
}

std::vector<CliffordTableau::LeftGate> random_gates(int n, size_t count) {
    std::vector<CliffordTableau::LeftGate> g;
    for (size_t i = 0; i < count; ++i) {
        const uint8_t kind = (uint8_t)(g_rng() % 8);
        const int a = rnd(0, n - 1);
        int b = -1;
        if (kind >= 6) { if (n < 2) continue; do b = rnd(0, n - 1); while (b == a); }
        g.push_back({kind, a, b});
    }
    return g;
}

// A random commuting term set with Y/Z content and dependencies: products of random subsets of a random tableau's
// stabilizer rows (Hermitian representative, phase ∈ {0,1}, the sign folded into the odd coefficient).
std::vector<PauliRotationForm::Entry> random_terms(int n, int m) {
    CliffordTableau U(n);
    U.left_rowwise(random_gates(n, (size_t)3 * (size_t)n + 2));
    std::vector<PauliRotationForm::Entry> terms;
    for (int t = 0; t < m; ++t) {
        Pauli P(n);
        const int picks = rnd(1, 3);
        for (int p = 0; p < picks; ++p) P = Pauli::multiply(P, U.Zrow[(size_t)rnd(0, n - 1)]);
        int coeff = 2 * rnd(0, 7) + 1;
        if (P.phase >= 2) { P.phase -= 2; coeff = (16 - coeff) % 16; }
        if (g_rng() % 7 == 0) { for (auto& w : P.x) w = 0; for (auto& w : P.z) w = 0; P.phase = 0; coeff = 1;
                                P.setz(rnd(0, n - 1)); }                        // a lone Z term (Z-content)
        terms.push_back({P, coeff});
    }
    return terms;
}

std::vector<CliffGate> dagger(const std::vector<CliffGate>& gs) {
    std::vector<CliffGate> out(gs.rbegin(), gs.rend());
    for (CliffGate& g : out) {
        if (g.kind == GateKind::S) g.kind = GateKind::SDG;
        else if (g.kind == GateKind::SDG) g.kind = GateKind::S;
    }
    return out;
}

bool pairwise_commute(const std::vector<PauliRotationForm::Entry>& terms) {
    for (size_t i = 0; i < terms.size(); ++i)
        for (size_t j = i + 1; j < terms.size(); ++j)
            if (!Pauli::commute(terms[i].pauli, terms[j].pauli)) return false;
    return true;
}

// The invariants of the completion and of the diagonalization on one commuting term set; returns k.
int check_terms(const std::vector<PauliRotationForm::Entry>& terms, int n, const char* label) {
    const std::vector<Pauli> gens = independent_subset(terms);
    const int r = (int)gens.size();
    const int rho = x_rank(gens);
    const std::vector<SparsePauli> L = complete_lagrangian_z(gens, n);
    if ((int)L.size() != n) std::fprintf(stderr, "  %s: |L| = %zu, n = %d\n", label, L.size(), n);
    CHECK((int)L.size() == n);
    std::vector<Pauli> Ld;
    for (const SparsePauli& s : L) {
        CHECK(s.n == n);
        for (size_t i = 1; i < s.x.size(); ++i) CHECK(s.x[i - 1] < s.x[i]);
        for (size_t i = 1; i < s.z.size(); ++i) CHECK(s.z[i - 1] < s.z[i]);
        Ld.push_back(to_dense(s));
    }
    for (int i = 0; i < r && i < (int)Ld.size(); ++i) {                 // the gens first, unchanged
        CHECK(Ld[(size_t)i].x == gens[(size_t)i].x && Ld[(size_t)i].z == gens[(size_t)i].z);
        CHECK(Ld[(size_t)i].phase == gens[(size_t)i].phase);
    }
    for (int i = r; i < (int)Ld.size(); ++i) {                          // then pure Z-strings, phase 0
        CHECK(L[(size_t)i].x.empty());
        CHECK(L[(size_t)i].phase == 0);
    }
    for (size_t i = 0; i < Ld.size(); ++i)                              // isotropic
        for (size_t j = i + 1; j < Ld.size(); ++j) CHECK(Pauli::commute(Ld[i], Ld[j]));
    {                                                                    // dim n, X-rank ρ
        std::vector<std::vector<uint64_t>> rows;
        for (const Pauli& P : Ld) rows.push_back(xz_vec(P));
        CHECK(gf2_rank(rows) == (int)Ld.size());
        CHECK(x_rank(Ld) == rho);
    }
    // the diagonalization on the Z completion: pure-Z images, a support with exactly ρ free variables
    const DiagResult diag = diagonalize_commuting_layer(terms, n, /*prefer_z=*/true);
    CHECK(diag.tz.size() == terms.size());
    for (const auto& zt : diag.tz) {
        for (auto w : zt.zstring.x) CHECK(w == 0);
        CHECK(zt.zstring.phase == 0);
    }
    const ParitySupport ps = restrict_to_support(dagger(diag.cprime), diag.tz, n);
    if (ps.support.k_ != rho) std::fprintf(stderr, "  %s: k = %d, rho = %d (n = %d, r = %d)\n", label, ps.support.k_, rho, n, r);
    CHECK(ps.support.k_ == rho);
    // the general completion (the pre-F2 route, kept for the carried-compose layout) is never below ρ
    const DiagResult dg = diagonalize_commuting_layer(terms, n, /*prefer_z=*/false);
    const ParitySupport pg = restrict_to_support(dagger(dg.cprime), dg.tz, n);
    CHECK(pg.support.k_ >= rho);
    CHECK(dg.tz.size() == terms.size());
    return ps.support.k_;
}

void random_sets() {
    int sets = 0, k_sum = 0, k_old_sum = 0;
    for (int trial = 0; trial < 400; ++trial) {
        const int n = trial < 300 ? rnd(1, 20) : rnd(60, 140);          // multi-word rows too
        const int m = rnd(0, std::min(n + 2, 9));
        const std::vector<PauliRotationForm::Entry> terms = random_terms(n, m);
        if (!pairwise_commute(terms)) continue;                          // products of one group always commute
        k_sum += check_terms(terms, n, "random");
        const DiagResult dg = diagonalize_commuting_layer(terms, n, false);
        k_old_sum += restrict_to_support(dagger(dg.cprime), dg.tz, n).support.k_;
        ++sets;
    }
    std::fprintf(stderr, "  %d random commuting term sets: sum k (ker(X)) = %d, sum k (general) = %d\n", sets, k_sum, k_old_sum);
    CHECK(sets >= 350);
}

// The empty layer: L = {Z_q}, no gate, k = 0 (the Clifford special case of build_parity_form is a projection of it).
void empty_layer() {
    for (int n : {1, 5, 64, 65, 130}) {
        const std::vector<SparsePauli> L = complete_lagrangian_z({}, n);
        CHECK((int)L.size() == n);
        for (int q = 0; q < n && q < (int)L.size(); ++q) CHECK(L[(size_t)q].x.empty() && L[(size_t)q].z == std::vector<int32_t>{q} && L[(size_t)q].phase == 0);
        const DiagResult d = diagonalize_commuting_layer({}, n, true);
        CHECK(d.cprime.empty() && d.tz.empty());
    }
}

// Single-qubit X terms (the T programs): L = {X_{q_j}} ∪ {Z_q : q not magic}, C' = the r H's, k = r.
void x_terms() {
    for (int n : {4, 17, 64, 100}) {
        std::vector<PauliRotationForm::Entry> terms;
        std::vector<int> qs = {0, n / 3, n - 1};
        for (int q : qs) { Pauli P(n); P.setx(q); terms.push_back({P, 1}); }
        if (n > 4) { Pauli P(n); P.setx(n / 3); terms.push_back({P, 15}); }  // a dependent term (the same X)
        const int k = check_terms(terms, n, "x_terms");
        CHECK(k == 3);
        const DiagResult d = diagonalize_commuting_layer(terms, n, true);
        CHECK((int)d.cprime.size() == 3);
        for (const CliffGate& g : d.cprime) CHECK(g.kind == GateKind::H);
    }
}

std::string slurp(const std::string& path) { std::ifstream f(path); std::stringstream ss; ss << f.rdbuf(); return ss.str(); }

void stim_files(const std::string& dir, std::vector<std::string>& out) {
    DIR* d = opendir(dir.c_str());
    if (!d) return;
    std::vector<std::string> names;
    while (dirent* e = readdir(d)) { const std::string nm = e->d_name; if (nm != "." && nm != "..") names.push_back(nm); }
    closedir(d);
    std::sort(names.begin(), names.end());
    for (const std::string& nm : names) {
        const std::string p = dir + "/" + nm;
        struct stat st;
        if (stat(p.c_str(), &st) != 0 || S_ISDIR(st.st_mode)) continue;
        if (nm.size() > 5 && nm.compare(nm.size() - 5, 5, ".stim") == 0) out.push_back(p);
    }
}

bool deferred_of(const std::string& text, Circuit& out) {
    ParsedStim ps = parse_stim_circuit(text);
    if (!ps.ok()) return false;
    NormalizePolicy pol;
    pol.coherentize = true;
    pol.coherentize_all = true;
    pol.defer = true;
    pol.want_map = true;
    pol.feedback = NormalizePolicy::Feedback::Reject;
    pol.hoist_feedback_on_class_exit = true;
    out = normalize(ps.circuit, pol).normalized;
    return true;
}

std::vector<std::string> g_dirs;

void corpus() {
    std::vector<std::string> files;
    for (const std::string& d : g_dirs) stim_files(d, files);
    int built = 0, skipped = 0, clifford = 0;
    for (const std::string& f : files) {
        const std::string label = f.substr(f.find_last_of('/') + 1);
        Circuit d;
        if (!deferred_of(slurp(f), d)) { ++skipped; continue; }
        PauliRotationForm form = build_pauli_rotation_form(d);
        if (form.rejected) { ++skipped; continue; }
        if (!pairwise_commute(form.terms)) settle_even_entries(form);
        if (!pairwise_commute(form.terms)) { ++skipped; continue; }
        if (form.terms.empty()) { ++clifford; continue; }
        const int k = check_terms(form.terms, d.n, label.c_str());
        // the production path: build_parity_form's support has the same k
        const ParityForm pf = build_parity_form(d);
        CHECK(!pf.rejected);
        if (!pf.rejected) CHECK(pf.ps->support.k_ == k);
        std::fprintf(stderr, "  %-40s n = %5d terms = %3zu k = %d\n", label.c_str(), d.n, form.terms.size(), k);
        ++built;
    }
    std::fprintf(stderr, "  corpus: %d magic circuits checked, %d Clifford, %d skipped (refused / not parsed)\n", built, clifford, skipped);
    CHECK(g_dirs.empty() || built > 0);
}

// Size tripwire: r single-qubit X terms on n = 60 000 wires complete to exactly r H gates and a support with k = r
// (the pre-F2 route: n H gates, k = n), in O(n·r) end to end — the completion, the sparse disentangling (F2 D) and
// the support — not O(n²) (the pre-F2 route: n dense rows, 3n²/4 B in the disentangler, tens of seconds). Generous
// cap (the dense route measured 16 s here).
void tripwire() {
    const int n = 60000;
    std::vector<PauliRotationForm::Entry> terms;
    for (int q : {137, 20000, 40000, 59999}) { Pauli P(n); P.setx(q); terms.push_back({P, 1}); }
    const auto t0 = std::chrono::steady_clock::now();
    const DiagResult d = diagonalize_commuting_layer(terms, n, true);
    const ParitySupport ps = restrict_to_support(dagger(d.cprime), d.tz, n);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "  tripwire: n = %d, 4 X terms: %.3f s, |C'| = %zu, k = %d\n", n, s, d.cprime.size(), ps.support.k_);
    CHECK(d.cprime.size() == 4);
    CHECK(ps.support.k_ == 4);
    CHECK(s < 3.0);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) g_dirs.push_back(argv[i]);
    RUN(empty_layer);
    RUN(x_terms);
    RUN(random_sets);
    RUN(corpus);
    RUN(tripwire);
    REPORT();
}
