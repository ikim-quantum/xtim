// test_disentangle_sparse.cpp — F2 (D): disentangle_from_generators_sparse against the dense routine, kept as the oracle.
//
// The sparse routine runs the SAME reduction (step q: the row equal to ±Z_q, else the first row by position with X,
// else Z, at q; CX / S / CZ / H / X in the same order; Z_q multiplied out of the later rows) on static lone ±Z rows
// plus dense copies of the other rows, with per-qubit row lists instead of per-step scans over all n rows. On every
// valid input (n mutually commuting, independent, Hermitian generators) its gate list must equal the dense routine's
// gate for gate: random full tableaux (dense rows, random signs and orders), block + lone-Z direct sums (the T
// programs' shape, with the swap mechanics the positions must reproduce), the ker(X) and the general completions of
// random commuting term sets, the corpus circuits' completions (directories on the command line), dependent inputs
// (both throw), and a size tripwire (O(n) on a 4-term completion of n = 60 000).
#include "check.hpp"

#include <algorithm>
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
#include "qeccore/normalize.hpp"
#include "qeccore/pauli_diagonalize.hpp"
#include "qeccore/pauli_rotation_form.hpp"
#include "qeccore/stab_disentangle.hpp"
#include "qeccore/stim_parse.hpp"

using namespace qeccore;

namespace {

std::mt19937_64 g_rng(0xD15E47A6ull);
int rnd(int lo, int hi) { return (int)(lo + (int)(g_rng() % (uint64_t)(hi - lo + 1))); }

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

CliffordTableau random_tableau(int n, size_t gates) {
    CliffordTableau U(n);
    U.left_rowwise(random_gates(n, gates));
    return U;
}

bool same_gates(const std::vector<DisentangleGate>& a, const std::vector<DisentangleGate>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].op != b[i].op || a[i].a != b[i].a || a[i].b != b[i].b) return false;
    return true;
}

std::vector<SparsePauli> sparse_of(const std::vector<Pauli>& rows) {
    std::vector<SparsePauli> out;
    for (const Pauli& P : rows) out.push_back(from_dense(P));
    return out;
}

// One comparison: the dense oracle on `rows`, the sparse routine on their sparse form.
int g_compared = 0, g_gates = 0;
void compare(const std::vector<Pauli>& rows, const char* label) {
    std::string ed, es;
    std::vector<DisentangleGate> gd, gs;
    try { gd = disentangle_from_generators(rows); } catch (const std::exception& e) { ed = e.what(); }
    try { gs = disentangle_from_generators_sparse(sparse_of(rows)); } catch (const std::exception& e) { es = e.what(); }
    if (!ed.empty() || !es.empty()) {
        std::fprintf(stderr, "  %s: n = %zu: dense '%s' sparse '%s'\n", label, rows.size(), ed.c_str(), es.c_str());
        CHECK(false);
        return;
    }
    if (!same_gates(gd, gs)) {
        std::fprintf(stderr, "  %s: n = %zu: gate lists differ (%zu vs %zu gates)\n", label, rows.size(), gd.size(), gs.size());
        CHECK(false);
        return;
    }
    ++g_compared;
    g_gates += (int)gd.size();
}

std::vector<Pauli> shuffled(std::vector<Pauli> rows) {
    for (size_t i = rows.size(); i > 1; --i) std::swap(rows[i - 1], rows[(size_t)(g_rng() % i)]);
    return rows;
}

// A. the n stabilizer rows of a random tableau, random signs, random order, some rows multiplied into others.
void full_tableaux() {
    for (int trial = 0; trial < 600; ++trial) {
        const int n = trial < 450 ? rnd(1, 24) : rnd(60, 140);
        CliffordTableau U = random_tableau(n, (size_t)rnd(0, 4 * n + 2));
        std::vector<Pauli> rows = U.Zrow;
        for (Pauli& P : rows) if (g_rng() & 1) P.phase ^= 2;
        for (int t = rnd(0, n); t > 0; --t) {                            // elementary row operations keep a basis
            const int i = rnd(0, n - 1), j = rnd(0, n - 1);
            if (i != j) rows[(size_t)i] = Pauli::multiply(rows[(size_t)i], rows[(size_t)j]);
        }
        compare(shuffled(rows), "full tableau");
    }
}

// B. a random block of s rows on s random wires (direct sum with lone ±Z elsewhere), random order: the T programs'
// shape, where the positions of the few dynamic rows move with every lone-Z swap.
void block_plus_lone() {
    for (int trial = 0; trial < 500; ++trial) {
        const int n = trial < 350 ? rnd(1, 40) : rnd(100, 300);
        const int s = rnd(0, std::min(n, 10));
        std::vector<int> wires(n);
        for (int q = 0; q < n; ++q) wires[(size_t)q] = q;
        for (int q = n; q > 1; --q) std::swap(wires[(size_t)q - 1], wires[(size_t)(g_rng() % (uint64_t)q)]);
        CliffordTableau B = random_tableau(std::max(s, 1), (size_t)rnd(0, 5 * s + 3));
        std::vector<Pauli> rows;
        for (int i = 0; i < s; ++i) {
            Pauli P(n);
            P.phase = (g_rng() & 1) ? (B.Zrow[(size_t)i].phase ^ 2) : B.Zrow[(size_t)i].phase;
            for (int j = 0; j < s; ++j) {
                if (B.Zrow[(size_t)i].xbit(j)) P.setx(wires[(size_t)j]);
                if (B.Zrow[(size_t)i].zbit(j)) P.setz(wires[(size_t)j]);
            }
            rows.push_back(std::move(P));
        }
        for (int j = s; j < n; ++j) { Pauli P(n); P.setz(wires[(size_t)j]); if (g_rng() % 3 == 0) P.phase = 2; rows.push_back(std::move(P)); }
        // a few lone rows multiplied into block rows (and vice versa): sparse Z-strings that are not lone
        for (int t = rnd(0, 3); t > 0 && n > 1; --t) {
            const int i = rnd(0, n - 1), j = rnd(0, n - 1);
            if (i != j) rows[(size_t)i] = Pauli::multiply(rows[(size_t)i], rows[(size_t)j]);
        }
        compare(shuffled(rows), "block + lone Z");
    }
}

// Random commuting term sets (products of a random tableau's rows; Hermitian representative) and the two completions.
std::vector<Pauli> random_commuting(int n, int m) {
    CliffordTableau U = random_tableau(n, (size_t)3 * (size_t)n + 2);
    std::vector<Pauli> terms;
    for (int t = 0; t < m; ++t) {
        Pauli P(n);
        for (int p = rnd(1, 3); p > 0; --p) P = Pauli::multiply(P, U.Zrow[(size_t)rnd(0, n - 1)]);
        if (P.phase >= 2) P.phase -= 2;
        terms.push_back(std::move(P));
    }
    return terms;
}

std::vector<Pauli> independent_subset(const std::vector<Pauli>& terms, int n) {
    // the symplectic vectors' GF(2) independence, as diagonalize_commuting_layer's Step 1a selects them
    std::vector<std::vector<uint64_t>> basis;
    std::vector<int> lead;
    std::vector<Pauli> gens;
    const int W = (n + 63) / 64;
    for (const Pauli& P : terms) {
        std::vector<uint64_t> v(P.x.begin(), P.x.end());
        v.insert(v.end(), P.z.begin(), P.z.end());
        for (size_t i = 0; i < basis.size(); ++i)
            if ((v[(size_t)lead[i] >> 6] >> (lead[i] & 63)) & 1ull)
                for (int w = 0; w < 2 * W; ++w) v[(size_t)w] ^= basis[i][(size_t)w];
        int p = -1;
        for (int w = 0; w < 2 * W && p < 0; ++w) if (v[(size_t)w]) p = 64 * w + __builtin_ctzll(v[(size_t)w]);
        if (p < 0) continue;
        for (size_t i = 0; i < basis.size(); ++i)
            if ((basis[i][(size_t)p >> 6] >> (p & 63)) & 1ull)
                for (int w = 0; w < 2 * W; ++w) basis[i][(size_t)w] ^= v[(size_t)w];
        basis.push_back(v);
        lead.push_back(p);
        gens.push_back(P);
    }
    return gens;
}

void completions() {
    for (int trial = 0; trial < 500; ++trial) {
        const int n = trial < 400 ? rnd(1, 30) : rnd(60, 130);
        const std::vector<Pauli> gens = independent_subset(random_commuting(n, rnd(0, std::min(n + 2, 9))), n);
        std::vector<Pauli> Lz;
        for (const SparsePauli& s : complete_lagrangian_z(gens, n)) Lz.push_back(to_dense(s));
        compare(Lz, "ker(X) completion");
        compare(complete_lagrangian_general(gens, n), "general completion");
    }
}

// Dependent inputs: both routines throw (the sparse one may name the dependence, the dense one runs out of rows).
void dependent() {
    int both = 0;
    for (int trial = 0; trial < 150; ++trial) {
        const int n = rnd(3, 30);
        CliffordTableau U = random_tableau(n, (size_t)rnd(0, 3 * n + 1));
        std::vector<Pauli> rows = U.Zrow;
        const int i = rnd(0, n - 1), j = (i + 1) % n, k = (i + 2) % n;
        if (g_rng() & 1) rows[(size_t)i] = rows[(size_t)j];                                       // a duplicate row
        else rows[(size_t)i] = Pauli::multiply(rows[(size_t)j], rows[(size_t)k]);                 // a product of two others
        rows = shuffled(rows);
        bool td = false, ts = false;
        try { (void)disentangle_from_generators(rows); } catch (const std::exception&) { td = true; }
        try { (void)disentangle_from_generators_sparse(sparse_of(rows)); } catch (const std::exception&) { ts = true; }
        CHECK(td == ts);
        both += (td && ts);
    }
    std::fprintf(stderr, "  dependent inputs: %d / 150 refused by both\n", both);
    CHECK(both >= 140);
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

std::vector<std::string> g_dirs;

void corpus() {
    std::vector<std::string> files;
    for (const std::string& d : g_dirs) stim_files(d, files);
    int checked = 0;
    for (const std::string& f : files) {
        const std::string label = f.substr(f.find_last_of('/') + 1);
        ParsedStim ps = parse_stim_circuit(slurp(f));
        if (!ps.ok()) continue;
        NormalizePolicy pol;
        pol.coherentize = true;
        pol.coherentize_all = true;
        pol.defer = true;
        pol.want_map = true;
        pol.feedback = NormalizePolicy::Feedback::Reject;
        pol.hoist_feedback_on_class_exit = true;
        const Circuit d = normalize(ps.circuit, pol).normalized;
        PauliRotationForm form = build_pauli_rotation_form(d);
        if (form.rejected) continue;
        bool commute = true;
        for (size_t i = 0; i < form.terms.size() && commute; ++i)
            for (size_t j = i + 1; j < form.terms.size(); ++j) if (!Pauli::commute(form.terms[i].pauli, form.terms[j].pauli)) { commute = false; break; }
        if (!commute) { settle_even_entries(form); commute = true;
            for (size_t i = 0; i < form.terms.size() && commute; ++i)
                for (size_t j = i + 1; j < form.terms.size(); ++j) if (!Pauli::commute(form.terms[i].pauli, form.terms[j].pauli)) { commute = false; break; } }
        if (!commute) continue;
        std::vector<Pauli> terms;
        for (const auto& t : form.terms) terms.push_back(t.pauli);
        const std::vector<Pauli> gens = independent_subset(terms, d.n);
        std::vector<Pauli> Lz;
        for (const SparsePauli& s : complete_lagrangian_z(gens, d.n)) Lz.push_back(to_dense(s));
        const int before = g_compared;
        compare(Lz, label.c_str());
        if (d.n <= 1200) compare(complete_lagrangian_general(gens, d.n), label.c_str());   // the dense route's n² objects
        std::fprintf(stderr, "  %-40s n = %5d terms = %3zu (%d comparisons)\n", label.c_str(), d.n, form.terms.size(), g_compared - before);
        ++checked;
    }
    std::fprintf(stderr, "  corpus: %d circuits\n", checked);
    CHECK(g_dirs.empty() || checked > 0);
}

// Size tripwire: the ker(X) completion of 4 single-qubit X terms on n = 60 000 wires disentangles in O(n) (the dense
// routine's 3n²/4 B and per-step scans: ~2.7 GB and tens of seconds). Generous cap.
void tripwire() {
    const int n = 60000;
    std::vector<Pauli> gens;
    for (int q : {137, 20000, 40000, 59999}) { Pauli P(n); P.setx(q); gens.push_back(P); }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<DisentangleGate> g = disentangle_from_generators_sparse(complete_lagrangian_z(gens, n));
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "  tripwire: n = %d: %.3f s, %zu gates\n", n, s, g.size());
    CHECK(g.size() == 4);
    for (const DisentangleGate& x : g) CHECK(x.op == 0);
    CHECK(s < 2.0);
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) g_dirs.push_back(argv[i]);
    RUN(full_tableaux);
    RUN(block_plus_lone);
    RUN(completions);
    RUN(dependent);
    RUN(corpus);
    RUN(tripwire);
    std::fprintf(stderr, "  %d gate lists compared (%d gates)\n", g_compared, g_gates);
    CHECK(g_compared >= 2000);
    REPORT();
}
