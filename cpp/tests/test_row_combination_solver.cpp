// test_row_combination_solver.cpp — F2 fix round 1 (review I-1): the parity assembler's RowCombinationSolver with
// zero-row placeholders against the pre-F2 solver (every row carries a selector), on random R with zero rows.
//
// The elimination swaps rows (std::swap(rows[rank], rows[sel])); a zero row at position `rank` is the row displaced
// to `sel`, so dropping zero rows from the vector (the first F2 version) changed the relative order of the nonzero
// rows and, on a later column with two candidate rows, the pivot: the review's replica found different selectors on
// 712 of 20 000 random R (smallest: n = 8, d = 2, rows [0, 0, 2, 2, 0, 2, 0, 3]). The placeholder version keeps every
// row in place without a selector: this test holds its pivot rows, selectors and every solution of the row space to
// the old solver's, bit for bit, on that example and on random R (n <= 70, d <= 6, ~1/3 zero rows, rank-deficient
// and full-rank). Mutant: the first F2 version (drop zero rows) must fail it.
#include "check.hpp"

#include <cstdio>
#include <random>
#include <vector>

#include "src/parity_assemble_internal.hpp"

using namespace qeccore;
using parity_internal::RowCombinationSolver;

namespace {

std::mt19937_64 g_rng(0x501E12ull);
int rnd(int lo, int hi) { return (int)(lo + (int)(g_rng() % (uint64_t)(hi - lo + 1))); }

// The pre-F2 solver (a5aa527's RowCombinationSolver::for_state / solve), verbatim: every row keeps a selector.
struct OldSolver {
    struct Row { std::vector<uint64_t> rbits; std::vector<uint64_t> sel; };
    int n = -1, d = -1, dwords = 0;
    std::vector<uint64_t> key;
    std::vector<Row> rows;
    std::vector<int> piv_row;
    void for_state(const AffineState& psi, int dw) {
        std::vector<uint64_t> k = RowCombinationSolver::key_of(psi, dw);
        if (psi.n_ == n && psi.k_ == d && dw == dwords && k == key) return;
        n = psi.n_; d = psi.k_; dwords = dw; key.swap(k);
        const int nwords = (n + 63) / 64;
        rows.clear();
        rows.reserve(n);
        for (int q = 0; q < n; ++q) {
            Row r;
            r.rbits.assign(key.begin() + (ptrdiff_t)q * dwords, key.begin() + (ptrdiff_t)(q + 1) * dwords);
            r.sel.assign(nwords, 0);
            r.sel[q >> 6] |= 1ull << (q & 63);
            rows.push_back(std::move(r));
        }
        piv_row.assign(d, -1);
        int rank = 0;
        for (int j = 0; j < d && rank < (int)rows.size(); ++j) {
            int sel = -1;
            for (int r = rank; r < (int)rows.size(); ++r)
                if ((rows[r].rbits[j >> 6] >> (j & 63)) & 1ull) { sel = r; break; }
            if (sel < 0) continue;
            std::swap(rows[rank], rows[sel]);
            for (int r = 0; r < (int)rows.size(); ++r) {
                if (r == rank) continue;
                if ((rows[r].rbits[j >> 6] >> (j & 63)) & 1ull) {
                    for (int w = 0; w < dwords; ++w) rows[r].rbits[w] ^= rows[rank].rbits[w];
                    for (int w = 0; w < nwords; ++w) rows[r].sel[w] ^= rows[rank].sel[w];
                }
            }
            piv_row[j] = rank;
            ++rank;
        }
    }
    std::vector<uint8_t> solve(const std::vector<uint64_t>& col) const {
        std::vector<uint8_t> m(n, 0);
        std::vector<uint64_t> work = col;
        for (int j = 0; j < d; ++j) {
            if (!((work[j >> 6] >> (j & 63)) & 1ull)) continue;
            int pr = piv_row[j];
            CHECK(pr >= 0);
            if (pr < 0) return m;
            for (int w = 0; w < dwords; ++w) work[w] ^= rows[pr].rbits[w];
            for (int q = 0; q < n; ++q)
                if ((rows[pr].sel[q >> 6] >> (q & 63)) & 1ull) m[q] ^= 1;
        }
        return m;
    }
};

// An AffineState with the given n × d R (rows = qubits; the bits of row q = the d-bit pattern), k = d.
AffineState state_with_R(int n, int d, const std::vector<uint64_t>& rowbits) {
    AffineState psi(n);
    for (int j = 0; j < d; ++j) {
        std::vector<uint8_t> col((size_t)n, 0);
        for (int q = 0; q < n; ++q) col[(size_t)q] = (uint8_t)((rowbits[(size_t)q] >> j) & 1ull);
        psi.R.append_col(col);
        psi.D.push_back(0);
        psi.J.append_zero();
    }
    psi.k_ = d;
    return psi;
}

int g_cases = 0, g_solves = 0;
void compare(int n, int d, const std::vector<uint64_t>& rowbits, const char* label) {
    const AffineState psi = state_with_R(n, d, rowbits);
    const int dw = (d + 63) / 64;
    RowCombinationSolver nw;
    OldSolver od;
    nw.for_state(psi, dw);
    od.for_state(psi, dw);
    bool same = nw.n == od.n && nw.d == od.d && nw.dwords == od.dwords && nw.piv_row == od.piv_row && nw.rows.size() == od.rows.size();
    for (size_t i = 0; same && i < nw.rows.size(); ++i) {
        same = nw.rows[i].rbits == od.rows[i].rbits;
        if (!same) break;
        if (!nw.rows[i].sel.empty()) { same = nw.rows[i].sel == od.rows[i].sel; continue; }
        // a placeholder: an INPUT zero row, never XORed into — the old solver's selector is still its own unit
        // vector e_q with rowbits[q] == 0, and its rbits are zero (a row the elimination reduced to zero keeps its
        // selector in both solvers and is compared above)
        int q = -1, bits = 0;
        for (size_t w = 0; w < od.rows[i].sel.size(); ++w)
            for (uint64_t b = od.rows[i].sel[w]; b; b &= b - 1) { q = (int)(64 * w + __builtin_ctzll(b)); ++bits; }
        bool zero = true;
        for (uint64_t w : nw.rows[i].rbits) if (w) { zero = false; break; }
        same = bits == 1 && q >= 0 && rowbits[(size_t)q] == 0 && zero;
    }
    if (!same) {
        std::fprintf(stderr, "  %s: n = %d d = %d: pivot rows / selectors differ (rows:", label, n, d);
        for (uint64_t b : rowbits) std::fprintf(stderr, " %llu", (unsigned long long)b);
        std::fprintf(stderr, ")\n");
        static int dumped = 0;
        if (dumped++ < 2 && n <= 24) {
            std::fprintf(stderr, "    piv_row new:"); for (int p : nw.piv_row) std::fprintf(stderr, " %d", p);
            std::fprintf(stderr, "  old:"); for (int p : od.piv_row) std::fprintf(stderr, " %d", p);
            std::fprintf(stderr, "\n");
            for (size_t i = 0; i < nw.rows.size() && i < od.rows.size(); ++i)
                std::fprintf(stderr, "    row %zu: rbits new %llu old %llu | sel new %llx old %llx\n", i,
                             (unsigned long long)(nw.rows[i].rbits.empty() ? 0 : nw.rows[i].rbits[0]),
                             (unsigned long long)(od.rows[i].rbits.empty() ? 0 : od.rows[i].rbits[0]),
                             (unsigned long long)(nw.rows[i].sel.empty() ? 0 : nw.rows[i].sel[0]),
                             (unsigned long long)(od.rows[i].sel.empty() ? 0 : od.rows[i].sel[0]));
        }
    }
    CHECK(same);
    // every column of the row space (all d-bit patterns the pivots reach), the same particular solution
    int rank = 0;
    std::vector<int> pivs;
    for (int j = 0; j < d; ++j) if (od.piv_row[(size_t)j] >= 0) { pivs.push_back(j); ++rank; }
    for (uint32_t mask = 0; mask < (1u << rank); ++mask) {
        std::vector<uint64_t> col((size_t)dw, 0);
        // a column in the row space: the sum of the pivot rows chosen by mask (their rbits after the RREF)
        for (int t = 0; t < rank; ++t)
            if ((mask >> t) & 1u)
                for (int w = 0; w < dw; ++w) col[(size_t)w] ^= od.rows[(size_t)od.piv_row[(size_t)pivs[(size_t)t]]].rbits[(size_t)w];
        const std::vector<uint8_t> a = nw.solve(col), b = od.solve(col);
        if (a != b) std::fprintf(stderr, "  %s: n = %d d = %d: solution differs for mask %u\n", label, n, d, mask);
        CHECK(a == b);
        ++g_solves;
    }
    ++g_cases;
}

void reviewers_example() {
    compare(8, 2, {0, 0, 2, 2, 0, 2, 0, 3}, "review I-1 example");
}

void random_R() {
    for (int t = 0; t < 20000; ++t) {
        const int n = t < 16000 ? rnd(1, 24) : rnd(60, 70), d = rnd(0, 6);
        std::vector<uint64_t> rows((size_t)n, 0);
        for (int q = 0; q < n; ++q) {
            if (g_rng() % 3 == 0) continue;                       // a zero row
            rows[(size_t)q] = d > 0 ? (uint64_t)(g_rng() % (1ull << d)) : 0;
        }
        compare(n, d, rows, "random");
    }
}

}  // namespace

int main() {
    RUN(reviewers_example);
    RUN(random_R);
    std::fprintf(stderr, "  %d R matrices, %d solutions compared\n", g_cases, g_solves);
    REPORT();
}
