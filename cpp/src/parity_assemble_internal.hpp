#pragma once
// The parity assembler's row-combination solver (parity_assemble.cpp), in its own header so that
// cpp/tests/test_row_combination_solver.cpp can hold it to the pre-F2 solver (no zero-row placeholders) on random
// R with zero rows: the same swap sequence, pivots, selectors and solutions. Internal to the engine; not installed.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <vector>

#include "qeccore/stab_affine.hpp"

namespace qeccore {
namespace parity_internal {

// Solve  m·R = col  over GF(2):  express the d-bit row `col` as a GF(2) sum of R's
// ROWS (R is n×d, full column rank ⇒ its rows span F2^d ⇒ always solvable).  solve() returns
// the qubit set m (length-n indicator) as a Z-string mask.  `dwords` = ceil(d/64).
//
// The elimination depends on R only, the back-substitution on col: prepare() runs the elimination
// once and records the R it ran on; for() re-prepares only when R's CONTENT differs (a content key,
// never an address), so every solve returns exactly what a from-scratch solve on the current R would
// (the same elimination, the same particular solution).  assemble_from_parities solves for every
// even column and every basis column against the same R (apply_parity_s' CX sandwich restores it).
struct RowCombinationSolver {
    struct Row { std::vector<uint64_t> rbits; std::vector<uint64_t> sel; };
    int n = -1, d = -1, dwords = 0;
    std::vector<uint64_t> key;       // R rows (d bits each, dwords words) the elimination ran on
    std::vector<Row> rows;
    std::vector<int> piv_row;

    static std::vector<uint64_t> key_of(const AffineState& psi, int dwords) {
        // Bits 0..k-1 of each row (the packed row may carry capacity words / stale bits beyond k).
        std::vector<uint64_t> k((size_t)psi.n_ * (size_t)dwords, 0);
        const int kk = psi.k_;
        const int cw = std::min(dwords, (kk + 63) / 64);
        for (int q = 0; q < psi.n_; ++q) {
            const uint64_t* rr = psi.R.row(q);
            uint64_t* out = &k[(size_t)q * (size_t)dwords];
            for (int w = 0; w < cw; ++w) out[w] = rr[w];
            if (cw > 0 && (kk & 63)) out[cw - 1] &= (1ull << (kk & 63)) - 1;
        }
        return k;
    }

    // Re-prepare iff psi's (n, d, R) differ from the prepared ones.
    void for_state(const AffineState& psi, int dw) {
        std::vector<uint64_t> k = key_of(psi, dw);
        if (psi.n_ == n && psi.k_ == d && dw == dwords && k == key) return;
        n = psi.n_; d = psi.k_; dwords = dw; key.swap(k);
        // Augmented rows: [ R[q,:] | e_q ] reduced; we want the combination of R-rows = col.
        // Work matrix: each entry is (d-bit R-row, n-bit selector). RREF on the R-row part.
        const int nwords = (n + 63) / 64;
        rows.clear();
        rows.reserve(n);
        for (int q = 0; q < n; ++q) {
            Row r;
            r.rbits.assign(key.begin() + (ptrdiff_t)q * dwords, key.begin() + (ptrdiff_t)(q + 1) * dwords);
            // F2 (C, fix round 1): a qubit whose R-row is zero is never a pivot and is never XORed into (the
            // elimination touches a row only through a set bit of the pivot column, and a zero row stays zero), so
            // it enters no solution — but it still takes part in the SWAPS (a zero row at position `rank` is the one
            // displaced to `sel`), which fix the relative order of the nonzero rows and hence the pivot choices. So
            // the row stays in place as a selector-less placeholder (its n/64-word selector is not kept: N²/8 bytes
            // on the T programs, where k = r and the rows off the magic wires are zero; O(1) per zero row): the
            // same swap sequence, the same pivots, the same selectors, the same solutions as the pre-F2 solver —
            // cpp/tests/test_row_combination_solver.cpp holds it to that solver on random R with zero rows.
            bool zero = true;
            for (uint64_t w : r.rbits) if (w) { zero = false; break; }
            if (!zero) {
                r.sel.assign(nwords, 0);
                r.sel[q >> 6] |= 1ull << (q & 63);
            }
            rows.push_back(std::move(r));
        }
        // Gaussian elimination over the d-bit R-row part, tracking selector.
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
        // Back-substitute: target = col, accumulate selector of pivot rows.
        std::vector<uint8_t> m(n, 0);
        std::vector<uint64_t> work = col;
        for (int j = 0; j < d; ++j) {
            if (!((work[j >> 6] >> (j & 63)) & 1ull)) continue;
            int pr = piv_row[j];
            assert(pr >= 0 && "solve_row_combination: col not in row space of R (R must be full rank)");
            // add pivot row pr (its rbits has leading bit j after RREF; xor it out)
            for (int w = 0; w < dwords; ++w) work[w] ^= rows[pr].rbits[w];
            for (int q = 0; q < n; ++q)
                if ((rows[pr].sel[q >> 6] >> (q & 63)) & 1ull) m[q] ^= 1;
        }
        for (auto w : work) { (void)w; assert(w == 0 && "solve_row_combination: residual after back-subst"); }
        return m;
    }
};

}  // namespace parity_internal
}  // namespace qeccore
