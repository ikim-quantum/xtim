#include "qeccore/port_contract.hpp"
#include "qeccore/bitmat.hpp"
#include "qeccore/pauli_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace qeccore {

namespace {

// Fast flat word-parallel GF(2) rank computation for port_ranks without building
// three bit-by-bit GF2Mat matrices. `gens` holds pointers to m Paulis of width n
// (phases ignored). Computes:
//   - rank_A_block = rank(proj_A(S)) and rank_B = rank(S ∩ P_B) in ONE [A|B] elimination,
//     giving rank_S = rank_A_block + rank_B;
//   - rank_B_block = rank(proj_B(S)) in one B-only elimination, giving rank_A = rank_S - rank_B_block.
// Only if !clifford_factorizes does the cold path build M and call row_reduce(M) for
// exact straddling row indices.
PortRanks port_ranks_impl(const std::vector<const Pauli*>& gens, int n,
                          const std::vector<int>& port_wires) {
    // Validate port_wires: every wire must be in [0, n) and unique.
    std::vector<uint8_t> is_port((size_t)(n > 0 ? n : 1), 0);
    for (int w : port_wires) {
        if (w < 0 || w >= n)
            throw std::invalid_argument(
                "port_ranks: port wire " + std::to_string(w) +
                " out of range [0, " + std::to_string(n) + ")");
        if (is_port[(size_t)w])
            throw std::invalid_argument(
                "port_ranks: duplicate port wire " + std::to_string(w));
        is_port[(size_t)w] = 1;
    }

    const int m = (int)gens.size();
    const int n_A = (int)port_wires.size();
    const int n_B = n - n_A;

    if (n == 0 || m == 0) {
        PortRanks result;
        result.rank_S = 0;
        result.rank_A = 0;
        result.rank_B = 0;
        result.n_B    = n_B;
        result.ok     = (0 == n_B);
        result.clifford_factorizes = true;
        return result;
    }

    const int W = (n + 63) >> 6;
    const uint64_t last_mask = (n & 63) ? ((1ull << (n & 63)) - 1ull) : ~0ull;
    std::vector<uint64_t> a_mask((size_t)W, 0), b_mask((size_t)W, 0);
    for (int w : port_wires) a_mask[(size_t)(w >> 6)] |= 1ull << (w & 63);
    for (int w = 0; w < W; ++w) {
        const uint64_t valid = (w == W - 1) ? last_mask : ~0ull;
        b_mask[(size_t)w] = (~a_mask[(size_t)w]) & valid;
    }

    const int W2 = 2 * W;
    const int W4 = 4 * W;
    const int nbits2 = 64 * W2;

    // Pass 1: block elimination on [A_x, A_z | B_x, B_z] -> rank_A_block and rank_B.
    int rank_A_block = 0;
    int rank_B = 0;
    {
        std::vector<uint64_t> rows((size_t)m * (size_t)W4);
        std::vector<int> a_piv((size_t)nbits2, -1);
        std::vector<int> b_piv((size_t)nbits2, -1);
        for (int i = 0; i < m; ++i) {
            const Pauli& g = *gens[(size_t)i];
            uint64_t* r = rows.data() + (size_t)i * (size_t)W4;
            for (int w = 0; w < W; ++w) {
                r[w]          = g.x[(size_t)w] & a_mask[(size_t)w];
                r[W + w]      = g.z[(size_t)w] & a_mask[(size_t)w];
                r[W2 + w]     = g.x[(size_t)w] & b_mask[(size_t)w];
                r[W2 + W + w] = g.z[(size_t)w] & b_mask[(size_t)w];
            }
            bool placed_a = false;
            for (int w = 0; w < W2 && !placed_a; ++w) {
                while (r[w]) {
                    const int c = (w << 6) + __builtin_ctzll(r[w]);
                    const int pr = a_piv[(size_t)c];
                    if (pr < 0) {
                        a_piv[(size_t)c] = i;
                        ++rank_A_block;
                        placed_a = true;
                        break;
                    }
                    const uint64_t* p = rows.data() + (size_t)pr * (size_t)W4;
                    for (int u = w; u < W4; ++u) r[u] ^= p[u];
                }
            }
            if (placed_a) continue;
            // A-part is identically zero -> row lies in S ∩ P_B; reduce B-part.
            uint64_t* rb = r + W2;
            bool placed_b = false;
            for (int w = 0; w < W2 && !placed_b; ++w) {
                while (rb[w]) {
                    const int c = (w << 6) + __builtin_ctzll(rb[w]);
                    const int pr = b_piv[(size_t)c];
                    if (pr < 0) {
                        b_piv[(size_t)c] = i;
                        ++rank_B;
                        placed_b = true;
                        break;
                    }
                    const uint64_t* pb = rows.data() + (size_t)pr * (size_t)W4 + W2;
                    for (int u = w; u < W2; ++u) rb[u] ^= pb[u];
                }
            }
        }
    }
    const int rank_S = rank_A_block + rank_B;

    // Pass 2: rank_B_block = rank(proj_B(S)), giving rank_A = rank_S - rank_B_block.
    int rank_B_block = 0;
    if (n_B > 0) {
        std::vector<uint64_t> brows((size_t)m * (size_t)W2);
        std::vector<int> b2_piv((size_t)nbits2, -1);
        for (int i = 0; i < m; ++i) {
            const Pauli& g = *gens[(size_t)i];
            uint64_t* r = brows.data() + (size_t)i * (size_t)W2;
            for (int w = 0; w < W; ++w) {
                r[w]     = g.x[(size_t)w] & b_mask[(size_t)w];
                r[W + w] = g.z[(size_t)w] & b_mask[(size_t)w];
            }
            bool placed = false;
            for (int w = 0; w < W2 && !placed; ++w) {
                while (r[w]) {
                    const int c = (w << 6) + __builtin_ctzll(r[w]);
                    const int pr = b2_piv[(size_t)c];
                    if (pr < 0) {
                        b2_piv[(size_t)c] = i;
                        ++rank_B_block;
                        placed = true;
                        break;
                    }
                    const uint64_t* p = brows.data() + (size_t)pr * (size_t)W2;
                    for (int u = w; u < W2; ++u) r[u] ^= p[u];
                }
            }
        }
    }
    const int rank_A = rank_S - rank_B_block;

    PortRanks result;
    result.rank_S = rank_S;
    result.rank_A = rank_A;
    result.rank_B = rank_B;
    result.n_B    = n_B;
    result.ok     = (rank_B == n_B);
    result.clifford_factorizes = (rank_A + rank_B == rank_S);

    // Straddling witnesses: rows of row_reduce(M) that have support in BOTH
    // A-columns and B-columns. Only populated when !clifford_factorizes (cold path).
    if (!result.clifford_factorizes) {
        GF2Mat M(m, 2 * n);
        for (int i = 0; i < m; ++i) {
            const Pauli& g = *gens[(size_t)i];
            for (int w = 0; w < W; ++w) {
                const uint64_t valid = (w == W - 1) ? last_mask : ~0ull;
                for (uint64_t bits = g.x[(size_t)w] & valid; bits; bits &= bits - 1)
                    M.set1(i, (w << 6) + __builtin_ctzll(bits));
                for (uint64_t bits = g.z[(size_t)w] & valid; bits; bits &= bits - 1)
                    M.set1(i, n + (w << 6) + __builtin_ctzll(bits));
            }
        }
        GF2Mat R = row_reduce(M);
        for (int i = 0; i < R.rows; ++i) {
            bool has_a = false, has_b = false;
            for (int c = 0; c < 2 * n; ++c) {
                if (!R.get(i, c)) continue;
                const int wire = (c < n) ? c : (c - n);
                if (is_port[(size_t)wire]) has_a = true;
                else                       has_b = true;
                if (has_a && has_b) break;
            }
            if (has_a && has_b) result.straddling.push_back(i);
        }
    }

    return result;
}

}  // namespace

PortRanks port_ranks(const std::vector<Pauli>& gens, int n,
                     const std::vector<int>& port_wires) {
    std::vector<const Pauli*> ptrs;
    ptrs.reserve(gens.size());
    for (const Pauli& g : gens) ptrs.push_back(&g);
    return port_ranks_impl(ptrs, n, port_wires);
}

// ── Task 2: port_contract() ────────────────────────────────────────────────────────────────

PortVerdict port_contract(const FramedSuperposition& st, const std::vector<int>& port_wires) {
    PortVerdict v;
    v.port_wires = port_wires;
    v.k_port     = (int)st.free.size();

    // VACUOUS CASE: empty port — the contract does not apply.
    if (port_wires.empty()) {
        v.product = true;
        v.witness = "";
        return v;
    }

    const int n = st.n();
    const int W = (n + 63) >> 6;
    std::vector<uint8_t> is_free((size_t)(n > 0 ? n : 1), 0);
    for (int f : st.free)
        if (f >= 0 && f < n) is_free[(size_t)f] = 1;

    // Collect pointers to common stabilizer generators { st.U.Zrow[a] : a not in st.free }
    // (port_ranks ignores phases, so no Pauli copies needed) and simultaneously accumulate
    // per-wire anticommute pre-filter masks for single-qubit X / Y / Z expectations.
    const CliffordTableau& U = st.U.dense();
    std::vector<const Pauli*> gens;
    gens.reserve((size_t)(n - v.k_port));
    std::vector<uint64_t> any_x((size_t)W, 0), any_z((size_t)W, 0), any_xy_diff((size_t)W, 0);
    for (int a = 0; a < n; ++a) {
        if (is_free[(size_t)a]) continue;
        const Pauli& g = U.Zrow[(size_t)a];
        gens.push_back(&g);
        for (int w = 0; w < W; ++w) {
            any_x[(size_t)w]       |= g.x[(size_t)w];
            any_z[(size_t)w]       |= g.z[(size_t)w];
            any_xy_diff[(size_t)w] |= g.x[(size_t)w] ^ g.z[(size_t)w];
        }
    }

    PortRanks pr = port_ranks_impl(gens, n, port_wires);
    v.product = pr.ok;

    // Build the stabilized list: for each port wire, read exact single-qubit expectations.
    // A non-free stabilizer g_a with z_q=1 anticommutes with X_q => <X_q> = 0 identically
    // (likewise x_q!=z_q kills Y_q, x_q=1 kills Z_q), eliminating most expectation calls.
    if (v.product) {
        const double kTol = 1e-9;
        FramedScratch fs;
        struct Cand { int wire_idx; int q; uint8_t axis; };
        std::vector<Cand> cands;
        cands.reserve(port_wires.size());
        for (int wi = 0; wi < (int)port_wires.size(); ++wi) {
            const int q = port_wires[(size_t)wi];
            const int w = q >> 6;
            const uint64_t bit = 1ull << (q & 63);
            if (!(any_z[(size_t)w] & bit))       cands.push_back({wi, q, 0});  // X
            if (!(any_xy_diff[(size_t)w] & bit)) cands.push_back({wi, q, 1});  // Y
            if (!(any_x[(size_t)w] & bit))       cands.push_back({wi, q, 2});  // Z
        }
        if (!cands.empty()) {
            const bool batch_dual = !U.dual_valid() && cands.size() > 1;
            std::vector<uint8_t> matched(port_wires.size(), 0);
            if (batch_dual) {
                std::vector<Pauli> targets(cands.size());
                std::vector<const Pauli*> tptrs(cands.size());
                std::vector<Pauli> Qs(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    reset_pauli_inplace(targets[i], n);
                    const int q = cands[i].q;
                    const uint8_t ax = cands[i].axis;
                    if (ax == 0) { targets[i].setx(q); }
                    else if (ax == 1) { targets[i].setx(q); targets[i].setz(q); targets[i].phase = 1; }
                    else { targets[i].setz(q); }
                    tptrs[i] = &targets[i];
                }
                dual_image_rows_scan(U.Xrow, U.Zrow, n, tptrs.data(), (int)cands.size(), Qs.data(), fs.p.dscan);
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (matched[(size_t)cands[i].wire_idx]) continue;
                    const auto pr_e = framed_expectation_frame(st, Qs[i], fs);
                    const double ev = pr_e.first - pr_e.second;
                    if (std::abs(std::abs(ev) - 1.0) < kTol) {
                        v.stabilized.push_back({cands[i].q, cands[i].axis, ev < 0 ? uint8_t(1) : uint8_t(0)});
                        matched[(size_t)cands[i].wire_idx] = 1;
                    }
                }
            } else {
                Pauli P(n);
                for (const Cand& c : cands) {
                    if (matched[(size_t)c.wire_idx]) continue;
                    reset_pauli_inplace(P, n);
                    if (c.axis == 0) { P.setx(c.q); }
                    else if (c.axis == 1) { P.setx(c.q); P.setz(c.q); P.phase = 1; }
                    else { P.setz(c.q); }
                    const auto pr_e = framed_expectation(st, P, fs);
                    const double ev = pr_e.first - pr_e.second;
                    if (std::abs(std::abs(ev) - 1.0) < kTol) {
                        v.stabilized.push_back({c.q, c.axis, ev < 0 ? uint8_t(1) : uint8_t(0)});
                        matched[(size_t)c.wire_idx] = 1;
                    }
                }
            }
        }
    }

    // Build witness string for refusal cases.
    if (!v.product) {
        if (!pr.clifford_factorizes) {
            // Entanglement straddles the cut.
            std::string wlist = "{";
            for (size_t i = 0; i < port_wires.size(); ++i) {
                if (i) wlist += ",";
                wlist += std::to_string(port_wires[i]);
            }
            wlist += "}";
            int n_strad = (int)pr.straddling.size();
            v.witness = "port wires " + wlist + " are entangled with the rest (" +
                        std::to_string(n_strad) + " stabilizer generator" +
                        (n_strad == 1 ? "" : "s") + " straddle the cut)";
        } else {
            // B is not a stabilizer state.
            int k_B = pr.n_B - pr.rank_B;
            v.witness = "the rest is not a stabilizer state (k_B = " +
                        std::to_string(k_B) + "); measure those wires in a product basis "
                        "(twirled) before the boundary";
        }
    }

    return v;
}

}  // namespace qeccore
