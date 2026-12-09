// FramedSuperposition (implementation): the measurement/conjugation kernels first, the framed
// method surface (expectation / apply_clifford / measure_pauli*) after — one TU.
//
// Production extraction of the validated spike (was cpp/tests/test_lean_anticommuting.cpp). See
// qeccore/framed_superposition.hpp for the API contract and the lean tableau sampling design (internal
// design note, 2026-06-27) §3.4 (+§2 primitive) for the algorithm. The code below is moved verbatim
// from the spike (which was validated exact vs statevector chi=1..4 + statistical on real d5).

#include <atomic>
#include "qeccore/framed_superposition.hpp"
#include <cstddef>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "qeccore/pauli_kernels.hpp"   // shared single_pauli/pmul_into/conj_cx_inplace/dual_image_rows_scan/partner_hash_chi_min

namespace qeccore {

// pmul_into / conj_cx_inplace / reset_pauli_inplace / dual_image_rows_scan / single_pauli now live in
// qeccore/pauli_kernels.hpp (verified byte-identical to the former file-local copies; shared with the
// CanonicalStabSum oracle). mk_single's callers use single_pauli directly.

// ───────────────────────────── batched diagonal-Clifford conjugation ─────────────────────────
// One-pass conjugation of every forward row M = i^ph X^x Z^z by the diagonal Clifford
//   D = X^v · (∏ CZ_{c,t}) · (∏_q S^{a_q})           (applied to the state in that left-to-right
// order; conjugation M -> D M D† is gate-by-gate D_k…D_1 M D_1†…D_k†, i.e. the gates are applied
// in apply order S-powers, then CZ, then X^v — matching active_block's apply sequence).
//
// A diagonal Clifford fixes the X-content of M (S/Z/CZ/X all leave X bits invariant under
// conjugation), so:
//   * the S-power on q contributes (per gate-by-gate equivalence, derived in clifford_tableau.cpp):
//       if x_q:  z_q ^= (a_q & 1)   and   phase += a_q          [a_q=1:S a_q=2:Z a_q=3:S† all match]
//   * each CZ_{c,t} contributes (reads the FIXED x bits):
//       if x_c:  z_t ^= 1 ;  if x_t:  z_c ^= 1 ;  if (x_c & x_t):  phase += 2
//   * X^v on q contributes (reads the FINAL z bit, X conjugation: X Z X = -Z):
//       if z_q (after all the above):  phase += 2
// S-powers and CZ both only READ x (fixed) and WRITE z/phase, so they accumulate independently and
// the S-then-CZ order is irrelevant to the result; X^v reads the final z, so it is folded last.
// Each step's per-row arithmetic is the closed form the matching left_* gate applies to one row,
// so the accumulated result is bit-identical to the sequential left_* replay.
void conjugate_by_diag_clifford(CliffordTableau& U, const std::vector<uint8_t>& a,
                                const std::vector<std::pair<int, int>>& cz,
                                const std::vector<uint8_t>& v, FramedScratch& fs) {
    const int n = U.n;
    if (n == 0) return;
    FramedScratch::Diag& sd = fs.p.diag;
    ScratchUse use(sd.busy);
    // Pack the X^v mask once (read against each row's FINAL z; X^v word-parity = phase delta).
    const int W = (n + 63) / 64;
    std::vector<uint64_t>& vmask = sd.vmask; vmask.assign(W, 0);
    bool any_v = false;
    if (!v.empty())
        for (int q = 0; q < n; ++q) if (v[q]) { vmask[q >> 6] |= 1ull << (q & 63); any_v = true; }

    // Pack S-power bitmasks once: a_q in {0,1,2,3} = (a_q & 1) + 2*((a_q >> 1) & 1).
    // Word-parallel per row: z ^= x & a1_mask; phase += popcount(x & a1_mask) + 2*popcount(x & a2_mask).
    std::vector<uint64_t>& a1_mask = sd.a1_mask; a1_mask.assign(W, 0);
    std::vector<uint64_t>& a2_mask = sd.a2_mask; a2_mask.assign(W, 0);
    bool any_a1 = false, any_a2 = false;
    if (!a.empty()) {
        for (int q = 0; q < n; ++q) {
            const uint8_t aq = a[q] & 3;
            if (!aq) continue;
            const uint64_t bit = 1ull << (q & 63);
            if (aq & 1) { a1_mask[q >> 6] |= bit; any_a1 = true; }
            if (aq & 2) { a2_mask[q >> 6] |= bit; any_a2 = true; }
        }
    }

    // ── CZ network as a flat contiguous SYMMETRIC adjacency over GF(2), applied WORD-PARALLEL per row.
    const bool any_cz = !cz.empty();
    std::vector<uint64_t>& adj = sd.adj_flat;
    if (any_cz) {
        adj.assign((size_t)n * (size_t)W, 0);
        for (const auto& pr : cz) {
            const int c = pr.first, t = pr.second;
            adj[(size_t)c * (size_t)W + (size_t)(t >> 6)] ^= 1ull << (t & 63);
            adj[(size_t)t * (size_t)W + (size_t)(c >> 6)] ^= 1ull << (c & 63);
        }
    }

    const uint64_t* a1p = a1_mask.data();
    const uint64_t* a2p = a2_mask.data();
    const uint64_t* adjp = adj.data();
    const uint64_t* vp = vmask.data();
    auto conj_row = [&](Pauli& M) {
        uint64_t* mx = M.x.data();
        uint64_t* mz = M.z.data();
        // S-powers (word-parallel): z ^= x & a1; phase += popcount(x & a1) + 2*popcount(x & a2).
        if (any_a1 || any_a2) {
            int p1 = 0, p2 = 0;
            for (int w = 0; w < W; ++w) {
                const uint64_t xw = mx[w];
                if (!xw) continue;
                if (any_a1) {
                    const uint64_t m1 = xw & a1p[w];
                    mz[w] ^= m1;
                    p1 += __builtin_popcountll(m1);
                }
                if (any_a2) p2 += __builtin_popcountll(xw & a2p[w]);
            }
            M.phase = (M.phase + p1 + 2 * p2) & 3;
        }
        // CZ network (word-parallel): iterate set x-bits c, XOR neighbour mask into z, sum endpoints.
        if (any_cz) {
            int tsum = 0;
            for (int w = 0; w < W; ++w) {
                uint64_t bits = mx[w];
                if (!bits) continue;
                const int base = w << 6;
                do {
                    const int c = base + __builtin_ctzll(bits);
                    bits &= bits - 1;
                    const uint64_t* ac = adjp + (size_t)c * (size_t)W;
                    for (int u = 0; u < W; ++u) { mz[u] ^= ac[u]; tsum += __builtin_popcountll(ac[u] & mx[u]); }
                } while (bits);
            }
            if ((tsum >> 1) & 1) M.phase = (M.phase + 2) & 3;
        }
        // X^v: read the FINAL z bits (X Z X = -Z): phase += 2·popcount(v & z).
        if (any_v) {
            uint64_t s = 0;
            for (int w = 0; w < W; ++w) s ^= vp[w] & mz[w];
            if (__builtin_popcountll(s) & 1) M.phase = (M.phase + 2) & 3;
        }
    };
    for (auto& M : U.Xrow) conj_row(M);
    for (auto& M : U.Zrow) conj_row(M);
    U.invalidate_dual();   // the lean reduction reads forward rows only; dual rebuilt lazily if needed
}

void release_thread_state_scratch() { release_thread_scratch_slots(); }

// ───────────────────────────── from_css (the compile→sampling conversion point) ──────────────
FramedSuperposition FramedSuperposition::from_css(const CanonicalStabSum& s) {
    FramedSuperposition L(0);                 // U and eps are assigned below: no n-qubit placeholder frame
    L.U = s.U;                                // S2-T3: the Frame in its shape (compact + pending C): no expansion
    L.eps = s.eps;
    L.free = s.free;
    L.sync_alpha_k();
    auto& eb = L.entries();
    eb.resize(s.chi());
    for (int i = 0; i < s.chi(); ++i) {
        if (s.branches[i].sigma.size() != s.free.size())
            throw std::logic_error("from_css: branch sigma width != |free| (engine bug)");
        eb[i].first = pack_key(s.branches[i].sigma, "from_css");
        eb[i].second = s.branches[i].c;
    }
    return L;
}

FramedSuperposition FramedSuperposition::from_css(CanonicalStabSum&& s) {
    FramedSuperposition L(0);                 // U and eps are assigned below: no n-qubit placeholder frame
    L.U = std::move(s.U);                     // the Frame (shape, pending C, dual) changes hands: no copy, no expansion
    L.eps = s.eps;
    L.free = s.free;
    L.sync_alpha_k();
    auto& eb = L.entries();
    eb.resize(s.chi());
    for (int i = 0; i < s.chi(); ++i) {
        if (s.branches[i].sigma.size() != s.free.size())
            throw std::logic_error("from_css: branch sigma width != |free| (engine bug)");
        eb[i].first = pack_key(s.branches[i].sigma, "from_css");
        eb[i].second = s.branches[i].c;
    }
    s.branches.clear();                       // consumed: the source keeps no branch and no frame
    return L;
}

// ───────────────────────────── lean canonicalise (frame coords; tableau-only) ────────────────
void framed_canonicalise(FramedSuperposition& L) {
    FramedScratch fs;
    framed_canonicalise(L, fs);
}

void framed_canonicalise(FramedSuperposition& L, FramedScratch& fs) {
    int r = (int)L.free.size();
    int x = L.chi();
    if (r == 0 || x == 0) return;
    auto& brs = L.entries();
    const int xw = (x + 63) / 64;
    // χ-scaled scratch: r difference columns + ≤ r reduced columns + one residual, xw words each.
    FramedScratch::Canon& sc = fs.p.canon;
    ScratchUse use(sc.busy);
    std::vector<std::vector<uint64_t>>& col = sc.col;
    std::vector<std::vector<uint64_t>>& red = sc.red;
    std::vector<uint64_t>& resid = sc.resid;
    sc.charge.need((int64_t)(2 * r + 1) * (heap_chunk_bytes((int64_t)xw * 8) + 24),
                   "framed canonicalise scratch");
    col.assign(r, std::vector<uint64_t>(xw, 0));
    {
        // Key invariant: no entry carries a bit at or above k (shift_key masks; every writer is
        // clean). A Debug assert, not a release mask (S2b: no dead guards).
        for (int i = 1; i < x; ++i) {  // set bits of the difference only (others are no-ops)
            assert(((brs[i].first ^ brs[0].first) & ~key_low_mask(r)) == 0);
            for (AmpKey b = brs[i].first ^ brs[0].first; b; b &= b - 1)
                col[__builtin_ctzll(b)][i >> 6] |= 1ull << (i & 63);
        }
    }

    std::vector<int>& pivot_cols = sc.pivot_cols; pivot_cols.clear();
    red.clear();
    std::vector<std::vector<uint8_t>>& comp = sc.comp; comp.clear();
    std::vector<uint8_t>& expand = sc.expand;
    bool rows_edited = false;
    auto lead_bit = [&](const std::vector<uint64_t>& v) {
        for (int w = 0; w < xw; ++w) if (v[w]) return (w << 6) + __builtin_ctzll(v[w]);
        return -1;
    };
    for (int c = 0; c < r; ++c) {
        bool varying = false;
        for (int w = 0; w < xw; ++w) if (col[c][w]) { varying = true; break; }
        if (!varying) continue;
        resid = col[c];
        expand.assign(pivot_cols.size(), 0);
        for (size_t k = 0; k < pivot_cols.size(); ++k) {
            const int lb = lead_bit(red[k]);
            if (lb >= 0 && ((resid[lb >> 6] >> (lb & 63)) & 1)) {
                for (int w = 0; w < xw; ++w) resid[w] ^= red[k][w];
                for (size_t t = 0; t < comp[k].size(); ++t) expand[t] = (uint8_t)(expand[t] ^ comp[k][t]);
            }
        }
        bool zero = true;
        for (int w = 0; w < xw; ++w) if (resid[w]) { zero = false; break; }
        if (!zero) {
            std::vector<uint8_t> cc(pivot_cols.size() + 1, 0);
            for (size_t t = 0; t < expand.size(); ++t) cc[t] = expand[t];
            cc[pivot_cols.size()] = 1;
            for (auto& v : comp) v.push_back(0);
            pivot_cols.push_back(c);
            red.push_back(resid);
            comp.push_back(std::move(cc));
        } else {
            rows_edited = true;
            CliffordTableau& T = L.U.dense();
            const int fc = L.free[c];
            const Pauli Xc = T.Xrow[fc];
            for (size_t k = 0; k < expand.size(); ++k) {
                if (!expand[k]) continue;
                const int p = pivot_cols[k];
                const int fp = L.free[p];
                pmul_into(T.Zrow[fc], T.Zrow[fp]);
                pmul_into(T.Xrow[fp], Xc);
                L.eps[fc] = (uint8_t)(L.eps[fc] ^ L.eps[fp]);
                for (auto& br : brs) br.first ^= (AmpKey)key_bit(br.first, p) << c;
            }
        }
    }
    if (rows_edited) L.U.dense().invalidate_dual();

    int rp = (int)pivot_cols.size();
    std::vector<uint8_t>& is_pivot = sc.is_pivot; is_pivot.assign(r, 0);
    for (int c2 : pivot_cols) is_pivot[c2] = 1;
    for (int col2 = 0; col2 < r; ++col2) {
        if (is_pivot[col2]) continue;
        if (key_bit(brs[0].first, col2)) L.eps[L.free[col2]] ^= 1;
    }
    for (int d = 0; d < rp; ++d) L.free[d] = L.free[pivot_cols[d]];
    L.free.resize(rp);
    for (auto& br : brs) {   // gather the pivot columns (ascending, pivot_cols[d] >= d) to 0..rp-1
        AmpKey nk = 0;
        for (int d = 0; d < rp; ++d) nk |= (AmpKey)key_bit(br.first, pivot_cols[d]) << d;
        br.first = nk;
    }
    L.sync_alpha_k();
}

// ───────────────────────────── LEAN PAULI EXPECTATION ────────────────────────────────────────
// Partner-lookup crossover chi for the Born pair-sums comes from the shared partner_hash_chi_min()
// in qeccore/pauli_kernels.hpp (same default 64 + QEC_PARTNER_HASH_MIN override) so the chi-gated
// scan/hash branch matches the oracle bit-for-bit.
namespace {

inline uint64_t hash_word_row(const uint64_t* row, int W) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)W;
    for (int w = 0; w < W; ++w) {
        uint64_t z = row[w] + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h ^= z ^ (z >> 31);
        h = (h << 13) | (h >> 51);
    }
    return h;
}

inline uint64_t hash_word_row_flip(const uint64_t* row, int W, int flip_w, uint64_t flip_m) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)W;
    for (int w = 0; w < W; ++w) {
        uint64_t v = (w == flip_w) ? (row[w] ^ flip_m) : row[w];
        uint64_t z = v + 0x9e3779b97f4a7c15ull;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        h ^= z ^ (z >> 31);
        h = (h << 13) | (h >> 51);
    }
    return h;
}

inline bool eq_word_row(const uint64_t* a, const uint64_t* b, int W) noexcept {
    for (int w = 0; w < W; ++w) if (a[w] != b[w]) return false;
    return true;
}

inline bool eq_word_row_flip(const uint64_t* a, const uint64_t* b, int W, int flip_w, uint64_t flip_m) noexcept {
    for (int w = 0; w < W; ++w) {
        uint64_t bv = (w == flip_w) ? (b[w] ^ flip_m) : b[w];
        if (a[w] != bv) return false;
    }
    return true;
}

// Case A's branch sum (Q Z-only with support on a free generator): lam_br = s0·(-1)^{parity(key & qmask)}.
std::pair<double, double> born_case_a_branches(const FramedSuperposition& L, int s0, AmpKey qmask) {
    double pp = 0.0;
    for (const auto& br : L.entries()) {
        const int dot = __builtin_popcountll(br.first & qmask) & 1;
        int lam = dot ? -s0 : s0;
        if (lam == +1) pp += std::norm(br.second);
    }
    if (pp < 0) pp = 0;
    if (pp > 1) pp = 1;
    return {pp, 1.0 - pp};
}

// The Born evaluation on the lean fields (eps/free/branches/chi; it mirrored the former affine
// born_from_conjugated, deleted at bloat-cut B1).
// Same Case A / Case B split, same packed synd build, same chi-gated scan-vs-hash partner pairing,
// same i-ascending `expt` accumulation, same ipow table — so the float result is bit-identical.
std::pair<double, double> framed_born_from_conjugated(const FramedSuperposition& L, const Pauli& Q,
                                                      FramedScratch& fs) {
    const int N = L.n();
    const int W = (N + 63) / 64;
    bool anyx = false;
    for (int w = 0; w < W; ++w) if (Q.x[w]) { anyx = true; break; }

    if (!anyx) {
        // Case A. Q = i^{Q.phase} Z^{q_z}; s0 = i^{Q.phase}·∏_{a:q_z[a]}(-1)^{eps[a]} ∈ {±1}.
        int s0 = ((Q.phase & 3) == 2) ? -1 : 1;
        for (int a = 0; a < N; ++a) if (Q.zbit(a) && L.eps[a]) s0 = -s0;
        // Stabiliser-observable sub-case: Q.z has NO support on any FREE generator. Then lam_br = s0
        // for EVERY branch, so ⟨P⟩ = s0·Σnorm(c_br) = s0 EXACTLY (±1). Return the exact result with
        // no float accumulation (the branch coeffs carry ~1e-15 collapse drift) so the downstream
        // forced-conditional gate reads an exact hard bit. (Support on NON-free generators only
        // flips s0's sign via eps, already folded above.)
        bool free_support = false;
        for (int d = 0; d < (int)L.free.size(); ++d)
            if (Q.zbit(L.free[d])) { free_support = true; break; }
        if (!free_support)
            return (s0 == +1) ? std::pair<double, double>{1.0, 0.0}
                              : std::pair<double, double>{0.0, 1.0};
        AmpKey qmask = 0;   // bit d set iff Q has Z on free[d]: dot = parity(key & qmask)
        for (int d = 0; d < (int)L.free.size(); ++d) if (Q.zbit(L.free[d])) qmask |= AmpKey(1) << d;
        return born_case_a_branches(L, s0, qmask);
    }

    // Case B: build the packed per-branch sign vectors (bit a of row i = synd[i][a]).
    const int x = L.chi();
    const auto& brs = L.entries();
    // χ-scaled scratch: x packed sign rows (+ the partner hash at large χ).
    FramedScratch::Born& sc = fs.p.born;
    ScratchUse use(sc.busy);
    std::vector<uint64_t>& synd_pk = sc.synd_pk;
    std::vector<int32_t>& sig_slots = sc.sig_slots;
    sc.charge.need((int64_t)x * (8 * (int64_t)W +
                   (x < partner_hash_chi_min() ? 0 : partner_hash_bytes_per_entry(8 * W))),
                   "framed Born-probability scratch");
    std::vector<uint64_t>& eps_pk = sc.eps_pk; eps_pk.assign(W, 0);
    for (int a = 0; a < N; ++a) if (L.eps[a]) eps_pk[a >> 6] |= 1ull << (a & 63);
    synd_pk.resize((size_t)x * W);
    for (int i = 0; i < x; ++i) {
        uint64_t* row = synd_pk.data() + (size_t)i * W;
        for (int w = 0; w < W; ++w) row[w] = eps_pk[w];
        assert((brs[i].first & ~key_low_mask((int)L.free.size())) == 0);   // key invariant (Debug)
        for (AmpKey b = brs[i].first; b; b &= b - 1) {   // set bits only
            const int f = L.free[__builtin_ctzll(b)];
            row[f >> 6] ^= 1ull << (f & 63);
        }
    }
    static const std::complex<double> Iunit(0, 1);
    static const std::complex<double> ipow[4] = {
        std::pow(Iunit, 0.0), std::pow(Iunit, 1.0), std::pow(Iunit, 2.0), std::pow(Iunit, 3.0)};
    std::vector<uint64_t>& tgt = sc.tgt; tgt.resize(W);
    std::complex<double> expt(0, 0);
    if (x < partner_hash_chi_min()) {
        for (int i = 0; i < x; ++i) {
            const uint64_t* si = synd_pk.data() + (size_t)i * W;
            for (int w = 0; w < W; ++w) tgt[w] = si[w] ^ Q.x[w];      // partner signature of i
            for (int j = 0; j < x; ++j) {
                const uint64_t* sj = synd_pk.data() + (size_t)j * W;
                bool match = true;
                for (int w = 0; w < W; ++w) if (sj[w] != tgt[w]) { match = false; break; }
                if (!match) continue;
                int par = 0;
                for (int w = 0; w < W; ++w) par += __builtin_popcountll(Q.z[w] & sj[w]);
                expt += std::conj(brs[i].second) * brs[j].second
                        * ipow[(Q.phase + 2 * (par & 1)) & 3];
            }
        }
    } else {
        size_t cap = 4;
        while (cap < (size_t)x * 2) cap <<= 1;
        const size_t mask = cap - 1;
        sig_slots.assign(cap, -1);
        for (int j = 0; j < x; ++j) {
            const uint64_t* sj = synd_pk.data() + (size_t)j * W;
            size_t slot = (size_t)hash_word_row(sj, W) & mask;
            for (;;) {
                const int32_t cur = sig_slots[slot];
                if (cur < 0) { sig_slots[slot] = j; break; }
                if (eq_word_row(synd_pk.data() + (size_t)cur * W, sj, W)) break;   // emplace keeps first
                slot = (slot + 1) & mask;
            }
        }
        for (int i = 0; i < x; ++i) {
            const uint64_t* si = synd_pk.data() + (size_t)i * W;
            for (int w = 0; w < W; ++w) tgt[w] = si[w] ^ Q.x[w];      // partner signature of i
            size_t slot = (size_t)hash_word_row(tgt.data(), W) & mask;
            int j = -1;
            for (;;) {
                const int32_t cur = sig_slots[slot];
                if (cur < 0) break;
                if (eq_word_row(synd_pk.data() + (size_t)cur * W, tgt.data(), W)) { j = cur; break; }
                slot = (slot + 1) & mask;
            }
            if (j < 0) continue;                                      // no partner: term vanishes
            const uint64_t* sj = synd_pk.data() + (size_t)j * W;
            int par = 0;
            for (int w = 0; w < W; ++w) par += __builtin_popcountll(Q.z[w] & sj[w]);
            expt += std::conj(brs[i].second) * brs[j].second
                    * ipow[(Q.phase + 2 * (par & 1)) & 3];
        }
    }
    double pp = 0.5 * (1.0 + std::real(expt));
    if (pp < 0) pp = 0;
    if (pp > 1) pp = 1;
    return {pp, 1.0 - pp};
}

// The same Born pair for Q given by support (QW-E D1): Case A reads only Q's Z support and the free
// generators, O(|Q| + |free| log |Q|) instead of O(n) bit tests; the same s0 sign, the same qmask and the
// same branch sum, so the result is bit-identical. Case B (X support) is O(chi·W) anyway: the dense routine.
std::pair<double, double> framed_born_from_conjugated(const FramedSuperposition& L, const SparsePauli& Q,
                                                      FramedScratch& fs) {
    if (!Q.x.empty()) return framed_born_from_conjugated(L, to_dense(Q), fs);
    int s0 = ((Q.phase & 3) == 2) ? -1 : 1;
    for (const int32_t a : Q.z) if (L.eps[(size_t)a]) s0 = -s0;
    bool free_support = false;
    AmpKey qmask = 0;
    for (int d = 0; d < (int)L.free.size(); ++d)
        if (std::binary_search(Q.z.begin(), Q.z.end(), (int32_t)L.free[d])) { free_support = true; qmask |= AmpKey(1) << d; }
    if (!free_support)   // no support on a free generator: the exact +-1, as in the dense routine
        return (s0 == +1) ? std::pair<double, double>{1.0, 0.0}
                          : std::pair<double, double>{0.0, 1.0};
    return born_case_a_branches(L, s0, qmask);
}

// rs-audit B1 (GATES p7, test_state_budget): aedf8c5's case-(b) expectation / born_p1 / measure_pauli cloned alpha
// into a budget-charged beta (sizeof(entry) per entry) for the call. 3632e62's fused dense kernels allocate no clone
// (their transient scratch, at most 17 B per entry and none when y == 0, is plain heap), which took that charge, and
// with it the budget refusal, away. The call charges the clone's bytes for its duration: the budget refuses exactly
// where aedf8c5 did, and the fused kernels' scratch is counted inside the charge.
StateBudgetTicket clone_room_ticket(const DenseAmplitudes& a) {
    return StateBudgetTicket(StateAllocator<DenseAmplitudes::Entry>::bytes_for(a.b_.size()), "chi-scaled state storage");
}
}  // namespace

std::pair<double, double> framed_expectation(const FramedSuperposition& L, const Pauli& P, FramedScratch& fs) {
    // Q = U†PU: cached inverse rows when the dual is valid (conjugate, O(weight)); else the forward
    // rows (dual_image, O(n²)) — never force a dual rebuild. Both give the same unique Q, so the
    // result matches born_probabilities bit-for-bit (same Q feeds the identical Born math below).
    // S2-T4b: Frame::inverse_image — today's expression on an expanded frame, the compact query otherwise (no expansion)
    Pauli Q = L.U.inverse_image(P);
    return framed_born_from_conjugated(L, Q, fs);
}
std::pair<double, double> framed_expectation_frame(const FramedSuperposition& L, const Pauli& Q, FramedScratch& fs) {
    return framed_born_from_conjugated(L, Q, fs);
}
std::pair<double, double> framed_expectation_frame(const FramedSuperposition& L, const SparsePauli& Q, FramedScratch& fs) {
    return framed_born_from_conjugated(L, Q, fs);
}
std::pair<double, double> framed_expectation_frame(const FramedSuperposition& L, const SparsePauli& Q) {
    FramedScratch fs;
    return framed_expectation_frame(L, Q, fs);
}
std::pair<double, double> framed_expectation(const FramedSuperposition& L, const Pauli& P) {
    FramedScratch fs;
    return framed_expectation(L, P, fs);
}
std::pair<double, double> framed_expectation_frame(const FramedSuperposition& L, const Pauli& Q) {
    FramedScratch fs;
    return framed_expectation_frame(L, Q, fs);
}

// ───────────────────── Compile-time bare-state certification API (Task 1) ─────────────────────
std::vector<Pauli> FramedSuperposition::certified_stabilizers() const {
    const int N = n();
    if (!U.expanded() || !U.gates().empty()) {
        // S2-T4b: a compact frame (or pending gates) is never expanded here: the same rows (I3), sign folded, by one
        // sparse sweep (Frame::certified_rows), each made dense as it is handed over.
        std::vector<SparsePauli> rows = U.certified_rows(free, &eps);
        std::vector<Pauli> gens;
        gens.reserve(rows.size());
        for (SparsePauli& r : rows) { gens.push_back(to_dense(r)); std::vector<int32_t>().swap(r.x); std::vector<int32_t>().swap(r.z); }
        return gens;
    }
    std::vector<uint8_t> is_free((size_t)(N > 0 ? N : 1), 0);
    for (int f : free)
        if (f >= 0 && f < N) is_free[(size_t)f] = 1;
    std::vector<Pauli> gens;
    gens.reserve((size_t)(N - k()));
    for (int a = 0; a < N; ++a) {
        if (is_free[(size_t)a]) continue;
        // g_a = U Z_a U† = Zrow[a]; the +1 stabiliser of |psi> is (-1)^{eps[a]}·g_a (eps carries the
        // reference sign g_a|ref> = (-1)^{eps[a]}|ref>, and g_a passes through the magic superposition
        // because a∉free ⇒ g_a commutes with every Xrow[free[d]]). Fold (-1)^{eps} into the phase.
        Pauli g = U.dense().Zrow[a];
        if (eps[a]) g.phase = (g.phase + 2) & 3;   // ×(-1) = ×i²
        gens.push_back(std::move(g));
    }
    return gens;
}

std::vector<SparsePauli> FramedSuperposition::certified_stabilizers_sparse() const {
    // S2-T5 + S2-T4b: a compact frame (or pending gates) hands over its sparse sweep directly (never expanded, no
    // dense copy); an expanded frame reads its rows, made sparse one at a time.
    if (!U.expanded() || !U.gates().empty()) return U.certified_rows(free, &eps);
    const int N = n();
    std::vector<uint8_t> is_free((size_t)(N > 0 ? N : 1), 0);
    for (int f : free)
        if (f >= 0 && f < N) is_free[(size_t)f] = 1;
    std::vector<SparsePauli> gens;
    gens.reserve((size_t)(N - k()));
    for (int a = 0; a < N; ++a) {
        if (is_free[(size_t)a]) continue;
        gens.push_back(from_dense(U.dense().Zrow[a]));   // certified_stabilizers()' g_a, its phase folded the same way
        if (eps[a]) gens.back().phase = (gens.back().phase + 2) & 3;
    }
    return gens;
}

std::complex<double> FramedSuperposition::pauli_expectation(const Pauli& P) const {
    // Hermitian canonical H(x,z) = i^{x·z} X^x Z^z; <H> = p+ − p− is exact (real) via the reused
    // framed_expectation engine. P = i^{(P.phase − x·z) mod 4}·H ⇒ <P> = i^{(P.phase − x·z) mod 4}·<H>.
    const int d = P.xz_overlap() & 3;
    Pauli H = P;
    H.phase = d;
    const std::pair<double, double> pr = framed_expectation(*this, H);
    const double h = pr.first - pr.second;                  // <H> ∈ [-1,1]
    static const std::complex<double> I4[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    const int ph = (((P.phase - d) % 4) + 4) % 4;
    return I4[ph] * h;
}

// ───────────────────────────── THE LEAN ANTICOMMUTING MEASUREMENT ────────────────────────────
// J-b1 P9a: the pivot-row choices of framed_measure_anticommuting_general that the read's pattern alone would not make.
std::atomic<long> g_pivot_nonpattern_{0};
long framed_pivot_nonpattern_count() { return g_pivot_nonpattern_.load(std::memory_order_relaxed); }

int framed_measure_anticommuting(FramedSuperposition& L, int pauli, int q, const Pauli& P,
                               const std::vector<int>& A, double u, FramedScratch& fs) {
    // Single-qubit lab read: conjugate via the cached inverse (O(n)) and delegate. labP = P (built
    // here identically to the old in-body labP from pauli/q), Q = U† P U.
    Pauli Q = L.U.dense().conjugate_single(pauli, q);
    return framed_measure_anticommuting_general(L, P, Q, A, u, fs);
}

int framed_measure_anticommuting_general(FramedSuperposition& L, const Pauli& P, const Pauli& Q,
                                       const std::vector<int>& A, double u, FramedScratch& fs) {
    const int N = L.n();
    const int x = L.chi();
    const auto& brs = L.entries();
    const int W = (N + 63) / 64;

    // χ-scaled scratch of this measurement, charged as one high-water estimate BEFORE anything
    // (state or scratch) is touched, so a budget refusal leaves L unchanged.
    using Surv = FramedSurvivor;
    FramedScratch::Fmag& sc = fs.p.fmag;
    ScratchUse use(sc.busy);
    std::vector<uint64_t>& synd_pk = sc.synd_pk;
    std::vector<uint64_t>& post_pk = sc.post_pk;
    std::vector<uint64_t>& fsynd = sc.fsynd;
    std::vector<uint64_t>& fsyndT = sc.fsyndT;
    std::vector<std::complex<double>>& c0 = sc.c0;
    std::vector<Pauli>& oW = sc.oW;
    std::vector<Pauli>& Wgs = sc.Wgs;
    std::vector<Pauli>& Qfs = sc.Qfs;
    std::vector<const Pauli*>& Wtg = sc.Wtg;
    std::vector<Pauli>& gen = sc.gen;
    std::vector<Pauli>& gimg = sc.gimg;
    std::vector<const Pauli*>& gptr = sc.gptr;
    std::vector<int>& order = sc.order;
    std::vector<Surv>& surv = sc.surv;
    std::vector<std::vector<uint64_t>>& redcol = sc.redcol;
    std::vector<int32_t>& post_slots = sc.post_slots;
    {
        const int64_t pauli_b = (int64_t)sizeof(Pauli) + 2 * heap_chunk_bytes(8 * (int64_t)W);
        const int64_t per = 3 * 8 * (int64_t)W            // synd_pk, post_pk, fsynd rows
                          + 16 + 4 + (int64_t)sizeof(Surv) // c0, order, surv
                          + 3 * pauli_b + 8                // oW, Wgs, Qfs, Wtg
                          + 2 * (((int64_t)N + 7) / 8)     // fsyndT and redcol: N bits per branch
                          + (x < partner_hash_chi_min() ? 0 : partner_hash_bytes_per_entry(8 * W + 1));
        sc.charge.need((int64_t)x * per + (int64_t)N * (16 + 48), "framed measurement scratch");
    }

    std::vector<int>& free_pos = sc.free_pos; free_pos.assign(N, -1);
    for (int d = 0; d < (int)L.free.size(); ++d) free_pos[L.free[d]] = d;
    std::vector<uint64_t>& eps_pk = sc.eps_pk; eps_pk.assign(W, 0);
    for (int a = 0; a < N; ++a) if (L.eps[a]) eps_pk[a >> 6] |= 1ull << (a & 63);
    synd_pk.resize((size_t)x * W);
    for (int i = 0; i < x; ++i) {
        uint64_t* row = synd_pk.data() + (size_t)i * W;
        for (int w = 0; w < W; ++w) row[w] = eps_pk[w];
        assert((brs[i].first & ~key_low_mask((int)L.free.size())) == 0);   // key invariant (Debug)
        for (AmpKey b = brs[i].first; b; b &= b - 1) {   // set bits only
            const int f = L.free[__builtin_ctzll(b)];
            row[f >> 6] ^= 1ull << (f & 63);
        }
    }
    auto synd_bit = [&](int i, int a) -> uint64_t {
        return (synd_pk[(size_t)i * W + (a >> 6)] >> (a & 63)) & 1ull;
    };

    c0.resize(x);
    for (int i = 0; i < x; ++i) c0[i] = brs[i].second;

    oW.resize(x);
    for (int i = 0; i < x; ++i) {
        reset_pauli_inplace(oW[i], N);
        for (AmpKey b = brs[i].first; b; b &= b - 1)   // set bits, ascending d (key invariant asserted above)
            pmul_into(oW[i], L.U.dense().Xrow[L.free[__builtin_ctzll(b)]]);
    }
    // Every survivor word below is an ordered product of F+1 GENERATORS: oW[i] = the product of the
    // free X rows (as they are HERE, before the pivot fold rewrites them) over brs[i]'s key bits,
    // ascending d, times s_lab when it anticommutes with the read. Keep them, gen[F] = s_lab below.
    // (F+1 Paulis: frame-sized, not χ-scaled, so outside the χ-scaled charge above, like Qr / s_lab.)
    const int F = (int)L.free.size();
    gen.resize((size_t)F + 1);
    for (int d = 0; d < F; ++d) gen[(size_t)d] = L.U.dense().Xrow[L.free[d]];

    int p = -1;
    for (int a : A) if (free_pos[a] >= 0) {
        bool vary = false;
        for (int i = 1; i < x; ++i) if (synd_bit(i, a) != synd_bit(0, a)) { vary = true; break; }
        if (vary) { p = a; break; }
    }
    if (p < 0) for (int a : A) if (free_pos[a] >= 0) { p = a; break; }
    if (p < 0) p = A[0];
    {   // J-b1 P9a (design Lemma R1): the pivot row must be chosen by the read's PATTERN only (A and the free set).
        // The pattern rule is "the first free row of A, else A[0]"; a choice that differs (the amplitude-dependent
        // "varies" preference picked another row) is counted — the gate asserts 0 on the barrier reads.
        int pp = -1;
        for (int a : A) if (free_pos[a] >= 0) { pp = a; break; }
        if (pp < 0) pp = A[0];
        if (pp != p) g_pivot_nonpattern_.fetch_add(1, std::memory_order_relaxed);
    }

    Pauli s_lab = L.U.dense().Zrow[p];
    if (L.eps[p]) s_lab.phase = (s_lab.phase + 2) & 3;
    gen[(size_t)F] = s_lab;

    Pauli Qr = Q;
    {
        std::vector<uint64_t>& amask = sc.amask; amask.assign(W, 0);
        for (int a : A) if (a != p) amask[a >> 6] |= 1ull << (a & 63);
        for (int i = 0; i < x; ++i) {
            uint64_t* row = synd_pk.data() + (size_t)i * W;
            if ((row[p >> 6] >> (p & 63)) & 1ull)
                for (int w = 0; w < W; ++w) row[w] ^= amask[w];
        }
    }
    for (int a : A) {
        if (a == p) continue;
        pmul_into(L.U.dense().Zrow[a], L.U.dense().Zrow[p]);
        pmul_into(L.U.dense().Xrow[p], L.U.dense().Xrow[a]);
        conj_cx_inplace(Qr, p, a);
    }

    static const std::complex<double> Iunit(0, 1);
    std::complex<double> Iph = std::pow(Iunit, (double)(Qr.phase & 3));
    auto qz_par = [&](int j) {
        const uint64_t* row = synd_pk.data() + (size_t)j * W;
        int s = 0; for (int w = 0; w < W; ++w) s += __builtin_popcountll(Qr.z[w] & row[w]);
        return s & 1;
    };
    auto mu = [&](int j) -> std::complex<double> { return Iph * (double)(qz_par(j) ? -1 : 1); };

    post_pk.resize((size_t)x * W);
    for (int i = 0; i < x; ++i) {
        const uint64_t* src = synd_pk.data() + (size_t)i * W;
        uint64_t* dst = post_pk.data() + (size_t)i * W;
        for (int w = 0; w < W; ++w) dst[w] = src[w];
        dst[p >> 6] &= ~(1ull << (p & 63));
    }
    auto post_eq = [&](int i, int j) {
        const uint64_t* a = post_pk.data() + (size_t)i * W;
        const uint64_t* b = post_pk.data() + (size_t)j * W;
        for (int w = 0; w < W; ++w) if (a[w] != b[w]) return false;
        return true;
    };

    // Born pairing: branch i's partner is the UNIQUE j with the same post-key (pivot column
    // zeroed) and the OPPOSITE pivot bit — the framed rep keeps the full packed syndrome rows
    // distinct (distinct branch sigma keys map injectively onto synd rows; the amask rotation
    // above is a bit-p-conditioned XOR by a p-free mask, so it preserves distinctness), hence at
    // most one j per i. CHI-GATED (see partner_hash_chi_min, same crossover as the Born hash in
    // framed_born_from_conjugated and the oracle's measure Step-2 hash): small chi keeps the
    // O(chi^2 W) scan; large chi uses the O(chi W) (post-key, pivot-bit)->index hash. BOTH keep
    // the outer i ascending with exactly one partner term each, so `expt` accumulates in the
    // identical FP order — bit-for-bit identical either side of the crossover.
    std::complex<double> expt(0, 0);
    if (x < partner_hash_chi_min()) {
        for (int i = 0; i < x; ++i)
            for (int j = 0; j < x; ++j) {
                if (!post_eq(i, j)) continue;
                if (synd_bit(i, p) == synd_bit(j, p)) continue;
                expt += std::conj(brs[i].second) * brs[j].second * mu(j);
            }
    } else {
        // Key (post_pk[j], synd_bit(j, p)) is identical to synd_pk[j]; the partner of i
        // has the same post_pk and opposite bit p, i.e., synd_pk[i] with bit p flipped.
        size_t cap = 4;
        while (cap < (size_t)x * 2) cap <<= 1;
        const size_t mask = cap - 1;
        post_slots.assign(cap, -1);
        for (int j = 0; j < x; ++j) {
            const uint64_t* sj = synd_pk.data() + (size_t)j * W;
            size_t slot = (size_t)hash_word_row(sj, W) & mask;
            for (;;) {
                const int32_t cur = post_slots[slot];
                if (cur < 0) { post_slots[slot] = j; break; }
                const bool dup = eq_word_row(synd_pk.data() + (size_t)cur * W, sj, W);
                assert(!dup && "collapse pairing hash: duplicate (post-key,pivot) (non-canonical state)");
                if (dup) break;
                slot = (slot + 1) & mask;
            }
        }
        const int pw = p >> 6;
        const uint64_t pm_bit = 1ull << (p & 63);
        for (int i = 0; i < x; ++i) {
            const uint64_t* si = synd_pk.data() + (size_t)i * W;
            size_t slot = (size_t)hash_word_row_flip(si, W, pw, pm_bit) & mask;
            int j = -1;
            for (;;) {
                const int32_t cur = post_slots[slot];
                if (cur < 0) break;
                if (eq_word_row_flip(synd_pk.data() + (size_t)cur * W, si, W, pw, pm_bit)) { j = cur; break; }
                slot = (slot + 1) & mask;
            }
            if (j < 0) continue;                           // no partner: branch i is unpaired here
            expt += std::conj(brs[i].second) * brs[j].second * mu(j);
        }
    }
    double pp = 0.5 * (1.0 + std::real(expt));
    if (pp < 0) pp = 0;
    if (pp > 1) pp = 1;
    int m = (u < pp) ? +1 : -1;
    double pm = (m == +1) ? pp : (1.0 - pp);
    double inv = (pm > 0) ? 1.0 / std::sqrt(pm) : 0.0;

    order.resize(x);
    for (int i = 0; i < x; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int i, int j) {
        const uint64_t* a = post_pk.data() + (size_t)i * W;
        const uint64_t* b = post_pk.data() + (size_t)j * W;
        for (int w = 0; w < W; ++w) if (a[w] != b[w]) {
            const int t = __builtin_ctzll(a[w] ^ b[w]);
            return ((a[w] >> t) & 1ull) == 0;
        }
        return false;
    });
    const double inv_sqrt2 = 1.0 / std::sqrt(2.0);
    surv.clear();
    for (int beg = 0; beg < x; ) {
        int end = beg + 1;
        while (end < x && post_eq(order[beg], order[end])) ++end;
        int w0 = -1, w1 = -1;
        for (int t = beg; t < end; ++t) { const int i = order[t]; if (synd_bit(i, p)) w1 = i; else w0 = i; }
        beg = end;
        if (w0 >= 0 && w1 >= 0) {
            std::complex<double> nu = inv_sqrt2 * (c0[w0] + (double)m * std::conj(mu(w0)) * c0[w1]) * inv;
            if (std::abs(nu) < 1e-12) continue;
            surv.push_back({nu, w0});
        } else {
            int w = (w0 >= 0) ? w0 : w1;
            std::complex<double> nu = inv_sqrt2 * c0[w] * inv;
            if (std::abs(nu) < 1e-12) continue;
            surv.push_back({nu, w});
        }
    }

    CliffordTableau& T = L.U.dense();
    Pauli newpiv = P;
    if (m == -1) newpiv.phase = (newpiv.phase + 2) & 3;
    Pauli new_dp = T.Zrow[p];
    T.Zrow[p] = newpiv;
    {
        // For every a != p, Xrow[a] was unchanged by the pivot-fold CX(p, a), and Qr.zbit(a)
        // is unchanged by conj_cx_inplace(Qr, p, a) — so Qr.zbit(a) == anticommute_bit(Xrow[a], P).
        const uint64_t last_mask = (N & 63) ? ((1ull << (N & 63)) - 1ull) : ~0ull;
        for (int w = 0; w < W; ++w) {
            uint64_t bits = Qr.z[w] & ((w == W - 1) ? last_mask : ~0ull);
            while (bits) {
                const int a = (w << 6) + __builtin_ctzll(bits);
                bits &= bits - 1;
                if (a != p) pmul_into(T.Xrow[a], new_dp);
            }
        }
    }
    T.Xrow[p] = new_dp;
    T.invalidate_dual();

    const int xs = (int)surv.size();
    if (xs == 0) {
        L.entries().clear(); L.free.clear(); L.sync_alpha_k(); L.eps.assign(N, 0);
        return m;
    }
    fsynd.assign((size_t)xs * W, 0);
    for (int g = 0; g < xs; ++g) {
        const uint64_t* src = synd_pk.data() + (size_t)surv[g].rep * W;
        uint64_t* dst = fsynd.data() + (size_t)g * W;
        for (int w = 0; w < W; ++w) dst[w] = src[w];
        dst[p >> 6] &= ~(1ull << (p & 63));
    }
    auto fbit = [&](int g, int a) -> uint64_t {
        return (fsynd[(size_t)g * W + (a >> 6)] >> (a & 63)) & 1ull;
    };

    {
        const int gw = (xs + 63) >> 6;
        fsyndT.assign((size_t)N * gw, 0);
        for (int g = 0; g < xs; ++g)
            for (int a = 0; a < N; ++a)
                if (fbit(g, a)) fsyndT[(size_t)a * gw + (g >> 6)] |= 1ull << (g & 63);
        std::vector<uint64_t>& onesg = sc.onesg; onesg.assign(gw, ~0ull);
        if (xs & 63) onesg[gw - 1] = (1ull << (xs & 63)) - 1;
        std::vector<int>& basis = sc.basis; basis.clear();
        redcol.clear();
        std::vector<std::vector<uint8_t>>& comp = sc.comp; comp.clear();
        size_t nb = 0;
        std::vector<uint64_t>& ecol = sc.ecol;
        std::vector<uint64_t>& resid = sc.resid;
        ecol.resize(gw); resid.resize(gw);
        std::vector<uint8_t>& expand = sc.expand;
        for (int a = 0; a < N; ++a) {
            const uint64_t* ta = fsyndT.data() + (size_t)a * gw;
            const uint64_t b0 = ta[0] & 1ull;
            for (int w = 0; w < gw; ++w) ecol[w] = ta[w] ^ (b0 ? onesg[w] : 0ull);
            bool allzero = true; for (int w = 0; w < gw; ++w) if (ecol[w]) { allzero = false; break; }
            if (allzero) continue;
            resid = ecol;
            expand.assign(nb, 0);
            for (size_t bi = 0; bi < nb; ++bi) {
                const std::vector<uint64_t>& rc = redcol[bi];
                int pr = -1;
                for (int w = 0; w < gw; ++w) if (rc[w]) { pr = (w << 6) + __builtin_ctzll(rc[w]); break; }
                if (pr >= 0 && ((resid[pr >> 6] >> (pr & 63)) & 1ull)) {
                    for (int w = 0; w < gw; ++w) resid[w] ^= rc[w];
                    for (size_t k = 0; k < comp[bi].size(); ++k) expand[k] ^= comp[bi][k];
                }
            }
            bool rz = true; for (int w = 0; w < gw; ++w) if (resid[w]) { rz = false; break; }
            if (rz) {
                Pauli dofa = L.U.dense().Xrow[a];
                for (size_t k = 0; k < expand.size(); ++k) if (expand[k]) {
                    int abase = basis[k];
                    pmul_into(L.U.dense().Zrow[a], L.U.dense().Zrow[abase]);
                    pmul_into(L.U.dense().Xrow[abase], dofa);
                    for (int g = 0; g < xs; ++g) {
                        uint64_t* row = fsynd.data() + (size_t)g * W;
                        row[a >> 6] ^= ((row[abase >> 6] >> (abase & 63)) & 1ull) << (a & 63);
                    }
                }
            } else {
                for (size_t bi = 0; bi < nb; ++bi) comp[bi].push_back(0);
                if (nb >= redcol.size()) { redcol.emplace_back(); comp.emplace_back(); }
                redcol[nb] = resid;
                std::vector<uint8_t>& cc = comp[nb]; cc.assign(nb + 1, 0); cc[nb] = 1;
                for (size_t k = 0; k < expand.size(); ++k) cc[k] = expand[k];
                basis.push_back(a);
                ++nb;
            }
        }
    }

    L.eps.assign(N, 0);
    for (int a = 0; a < N; ++a) L.eps[a] = (uint8_t)fbit(0, a);
    std::vector<uint64_t>& varies = sc.varies; varies.assign(W, 0);
    for (int g = 1; g < xs; ++g) {
        const uint64_t* rg = fsynd.data() + (size_t)g * W;
        for (int w = 0; w < W; ++w) varies[w] |= rg[w] ^ fsynd[w];
    }
    std::vector<int>& nfree = sc.nfree; nfree.clear();
    for (int w = 0; w < W; ++w) {
        uint64_t bits = varies[w]; const int base = w << 6;
        while (bits) { nfree.push_back(base + __builtin_ctzll(bits)); bits &= bits - 1; }
    }
    L.free = nfree;
    L.sync_alpha_k();

    std::vector<uint64_t>& epsn_pk = sc.epsn_pk; epsn_pk.assign(W, 0);
    for (int a = 0; a < N; ++a) if (L.eps[a]) epsn_pk[a >> 6] |= 1ull << (a & 63);
    const Pauli& labP = P;     // the standard lab Pauli of the read (single-qubit or general)
    static const std::complex<double> ipw[4] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
    // Survivor g's word W_g = oW[rep] · (s_lab if oW[rep] anticommutes with the read), and we need
    // its dual image Qf_g = U'† W_g U' under the post-measurement frame U'. Two exact routes:
    //  * xs ≤ F+1: scan the xs words themselves (one dual_image_rows_scan target per survivor);
    //  * xs > F+1: scan only the F+1 generators, then form each Qf_g as the SAME ordered product of
    //    generator images. P ↦ U'† P U' is a group automorphism of the Pauli group (phases
    //    included: U'†(AB)U' = (U'†AU')(U'†BU')), so the image of an ordered product is the ordered
    //    product of the images, and pmul_into tracks the product phase exactly in both. A Pauli's
    //    representation (bits + phase mod 4) is unique, so both routes give identical Qfs.
    // The second route costs O(F·N·W) for the scan plus O(xs·F·W) for the products, instead of
    // O(xs·N·W): χ ≫ F on deep superpositions (χ up to 2^F), where the per-survivor scan dominated
    // the read. The work meter keeps its per-survivor units either way (dual_image_scan_visits(N, xs)):
    // it is the deterministic cost model the work-sized battery sizes by (ref_compile.cpp
    // noiseless_invariants) and the tree-fail memo credits, so the battery is unchanged by the route.
    Qfs.resize(xs);
    if (xs <= F + 1) {
        Wgs.resize(xs);
        Wtg.resize(xs);
        for (int g = 0; g < xs; ++g) {
            Wgs[g] = oW[surv[g].rep];
            int ac = 0;
            for (int w = 0; w < W; ++w)
                ac += __builtin_popcountll(Wgs[g].x[w] & labP.z[w]) + __builtin_popcountll(Wgs[g].z[w] & labP.x[w]);
            if (ac & 1) pmul_into(Wgs[g], s_lab);
            Wtg[g] = &Wgs[g];
        }
        dual_image_rows_scan(L.U.dense().Xrow, L.U.dense().Zrow, N, Wtg.data(), xs, Qfs.data(), fs.p.dscan);
    } else {
        gimg.resize((size_t)F + 1);
        gptr.resize((size_t)F + 1);
        for (int d = 0; d <= F; ++d) gptr[(size_t)d] = &gen[(size_t)d];
        const uint64_t w0 = dual_image_work;
        dual_image_rows_scan(L.U.dense().Xrow, L.U.dense().Zrow, N, gptr.data(), F + 1, gimg.data(), fs.p.dscan);
        dual_image_work = w0 + dual_image_scan_visits(N, xs);   // per-survivor units (above)
        for (int g = 0; g < xs; ++g) {
            const int rep = surv[g].rep;
            Pauli& Qf = Qfs[g];
            reset_pauli_inplace(Qf, N);
            for (AmpKey b = brs[rep].first; b; b &= b - 1)   // oW[rep]'s factor order: ascending d
                pmul_into(Qf, gimg[(size_t)__builtin_ctzll(b)]);
            const Pauli& og = oW[rep];
            int ac = 0;
            for (int w = 0; w < W; ++w)
                ac += __builtin_popcountll(og.x[w] & labP.z[w]) + __builtin_popcountll(og.z[w] & labP.x[w]);
            if (ac & 1) pmul_into(Qf, gimg[(size_t)F]);
        }
    }
    // The new reference is survivor 0's branch state (eps ← fsynd row 0 above), NOT the projected
    // σ=0 state R0 = √2·Π_m|ref_old> the W_g act on: R0 = D_{x0}|ref_new> with x0 = Qfs[0].x
    // (= row-0 syndrome ⊕ R0's syndrome, the frame-X part of survivor 0's W). So branch g is
    //   W_g·R0 = W_g·D_{x0}|ref_new> = U·(Qf_g X^{x0})|eps> = i^{ph_g}(-1)^{z_g·(eps⊕x0)} D_{x_g⊕x0}|ref_new>:
    // label x_g ⊕ x0 (supported on nfree — the survivors' syndromes differ only there) and the sign
    // parity against eps ⊕ x0. x0 = 0 whenever survivor 0 is the σ=0 branch (the previous code's
    // implicit assumption): then this is exactly the old label/sign. Otherwise the old code dropped
    // x0 — a relative Pauli frame error D_{x0} on the post-measurement state (wrong signs on every
    // later read anticommuting with it; xtim audit finding G).
    // x0 = 0 (the common case) keeps the old arithmetic verbatim; otherwise fold x0 into the
    // sign mask once and XOR it into every label.
    const Pauli& Q0 = Qfs[0];
    bool x0_any = false;
    for (int w = 0; w < W; ++w) x0_any |= (Q0.x[w] != 0);
    if (x0_any)
        for (int w = 0; w < W; ++w) epsn_pk[w] ^= Q0.x[w];          // parity against eps ⊕ x0
    FramedSuperposition::EntryVec& nb = sc.entries; nb.clear();
    for (int g = 0; g < xs; ++g) {
        const Pauli& Qf = Qfs[g];
        AmpKey key = 0;
        if (!x0_any) {
            for (int d = 0; d < (int)nfree.size(); ++d) key |= (AmpKey)Qf.xbit(nfree[d]) << d;
        } else {
            for (int d = 0; d < (int)nfree.size(); ++d)
                key |= (AmpKey)(Qf.xbit(nfree[d]) ^ Q0.xbit(nfree[d])) << d;
        }
#ifndef NDEBUG
        {   // x_g ⊕ x0 must live on the new free set (else the branch is not representable)
            std::vector<uint8_t>& isnf = sc.isnf; isnf.assign(N, 0);
            for (int f : nfree) isnf[f] = 1;
            for (int a = 0; a < N; ++a) assert(isnf[a] || !(Qf.xbit(a) ^ (x0_any && Q0.xbit(a))));
        }
#endif
        int zs = 0; for (int w = 0; w < W; ++w) zs += __builtin_popcountll(Qf.z[w] & epsn_pk[w]);
        std::complex<double> gph = ipw[Qf.phase & 3];
        if (zs & 1) gph = -gph;
        nb.push_back(FramedSuperposition::Entry(key, surv[g].coeff * gph));
    }
    L.entries().swap(nb);
    framed_canonicalise(L, fs);   // restore Minimality (independent free set) for the post-measurement rep
    return m;
}

// ───────────────────────────── Case-A commuting split (shared by batch_measure + ref read) ────
// For a COMMUTING read with conjugate Qf (= U†PU, all X-bits zero), classify each branch by the
// read eigenvalue bit (0:+1, 1:-1) and return the +1/-1 branch weights in p0/p1. The chosen bit is
// returned as a convenience (b argument for callers that want the deterministic outcome). No state
// mutation. This is the exact eigenvalue column the affine measure_single Case A computes (s0 ·
// (-1)^{q_z·σ̃_i}), re-expressed on the lean fields.
static int framed_caseA_eig(const FramedSuperposition& L, const Pauli& Qf, double& p0, double& p1) {
    const int N = L.n();
    const auto& brs = L.entries();
    int zpar = 0; for (int a = 0; a < N; ++a) if (Qf.zbit(a) && L.eps[a]) zpar ^= 1;
    int base = (((Qf.phase & 3) == 2) ? 1 : 0) ^ zpar;
    AmpKey qmask = 0;   // bit d set iff Qf has Z on free[d]: sp = parity(key & qmask)
    for (int d = 0; d < (int)L.free.size(); ++d) if (Qf.zbit(L.free[d])) qmask |= AmpKey(1) << d;
    p0 = 0; p1 = 0;
    int firstbit = 0;
    for (int i = 0; i < L.chi(); ++i) {
        const int sp = __builtin_popcountll(brs[i].first & qmask) & 1;
        int b = base ^ sp;
        if (i == 0) firstbit = b;
        (b ? p1 : p0) += std::norm(brs[i].second);
    }
    return firstbit;
}

// Collapse a commuting Case-A read to the eigenvalue bit `bsel` (0:+1, 1:-1): keep the branches with
// that eigenvalue, renormalise, re-canonicalise. Shares the exact keep/renorm/canonicalise block
// the affine measure_single Case A (and batch_measure's inline split) use. Mutates L in place.
static void framed_split_to_outcome(FramedSuperposition& L, const Pauli& Qf, int bsel, FramedScratch& fs) {
    const int N = L.n();
    const auto& brs = L.entries();
    int zpar = 0; for (int a = 0; a < N; ++a) if (Qf.zbit(a) && L.eps[a]) zpar ^= 1;
    int base = (((Qf.phase & 3) == 2) ? 1 : 0) ^ zpar;
    AmpKey qmask = 0;   // bit d set iff Qf has Z on free[d]: sp = parity(key & qmask)
    for (int d = 0; d < (int)L.free.size(); ++d) if (Qf.zbit(L.free[d])) qmask |= AmpKey(1) << d;
    FramedSuperposition::EntryVec nb;
    for (int i = 0; i < L.chi(); ++i) {
        const int sp = __builtin_popcountll(brs[i].first & qmask) & 1;
        if ((base ^ sp) == bsel) nb.push_back(brs[i]);
    }
    double nrm = 0; for (auto& br : nb) nrm += std::norm(br.second);
    double s = nrm > 0 ? 1.0 / std::sqrt(nrm) : 1.0;
    for (auto& br : nb) br.second *= s;
    L.entries().swap(nb);
    framed_canonicalise(L, fs);
}

// ───────────────────────────── LEAN REFERENCE-COLLAPSE PRIMITIVE ──────────────────────────────
// Classify + collapse a single-qubit read at the u=0 reference. MUTATES L to the reference
// post-state. Reference convention:
//   out = (pp>1e-12) ? +1 : -1, i.e. m = (0 < pp) ? +1 : -1.
FramedRefRead framed_reference_read(FramedSuperposition& L, int pauli, int q, FramedScratch& fs) {
    return framed_reference_read_toward(L, pauli, q, 0, fs);
}

FramedRefRead framed_reference_read_toward(FramedSuperposition& L, int pauli, int q, int want,
                                           FramedScratch& fs) {
    const int N = L.n();
    FramedRefRead r;
    r.chi_pre = L.chi();
    Pauli P = single_pauli(pauli, q, N);
    // Compute Qf = U† P U ONCE and reuse for both Born probabilities and Case A/B collapse.
    Pauli Qf = L.U.inverse_image(P);
    auto pr = framed_born_from_conjugated(L, Qf, fs);
    r.pp = pr.first; r.pm = pr.second;
    r.is_coin = (r.pp > 1e-12 && r.pm > 1e-12);
    if (want == 0) r.out = (r.pp > 1e-12) ? +1 : -1;
    else           r.out = (r.pm > 1e-12) ? -1 : +1;
    bool caseB = false;
    const int W = (N + 63) / 64;
    for (int w = 0; w < W; ++w) if (Qf.x[w]) { caseB = true; break; }
    r.commuting = !caseB;
    if (caseB) {
        // Anticommuting collapse: m = (u < pp) ? +1 : -1, so u=0 selects +1 (the u=0 reference the
        // affine measure_single uses) and u=1 selects -1 (only reached when pm > 1e-12).
        std::vector<int> A;
        for (int a = 0; a < N; ++a) if (Qf.xbit(a)) A.push_back(a);
        int m = framed_measure_anticommuting_general(L, P, Qf, A, r.out == +1 ? 0.0 : 1.0, fs);
        (void)m;   // m == r.out by construction
    } else {
        // Commuting read. Deterministic (pp or pm ≈ 0): no state change. Coin (χ-discriminating):
        // keep the branches consistent with the reference outcome (bit 0:+1 / 1:-1).
        if (r.is_coin) {
            const int bsel = (r.out == +1) ? 0 : 1;
            framed_split_to_outcome(L, Qf, bsel, fs);
        }
    }
    return r;
}

// ───────────────────────────── BATCH measurement (commuting reads, no post-state) ────────────
// ── Batch-conjugate single-qubit reads: out[k] = U† P_{read k} U, all in ONE forward-row pass.
//    The reads are single-qubit, so this is dual_image_rows_scan over the SAME 2N forward rows for
//    every target — amortizing the row iteration that a per-read conjugate_single (O(n²) each on a
//    stale dual) re-pays |reads| times. Bit-identical to conjugate_single(reads[k]...) per read (same
//    forward-row decomposition + phase convention as dual_image). `Qs` is resized to reads.size().
static void batch_conjugate_reads(const FramedSuperposition& L,
                                  const std::vector<std::pair<int, int>>& reads,
                                  std::vector<Pauli>& Qs, FramedScratch& fs) {
    const int N = L.n();
    const size_t M = reads.size();
    Qs.resize(M);
    if (M == 0) return;
    FramedScratch::Conj& sc = fs.p.conj;
    ScratchUse use(sc.busy);
    std::vector<Pauli>& Tg = sc.Tg;   // single-qubit lab Paulis (targets)
    std::vector<const Pauli*>& Tp = sc.Tp;
    Tg.resize(M); Tp.resize(M);
    for (size_t k = 0; k < M; ++k) {
        reset_pauli_inplace(Tg[k], N);
        const int pauli = reads[k].first, q = reads[k].second;
        if (pauli == 0) Tg[k].setx(q);
        else if (pauli == 1) { Tg[k].setx(q); Tg[k].setz(q); Tg[k].phase = 1; }
        else Tg[k].setz(q);
        Tp[k] = &Tg[k];
    }
    dual_image_rows_scan(L.U.dense().Xrow, L.U.dense().Zrow, N, Tp.data(), (int)M, Qs.data(), fs.p.dscan);
}

// chi==1 batch, conjugates already computed (Qpre[k] = U† P_{read k} U). Shared by batch_chi1 and
// batch_measure's pass-2 (which precomputes conjugates in one forward pass). Behaviour-identical to
// the per-read conjugate_single form; only the conjugation source differs.
static void batch_chi1_pre(const FramedSuperposition& L, const std::vector<std::pair<int, int>>& reads,
                           const std::vector<Pauli>& Qpre, std::function<double()> rng,
                           std::vector<int>& out, FramedScratch& fs) {
    const int N = L.n(), W = (N + 63) / 64;
    FramedScratch::Chi1Pre& sc = fs.p.chi1pre;
    ScratchUse use(sc.busy);
    std::vector<uint64_t>& eps_pk = sc.eps_pk; eps_pk.assign(W, 0);
    for (int a = 0; a < N; ++a) if (L.eps[a]) eps_pk[a >> 6] |= 1ull << (a & 63);
    std::vector<MeasCoin>& coins = sc.coins; coins.clear();
    out.assign(reads.size(), 0);
    for (size_t k = 0; k < reads.size(); ++k) {
        Pauli acc = Qpre[k];
        int sign = 0;
        for (auto& c : coins)
            if ((acc.x[c.pivot >> 6] >> (c.pivot & 63)) & 1ull) { pmul_into(acc, c.Qc); sign ^= c.o; }
        int xnz = -1;
        for (int w = 0; w < W; ++w) if (acc.x[w]) { xnz = (w << 6) + __builtin_ctzll(acc.x[w]); break; }
        if (xnz < 0) {
            int zpar = 0; for (int w = 0; w < W; ++w) zpar += __builtin_popcountll(acc.z[w] & eps_pk[w]);
            int ob = (((acc.phase & 3) == 2) ? 1 : 0) ^ (zpar & 1) ^ sign;
            out[k] = ob;
        } else {
            int o = (rng() < 0.5) ? 0 : 1;
            out[k] = o ^ sign;
            coins.push_back({std::move(acc), xnz, o});
        }
    }
}

void batch_chi1(const FramedSuperposition& L, const std::vector<std::pair<int, int>>& reads,
                std::function<double()> rng, std::vector<int>& out, FramedScratch& fs) {
    FramedScratch::Chi1& sc = fs.p.chi1;
    ScratchUse use(sc.busy);
    std::vector<Pauli>& Qpre = sc.Qpre;
    batch_conjugate_reads(L, reads, Qpre, fs);
    batch_chi1_pre(L, reads, Qpre, rng, out, fs);
}

// COLUMN-form couple test — no conjugation needed. For a single-qubit read P_q, the conjugate
// Qf = U† P_q U has, on forward index b, an X-bit iff ⟨P_q, Zrow[b]⟩ and a Z-bit iff ⟨P_q, Xrow[b]⟩
//   (dual_image's α_b/β_b). For a single-qubit P_q the symplectic product ⟨P_q,R⟩ reads ONLY
//   column q of R: Z-read → R.xbit(q); X-read → R.zbit(q); Y-read → R.xbit(q)^R.zbit(q). So Qf
//   couples a free generator fa iff that column bit is set in Zrow[fa] OR Xrow[fa] — an O(|free|)
//   column lookup, NOT an O(n²) dual_image. Only the ONE picked read is then fully conjugated.
// Shared with the TreePlan extractor (framed_sampler.cpp) so its forced-collapse order matches
// batch_measure's Pass-1 by construction.
bool framed_read_couples_free(const FramedSuperposition& L, int pauli, int q) {
    auto sp_col = [](const Pauli& R, int pauli, int q) -> int {
        if (pauli == 2) return (int)R.xbit(q);                       // ⟨Z_q,R⟩ = R.x[q]
        if (pauli == 0) return (int)R.zbit(q);                       // ⟨X_q,R⟩ = R.z[q]
        return (int)R.xbit(q) ^ (int)R.zbit(q);                      // ⟨Y_q,R⟩ = R.x[q]^R.z[q]
    };
    for (int fa : L.free)
        if (sp_col(L.U.dense().Zrow[fa], pauli, q) || sp_col(L.U.dense().Xrow[fa], pauli, q)) return true;
    return false;
}

void batch_measure(FramedSuperposition& L, const std::vector<std::pair<int, int>>& reads,
                   std::function<double()> rng, std::vector<int>& out, FramedScratch& fs) {
    const int N = L.n(), W = (N + 63) / 64;
    FramedScratch::Bm& sc = fs.p.bm;
    ScratchUse use(sc.busy);
    out.assign(reads.size(), -1);
    while (L.chi() > 1) {
        int pick = -1; Pauli Qf;
        for (size_t k = 0; k < reads.size(); ++k) if (out[k] == -1) {
            if (framed_read_couples_free(L, reads[k].first, reads[k].second)) { pick = (int)k; break; }
        }
        if (pick >= 0) Qf = L.U.dense().conjugate_single(reads[pick].first, reads[pick].second);
        if (pick < 0) break;
        bool caseB = false; for (int w = 0; w < W; ++w) if (Qf.x[w]) { caseB = true; break; }
        if (!caseB) {
            double p0, p1;
            int b = framed_caseA_eig(L, Qf, p0, p1);
            double tot = p0 + p1, pr0 = tot > 0 ? p0 / tot : 0.5;
            int bsel = (rng() < pr0) ? 0 : 1;
            (void)b;
            framed_split_to_outcome(L, Qf, bsel, fs);
            out[pick] = bsel;
        } else {
            std::vector<int>& A = sc.A; A.clear();
            for (int a = 0; a < N; ++a) if (Qf.xbit(a)) A.push_back(a);
            Pauli P = single_pauli(reads[pick].first, reads[pick].second, N);
            int m = framed_measure_anticommuting_general(L, P, Qf, A, rng(), fs);
            out[pick] = (m == -1) ? 1 : 0;
        }
    }
    // Pass-2 (chi==1): the branch-independent remainder. batch_chi1 conjugates the remaining reads in
    // ONE batched forward pass (dual_image_rows_scan), not |rem| × O(n²) per-read conjugate_single.
    std::vector<std::pair<int, int>>& rem = sc.rem; rem.clear();
    std::vector<int>& remidx = sc.remidx; remidx.clear();
    for (size_t k = 0; k < reads.size(); ++k) if (out[k] == -1) { rem.push_back(reads[k]); remidx.push_back((int)k); }
    std::vector<int>& ro = sc.ro; batch_chi1(L, rem, rng, ro, fs);
    for (size_t j = 0; j < remidx.size(); ++j) out[remidx[j]] = ro[j];
}


// ═════════════════════════ the framed method surface (former framed_superposition.cpp TU) ═══

// [from_css lives in the kernels half of this TU — the compile→sampling conversion point: frame made current,
//  (U, eps, free) copied, branch (σ, c) pairs copied VERBATIM (order preserved, no dedup/prune).
//  The pre-merge FramedSuperposition::from_css routed through make_dense, which additionally
//  merged duplicate σ keys and dropped |c|<1e-15 entries; CanonicalStabSum branches are distinct,
//  and zero-coefficient entries contribute 0 to every container op, so the two agreed on all
//  production states. The verbatim copy is the byte-oracle-covered production semantics.]

// ── expectation ─────────────────────────────────────────────────────────────────────────────
// <P> = p₊ − p₋, expressed through the amplitude container ops. Derivation:
//
//   Q = U† P U. Each branch i carries the generator-sign syndrome synd[i][a] = eps[a] ⊕ σ_i over
//   the free positions (synd[i][free[d]] ^= σ_i[d]). The oracle Born sum pairs branches i,j with
//   synd[j] = synd[i] ⊕ Q.x and accumulates conj(c_i) c_j · i^{Q.phase + 2·(Q.z · synd[j])}.
//
//   Q.x can only be supported on free positions (else no partner exists → <P> = 0): Xa = { b :
//   Q.xbit(b) && b∉free } non-empty ⇒ return 0. On the free positions define
//       y[d]   = Q.xbit(free[d])      (partner XOR: σ_j = σ_i ⊕ y),
//       sgn[d] = Q.zbit(free[d]).
//   Split the parity Q.z·synd[j] = P0 ⊕ Σ_d sgn[d]·σ_j[d], with the branch-independent part
//       P0 = Σ_a Q.zbit(a)·eps[a]  (mod 2).
//   The container product β = shift_y( diag_{(-1)^sgn}( clone α ) ) — diagonal FIRST, then shift, so
//   β_x = (-1)^{Σ sgn·(x⊕y)} α_{x⊕y}; inner(α, β) then already carries BOTH the σ_j·sgn branch sign
//   and the shift, so the reindexing needs no extra Q.xz_overlap correction. Folding i^{Q.phase} and
//   the branch-independent (-1)^{P0}:
//       c = i^{Q.phase} · (-1)^{P0},
//       <P> = Re( c · inner(α, β) ) / ||α||².
//   (Dividing by ||α||² makes it robust to un-normalised coefficients; the oracle assumes ‖·‖=1.)
//   [NB: an earlier draft carried a spurious (-1)^{Q.xz_overlap()} term from a diag-AFTER-shift
//    ordering; the diag-then-shift order used below is correct — verified against the oracle.]
// First b < n with Q.xbit(b) and b ∉ free (−1 if none): the X-support of Q off the free set. `y` holds Q's X bits on
// the free set (bit d ⇔ Q.xbit(free[d])); they are cleared for the word scan and restored before returning, so Q is
// unchanged on return. Replaces an n-byte is_free table (TLC): same pivot, O(k + W).
namespace framed_detail {
int first_x_off_free(Pauli& Q, int n, const std::vector<int>& free, AmpKey y) {
    for (AmpKey b = y; b; b &= b - 1) { const int f = free[__builtin_ctzll(b)]; Q.x[f >> 6] &= ~(1ull << (f & 63)); }
    const int W = (n + 63) / 64;
    int pivot = -1;
    for (int w = 0; w < W; ++w) {
        uint64_t m = Q.x[w];
        if (w == W - 1) m &= (n & 63) ? (1ull << (n & 63)) - 1 : ~0ull;
        if (m) { pivot = (w << 6) + __builtin_ctzll(m); break; }
    }
    for (AmpKey b = y; b; b &= b - 1) { const int f = free[__builtin_ctzll(b)]; Q.x[f >> 6] |= 1ull << (f & 63); }
    return pivot;
}
}  // namespace framed_detail
using framed_detail::first_x_off_free;
// y for first_x_off_free and the commuting-case decode: bit d ⇔ Q.xbit(free[d]).
static AmpKey free_x_bits(const Pauli& Q, const std::vector<int>& free) {
    AmpKey y = 0;
    for (int d = 0; d < (int)free.size(); ++d) if (Q.xbit(free[d])) y |= AmpKey(1) << d;
    return y;
}

double FramedSuperposition::expectation(const Pauli& P) const {
    const int kk = k();
    // Q = U† P U. dual_image reads the forward rows only (needs no valid inverse tableau).
    Pauli Q = U.inverse_image(P);   // S2-T4b: today's expression on an expanded frame; compact-safe otherwise

    // Active-vs-consumed X support: any X-support off the free set kills the expectation.
    const AmpKey y = free_x_bits(Q, free);   // partner shift over the free set
    if (first_x_off_free(Q, n(), free, y) >= 0) return 0.0;

    // Global phase c = i^{Q.phase} · (-1)^{P0},  P0 = Σ_a Q.zbit(a)·eps[a]  (mod 2).
    int par = 0;
    for (int a = 0; a < n(); ++a)
        if (Q.zbit(a) && eps[a]) par ^= 1;               // P0
    static const cd ipow[4] = {cd(1, 0), cd(0, 1), cd(-1, 0), cd(0, -1)};
    cd c = ipow[Q.phase & 3];
    if (par & 1) c = -c;

    if (dense_) {
        const StateBudgetTicket clone_room = clone_room_ticket(*dense_);   // rs-audit B1 (see clone_room_ticket)
        AmpKey zmask = 0;
        for (int d = 0; d < kk; ++d)
            if (Q.zbit(free[d])) zmask |= AmpKey(1) << d;
        AmpIndexLocal idx;
        double nrm2 = 0.0;
        const cd num = c * dense_->born_inner_zmask(zmask, y, idx, nrm2);
        if (nrm2 < 1e-30) return 0.0;
        return num.real() / nrm2;
    }

    // Fallback for non-DenseAmplitudes backends.
    std::vector<cd> g(kk, cd(1.0, 0.0));
    for (int d = 0; d < kk; ++d)
        if (Q.zbit(free[d])) g[d] = cd(-1.0, 0.0);
    std::unique_ptr<Amplitudes> beta = alpha->clone();
    beta->apply_diagonal(cd(1.0, 0.0), g);
    beta->shift_key(y);
    const cd num = c * alpha->inner(*beta);
    const double nrm2 = alpha->norm2();
    if (nrm2 < 1e-30) return 0.0;
    return num.real() / nrm2;
}

// ── apply_clifford ───────────────────────────────────────────────────────────────────────────
// Design §3.2: Clifford gates update only the frame (U, eps unchanged as the reference state sign
// is absorbed into the tableau) — α is left UNTOUCHED. Dispatch 8-way on `kind`:
//   0:H  1:S  2:Sdg  3:X  4:Y  5:Z  (single-qubit on a, b ignored)
//   6:CX  7:CZ  (two-qubit: control=a, target/other=b)
void FramedSuperposition::apply_clifford(uint8_t kind, int a, int b) {
    switch (kind) {
        case 0: U.dense().left_h(a);      break;
        case 1: U.dense().left_s(a);      break;
        case 2: U.dense().left_sdg(a);    break;
        case 3: U.dense().left_x(a);      break;
        case 4: U.dense().left_y(a);      break;
        case 5: U.dense().left_z(a);      break;
        case 6: U.dense().left_cx(a, b);  break;
        case 7: U.dense().left_cz(a, b);  break;
        default: throw std::runtime_error("FramedSuperposition::apply_clifford: unknown kind");
    }
}
// ── born_p1 — the +1 Born probability measure_pauli would use, WITHOUT collapsing ─────────────
// Decoder-feedback perf: the memoized Born-decision coin (fold_p1 pattern). This replicates the
// EXACT pp arithmetic of measure_pauli below — the anticommuting-active branch returns 0.5 (⟨P⟩=0
// exactly) and the commuting branch computes the identical exp_p = Re(c·⟨α,β⟩)/‖α‖² with the same
// clamp and pp = 0.5·(1+exp_p). Because the operation sequence and operands are identical to
// measure_pauli on the SAME (unmutated) state, the double is bit-for-bit equal to measure_pauli's
// internal pp — so `u < born_p1(P)` reproduces measure_pauli(P,u)'s ε=+1 (bit 0) decision exactly,
// with NO ULP window. const: reads the dual cache / amplitude container, mutates nothing (β is a
// fresh clone). Off the hot path (called ~once per distinct record on a memo miss).
double FramedSuperposition::born_p1(const Pauli& P) const {
    const int kk = k();
    Pauli Q = U.inverse_image(P);   // S2-T4b: compact-safe (today's expression on an expanded frame)

    // Xa: X-support off the free set. Non-empty ⇒ anticommuting-active (measure_pauli case a) ⇒
    // ⟨P⟩=0 EXACTLY ⇒ pp = ½. Same pivot search measure_pauli uses (first active X = pivot).
    const AmpKey y = free_x_bits(Q, free);
    if (first_x_off_free(Q, n(), free, y) >= 0) return 0.5;

    // Commuting (measure_pauli case b): decode (y, zmask/g, c) and exp_p — IDENTICAL to measure_pauli.
    int par = 0;
    for (int a = 0; a < n(); ++a)
        if (Q.zbit(a) && eps[a]) par ^= 1;               // P0
    static const cd ipow[4] = {cd(1, 0), cd(0, 1), cd(-1, 0), cd(0, -1)};
    cd c = ipow[Q.phase & 3];
    if (par & 1) c = -c;

    double exp_p = 0.0;
    if (dense_) {
        const StateBudgetTicket clone_room = clone_room_ticket(*dense_);   // rs-audit B1 (see clone_room_ticket)
        AmpKey zmask = 0;
        for (int d = 0; d < kk; ++d)
            if (Q.zbit(free[d])) zmask |= AmpKey(1) << d;
        AmpIndexLocal idx;
        double nrm2 = 0.0;
        const cd ip = dense_->born_inner_zmask(zmask, y, idx, nrm2);
        if (nrm2 >= 1e-30) exp_p = (c * ip).real() / nrm2;
    } else {
        std::vector<cd> g(kk, cd(1.0, 0.0));
        for (int d = 0; d < kk; ++d)
            if (Q.zbit(free[d])) g[d] = cd(-1.0, 0.0);
        std::unique_ptr<Amplitudes> beta = alpha->clone();
        beta->apply_diagonal(cd(1.0, 0.0), g);
        beta->shift_key(y);
        const double nrm2 = alpha->norm2();
        if (nrm2 >= 1e-30) exp_p = (c * alpha->inner(*beta)).real() / nrm2;
    }
    if (exp_p < -1.0) exp_p = -1.0;
    if (exp_p > 1.0) exp_p = 1.0;
    return 0.5 * (1.0 + exp_p);
}

// ── measure_pauli — case (b): read COMMUTES with the active stabilizers ───────────────────────
// Design §3.2 case (b): Q = U†PU has NO X-support on the active (non-free) indices (Xa empty), so P
// is a container operator — the tableau (U, eps) is UNTOUCHED. In the amplitude representation
// P|φ⟩ = c · β with β = shift_y(diag_g(α)) and (c, y, g) decoded exactly as in `expectation`
// (Task 2): y[d]=Q.xbit(free[d]), g[d]=(-1)^{Q.zbit(free[d])}, c = i^{Q.phase}·(-1)^{P0}. The
// projector for outcome ε is Π_ε = (I + ε·P)/2, so α ← (α + ε·c·β)/2; the 1/2 (and the 1/√p_ε
// Born rescale) are absorbed by normalize(). Outcome convention: ε=+1 iff u < p_+ = (1+⟨P⟩)/2.
//
// The projection can make a free container index constant across the surviving support (the χ-drop):
// drop it and erase the matching `free` entry, keeping the free↔container-index correspondence.
int FramedSuperposition::measure_pauli(const Pauli& P, double u) {
    const int kk = k();
    Pauli Q = U.dense().dual_valid() ? U.dense().conjugate(P) : U.dense().dual_image(P);

    // Xa: X-support off the free set. Non-empty ⇒ case (a) (anticommuting active) — Task 5.
    const AmpKey y = free_x_bits(Q, free);   // free-set X bits (partner shift of case (b))
    const int pivot = first_x_off_free(Q, n(), free, y);   // first active anticommuter = pivot j

    // ── measure_pauli — case (a): read ANTICOMMUTES with an ACTIVE stabilizer (Xa ≠ ∅) ──────────
    // Design §3.2 case (a). A = { a : Q.xbit(a) } is the set of generators g_a = Zrow[a] that P
    // anticommutes with (Q = U†PU carries an X on a ⟺ P anticommutes with g_a). Since the pivot j
    // is ACTIVE (j∉free), every branch shares the same pivot generator sign (there is no free
    // coordinate on j) so ⟨P⟩ = 0 EXACTLY — the outcome is a FAIR COIN and α is left UNTOUCHED (no
    // branch merge; that is case (b)). This is the standard Aaronson–Gottesman anticommuting-
    // measurement collapse on the SIGNED tableau, done in DIRECT form (no CX pivot rotation).
    //
    // Sign bookkeeping. The reference state |ψ⟩ is fixed by the SIGNED stabilizers S_a =
    // (-1)^{eps[a]}·Zrow[a]. Destabilizers D_a = Xrow[a] carry their sign wholly in the Pauli phase
    // (no eps). We fold eps into the Pauli phase for every stabilizer we touch and re-emit eps=0 on
    // it (equivalent: (-1)^{eps}Zrow with eps=0). Steps (matches measure_single_anticommuting's
    // Step-4 patch, direct form):
    //   1. Let S_j = signed pivot stabilizer, D_j = Xrow[j] (destabiliser).
    //   2. For EVERY OTHER generator P anticommutes with — both stabilizers Zrow[b] (b∈A, b≠j) and
    //      destabilizers Xrow[b] anticommuting with P (incl. the distinguished d_i=Xrow[free[a]]:
    //      the Lemma cleanup d_i ← d_i·s_j) — multiply it by S_j. Afterwards ONLY S_j anticommutes
    //      with P.  (Multiplying by S_j = old g_j keeps the symplectic frame: S_j commutes with every
    //      other generator/destabiliser, so the product's commutation with the rest is preserved.)
    //   3. Fair coin: ε=+1 iff u<0.5 (⟨P⟩=0). Draw exactly as the oracle's anticommuting branch
    //      (pp=½ ⇒ m = (u<pp)?+1:-1) with the same u.
    //   4. New destabiliser D_j ← old S_j; new stabiliser S_j ← ε·P (eps[j]=0, sign in the phase).
    //   5. α untouched; free/k unchanged; U.invalidate_dual().
    if (pivot >= 0) {
        const int N = n();
        const int W = (N + 63) >> 6;
        const uint64_t last_mask = (N & 63) ? ((1ull << (N & 63)) - 1ull) : ~0ull;
        const int j = pivot;
        CliffordTableau& T = U.dense();

        // S_j = signed pivot stabiliser (eps folded into the Pauli phase). new_dj becomes the new
        // destabiliser D_j after the collapse (= old signed generator g_j, which anticommutes with P).
        Pauli S_j = T.Zrow[j];
        if (eps[j]) S_j.phase = (S_j.phase + 2) & 3;
        Pauli new_dj = S_j;

        // Step 2 — clean every OTHER generator/destabiliser anticommuting with P by folding in S_j.
        // Stabilisers: b∈A (Q.xbit(b)) with b≠j. Fold eps[b] in, multiply in-place, re-emit eps[b]=0.
        for (int w = 0; w < W; ++w) {
            uint64_t bits = Q.x[w] & ((w == W - 1) ? last_mask : ~0ull);
            while (bits) {
                const int b = (w << 6) + __builtin_ctzll(bits);
                bits &= bits - 1;
                if (b == j) continue;
                Pauli& s_b = T.Zrow[b];
                if (eps[b]) s_b.phase = (s_b.phase + 2) & 3;
                pmul_into(s_b, S_j);
                eps[b] = 0;
            }
        }
        // Destabilisers Xrow[b] that anticommute with P: Q.zbit(b) == <Xrow[b], P>.
        for (int w = 0; w < W; ++w) {
            uint64_t bits = Q.z[w] & ((w == W - 1) ? last_mask : ~0ull);
            while (bits) {
                const int b = (w << 6) + __builtin_ctzll(bits);
                bits &= bits - 1;
                if (b != j) pmul_into(T.Xrow[b], S_j);
            }
        }

        // Step 3 — fair coin (⟨P⟩=0 ⇒ pp=½): ε=+1 iff u<0.5 (oracle's m=(u<pp)?+1:-1 with pp=½).
        const int eps_out = (u < 0.5) ? +1 : -1;

        // Step 4 — install the new pivot rows. New generator g_j = ε·P (sign in the phase, eps[j]=0);
        // new destabiliser d_j = old signed g_j.
        Pauli newpiv = P;
        if (eps_out == -1) newpiv.phase = (newpiv.phase + 2) & 3;
        T.Zrow[j] = std::move(newpiv);
        T.Xrow[j] = std::move(new_dj);
        eps[j] = 0;

        // α untouched; free/k unchanged. Forward rows were edited in place ⇒ dual is stale.
        T.invalidate_dual();
        return eps_out;
    }

    // Global phase c — identical to `expectation` / `born_p1`.
    int par = 0;
    for (int a = 0; a < n(); ++a)
        if (Q.zbit(a) && eps[a]) par ^= 1;               // P0
    static const cd ipow[4] = {cd(1, 0), cd(0, 1), cd(-1, 0), cd(0, -1)};
    cd c = ipow[Q.phase & 3];
    if (par & 1) c = -c;

    // ⟨P⟩ = Re(c · inner(α, β)) / ||α||²,  β = shift_y(diag_zmask(α)).
    double exp_p = 0.0;
    AmpIndexLocal idx;   // this projection's key-lookup scratch (inner + project), charged for the call
    int eps_out = +1;
    if (dense_) {
        const StateBudgetTicket clone_room = clone_room_ticket(*dense_);   // rs-audit B1 (see clone_room_ticket)
        AmpKey zmask = 0;
        for (int d = 0; d < kk; ++d)
            if (Q.zbit(free[d])) zmask |= AmpKey(1) << d;
        double nrm2 = 0.0;
        const cd ip = dense_->born_inner_zmask(zmask, y, idx, nrm2);
        if (nrm2 >= 1e-30) exp_p = (c * ip).real() / nrm2;
        if (exp_p < -1.0) exp_p = -1.0;
        if (exp_p > 1.0) exp_p = 1.0;
        const double pp = 0.5 * (1.0 + exp_p);
        eps_out = (u < pp) ? +1 : -1;
        dense_->born_project_zmask_transient(zmask, y, cd((double)eps_out, 0.0) * c, idx);
    } else {
        std::vector<cd> g(kk, cd(1.0, 0.0));
        for (int d = 0; d < kk; ++d)
            if (Q.zbit(free[d])) g[d] = cd(-1.0, 0.0);
        std::unique_ptr<Amplitudes> beta = alpha->clone();
        beta->apply_diagonal(cd(1.0, 0.0), g);
        beta->shift_key(y);
        const double nrm2 = alpha->norm2();
        if (nrm2 >= 1e-30) exp_p = (c * alpha->inner(*beta, idx)).real() / nrm2;
        if (exp_p < -1.0) exp_p = -1.0;
        if (exp_p > 1.0) exp_p = 1.0;
        const double pp = 0.5 * (1.0 + exp_p);
        eps_out = (u < pp) ? +1 : -1;
        alpha->axpy(cd((double)eps_out, 0.0) * c, *beta, idx);
        alpha->normalize();
    }

    // χ-drop: any container index now constant across the surviving support folds out (its free
    // generator became a fixed sign, absorbed into the reference). Walk high→low so drop_index's
    // positional erase and the matching `free` erase stay aligned.
    for (int d = k() - 1; d >= 0; --d) {
        if (alpha->support() == 0) break;
        // Constancy test: compare bit d of the first key against the rest.
        const auto* dd = dynamic_cast<const DenseAmplitudes*>(alpha.get());
        if (!dd) throw std::runtime_error("measure_pauli: χ-drop needs DenseAmplitudes");
        if (dd->b_.empty()) break;
        const uint8_t ref_bit = key_bit(dd->b_[0].first, d);
        bool constant = true;
        for (const auto& e : dd->b_) if (key_bit(e.first, d) != ref_bit) { constant = false; break; }
        if (constant) {
            // A constant-1 index means the destabiliser d_{free[d]} multiplies EVERY branch: factor
            // it out. Since FramedSuperposition carries no explicit anchor, absorb it into the frame
            // reference by flipping eps[free[d]] (d_a anticommutes only with g_a, so the reference
            // d_a|ψ⟩ has that single sign flipped) — mirrors canonicalise's constant-1 fold. Then
            // drop the (now redundant) index. Constant-0 just drops.
            if (ref_bit) eps[free[d]] ^= 1;
            alpha->drop_index(d);
            free.erase(free.begin() + d);
        }
    }
    return eps_out;
}

}  // namespace qeccore
