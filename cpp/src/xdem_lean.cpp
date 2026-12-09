// xdem_lean.cpp — the lean xdem route (LEAN-EXPORT-PLAN). Task 1: algebraic determinism (nondeterministic_columns).
// Task 4: the line merge (LeanLineAccumulator). Task 5: the emitter (emit_fast).
#include "qeccore/xdem_lean.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qeccore/branch_hint.hpp"   // XTIM_UNLIKELY (MSVC: no __builtin_expect; rs-audit W1)
#include "qeccore/pauli_kernels.hpp"
#include "qeccore/xdem_file.hpp"

namespace qeccore::xdem {

namespace {
std::atomic<bool> g_inject_throw{false};   // set_lean_inject_throw_for_test
// LM-2: one column-word chunk of a row-major bit matrix transposed: for the columns [c0, c1) (c0 a multiple of 64),
// the rows holding each column's bit, ascending, as CSR (off: c1 - c0 + 1 offsets). row_word(i, w): row i's word w.
template <class RowWord>
void transpose_chunk(size_t nrows, int c0, int c1, const RowWord& row_word, std::vector<size_t>& off,
                     std::vector<size_t>& cur, std::vector<int32_t>& idx) {
    const size_t w0 = (size_t)c0 >> 6, w1 = ((size_t)c1 + 63) >> 6;
    const uint64_t last = (c1 & 63) ? (1ull << (c1 & 63)) - 1 : ~0ull;
    off.assign((size_t)(c1 - c0) + 1, 0);
    for (size_t i = 0; i < nrows; ++i)
        for (size_t w = w0; w < w1; ++w) {
            uint64_t b = row_word(i, w);
            if (w + 1 == w1) b &= last;
            for (; b; b &= b - 1) ++off[(w - w0) * 64 + (size_t)__builtin_ctzll(b) + 1];
        }
    for (size_t j = 1; j < off.size(); ++j) off[j] += off[j - 1];
    idx.resize(off.back());
    cur.assign(off.begin(), off.end() - 1);
    for (size_t i = 0; i < nrows; ++i)
        for (size_t w = w0; w < w1; ++w) {
            uint64_t b = row_word(i, w);
            if (w + 1 == w1) b &= last;
            for (; b; b &= b - 1) idx[cur[(w - w0) * 64 + (size_t)__builtin_ctzll(b)]++] = (int32_t)i;
        }
}
}  // namespace

void set_lean_inject_throw_for_test(bool on) { g_inject_throw.store(on, std::memory_order_relaxed); }

// <P> = E_u prod_{a in A_P} e^{i pi n_a q_a / 4} q_B, q_a = (-1)^{b_a + kappa_a.u} (derivation: see
// docs/xdem.md): deterministic iff the Z4 form Phi(u) is constant (see the header). LM-2: the sparse form (the
// header); the dense one it replaced is the test oracle (cpp/testapi/xdem_lean_dense_oracle.hpp).
std::vector<int> nondeterministic_columns(const WriterModel& wm, const FaultColumns& fc, NondetStats* stats) {
    if (g_inject_throw.load(std::memory_order_relaxed)) throw std::runtime_error("xdem nondeterministic_columns: injected (test)");
    const Skeleton& sk = *wm.sk;
    const Header& H = wm.header;
    const int A = (int)H.axes.size(), N = sk.N, r = H.r, T = H.D + H.O;
    const bool xsp = fc.x_sparse();                            // LM-3: x_start as per-column wire lists
    if ((int)sk.axis_p0.size() != A || fc.ncols < T ||
        (xsp ? (fc.xs_off.size() != (size_t)fc.ncols + 1 || fc.xs_off.back() != fc.xs_wire.size() ||
                !fc.x_start.empty())
             : fc.x_start.size() != (size_t)N * fc.cw))
        throw std::logic_error("xdem nondeterministic_columns: writer model / fault columns mismatch (engine bug)");
    auto getb = [](const std::vector<uint64_t>& w, size_t i) { return ((w[i >> 6] >> (i & 63)) & 1ull) != 0; };
    std::vector<int> n((size_t)A, 0);                          // n_a mod 8
    for (const Group& gr : H.groups)
        for (size_t vi = 0; vi < gr.v_axis.size(); ++vi) {
            const auto [a, s] = gr.v_axis[vi];
            if (a < 0) continue;                               // an identity axis: a global phase
            n[(size_t)a] = ((n[(size_t)a] + s * gate_rotation_count(gr.gate, (uint32_t)(vi + 1))) % 8 + 8) % 8;
        }
    std::vector<uint8_t> wa((size_t)A);                        // w_a = n_a (1 - 2 b_a) mod 4
    for (int a = 0; a < A; ++a) wa[(size_t)a] = (uint8_t)(((n[(size_t)a] * (H.axes[(size_t)a].b ? -1 : 1)) % 4 + 4) % 4);
    // Fully reduced echelon of X(U^dag Q_a U) (N bits), pivot = lowest set bit, carrying kappa_a directly (RW words)
    // so each column's reduction yields kB directly without tracking AW-word axis combinations.
    const size_t NW = (size_t)(N + 63) / 64, RW = std::max<size_t>(1, words_for(r));
    std::vector<std::vector<uint64_t>> rows, row_k;
    std::vector<int32_t> pivot_row((size_t)N, -1);
    std::vector<int32_t> app;                                  // the rows a reduction applies
    for (int a = 0; a < A; ++a) {
        std::vector<uint64_t> v = sk.axis_p0[(size_t)a].x, rk(RW, 0);
        v.resize(NW, 0);
        const std::vector<uint64_t>& ka = H.axes[(size_t)a].k;
        for (size_t u = 0; u < RW && u < ka.size(); ++u) rk[u] = ka[u];
        app.clear();
        for (size_t w = 0; w < NW; ++w)
            for (uint64_t b = v[w]; b; b &= b - 1) {
                const size_t q = w * 64 + (size_t)__builtin_ctzll(b);
                if (q < (size_t)N && pivot_row[q] >= 0) app.push_back(pivot_row[q]);
            }
        for (int32_t i : app) {
            for (size_t w = 0; w < NW; ++w) v[w] ^= rows[(size_t)i][w];
            for (size_t u = 0; u < RW; ++u) rk[u] ^= row_k[(size_t)i][u];
        }
        int h = -1;
        for (size_t w = 0; w < NW && h < 0; ++w) if (v[w]) h = (int)(w * 64 + (size_t)__builtin_ctzll(v[w]));
        if (h < 0) continue;
        for (size_t i = 0; i < rows.size(); ++i)
            if (getb(rows[i], (size_t)h)) {
                for (size_t w = 0; w < NW; ++w) rows[i][w] ^= v[w];
                for (size_t u = 0; u < RW; ++u) row_k[i][u] ^= rk[u];
            }
        pivot_row[(size_t)h] = (int32_t)rows.size();
        rows.push_back(std::move(v)); row_k.push_back(std::move(rk));
    }
    // Column-word chunks: a chunk's lists (x supports + axis images) hold at most 2 (N + A) TW int32 entries (the bytes
    // of the T columns' bitmaps), EXCEPT that a single column word is always admitted: one word's lists can hold up to
    // 64 (N + A) entries, 32x its bitmap; it exceeds the 2 (N + A) TW budget whenever TW < 32 and that word's supports
    // are dense. Memory stays linear in N + A.
    const size_t TW = words_for(T);
    std::vector<size_t> wnnz(TW, 0);
    auto x_word = [&](size_t w, size_t tw) { return fc.x_start[w * fc.cw + tw]; };
    auto img_word = [&](size_t a, size_t tw) {
        const std::vector<uint64_t>& iw = H.axes[a].img.w;
        return tw < iw.size() ? iw[tw] : 0ull;
    };
    const uint64_t tmask = (T & 63) ? (1ull << (T & 63)) - 1 : ~0ull;
    if (xsp) {                                                 // LM-3: the lists' counts per column word
        for (size_t tw = 0; tw < TW; ++tw)
            wnnz[tw] += fc.xs_off[std::min((size_t)T, (tw + 1) * 64)] - fc.xs_off[tw * 64];
    } else {
        for (size_t w = 0; w < (size_t)N; ++w)
            for (size_t tw = 0; tw < TW; ++tw)
                wnnz[tw] += (size_t)__builtin_popcountll(x_word(w, tw) & (tw + 1 == TW ? tmask : ~0ull));
    }
    for (size_t a = 0; a < (size_t)A; ++a)
        for (size_t tw = 0; tw < TW; ++tw) wnnz[tw] += (size_t)__builtin_popcountll(img_word(a, tw) & (tw + 1 == TW ? tmask : ~0ull));
    const size_t budget = 2 * ((size_t)N + (size_t)A) * TW;
    std::vector<int> bad;
    std::vector<uint64_t> x(NW, 0), kB(RW, 0);
    std::vector<uint8_t> alpha((size_t)r, 0), alpha_on((size_t)r, 0), brow_on((size_t)r, 0);
    std::vector<int32_t> alpha_list, brows;                    // the gauge bits / beta rows this column touched
    std::vector<std::vector<uint64_t>> beta((size_t)r);        // allocated on first touch; zero between columns
    std::vector<size_t> xoff, ioff, cur;
    std::vector<int32_t> xidx, iidx;
    auto touch_alpha = [&](size_t i) { if (!alpha_on[i]) { alpha_on[i] = 1; alpha_list.push_back((int32_t)i); } };
    for (size_t tw0 = 0; tw0 < TW;) {
        size_t tw1 = tw0 + 1, acc = wnnz[tw0];
        while (tw1 < TW && acc + wnnz[tw1] <= budget) acc += wnnz[tw1++];
        const int c0 = (int)(tw0 * 64), c1 = std::min(T, (int)(tw1 * 64));
        const size_t* xo;                                      // the chunk's column lists: xo[j] .. xo[j + 1] in xi
        const int32_t* xi;
        if (xsp) {                                             // LM-3: slices of the sweep's lists (no transpose)
            xo = fc.xs_off.data() + c0;
            xi = fc.xs_wire.data();
        } else {
            transpose_chunk((size_t)N, c0, c1, x_word, xoff, cur, xidx);
            xo = xoff.data();
            xi = xidx.data();
        }
        transpose_chunk((size_t)A, c0, c1, img_word, ioff, cur, iidx);
        if (stats) {
            ++stats->chunks;
            stats->x_nnz += (long long)(xo[c1 - c0] - xo[0]);
            stats->img_nnz += (long long)iidx.size();
        }
        for (int t = c0; t < c1; ++t) {
            const size_t j = (size_t)(t - c0);
            // reduce X(U^dag P U) (the column's start X support) by the echelon
            app.clear();
            for (size_t e = xo[j]; e < xo[j + 1]; ++e)
                if (pivot_row[(size_t)xi[e]] >= 0) app.push_back(pivot_row[(size_t)xi[e]]);
            if (app.empty() && xo[j + 1] > xo[j]) { bad.push_back(t); continue; }   // nothing cancels it: <P> = 0
            std::fill(kB.begin(), kB.end(), 0);
            if (!app.empty()) {
                for (size_t e = xo[j]; e < xo[j + 1]; ++e) x[(size_t)xi[e] >> 6] |= 1ull << (xi[e] & 63);
                for (int32_t i : app) {
                    for (size_t w = 0; w < NW; ++w) x[w] ^= rows[(size_t)i][w];
                    for (size_t u = 0; u < RW; ++u) kB[u] ^= row_k[(size_t)i][u];
                }
                bool nz = false;
                for (uint64_t w : x) nz |= w != 0;
                std::fill(x.begin(), x.end(), 0);
                if (nz) { bad.push_back(t); continue; }        // not in the axes' span
            }
            for (size_t w = 0; w < RW; ++w)
                for (uint64_t b = kB[w]; b; b &= b - 1) {
                    const size_t i = w * 64 + (size_t)__builtin_ctzll(b);
                    if (i >= (size_t)r) break;
                    alpha[i] = 2; touch_alpha(i);
                }
            for (size_t e = ioff[j]; e < ioff[j + 1]; ++e) {   // a in A_P
                const size_t a = (size_t)iidx[e];
                if (!wa[a]) continue;
                const std::vector<uint64_t>& ka = H.axes[a].k;
                for (size_t w = 0; w < ka.size(); ++w)
                    for (uint64_t b = ka[w]; b; b &= b - 1) {
                        const size_t i = w * 64 + (size_t)__builtin_ctzll(b);
                        if (i >= (size_t)r) break;
                        alpha[i] = (uint8_t)((alpha[i] + wa[a]) & 3); touch_alpha(i);
                        if (wa[a] & 1) {
                            std::vector<uint64_t>& row = beta[i];
                            if (row.empty()) row.assign(RW, 0);
                            if (!brow_on[i]) { brow_on[i] = 1; brows.push_back((int32_t)i); }
                            for (size_t u = 0; u < ka.size() && u < RW; ++u) row[u] ^= ka[u];
                        }
                    }
            }
            bool det = true;
            for (int32_t i : alpha_list) { if (alpha[(size_t)i] & 3) det = false; alpha[(size_t)i] = 0; alpha_on[(size_t)i] = 0; }
            alpha_list.clear();
            for (int32_t i : brows) {                          // only the touched rows can be nonzero
                std::vector<uint64_t>& row = beta[(size_t)i];
                row[(size_t)i >> 6] &= ~(1ull << (i & 63));    // the diagonal is not a pair coefficient
                for (uint64_t w : row) if (w) det = false;
                std::fill(row.begin(), row.end(), 0);          // back to zero for the next column
                brow_on[(size_t)i] = 0;
            }
            brows.clear();
            if (!det) bad.push_back(t);
        }
        tw0 = tw1;
    }
    return bad;
}

GaussZ4 gauss_z4(std::vector<uint8_t> alpha, std::vector<std::vector<uint64_t>> adj) {
    const int m = (int)alpha.size();
    if ((int)adj.size() != m) throw std::logic_error("xdem gauss_z4: alpha / adj size mismatch (engine bug)");
    const size_t MW = std::max<size_t>(1, words_for(m));
    for (auto& row : adj) row.resize(MW, 0);
    GaussZ4 g;
    int K = 0;                                                   // the constant term (mod 4)
    std::vector<uint8_t> alive((size_t)m, 1);
    auto nbrs = [&](int i) {
        std::vector<int> v;
        for (size_t w = 0; w < MW; ++w)
            for (uint64_t b = adj[(size_t)i][w]; b; b &= b - 1) v.push_back((int)(w * 64 + (size_t)__builtin_ctzll(b)));
        return v;
    };
    auto toggle = [&](int k, int l) {
        adj[(size_t)k][(size_t)l >> 6] ^= 1ull << (l & 63);
        adj[(size_t)l][(size_t)k >> 6] ^= 1ull << (k & 63);
    };
    auto remove = [&](int i) {
        for (int k : nbrs(i)) adj[(size_t)k][(size_t)i >> 6] &= ~(1ull << (i & 63));
        std::fill(adj[(size_t)i].begin(), adj[(size_t)i].end(), 0);
        alive[(size_t)i] = 0;
    };
    for (int i = 0; i < m; ++i) {
        if (!alive[(size_t)i]) continue;
        const int ai = alpha[(size_t)i] & 3;
        const std::vector<int> Ni = nbrs(i);
        remove(i);
        if (ai & 1) {                                            // (1 + i^{a}) / 2 = 2^{-1/2} e^{+-i pi/4}
            g.h += 1;
            g.p8 += ai == 1 ? 1 : 7;
            for (int k : Ni) alpha[(size_t)k] = (uint8_t)((alpha[(size_t)k] + 4 - ai) & 3);   // -a [L(u)]: linear
            for (size_t x = 0; x < Ni.size(); ++x)                                           // ... and 2a = 2 pairs
                for (size_t y = x + 1; y < Ni.size(); ++y) toggle(Ni[x], Ni[y]);
            continue;
        }
        if (Ni.empty()) {                                        // E (-1)^{(a/2) u_i}: 1 or 0
            if (ai == 2) { g.zero = true; return g; }
            continue;
        }
        // [L(u) = c]: u_j = c xor (xor_{S} u_k), a factor 1/2; substitute it into u_j's terms a_j u_j + 2 u_j M(u).
        const int c = ai >> 1, j = Ni[0];
        const std::vector<int> S(Ni.begin() + 1, Ni.end());
        const int aj = alpha[(size_t)j] & 3;
        const std::vector<int> M = nbrs(j);
        remove(j);
        g.h += 2;
        K = (K + aj * c) & 3;                                    // a_j [c xor y] = a_j c + a_j (1 - 2c) [y]
        for (int k : S) alpha[(size_t)k] = (uint8_t)((alpha[(size_t)k] + 4 + aj * (1 - 2 * c)) & 3);
        if (aj & 1)
            for (size_t x = 0; x < S.size(); ++x)
                for (size_t y = x + 1; y < S.size(); ++y) toggle(S[x], S[y]);
        for (int mm : M) alpha[(size_t)mm] = (uint8_t)((alpha[(size_t)mm] + 2 * c) & 3);   // 2 c M(u)
        for (int k : S)                                                                   // 2 y M(u), u_k^2 = u_k
            for (int mm : M) {
                if (k == mm) alpha[(size_t)k] = (uint8_t)((alpha[(size_t)k] + 2) & 3);
                else toggle(k, mm);
            }
    }
    g.p8 = (g.p8 + 2 * K) & 7;
    return g;
}

double column_expectation(const WriterModel& wm, int t) {
    const Skeleton& sk = *wm.sk;
    const Header& H = wm.header;
    const int A = (int)H.axes.size(), N = sk.N, r = H.r;
    if (t < 0 || t >= H.D + H.O || t >= (int)sk.targets.size() || (int)sk.axis_p0.size() != A)
        throw std::logic_error("xdem column_expectation: column out of range (engine bug)");
    auto getb = [](const std::vector<uint64_t>& w, size_t i) { return ((w[i >> 6] >> (i & 63)) & 1ull) != 0; };
    // P_t at the end of the deferred circuit (the oracle's construction), pulled back through the skeleton.
    Pauli P(N);
    int ny = 0;
    for (int j : sk.targets[(size_t)t]) {
        const auto& [b, q] = sk.reads[(size_t)j];
        if (b == 0) P.setx(q); else if (b == 1) { P.setx(q); P.setz(q); ++ny; } else P.setz(q);
    }
    if (sk.targets[(size_t)t].empty()) return 1.0;               // constant parity
    P.phase = ny & 3;
    for (size_t o = sk.ops.size(); o-- > 0;) conj_backward(P, sk.ops[o]);
    // B: X(U^dag P U) = sum_{a in B} X(U^dag Q_a U) (an echelon of the axes' X parts with combinations).
    const size_t NW = (size_t)(N + 63) / 64, AW = (size_t)A / 64 + 1;
    std::vector<std::vector<uint64_t>> rows, comb;
    std::vector<int> piv;
    auto reduce = [&](std::vector<uint64_t>& v, std::vector<uint64_t>& cb) {
        for (size_t i = 0; i < rows.size(); ++i)
            if (getb(v, (size_t)piv[i])) {
                for (size_t w = 0; w < NW; ++w) v[w] ^= rows[i][w];
                for (size_t w = 0; w < AW; ++w) cb[w] ^= comb[i][w];
            }
    };
    for (int a = 0; a < A; ++a) {
        std::vector<uint64_t> v = sk.axis_p0[(size_t)a].x, cb(AW, 0);
        v.resize(NW, 0);
        cb[(size_t)a >> 6] |= 1ull << (a & 63);
        reduce(v, cb);
        int h = -1;
        for (size_t w = 0; w < NW && h < 0; ++w) if (v[w]) h = (int)(w * 64 + (size_t)__builtin_ctzll(v[w]));
        if (h < 0) continue;
        rows.push_back(std::move(v)); comb.push_back(std::move(cb)); piv.push_back(h);
    }
    std::vector<uint64_t> x = P.x, cB(AW, 0);
    x.resize(NW, 0);
    reduce(x, cB);
    for (uint64_t w : x) if (w) return 0.0;                      // not in the span: every term vanishes, <P> = 0
    // W = (U^dag P U)(U^dag Q_B U) = c Z(z): c = i^{W.phase} (U^dag g U = +Z(z) stabilizes |0>).
    Pauli W = P;
    int bB = 0;
    std::vector<uint64_t> kB(std::max<size_t>(1, words_for(r)), 0);
    for (int a = 0; a < A; ++a)
        if (getb(cB, (size_t)a)) {
            W = Pauli::multiply(W, sk.axis_p0[(size_t)a]);
            bB ^= H.axes[(size_t)a].b;
            for (size_t w = 0; w < kB.size() && w < H.axes[(size_t)a].k.size(); ++w) kB[w] ^= H.axes[(size_t)a].k[w];
        }
    for (uint64_t w : W.x)
        if (w) throw std::logic_error("xdem column_expectation: P Q_B is not X-free (engine bug)");
    std::vector<int> n((size_t)A, 0);                            // n_a mod 8 (as nondeterministic_columns)
    for (const Group& gr : H.groups)
        for (size_t vi = 0; vi < gr.v_axis.size(); ++vi) {
            const auto [a, s] = gr.v_axis[vi];
            if (a < 0) continue;
            n[(size_t)a] = ((n[(size_t)a] + s * gate_rotation_count(gr.gate, (uint32_t)(vi + 1))) % 8 + 8) % 8;
        }
    int ph8 = 2 * (W.phase & 3) + 4 * bB, C0 = 0;                // the phase of <P>, in units of pi/4
    // Phi(u) = 2[kappa_B.u] + sum_{a in A_P} n_a [b_a xor kappa_a.u] = C0 + sum w_a [kappa_a.u] + 2[kappa_B.u].
    // Restricted to the variables it touches (local ids), then alpha_i and the pair matrix as nondeterministic_columns.
    std::vector<int> loc((size_t)r, -1), vars;
    auto lid = [&](int i) { if (loc[(size_t)i] < 0) { loc[(size_t)i] = (int)vars.size(); vars.push_back(i); } return loc[(size_t)i]; };
    std::vector<std::pair<int, int>> wa_axes;                    // (axis, w_a) for a in A_P with w_a != 0
    for (int a = 0; a < A; ++a) {
        if (!getb(H.axes[(size_t)a].img.w, (size_t)t)) continue;  // a not in A_P
        ph8 -= n[(size_t)a];                                     // e^{-i pi n_a / 4}
        C0 += n[(size_t)a] * H.axes[(size_t)a].b;
        const int wa = ((n[(size_t)a] * (H.axes[(size_t)a].b ? -1 : 1)) % 4 + 4) % 4;
        if (!wa) continue;
        wa_axes.push_back({a, wa});
        for (int i = 0; i < r; ++i) if (getb(H.axes[(size_t)a].k, (size_t)i)) lid(i);
    }
    for (int i = 0; i < r; ++i) if (getb(kB, (size_t)i)) lid(i);
    const int m = (int)vars.size();
    std::vector<uint8_t> alpha((size_t)m, 0);
    std::vector<std::vector<uint64_t>> adj((size_t)m, std::vector<uint64_t>(std::max<size_t>(1, words_for(m)), 0));
    for (int i = 0; i < r; ++i) if (getb(kB, (size_t)i)) alpha[(size_t)loc[(size_t)i]] = 2;
    for (const auto& [a, wa] : wa_axes) {
        std::vector<int> ka;
        for (int i = 0; i < r; ++i) if (getb(H.axes[(size_t)a].k, (size_t)i)) ka.push_back(loc[(size_t)i]);
        for (int li : ka) alpha[(size_t)li] = (uint8_t)((alpha[(size_t)li] + wa) & 3);
        if (wa & 1)                                              // [kappa.u] = sum u_i - 2 sum_{i<j} u_i u_j
            for (size_t x1 = 0; x1 < ka.size(); ++x1)
                for (size_t y1 = x1 + 1; y1 < ka.size(); ++y1) {
                    adj[(size_t)ka[x1]][(size_t)ka[y1] >> 6] ^= 1ull << (ka[y1] & 63);
                    adj[(size_t)ka[y1]][(size_t)ka[x1] >> 6] ^= 1ull << (ka[x1] & 63);
                }
    }
    const GaussZ4 G = gauss_z4(std::move(alpha), std::move(adj));
    if (G.zero) return 0.0;
    ph8 = ((ph8 + 2 * C0 + G.p8) % 8 + 8) % 8;
    if (ph8 != 0 && ph8 != 4)
        throw std::logic_error("xdem column_expectation: a non-real expectation (engine bug)");
    const double mag = (G.h & 1) ? std::ldexp(std::sqrt(0.5), -(G.h - 1) / 2) : std::ldexp(1.0, -G.h / 2);
    return ph8 == 0 ? mag : -mag;
}

// ── Task 4: LeanLineAccumulator ──────────────────────────────────────────────────────────────────────────────────
uint64_t LeanLineAccumulator::hash_key(const LineKey& k) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)k.side;
    auto mix = [&](uint64_t v) { h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2); };
    mix(k.f.size()); for (int32_t v : k.f) mix((uint64_t)(uint32_t)v);
    mix(k.tau.size()); for (int32_t v : k.tau) mix((uint64_t)(uint32_t)v);
    mix(k.lt.size()); for (const auto& [a, e] : k.lt) mix(((uint64_t)(uint32_t)a << 8) | e);
    mix(k.gt.size()); for (const auto& [a, e] : k.gt) mix(((uint64_t)(uint32_t)a << 8) | e);
    return h;
}

bool LeanLineAccumulator::key_eq(int id, const LineKey& k) const noexcept {
    const size_t i = (size_t)id;
    if (key_side_[i] != k.side) return false;
    const size_t f0 = f_off_[i], f1 = f_off_[i + 1];
    if (f1 - f0 != k.f.size()) return false;
    const size_t t0 = tau_off_[i], t1 = tau_off_[i + 1];
    if (t1 - t0 != k.tau.size()) return false;
    const size_t l0 = lt_off_[i], l1 = lt_off_[i + 1];
    if (l1 - l0 != k.lt.size()) return false;
    const size_t g0 = gt_off_[i], g1 = gt_off_[i + 1];
    if (g1 - g0 != k.gt.size()) return false;
    if (f1 > f0 && std::memcmp(f_data_.data() + f0, k.f.data(), (f1 - f0) * sizeof(int32_t)) != 0) return false;
    if (t1 > t0 && std::memcmp(tau_data_.data() + t0, k.tau.data(), (t1 - t0) * sizeof(int32_t)) != 0) return false;
    for (size_t j = 0; j < l1 - l0; ++j)
        if (lt_data_[l0 + j] != k.lt[j]) return false;
    for (size_t j = 0; j < g1 - g0; ++j)
        if (gt_data_[g0 + j] != k.gt[j]) return false;
    return true;
}

void LeanLineAccumulator::rehash(size_t new_cap) {
    buckets_.assign(new_cap, -1);
    const size_t mask = new_cap - 1;
    for (size_t id = 0; id < key_hash_.size(); ++id) {
        size_t slot = (size_t)key_hash_[id] & mask;
        while (buckets_[slot] >= 0) slot = (slot + 1) & mask;
        buckets_[slot] = (int32_t)id;
    }
}

void LeanLineAccumulator::set_axes(const std::vector<Axis>& axes) { axes_ = &axes; merged_ = false; }

void LeanLineAccumulator::add(const LineKey& k, double p, const TimeKey& t) {
    if (!(p > 0.0) || k.empty()) return;
    if (!k.lt.empty() || !k.gt.empty()) any_rot_ = true;   // a line's key is its members' key
    const uint64_t h = hash_key(k);
    if (buckets_.empty()) buckets_.assign(16, -1);
    else if ((key_side_.size() + 1) * 2 > buckets_.size()) rehash(buckets_.size() * 2);
    const size_t mask = buckets_.size() - 1;
    size_t slot = (size_t)h & mask;
    int id = -1;
    while (true) {
        const int32_t cur = buckets_[slot];
        if (cur < 0) {
            id = (int)key_side_.size();
            key_side_.push_back(k.side);
            key_hash_.push_back(h);
            f_data_.insert(f_data_.end(), k.f.begin(), k.f.end());
            f_off_.push_back(f_data_.size());
            tau_data_.insert(tau_data_.end(), k.tau.begin(), k.tau.end());
            tau_off_.push_back(tau_data_.size());
            lt_data_.insert(lt_data_.end(), k.lt.begin(), k.lt.end());
            lt_off_.push_back(lt_data_.size());
            gt_data_.insert(gt_data_.end(), k.gt.begin(), k.gt.end());
            gt_off_.push_back(gt_data_.size());
            buckets_[slot] = (int32_t)id;
            break;
        }
        if (key_hash_[(size_t)cur] == h && key_eq(cur, k)) {
            id = cur;
            break;
        }
        slot = (slot + 1) & mask;
    }
    mechs_.push_back({id, p, t});
    merged_ = false;
}

bool LeanLineAccumulator::any_rotation() const { return any_rot_; }

size_t LeanLineAccumulator::num_lines() { merge(); return line_key_.size(); }

void LeanLineAccumulator::release() {
    std::vector<int>().swap(key_side_);
    std::vector<size_t>().swap(f_off_); f_off_.push_back(0);
    std::vector<size_t>().swap(tau_off_); tau_off_.push_back(0);
    std::vector<size_t>().swap(lt_off_); lt_off_.push_back(0);
    std::vector<size_t>().swap(gt_off_); gt_off_.push_back(0);
    std::vector<int32_t>().swap(f_data_);
    std::vector<int32_t>().swap(tau_data_);
    std::vector<std::pair<int32_t, uint8_t>>().swap(lt_data_);
    std::vector<std::pair<int32_t, uint8_t>>().swap(gt_data_);
    std::vector<uint64_t>().swap(key_hash_);
    std::vector<int32_t>().swap(buckets_);
    std::vector<Mech>().swap(mechs_);
    std::vector<int>().swap(line_key_);
    std::vector<double>().swap(line_p_);
    any_rot_ = false;
    merged_ = false;
}

namespace {
// A deliberate lean-only divergence (header: (i), plan M10).
[[noreturn]] void axis_beyond() {
    throw std::logic_error("xdem LeanLineAccumulator: an axis id beyond set_axes (engine bug)");
}
inline uint64_t hash_class_slices(const int32_t* t, size_t nt, const int32_t* o, size_t no) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ull ^ ((uint64_t)nt << 32) ^ (uint64_t)no;
    for (size_t i = 0; i < nt; ++i) h ^= (uint64_t)(uint32_t)t[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    h ^= 0xffffffffffffffffull + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    for (size_t i = 0; i < no; ++i) h ^= (uint64_t)(uint32_t)o[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}
}  // namespace

// LineAccumulator::merge (xdem_writer.cpp), the same decisions on other containers. The oracle's visibility test for
// an open line of class c against the event's class k is
//     visible(c, k)  <=>  xor_{a in S} img_a != 0,   S = (tau_c & odd_k) xor (tau_k & odd_c)
// (its sorted-vector meets XOR an image per meet in both halves, so an axis in both cancels: exactly the set S).
//
// Zero-image axis prune (exact). Let Z = {a : img_a != 0}. Then xor_{a in S} img_a = xor_{a in S & Z} img_a, and
//     S & Z = ((tau_c & Z) & (odd_k & Z)) xor ((tau_k & Z) & (odd_c & Z)),
// so visible(c, k) depends on the classes only through (tau & Z, odd & Z). Hence:
//  (i)  classes are interned on (tau & Z, odd & Z). The oracle's classes (tau, odd) refine these; every oracle class
//       inside one lean class has the same visibility against every event, so the oracle closes all of them at the
//       same events, which is what closing the lean class does. For two oracle classes in one lean class, S & Z is
//       empty (the two halves coincide), so the oracle never closes one by the other: visible(kc, kc) is false
//       (s = (t & o) xor (t & o) = 0 word by word), so the event's own class is never closed, with no special case.
//  (ii) the per-axis indexes list classes under the axes of Z only. A class sharing no axis of Z with the event (tau_c
//       with odd_k, or odd_c with tau_k) has S & Z empty, so it is not visible: never collecting it drops only
//       non-closing candidates.
//  (iii) the remaining effect of collecting is the expiry prune (a class past its keys' last member leaves the
//       indexes, its lines left open). No mechanism after its expire joins one of its lines (expire = the last sorted
//       index of a member of any of its open lines' keys), and every other read of a line's openness is a later
//       mechanism of its key, so when (or whether) an expired class is pruned or closed never changes a decision.
// So the lines, their members and their p (accumulated in time order, as in the oracle) are the oracle's.
// The visibility predicate itself runs on bit words over the compacted Z axes: per word s = (tau_c & odd_k) xor
// (tau_k & odd_c), then xor img_a over the set bits of s, then image != 0: the same predicate (amendment 1).
void LeanLineAccumulator::merge() {
    if (merged_) return;
    static const std::vector<Axis> kNoAxes;
    const std::vector<Axis>& axes = axes_ ? *axes_ : kNoAxes;
    const size_t M = mechs_.size(), K = key_side_.size(), A = axes.size();
    std::vector<size_t> order(M);
    for (size_t i = 0; i < M; ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return mechs_[a].t < mechs_[b].t; });
    std::vector<size_t> last_of(K, 0);
    for (size_t r = 0; r < M; ++r) last_of[(size_t)mechs_[order[r]].key] = r;

    // Z: the axes with a nonzero readout image, renumbered 0..nz-1 in ascending order (so sorted lists stay sorted).
    const size_t W = axes.empty() ? 0 : axes[0].img.w.size();
    std::vector<int32_t> zid(A, -1);
    std::vector<uint64_t> zimg;                             // nz x W: the images of Z, contiguous
    size_t nz = 0;
    for (size_t a = 0; a < A; ++a) {
        const auto& w = axes[a].img.w;
        // a deliberate lean-only divergence (header: (ii), Task 4 review M2): the oracle does not check
        if (w.size() != W) throw std::logic_error("xdem LeanLineAccumulator: axis images of unequal width (engine bug)");
        bool any = false;
        for (uint64_t x : w) any |= x != 0;
        if (!any) continue;
        zid[a] = (int32_t)nz++;
        zimg.insert(zimg.end(), w.begin(), w.end());
    }
    const size_t AW = (nz + 63) / 64;

    // classes (tau & Z, odd & Z), interned once per distinct key into flat c_ax + open-addressed table
    std::vector<int32_t> c_ax;                              // per class: tau & Z, then odd & Z (compact ids)
    std::vector<size_t> c_off{0}, c_mid;                    // class c: tau [c_off[c], c_mid[c]), odd [c_mid[c], c_off[c+1])
    std::vector<uint64_t> c_bits;                           // per class: AW words of tau & Z, then AW of odd & Z
    std::vector<int> cls_of_key(K);
    {
        size_t bcap = 16;
        while (bcap < K * 2) bcap *= 2;
        std::vector<int32_t> cbuck(bcap, -1);
        std::vector<uint64_t> chash;
        chash.reserve(K);
        std::vector<int32_t> ut, uo;
        const size_t bmask = bcap - 1;
        for (size_t k = 0; k < K; ++k) {
            ut.clear();
            uo.clear();
            for (size_t i = tau_off_[k], e = tau_off_[k + 1]; i < e; ++i) {
                const int32_t a = tau_data_[i];
                if (a < 0 || (size_t)a >= A) axis_beyond();
                if (zid[(size_t)a] >= 0) ut.push_back(zid[(size_t)a]);
            }
            // odd axes of key k: two-pointer merge of lt and gt slices
            size_t li = lt_off_[k], le = lt_off_[k + 1];
            size_t gi = gt_off_[k], ge = gt_off_[k + 1];
            while (li < le || gi < ge) {
                const int32_t a = (gi >= ge || (li < le && lt_data_[li].first <= gt_data_[gi].first))
                                      ? lt_data_[li].first
                                      : gt_data_[gi].first;
                int ex = 0;
                if (li < le && lt_data_[li].first == a) ex += lt_data_[li++].second;
                if (gi < ge && gt_data_[gi].first == a) ex += gt_data_[gi++].second;
                if (ex & 1) {
                    if (a < 0 || (size_t)a >= A) axis_beyond();
                    if (zid[(size_t)a] >= 0) uo.push_back(zid[(size_t)a]);
                }
            }
            const uint64_t h = hash_class_slices(ut.data(), ut.size(), uo.data(), uo.size());
            size_t slot = (size_t)h & bmask;
            int found = -1;
            while (true) {
                const int32_t cur = cbuck[slot];
                if (cur < 0) {
                    found = (int)c_mid.size();
                    c_ax.insert(c_ax.end(), ut.begin(), ut.end());
                    c_mid.push_back(c_ax.size());
                    c_ax.insert(c_ax.end(), uo.begin(), uo.end());
                    c_off.push_back(c_ax.size());
                    c_bits.resize(c_bits.size() + 2 * AW, 0);
                    uint64_t* tb = c_bits.data() + (size_t)found * 2 * AW;
                    for (int32_t z : ut) tb[(size_t)z >> 6] |= 1ull << (z & 63);
                    for (int32_t z : uo) tb[AW + ((size_t)z >> 6)] |= 1ull << (z & 63);
                    chash.push_back(h);
                    cbuck[slot] = (int32_t)found;
                    break;
                }
                if (chash[(size_t)cur] == h) {
                    const size_t t0 = c_off[(size_t)cur], tm = c_mid[(size_t)cur], t1 = c_off[(size_t)cur + 1];
                    if (tm - t0 == ut.size() && t1 - tm == uo.size() &&
                        (ut.empty() || std::memcmp(c_ax.data() + t0, ut.data(), ut.size() * sizeof(int32_t)) == 0) &&
                        (uo.empty() || std::memcmp(c_ax.data() + tm, uo.data(), uo.size() * sizeof(int32_t)) == 0)) {
                        found = cur;
                        break;
                    }
                }
                slot = (slot + 1) & bmask;
            }
            cls_of_key[k] = found;
        }
    }
    const size_t NC = c_mid.size();
    struct Class {
        std::vector<int> lines;
        bool listed = false;
        int gen = 0;
        size_t expire = 0;
    };
    std::vector<Class> cls(NC);
    std::vector<int> open_line(K, -1), cand, stamp(NC, -1);
    std::vector<char> is_open;
    bool indexed = false;
    std::vector<int> active_cls;
    std::vector<std::vector<std::pair<int, int>>> by_tau, by_odd;   // lazily built if > 64 active classes
    line_key_.clear(); line_p_.clear();
    int now = 0;
    std::vector<uint64_t> acc(W, 0);
    auto visible = [&](int c, int k) {                     // the oracle's predicate, on bit words (see above)
        const uint64_t* tc = c_bits.data() + (size_t)c * 2 * AW;
        const uint64_t* oc = tc + AW;
        const uint64_t* tk = c_bits.data() + (size_t)k * 2 * AW;
        const uint64_t* ok = tk + AW;
        if (AW == 1) {
            const uint64_t s = (tc[0] & ok[0]) ^ (tk[0] & oc[0]);
            if (!s) return false;
            if (!(s & (s - 1))) return true;               // every axis in Z has nonzero image
            if (W == 1) {
                uint64_t a0 = 0;
                for (uint64_t m = s; m; m &= m - 1) a0 ^= zimg[(size_t)__builtin_ctzll(m)];
                return a0 != 0;
            }
            for (uint64_t m = s; m; m &= m - 1) {
                const uint64_t* im = zimg.data() + (size_t)__builtin_ctzll(m) * W;
                for (size_t q = 0; q < W; ++q) acc[q] ^= im[q];
            }
            bool nzr = false;
            for (size_t q = 0; q < W; ++q) { nzr |= acc[q] != 0; acc[q] = 0; }
            return nzr;
        }
        int total_bits = 0;
        for (size_t w = 0; w < AW; ++w) {
            const uint64_t s = (tc[w] & ok[w]) ^ (tk[w] & oc[w]);
            if (s) {
                total_bits += __builtin_popcountll(s);
                if (total_bits >= 2) break;
            }
        }
        if (total_bits == 0) return false;
        if (total_bits == 1) return true;                  // every axis in Z has nonzero image
        for (size_t w = 0; w < AW; ++w) {
            for (uint64_t s = (tc[w] & ok[w]) ^ (tk[w] & oc[w]); s; s &= s - 1) {
                const uint64_t* im = zimg.data() + (w * 64 + (size_t)__builtin_ctzll(s)) * W;
                for (size_t q = 0; q < W; ++q) acc[q] ^= im[q];
            }
        }
        bool nzr = false;
        for (size_t q = 0; q < W; ++q) { nzr |= acc[q] != 0; acc[q] = 0; }
        return nzr;
    };
    auto list_class = [&](int c) {
        Class& C = cls[(size_t)c];
        if (C.listed) return;
        C.listed = true;
        ++C.gen;
        if (indexed) {
            for (size_t i = c_off[(size_t)c]; i < c_mid[(size_t)c]; ++i) by_tau[(size_t)c_ax[i]].push_back({c, C.gen});
            for (size_t i = c_mid[(size_t)c]; i < c_off[(size_t)c + 1]; ++i) by_odd[(size_t)c_ax[i]].push_back({c, C.gen});
        } else {
            active_cls.push_back(c);
            if (active_cls.size() > 64) {
                indexed = true;
                by_tau.assign(nz, {});
                by_odd.assign(nz, {});
                for (int ac : active_cls) {
                    const int g = cls[(size_t)ac].gen;
                    for (size_t i = c_off[(size_t)ac]; i < c_mid[(size_t)ac]; ++i) by_tau[(size_t)c_ax[i]].push_back({ac, g});
                    for (size_t i = c_mid[(size_t)ac]; i < c_off[(size_t)ac + 1]; ++i) by_odd[(size_t)c_ax[i]].push_back({ac, g});
                }
                active_cls.clear();
            }
        }
    };
    auto collect = [&](std::vector<std::vector<std::pair<int, int>>>& idx, size_t from, size_t to, size_t r) {
        for (size_t i = from; i < to; ++i) {
            auto& v = idx[(size_t)c_ax[i]];
            size_t keep = 0;
            for (const auto& [c, g] : v) {
                Class& C = cls[(size_t)c];
                if (!C.listed || C.gen != g) continue;       // emptied (or re-listed) since: pruned
                if (C.expire <= r) { C.lines.clear(); C.listed = false; continue; }   // expired: pruned for good
                v[keep++] = {c, g};
                if (stamp[(size_t)c] != now) { stamp[(size_t)c] = now; cand.push_back(c); }
            }
            v.resize(keep);
        }
    };
    for (size_t r = 0; r < M; ++r) {
        const Mech& m = mechs_[order[r]];
        const int kc = cls_of_key[(size_t)m.key];
        const bool kc_empty = c_off[(size_t)kc] == c_off[(size_t)kc + 1];
        const size_t last = last_of[(size_t)m.key];
        int id = open_line[(size_t)m.key];
        if (id >= 0) {
            double& P = line_p_[(size_t)id];
            P = xor_compose(P, m.p);                       // the oracle's own function (bitwise equal)
            if (last == r) { is_open[(size_t)id] = 0; open_line[(size_t)m.key] = -1; }
        } else {
            id = (int)line_key_.size();
            line_key_.push_back(m.key);
            line_p_.push_back(m.p);
            if (last == r) {
                is_open.push_back(0);                      // final occurrence of this key: never needs open tracking
            } else if (kc_empty) {
                is_open.push_back(1);                      // empty class commutes with everything: stays open
                open_line[(size_t)m.key] = id;
            } else {
                is_open.push_back(1);
                open_line[(size_t)m.key] = id;
                Class& C = cls[(size_t)kc];
                if (C.lines.empty() || last > C.expire) C.expire = last;
                C.lines.push_back(id);
                list_class(kc);
            }
        }
        // empty class (no tau/odd in Z) commutes with everything: never closes any open class
        if (kc_empty) continue;
        // this event closes every open line whose swap with m's key is visible
        if (!indexed) {
            size_t idx = 0;
            while (idx < active_cls.size()) {
                const int c = active_cls[idx];
                Class& C = cls[(size_t)c];
                if (C.expire <= r) {
                    C.lines.clear();
                    C.listed = false;
                    active_cls[idx] = active_cls.back();
                    active_cls.pop_back();
                    continue;
                }
                if (c != kc && visible(c, kc)) {
                    for (int l : C.lines)
                        if (is_open[(size_t)l]) { is_open[(size_t)l] = 0; open_line[(size_t)line_key_[(size_t)l]] = -1; }
                    C.lines.clear();
                    C.listed = false;
                    active_cls[idx] = active_cls.back();
                    active_cls.pop_back();
                    continue;
                }
                ++idx;
            }
        } else {
            ++now;
            cand.clear();
            collect(by_tau, c_mid[(size_t)kc], c_off[(size_t)kc + 1], r);   // tau_c meets odd_k
            collect(by_odd, c_off[(size_t)kc], c_mid[(size_t)kc], r);       // odd_c meets tau_k
            for (int c : cand) {
                if (!visible(c, kc)) continue;                 // own class (c == kc): S & Z is empty, never visible
                Class& C = cls[(size_t)c];
                for (int l : C.lines)
                    if (is_open[(size_t)l]) { is_open[(size_t)l] = 0; open_line[(size_t)line_key_[(size_t)l]] = -1; }
                C.lines.clear();
                C.listed = false;                              // pruned from the indexes on their next scan
            }
        }
    }
    merged_ = true;
}

File LeanLineAccumulator::to_file(int D, int O, const Canon& C, const std::vector<Axis>& axes) {
    merge();
    // file_begin + file_add_line are shared with LineAccumulator::to_file (final review M3); only the exact reserves
    // below are lean-only (they change capacity, never content).
    File F = file_begin(D, O, C, axes);
    const size_t L = line_key_.size();
    size_t nf = 0, nt = 0, nr = 0, nl = 0;
    for (size_t i = 0; i < L; ++i) {
        const size_t k = (size_t)line_key_[i];
        nf += f_off_[k + 1] - f_off_[k];
        nt += tau_off_[k + 1] - tau_off_[k];
        nr += lt_off_[k + 1] - lt_off_[k];
        nl += gt_off_[k + 1] - gt_off_[k];
    }
    F.p.reserve(L);
    F.src_line.reserve(L);
    F.flip_off.reserve(L + 1);
    F.tau_off.reserve(L + 1);
    F.rot_off.reserve(L + 1);
    F.late_off.reserve(L + 1);
    F.flip_cols.reserve(nf);
    F.tau_ax.reserve(nt);
    F.rot.reserve(nr);
    F.late.reserve(nl);
    for (size_t i = 0; i < L; ++i) {   // the one shared line append (slice form), on this key's arena slices
        const size_t k = (size_t)line_key_[i];
        file_add_line(F, key_side_[k], f_data_.data() + f_off_[k], f_off_[k + 1] - f_off_[k],
                      tau_data_.data() + tau_off_[k], tau_off_[k + 1] - tau_off_[k],
                      lt_data_.data() + lt_off_[k], lt_off_[k + 1] - lt_off_[k],
                      gt_data_.data() + gt_off_[k], gt_off_[k + 1] - gt_off_[k], line_p_[i]);
    }
    return F;
}

namespace {
// rs-audit M1 (REVIEW-A M8): the upper-bound estimate is RESERVED (address space only) and the writable size grows in
// steps of at most kStep inside it, so the pages touched track the bytes written, not the bound (resize(est) used to
// zero-fill the whole estimate). The bytes written are unchanged.
struct FastOut {
    static constexpr size_t kStep = size_t(1) << 20;
    std::string buf;
    size_t pos = 0;
    explicit FastOut(size_t init_cap) { buf.reserve(init_cap); buf.resize(std::min(init_cap, kStep)); }
    inline void ensure(size_t extra) {
        if (XTIM_UNLIKELY(pos + extra > buf.size()))
            buf.resize(std::max(pos + extra, std::min(buf.capacity(), buf.size() + kStep)));
    }
    inline void put_c(char c) { buf[pos++] = c; }
    inline void put_s(const char* s, size_t n) { std::memcpy(buf.data() + pos, s, n); pos += n; }
    template <size_t N>
    inline void put_lit(const char (&s)[N]) { std::memcpy(buf.data() + pos, s, N - 1); pos += N - 1; }
    inline void put_u(uint64_t v) {
        if (v < 10) { buf[pos++] = (char)('0' + v); return; }
        if (v < 100) {
            buf[pos++] = (char)('0' + v / 10);
            buf[pos++] = (char)('0' + v % 10);
            return;
        }
        char tmp[24];
        char* p = tmp + sizeof tmp;
        while (v >= 100) {
            const uint64_t q = v / 100, r = v % 100;
            *--p = (char)('0' + r % 10);
            *--p = (char)('0' + r / 10);
            v = q;
        }
        if (v >= 10) { *--p = (char)('0' + v % 10); *--p = (char)('0' + v / 10); }
        else *--p = (char)('0' + v);
        const size_t n = (size_t)(tmp + sizeof tmp - p);
        std::memcpy(buf.data() + pos, p, n);
        pos += n;
    }
    inline void put_i(long long v) {
        if (v < 0) { buf[pos++] = '-'; put_u((uint64_t)(-(v + 1)) + 1ull); }
        else put_u((uint64_t)v);
    }
    std::string finish() { buf.resize(pos); return std::move(buf); }
};
}  // namespace

// xdem::emit (xdem_file.cpp) statement for statement, the same tokens in the same order; writes directly into one
// pre-sized buffer with a bit-exact direct-mapped cache for snprintf("%.17g") (most QEC circuits share ~50 distinct p).
std::string emit_fast(const File& F, const char* header_comment) {
    const size_t cmt_len = header_comment ? std::strlen(header_comment) : 0;
    auto digits = [](long long v) { size_t d = 1; for (; v >= 10; v /= 10) ++d; return d; };
    const size_t dcol = digits(std::max<long long>({(long long)F.D - 1, (long long)F.O - 1, 0}));
    const size_t dax = digits(std::max<long long>((long long)F.axes.size() - 1, 0));
    const size_t dg = digits(std::max<long long>((long long)F.r - 1, 0));
    const size_t dh = digits(std::max<long long>((long long)F.m - 1, 0));
    size_t est = 256 + cmt_len;
    for (const Axis& ax : F.axes) {
        size_t ni = 0, nk = 0;
        for (uint64_t w : ax.img.w) ni += (size_t)__builtin_popcountll(w);
        for (uint64_t w : ax.k) nk += (size_t)__builtin_popcountll(w);
        est += 32 + dax + ni * (2 + dcol) + nk * (2 + dg) + ax.hidden.size() * (2 + dh);
    }
    est += F.num_lines() * 43 + F.flip_cols.size() * (2 + dcol) + F.tau_ax.size() * (2 + dax) +
           (F.rot.size() + F.late.size()) * (3 + dax);
    FastOut out(est + 64);
    out.ensure(256 + cmt_len);
    out.put_lit("xdem 1 detectors "); out.put_i(F.D);
    out.put_lit(" observables "); out.put_i(F.O);
    out.put_lit(" gauge "); out.put_i(F.r);
    out.put_lit(" hidden "); out.put_i(F.m);
    out.put_lit(" tc "); out.put_i(F.tc);
    out.put_c('\n');
    if (cmt_len) out.put_s(header_comment, cmt_len);
    auto target = [&](int j) {
        if (j < F.D) { out.put_c('D'); out.put_i(j); }
        else { out.put_c('L'); out.put_i(j - F.D); }
    };
    for (size_t a = 0; a < F.axes.size(); ++a) {
        const Axis& ax = F.axes[a];
        size_t ni = 0, nk = 0;
        for (uint64_t w : ax.img.w) ni += (size_t)__builtin_popcountll(w);
        for (uint64_t w : ax.k) nk += (size_t)__builtin_popcountll(w);
        out.ensure(64 + ni * 16 + nk * 16 + ax.hidden.size() * 16);
        out.put_lit("axis Q"); out.put_u(a);
        if (ax.b) out.put_lit(" sign -");
        bool first = true;
        for (size_t w = 0; w < ax.img.w.size(); ++w)
            for (uint64_t x = ax.img.w[w]; x; x &= x - 1) {
                if (first) { out.put_lit(" img"); first = false; }
                out.put_c(' '); target((int)(w * 64 + (size_t)__builtin_ctzll(x)));
            }
        first = true;
        for (size_t w = 0; w < ax.k.size(); ++w)
            for (uint64_t x = ax.k[w]; x; x &= x - 1) {
                if (first) { out.put_lit(" gauge"); first = false; }
                out.put_lit(" g"); out.put_u(w * 64 + (size_t)__builtin_ctzll(x));
            }
        first = true;
        for (int32_t h : ax.hidden) {
            if (first) { out.put_lit(" hidden"); first = false; }
            out.put_lit(" h"); out.put_i(h);
        }
        out.put_c('\n');
    }
    struct ProbEntry { uint64_t bits = 0; uint8_t len = 0; char str[31]; };
    std::array<ProbEntry, 512> pcache{};
    for (size_t i = 0; i < F.num_lines(); ++i) {
        const size_t nf = (size_t)(F.flip_off[i + 1] - F.flip_off[i]);
        const size_t nt = (size_t)(F.tau_off[i + 1] - F.tau_off[i]);
        const size_t nr = (size_t)(F.rot_off[i + 1] - F.rot_off[i]);
        const size_t nl = (size_t)(F.late_off[i + 1] - F.late_off[i]);
        out.ensure(64 + (nf + nt + nr + nl) * 16);
        uint64_t pbits = 0;
        std::memcpy(&pbits, &F.p[i], sizeof pbits);
        ProbEntry& pe = pcache[((pbits * 0x9e3779b97f4a7c15ull) >> 55) & 511u];
        if (XTIM_UNLIKELY(pe.len == 0 || pe.bits != pbits)) {
            pe.bits = pbits;
            pe.len = (uint8_t)std::snprintf(pe.str, sizeof pe.str, "%.17g", F.p[i]);
        }
        out.put_lit("error("); out.put_s(pe.str, pe.len); out.put_c(')');
        for (uint64_t t = F.flip_off[i]; t < F.flip_off[i + 1]; ++t) { out.put_c(' '); target(F.flip_cols[t]); }
        if (nt > 0) {
            out.put_lit(" x");
            for (uint64_t t = F.tau_off[i]; t < F.tau_off[i + 1]; ++t) { out.put_lit(" Q"); out.put_i(F.tau_ax[t]); }
        }
        if (nr > 0) {
            out.put_lit(" rot");
            for (uint64_t t = F.rot_off[i]; t < F.rot_off[i + 1]; ++t) {
                if (F.rot[t].e == 1) out.put_lit(" +Q"); else out.put_lit(" -Q");
                out.put_i(F.rot[t].axis);
            }
        }
        if (nl > 0) {
            out.put_lit(" late");
            for (uint64_t t = F.late_off[i]; t < F.late_off[i + 1]; ++t) {
                if (F.late[t].e == 1) out.put_lit(" +Q"); else out.put_lit(" -Q");
                out.put_i(F.late[t].axis);
            }
        }
        out.put_c('\n');
    }
    return out.finish();
}

// ── Task 6: the sparse line-key builder (== the export's dense xdem_key; see the header) ─────────────────────────────
// Why it is the same key. The dense builder computes, per mechanism: f = XOR of the flip ids (a bitset), Elt / Egt =
// sum over (g, x_g) and residue terms (v, e) of -(sign * e) mod 4 at axis a (fault_rotations), then for each field and
// each axis with exponent 2: f ^= img_a and the entry -> 0 (fold_field), then lt / gt = the nonzero entries by axis
// ascending and f's set bits ascending. Here the same sums are taken at the same axes (mod-4 addition and XOR commute,
// so the order of the terms is immaterial), the folds read img_a only where it is nonzero (XOR with a zero word is
// the identity), and the outputs are read off the touched axes / words sorted ascending, which are a superset of the
// nonzero ones (an untouched entry is zero). tau and x are copied from sig in its order, as xdem_key / xdem_x do.
void LeanKeyBuilder::init(const Header& H, const std::vector<Axis>& axes, const std::vector<std::pair<int, int>>& xid,
                          int ncols, int Gl) {
    H_ = &H;
    axes_ = &axes;
    xid_ = &xid;
    ncols_ = ncols;
    nx_ = (int)xid.size();
    Gl_ = Gl;
    const size_t W = words_for((long long)ncols), A = axes.size();
    img_nz_.assign(A, {});
    for (size_t a = 0; a < A; ++a) {
        if (axes[a].img.w.size() != W)
            throw std::logic_error("xdem LeanKeyBuilder: an axis image of width other than D + O (engine bug)");
        for (size_t w = 0; w < W; ++w)
            if (axes[a].img.w[w]) img_nz_[a].push_back((uint32_t)w);
    }
    res_tab_.assign(H.groups.size(), {});
    for (size_t g = 0; g < H.groups.size(); ++g) {
        const std::string& gn = H.groups[g].gate;
        const uint32_t lim = (gn == "T" || gn == "T_DAG") ? 2u
                           : (gn == "CS" || gn == "CS_DAG") ? 4u
                           : (gn == "CCZ") ? 8u : 0u;
        for (uint32_t xx = 1; xx < lim; ++xx) res_tab_[g][xx] = &residue_terms(gn, xx);
    }
    elt_.assign(A, 0);
    egt_.assign(A, 0);
    axis_hit_.assign(A, 0);
    axes_list_.clear();
    f_.assign(W, 0);
    word_hit_.assign(W, 0);
    words_list_.clear();
    dirty_ = false;
}

void LeanKeyBuilder::reset_scratch() {
    std::fill(elt_.begin(), elt_.end(), 0);
    std::fill(egt_.begin(), egt_.end(), 0);
    std::fill(axis_hit_.begin(), axis_hit_.end(), 0);
    std::fill(f_.begin(), f_.end(), 0);
    std::fill(word_hit_.begin(), word_hit_.end(), 0);
    axes_list_.clear();
    words_list_.clear();
    dirty_ = false;
}

void LeanKeyBuilder::finish_into(LineKey& K, bool flips_strict) {
    if (!x_.empty()) {
        const int32_t A = (int32_t)elt_.size();
        for (const auto& [g, xg] : x_) {                   // fault_rotations, at the axes hit
            const Group& gr = H_->groups[(size_t)g];
            std::vector<uint8_t>& E = g < Gl_ ? elt_ : egt_;
            const std::vector<std::pair<int, int>>& terms =
                (xg < 8u && res_tab_[(size_t)g][xg]) ? *res_tab_[(size_t)g][xg] : residue_terms(gr.gate, xg);
            for (const auto& [v, e] : terms) {
                const auto& [a, sgn] = gr.v_axis[(size_t)(v - 1)];
                if (a < 0) continue;                       // an identity axis: a global phase
                if (a >= A) throw std::logic_error("xdem LeanKeyBuilder: an axis id beyond the axes (engine bug)");
                if (!axis_hit_[(size_t)a]) { axis_hit_[(size_t)a] = 1; axes_list_.push_back(a); }
                E[(size_t)a] = (uint8_t)((E[(size_t)a] + 4 - ((sgn * e) & 3)) & 3);   // -(sign * e) mod 4
            }
        }
        std::sort(axes_list_.begin(), axes_list_.end());
        const std::vector<Axis>& axes = *axes_;
        for (int32_t a : axes_list_) {                     // fold_field on both fields, then the entries (ascending)
            uint8_t& lt = elt_[(size_t)a];
            uint8_t& gt = egt_[(size_t)a];
            const int folds = (lt == 2) + (gt == 2);        // two folds of the same image cancel
            if (folds == 1 && !img_nz_[(size_t)a].empty()) {
                if (flips_strict) {
                    for (int32_t fid : K.f) {
                        const uint32_t w = (uint32_t)fid >> 6;
                        touch_word(w);
                        f_[w] ^= 1ull << (fid & 63);
                    }
                    K.f.clear();
                    flips_strict = false;
                }
                for (uint32_t w : img_nz_[(size_t)a]) { touch_word(w); f_[w] ^= axes[(size_t)a].img.w[w]; }
            }
            if (lt == 2) lt = 0;
            if (gt == 2) gt = 0;
            if (lt) K.lt.push_back({a, lt});
            if (gt) K.gt.push_back({a, gt});
            lt = 0;
            gt = 0;
            axis_hit_[(size_t)a] = 0;
        }
        axes_list_.clear();
    }
    if (!flips_strict) {
        std::sort(words_list_.begin(), words_list_.end());
        for (uint32_t w : words_list_) {
            for (uint64_t b = f_[w]; b; b &= b - 1) K.f.push_back((int32_t)(w * 64 + (uint32_t)__builtin_ctzll(b)));
            f_[w] = 0;
            word_hit_[w] = 0;
        }
        words_list_.clear();
    }
    dirty_ = false;
}

void LeanKeyBuilder::build_into(const std::vector<int32_t>& sig, int side, LineKey& K) {
    if (!H_)   // release() nulls the pointers and frees the scratch: a build needs init() again (review M5)
        throw std::logic_error("xdem LeanKeyBuilder: build before init() or after release() (engine bug)");
    if (dirty_) reset_scratch();
    dirty_ = true;
    K.side = side;
    K.f.clear();
    K.tau.clear();
    K.lt.clear();
    K.gt.clear();
    x_.clear();
    bool flips_strict = true;
    int32_t prev_f = -1;
    for (int32_t id : sig) {
        if (id < 0) throw std::logic_error("xdem LeanKeyBuilder: a negative converter id (engine bug)");
        if (id < ncols_) {
            if (flips_strict && id > prev_f) {
                K.f.push_back(id);
                prev_f = id;
            } else {
                if (flips_strict) {
                    for (int32_t fid : K.f) {
                        const uint32_t w = (uint32_t)fid >> 6;
                        touch_word(w);
                        f_[w] ^= 1ull << (fid & 63);
                    }
                    K.f.clear();
                    flips_strict = false;
                }
                const uint32_t w = (uint32_t)id >> 6;
                touch_word(w);
                f_[w] ^= 1ull << (id & 63);
            }
        } else if (id < ncols_ + nx_) {
            const auto& [g, bit] = (*xid_)[(size_t)(id - ncols_)];
            if (x_.empty() || x_.back().first != g) x_.push_back({g, 0u});
            x_.back().second |= 1u << bit;
        } else {
            K.tau.push_back(id - ncols_ - nx_);
        }
    }
    finish_into(K, flips_strict);
}

void LeanKeyBuilder::build_into_bitset(const int32_t* ids, const uint64_t* bits, size_t uw, int side, LineKey& K) {
    if (!H_)
        throw std::logic_error("xdem LeanKeyBuilder: build before init() or after release() (engine bug)");
    if (dirty_) reset_scratch();
    dirty_ = true;
    K.side = side;
    K.f.clear();
    K.tau.clear();
    K.lt.clear();
    K.gt.clear();
    x_.clear();
    for (size_t w = 0; w < uw; ++w) {
        for (uint64_t m = bits[w]; m; m &= m - 1) {
            const int32_t id = ids[w * 64 + (size_t)__builtin_ctzll(m)];
            if (id < 0) throw std::logic_error("xdem LeanKeyBuilder: a negative converter id (engine bug)");
            if (id < ncols_) {
                K.f.push_back(id);
            } else if (id < ncols_ + nx_) {
                const auto& [g, bit] = (*xid_)[(size_t)(id - ncols_)];
                if (x_.empty() || x_.back().first != g) x_.push_back({g, 0u});
                x_.back().second |= 1u << bit;
            } else {
                K.tau.push_back(id - ncols_ - nx_);
            }
        }
    }
    finish_into(K, /*flips_strict=*/true);
}

LineKey LeanKeyBuilder::build(const std::vector<int32_t>& sig, int side) {
    LineKey K;
    build_into(sig, side, K);
    return K;
}

void LeanKeyBuilder::release() {
    std::vector<std::vector<uint32_t>>().swap(img_nz_);
    std::vector<std::array<const std::vector<std::pair<int, int>>*, 8>>().swap(res_tab_);
    std::vector<uint8_t>().swap(elt_);
    std::vector<uint8_t>().swap(egt_);
    std::vector<uint8_t>().swap(axis_hit_);
    std::vector<int32_t>().swap(axes_list_);
    std::vector<uint64_t>().swap(f_);
    std::vector<uint8_t>().swap(word_hit_);
    std::vector<uint32_t>().swap(words_list_);
    std::vector<std::pair<int, uint32_t>>().swap(x_);
    dirty_ = false;
    H_ = nullptr;   // the init() arguments may be gone: build_into refuses until init() runs again
    axes_ = nullptr;
    xid_ = nullptr;
    ncols_ = nx_ = Gl_ = 0;
}

namespace {
std::atomic<bool> g_key_check{false};
std::atomic<long long> g_key_compared{0}, g_key_mismatched{0};
}  // namespace

void set_lean_key_check_for_test(bool on) {
    if (on) {
        g_key_compared.store(0, std::memory_order_relaxed);
        g_key_mismatched.store(0, std::memory_order_relaxed);
    }
    g_key_check.store(on, std::memory_order_relaxed);
}
bool lean_key_check_on() { return g_key_check.load(std::memory_order_relaxed); }
void lean_key_check_record(bool same) {
    g_key_compared.fetch_add(1, std::memory_order_relaxed);
    if (!same) g_key_mismatched.fetch_add(1, std::memory_order_relaxed);
}
std::pair<long long, long long> lean_key_check_counts() {
    return {g_key_compared.load(std::memory_order_relaxed), g_key_mismatched.load(std::memory_order_relaxed)};
}

namespace {

// Word-parallel exact-phase backward conjugation G^dag M G across TW column-words (64 columns/word).
// phase(t) = ((ph0 >> t) & 1) + 2 * ((ph1 >> t) & 1) (mod 4).
inline void sweep_gate_backward_wp(uint8_t kind, int a, int b, size_t TW,
                                   std::vector<uint64_t>& X, std::vector<uint64_t>& Z,
                                   std::vector<uint64_t>& ph0, std::vector<uint64_t>& ph1) {
    uint64_t* xa = X.data() + (size_t)a * TW;
    uint64_t* za = Z.data() + (size_t)a * TW;
    switch (kind) {
        case Skeleton::H:
            for (size_t w = 0; w < TW; ++w) {
                const uint64_t xv = xa[w], zv = za[w];
                ph1[w] ^= xv & zv;
                xa[w] = zv;
                za[w] = xv;
            }
            break;
        case Skeleton::S:   // backward = S^dag M S -> conj_sdg: za ^= xa; phase += 3 * xa
            for (size_t w = 0; w < TW; ++w) {
                const uint64_t m = xa[w];
                za[w] ^= m;
                ph1[w] ^= (~ph0[w]) & m;
                ph0[w] ^= m;
            }
            break;
        case Skeleton::SDG: // backward = S M S^dag -> conj_s: za ^= xa; phase += 1 * xa
            for (size_t w = 0; w < TW; ++w) {
                const uint64_t m = xa[w];
                za[w] ^= m;
                ph1[w] ^= ph0[w] & m;
                ph0[w] ^= m;
            }
            break;
        case Skeleton::X:
            for (size_t w = 0; w < TW; ++w) ph1[w] ^= za[w];
            break;
        case Skeleton::Z:
            for (size_t w = 0; w < TW; ++w) ph1[w] ^= xa[w];
            break;
        case Skeleton::Y:
            for (size_t w = 0; w < TW; ++w) ph1[w] ^= xa[w] ^ za[w];
            break;
        case Skeleton::CX: {
            uint64_t* xb = X.data() + (size_t)b * TW;
            uint64_t* zb = Z.data() + (size_t)b * TW;
            for (size_t w = 0; w < TW; ++w) {
                xb[w] ^= xa[w];
                za[w] ^= zb[w];
            }
            break;
        }
        case Skeleton::CZ: {
            uint64_t* xb = X.data() + (size_t)b * TW;
            uint64_t* zb = Z.data() + (size_t)b * TW;
            for (size_t w = 0; w < TW; ++w) {
                const uint64_t xc = xa[w], xt = xb[w];
                ph1[w] ^= xc & xt;
                zb[w] ^= xc;
                za[w] ^= xt;
            }
            break;
        }
        default:
            break;
    }
}

void seed_col_planes(int N, const std::vector<std::pair<int, int>>& reads,
                     const std::vector<std::vector<int>>& col_recs,
                     size_t TW, std::vector<uint64_t>& X, std::vector<uint64_t>& Z,
                     std::vector<uint64_t>& ph0, std::vector<uint64_t>& ph1,
                     std::vector<uint8_t>& col_empty) {
    const size_t T = col_recs.size();
    X.assign((size_t)N * TW, 0);
    Z.assign((size_t)N * TW, 0);
    ph0.assign(TW, 0);
    ph1.assign(TW, 0);
    col_empty.assign(T, 0);
    std::vector<int> odd;
    for (size_t t = 0; t < T; ++t) {
        odd = col_recs[t];
        std::sort(odd.begin(), odd.end());
        size_t w = 0;
        for (size_t i = 0; i < odd.size();) {
            size_t j = i;
            while (j < odd.size() && odd[j] == odd[i]) ++j;
            if ((j - i) & 1) odd[w++] = odd[i];
            i = j;
        }
        odd.resize(w);
        if (odd.empty()) { col_empty[t] = 1; continue; }
        const size_t tw = t >> 6;
        const uint64_t tb = 1ull << (t & 63);
        int ny = 0;
        for (int j : odd) {
            const auto [b, q] = reads[(size_t)j];
            if (b != 2) X[(size_t)q * TW + tw] |= tb;
            if (b != 0) Z[(size_t)q * TW + tw] |= tb;
            if (b == 1) ++ny;
        }
        if (ny & 1) ph0[tw] |= tb;
        if (ny & 2) ph1[tw] |= tb;
    }
}

}  // namespace

bool clifford_column_expectations(const Circuit& deferred,
                                  const std::vector<std::pair<int, int>>& reads,
                                  const std::vector<std::vector<int>>& col_recs,
                                  std::vector<double>& out_exp,
                                  std::vector<uint8_t>& out_det) {
    const size_t T = col_recs.size();
    out_exp.assign(T, 1.0);
    out_det.assign(T, 1);
    if (T == 0) return true;
    const int N = deferred.n;
    const size_t TW = words_for((int)T);
    std::vector<uint64_t> X, Z, ph0, ph1;
    std::vector<uint8_t> col_empty;
    seed_col_planes(N, reads, col_recs, TW, X, Z, ph0, ph1, col_empty);

    for (size_t i = deferred.stream.size(); i-- > 0;) {
        const Instr& ins = deferred.stream[i];
        if (ins.kind != Instr::Kind::Gate) continue;
        uint8_t k = Skeleton::LOC;
        int a = ins.targets[0], b = ins.targets.size() > 1 ? ins.targets[1] : -1;
        switch (ins.gate) {
            case GateKind::H:   k = Skeleton::H; break;
            case GateKind::S:   k = Skeleton::S; break;
            case GateKind::SDG: k = Skeleton::SDG; break;
            case GateKind::X:   k = Skeleton::X; break;
            case GateKind::Y:   k = Skeleton::Y; break;
            case GateKind::Z:   k = Skeleton::Z; break;
            case GateKind::CX:  k = Skeleton::CX; break;
            case GateKind::CZ:  k = Skeleton::CZ; break;
            default: return false;
        }
        sweep_gate_backward_wp(k, a, b, TW, X, Z, ph0, ph1);
    }

    std::vector<uint64_t> any_x(TW, 0);
    for (int q = 0; q < N; ++q) {
        const uint64_t* xq = X.data() + (size_t)q * TW;
        for (size_t w = 0; w < TW; ++w) any_x[w] |= xq[w];
    }
    for (size_t t = 0; t < T; ++t) {
        if (col_empty[t]) { out_det[t] = 1; out_exp[t] = 1.0; continue; }
        const size_t tw = t >> 6;
        const uint64_t tb = 1ull << (t & 63);
        if (any_x[tw] & tb) {
            out_det[t] = 0;
            out_exp[t] = 0.0;
        } else {
            const int ph = (int)(((ph0[tw] >> (t & 63)) & 1ull) | (((ph1[tw] >> (t & 63)) & 1ull) << 1));
            out_det[t] = 1;
            out_exp[t] = (ph == 2) ? -1.0 : 1.0;
        }
    }
    return true;
}

bool algebraic_column_expectations(const WriterModel& wm,
                                   const std::vector<int>& col_target_ids,
                                   const std::vector<std::vector<int>>& col_recs,
                                   std::vector<double>& out_exp,
                                   std::vector<uint8_t>& out_det) {
    const size_t T = col_recs.size();
    out_exp.assign(T, 1.0);
    out_det.assign(T, 1);
    if (T == 0) return true;
    const Skeleton& sk = *wm.sk;
    const Header& H = wm.header;
    const int A = (int)H.axes.size(), N = sk.N, r = H.r;
    const size_t TW = words_for((int)T);

    // 1. Word-parallel exact-phase backward sweep over sk.ops for all T columns.
    std::vector<uint64_t> X, Z, ph0, ph1;
    std::vector<uint8_t> col_empty;
    seed_col_planes(N, sk.reads, col_recs, TW, X, Z, ph0, ph1, col_empty);
    for (size_t i = sk.ops.size(); i-- > 0;) {
        const Skeleton::Op& o = sk.ops[i];
        if (o.kind == Skeleton::LOC) continue;
        sweep_gate_backward_wp(o.kind, o.a, o.b, TW, X, Z, ph0, ph1);
    }

    auto getb = [](const std::vector<uint64_t>& w, size_t i) {
        return (i >> 6) < w.size() && (((w[i >> 6] >> (i & 63)) & 1ull) != 0);
    };

    // 2. Rotation counts n_a (mod 8) and w_a = n_a (1 - 2 b_a) mod 4.
    std::vector<int> n_ax((size_t)A, 0);
    for (const Group& gr : H.groups)
        for (size_t vi = 0; vi < gr.v_axis.size(); ++vi) {
            const auto [a, s] = gr.v_axis[vi];
            if (a < 0) continue;
            n_ax[(size_t)a] = ((n_ax[(size_t)a] + s * gate_rotation_count(gr.gate, (uint32_t)(vi + 1))) % 8 + 8) % 8;
        }
    std::vector<uint8_t> wa((size_t)A);
    for (int a = 0; a < A; ++a)
        wa[(size_t)a] = (uint8_t)(((n_ax[(size_t)a] * (H.axes[(size_t)a].b ? -1 : 1)) % 4 + 4) % 4);

    // 3. Fully reduced RREF echelon of X(U^dag Q_a U) (N bits) with combinations (A bits).
    const size_t NW = (size_t)(N + 63) / 64, AW = (size_t)A / 64 + 1, RW = std::max<size_t>(1, words_for(r));
    std::vector<std::vector<uint64_t>> rows, comb;
    std::vector<int32_t> pivot_row((size_t)N, -1);
    std::vector<int32_t> app;
    for (int a = 0; a < A; ++a) {
        std::vector<uint64_t> v = sk.axis_p0[(size_t)a].x, c(AW, 0);
        v.resize(NW, 0);
        c[(size_t)a >> 6] |= 1ull << (a & 63);
        app.clear();
        for (size_t w = 0; w < NW; ++w)
            for (uint64_t b = v[w]; b; b &= b - 1) {
                const size_t q = w * 64 + (size_t)__builtin_ctzll(b);
                if (q < (size_t)N && pivot_row[q] >= 0) app.push_back(pivot_row[q]);
            }
        for (int32_t i : app) {
            for (size_t w = 0; w < NW; ++w) v[w] ^= rows[(size_t)i][w];
            for (size_t w = 0; w < AW; ++w) c[w] ^= comb[(size_t)i][w];
        }
        int h = -1;
        for (size_t w = 0; w < NW && h < 0; ++w)
            if (v[w]) h = (int)(w * 64 + (size_t)__builtin_ctzll(v[w]));
        if (h < 0) continue;
        for (size_t i = 0; i < rows.size(); ++i)
            if (getb(rows[i], (size_t)h)) {
                for (size_t w = 0; w < NW; ++w) rows[i][w] ^= v[w];
                for (size_t w = 0; w < AW; ++w) comb[i][w] ^= c[w];
            }
        pivot_row[(size_t)h] = (int32_t)rows.size();
        rows.push_back(std::move(v));
        comb.push_back(std::move(c));
    }

    // 4. Transpose X (N x T) into per-column wire lists, and axis images (A x (D+O)) into per-target axis CSR.
    std::vector<size_t> xoff, ioff, cur;
    std::vector<int32_t> xidx, iidx;
    transpose_chunk((size_t)N, 0, (int)T,
                    [&](size_t q, size_t tw) { return X[q * TW + tw]; },
                    xoff, cur, xidx);
    const int n_targets = H.D + H.O;
    transpose_chunk((size_t)A, 0, n_targets,
                    [&](size_t a, size_t tw) {
                        const auto& iw = H.axes[a].img.w;
                        return tw < iw.size() ? iw[tw] : 0ull;
                    },
                    ioff, cur, iidx);

    // 5. Evaluate each column algebraically via the Z4 quadratic form.
    std::vector<uint64_t> x(NW, 0), cB(AW, 0), kB(RW, 0);
    std::vector<uint8_t> alpha((size_t)r, 0), alpha_on((size_t)r, 0), brow_on((size_t)r, 0);
    std::vector<int32_t> alpha_list, brows, ap_axes;
    std::vector<std::vector<uint64_t>> beta((size_t)r);
    auto touch_alpha = [&](size_t i) { if (!alpha_on[i]) { alpha_on[i] = 1; alpha_list.push_back((int32_t)i); } };

    for (size_t t = 0; t < T; ++t) {
        if (col_empty[t]) { out_det[t] = 1; out_exp[t] = 1.0; continue; }
        const size_t x0 = xoff[t], x1 = xoff[t + 1];
        app.clear();
        for (size_t e = x0; e < x1; ++e)
            if (pivot_row[(size_t)xidx[e]] >= 0) app.push_back(pivot_row[(size_t)xidx[e]]);
        if (app.empty() && x1 > x0) {
            out_det[t] = 0;
            out_exp[t] = 0.0;
            continue;
        }
        std::fill(kB.begin(), kB.end(), 0);
        std::fill(cB.begin(), cB.end(), 0);
        bool has_B = false;
        if (!app.empty()) {
            for (size_t e = x0; e < x1; ++e) x[(size_t)xidx[e] >> 6] |= 1ull << (xidx[e] & 63);
            for (int32_t i : app) {
                for (size_t w = 0; w < NW; ++w) x[w] ^= rows[(size_t)i][w];
                for (size_t w = 0; w < AW; ++w) cB[w] ^= comb[(size_t)i][w];
            }
            bool nz = false;
            for (uint64_t w : x) nz |= w != 0;
            std::fill(x.begin(), x.end(), 0);
            if (nz) {
                out_det[t] = 0;
                out_exp[t] = 0.0;
                continue;
            }
            for (size_t w = 0; w < AW; ++w)
                for (uint64_t b = cB[w]; b; b &= b - 1) {
                    has_B = true;
                    const std::vector<uint64_t>& ka = H.axes[w * 64 + (size_t)__builtin_ctzll(b)].k;
                    for (size_t u = 0; u < RW && u < ka.size(); ++u) kB[u] ^= ka[u];
                }
        }

        // Accumulate alpha (mod 4) and beta (mod 2) over touched gauge variables.
        alpha_list.clear();
        brows.clear();
        ap_axes.clear();
        const size_t tid = (size_t)col_target_ids[t];
        for (size_t u = 0; u < RW; ++u)
            for (uint64_t b = kB[u]; b; b &= b - 1) {
                const size_t i = u * 64 + (size_t)__builtin_ctzll(b);
                touch_alpha(i);
                alpha[i] = 2;
            }
        int sum_n = 0, sum_nb = 0;
        if (tid < (size_t)n_targets)
            for (size_t ie = ioff[tid], ie_end = ioff[tid + 1]; ie < ie_end; ++ie) {
                const int a = iidx[ie];
                ap_axes.push_back(a);
                sum_n += n_ax[(size_t)a];
                sum_nb += n_ax[(size_t)a] * H.axes[(size_t)a].b;
                const uint8_t w_a = wa[(size_t)a];
                if (!w_a) continue;
                const std::vector<uint64_t>& ka = H.axes[(size_t)a].k;
                const size_t kw = std::min(RW, ka.size());
                for (size_t u = 0; u < kw; ++u)
                    for (uint64_t b = ka[u]; b; b &= b - 1) {
                        const size_t i = u * 64 + (size_t)__builtin_ctzll(b);
                        touch_alpha(i);
                        alpha[i] = (uint8_t)((alpha[i] + w_a) & 3);
                    }
                if (w_a & 1) {
                    for (size_t u = 0; u < kw; ++u)
                        for (uint64_t b = ka[u]; b; b &= b - 1) {
                            const size_t i = u * 64 + (size_t)__builtin_ctzll(b);
                            if (!brow_on[i]) {
                                brow_on[i] = 1;
                                brows.push_back((int32_t)i);
                                if (beta[i].empty()) beta[i].assign(RW, 0);
                            }
                            for (size_t v = 0; v < kw; ++v) beta[i][v] ^= ka[v];
                            beta[i][u] ^= 1ull << (i & 63);
                        }
                }
            }

        bool is_det = true;
        for (int32_t i : alpha_list) if (alpha[(size_t)i]) { is_det = false; break; }
        if (is_det)
            for (int32_t i : brows) {
                for (uint64_t bw : beta[(size_t)i]) if (bw) { is_det = false; break; }
                if (!is_det) break;
            }

        if (is_det) {
            // Reset sparse scratch before next column.
            for (int32_t i : alpha_list) { alpha[(size_t)i] = 0; alpha_on[(size_t)i] = 0; }
            for (int32_t i : brows) { std::fill(beta[(size_t)i].begin(), beta[(size_t)i].end(), 0); brow_on[(size_t)i] = 0; }

            // Exact sign: W = (U^dag P_t U) * prod_{a in cB} axis_p0[a].
            const size_t tw = t >> 6;
            const uint64_t tb = 1ull << (t & 63);
            int w_phase = (int)(((ph0[tw] >> (t & 63)) & 1ull) | (((ph1[tw] >> (t & 63)) & 1ull) << 1));
            int bB = 0;
            if (has_B) {
                Pauli W(N);
                W.phase = w_phase;
                for (size_t e = x0; e < x1; ++e) W.setx(xidx[e]);
                for (int q = 0; q < N; ++q)
                    if (Z[(size_t)q * TW + tw] & tb) W.setz(q);
                for (size_t w = 0; w < AW; ++w)
                    for (uint64_t b = cB[w]; b; b &= b - 1) {
                        const int a = (int)(w * 64) + __builtin_ctzll(b);
                        pmul_into(W, sk.axis_p0[(size_t)a]);
                        bB ^= H.axes[(size_t)a].b;
                    }
                w_phase = W.phase & 3;
            }
            const int ph8 = ((2 * w_phase + 4 * bB - sum_n + 2 * sum_nb) % 8 + 8) % 8;
            if (ph8 != 0 && ph8 != 4) return false;
            out_det[t] = 1;
            out_exp[t] = (ph8 == 4) ? -1.0 : 1.0;
        } else {
            // Non-deterministic: evaluate gauss_z4 on the touched local gauge variables.
            const int m = (int)alpha_list.size();
            const size_t mw = std::max<size_t>(1, words_for(m));
            std::vector<int> loc((size_t)r, -1);
            std::vector<uint8_t> al((size_t)m, 0);
            for (int li = 0; li < m; ++li) {
                const int gi = alpha_list[(size_t)li];
                loc[(size_t)gi] = li;
                al[(size_t)li] = alpha[(size_t)gi];
            }
            std::vector<std::vector<uint64_t>> adj((size_t)m, std::vector<uint64_t>(mw, 0));
            for (int32_t gi : brows) {
                const int li = loc[(size_t)gi];
                if (li < 0) continue;
                const auto& row = beta[(size_t)gi];
                for (size_t u = 0; u < RW; ++u)
                    for (uint64_t b = row[u]; b; b &= b - 1) {
                        const int gj = (int)(u * 64) + __builtin_ctzll(b);
                        const int lj = loc[(size_t)gj];
                        if (lj >= 0 && lj != li) adj[(size_t)li][(size_t)lj >> 6] |= 1ull << (lj & 63);
                    }
            }
            // Reset sparse scratch.
            for (int32_t i : alpha_list) { alpha[(size_t)i] = 0; alpha_on[(size_t)i] = 0; }
            for (int32_t i : brows) { std::fill(beta[(size_t)i].begin(), beta[(size_t)i].end(), 0); brow_on[(size_t)i] = 0; }

            const GaussZ4 G = gauss_z4(std::move(al), std::move(adj));
            if (G.zero) {
                out_det[t] = 0;
                out_exp[t] = 0.0;
            } else {
                // Non-zero fractional expectation (0 < |<P>| < 1, e.g. 1/sqrt(2)): fall back to
                // bare-state framed_expectation for exact 64-bit IEEE-754 bit parity with F5 tests.
                return false;
            }
        }
    }
    return true;
}

}  // namespace qeccore::xdem
