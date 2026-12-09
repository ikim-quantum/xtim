#include "qeccore/stab_disentangle.hpp"
#include <cstddef>
#include "qeccore/pauli_kernels.hpp"
#include <stdexcept>
#include <cassert>

namespace qeccore {

namespace {

constexpr int DG_H = 0, DG_S = 1, DG_SDG = 2, DG_X = 3, DG_Y = 4, DG_Z = 5,
              DG_CX = 6, DG_CZ = 7;

// Branchless single-Pauli conjugation rules M <- G M G†
inline void conj_h(Pauli& M, int q) {
    const size_t w = (size_t)(q >> 6);
    const int b = q & 63;
    const uint64_t x = (M.x[w] >> b) & 1ull;
    const uint64_t z = (M.z[w] >> b) & 1ull;
    const uint64_t d = (x ^ z) << b;
    M.x[w] ^= d;
    M.z[w] ^= d;
    M.phase = (M.phase + 2 * (int)(x & z)) & 3;
}
inline void conj_s(Pauli& M, int q) {
    const size_t w = (size_t)(q >> 6);
    const int b = q & 63;
    const uint64_t x = (M.x[w] >> b) & 1ull;
    M.z[w] ^= x << b;
    M.phase = (M.phase + (int)x) & 3;
}
inline void conj_sdg(Pauli& M, int q) {
    const size_t w = (size_t)(q >> 6);
    const int b = q & 63;
    const uint64_t x = (M.x[w] >> b) & 1ull;
    M.z[w] ^= x << b;
    M.phase = (M.phase + 3 * (int)x) & 3;
}
inline void conj_x(Pauli& M, int q) {
    const uint64_t z = (M.z[(size_t)(q >> 6)] >> (q & 63)) & 1ull;
    M.phase = (M.phase + 2 * (int)z) & 3;
}
inline void conj_y(Pauli& M, int q) {
    const size_t w = (size_t)(q >> 6);
    const int b = q & 63;
    const uint64_t xz = ((M.x[w] ^ M.z[w]) >> b) & 1ull;
    M.phase = (M.phase + 2 * (int)xz) & 3;
}
inline void conj_z(Pauli& M, int q) {
    const uint64_t x = (M.x[(size_t)(q >> 6)] >> (q & 63)) & 1ull;
    M.phase = (M.phase + 2 * (int)x) & 3;
}
inline void conj_cx(Pauli& M, int c, int t) {
    const size_t wc = (size_t)(c >> 6), wt = (size_t)(t >> 6);
    const int bc = c & 63, bt = t & 63;
    const uint64_t xc = (M.x[wc] >> bc) & 1ull;
    const uint64_t zt = (M.z[wt] >> bt) & 1ull;
    M.x[wt] ^= xc << bt;
    M.z[wc] ^= zt << bc;
}
inline void conj_cz(Pauli& M, int c, int t) {
    const size_t wc = (size_t)(c >> 6), wt = (size_t)(t >> 6);
    const int bc = c & 63, bt = t & 63;
    const uint64_t xc = (M.x[wc] >> bc) & 1ull;
    const uint64_t xt = (M.x[wt] >> bt) & 1ull;
    M.z[wt] ^= xc << bt;
    M.z[wc] ^= xt << bc;
    M.phase = (M.phase + 2 * (int)(xc & xt)) & 3;
}

inline void conj_gate(Pauli& M, const DisentangleGate& g) {
    switch (g.op) {
        case DG_H:   conj_h(M, g.a);        break;
        case DG_S:   conj_s(M, g.a);        break;
        case DG_SDG: conj_sdg(M, g.a);      break;
        case DG_X:   conj_x(M, g.a);        break;
        case DG_Y:   conj_y(M, g.a);        break;
        case DG_Z:   conj_z(M, g.a);        break;
        case DG_CX:  conj_cx(M, g.a, g.b);  break;
        case DG_CZ:  conj_cz(M, g.a, g.b);  break;
        default: throw std::logic_error("conj_gate(DisentangleGate): bad op");
    }
}

// GF(2) row vector over n bits, stored in ceil(n/64) uint64_t words.
// Word-packed: bit j lives in word j/64, bit j%64.  (Row XOR: qeccore::xor_into.)
static void set_bit(std::vector<uint64_t>& row, int j) {
    row[(size_t)j / 64] |= (uint64_t)1 << (j % 64);
}

}  // namespace

// Reduce n Pauli stabilizer generators to {+Z_0, ..., +Z_{n-1}} by conjugating with
// H/S/X/CX/CZ; the recorded gate list G maps |stabilized_state> -> e^{i theta}|0...0>.
// Step q fixes row q to +Z_q and clears column q from the remaining rows.
//
// Row permutation tracking: `row_of` is the ORIGINAL input row index that is now at
// position i after swaps. After reduction, the original generator `a` (= row_of[q] at
// the moment step q's pivot was row a) is encoded at qubit q. The returned `perm_out`
// (if non-null) satisfies: syndrome bit for original generator `a` = f(disentangled, perm[a])
// where perm[a] = the qubit that original row a was reduced to = q_of[a].
//
// GF(2) transformation tracking (trans_out): row multiply steps mix original generators.
// trans[a][j] = 1 iff original generator j was included in the row assigned to generator a.
// After applying all gates, bit perm[a] of the disentangled b vector equals
//   XOR_{j: trans[a][j]=1} fs[j]    (a XOR of original syndrome bits).
// Use recover_syndromes() to invert this and obtain individual fs[a] values.
std::vector<DisentangleGate> disentangle_from_generators(
    std::vector<Pauli> rows,
    std::vector<int>* perm_out,
    std::vector<std::vector<uint64_t>>* trans_out) {
    const int n = (int)rows.size();
    if (n == 0) {
        if (perm_out) perm_out->clear();
        if (trans_out) trans_out->clear();
        return {};
    }

    const int W = (n + 63) / 64;  // words per row

    // row_of[i] = original index of the generator currently at position i
    std::vector<int> row_of(n);
    for (int i = 0; i < n; ++i) row_of[i] = i;
    // perm[a] = qubit that original generator a was reduced to (filled as we go)
    std::vector<int> perm(n, -1);

    // combo[i] = GF(2) bitmask: which original generators have been combined into current rows[i].
    // Initially each row is just its own generator.
    std::vector<std::vector<uint64_t>> combo(n, std::vector<uint64_t>(W, 0));
    for (int i = 0; i < n; ++i) set_bit(combo[i], i);

    // trans[a] = combo[q] at the moment perm[a] = q was assigned.
    // Indexed by original generator a (not by qubit q).
    // Built up as each generator's qubit is assigned.
    std::vector<std::vector<uint64_t>> trans(n, std::vector<uint64_t>(W, 0));

    // Exactly lone +-Z_q (no X anywhere, Z only at q; the phase is checked by the caller): the
    // per-bit scan over r < n, word-parallel (bits >= n masked off, so it reads the same bits).
    const uint64_t last_mask = (n & 63) ? ((1ULL << (n & 63)) - 1) : ~0ULL;
    auto lone_z = [&](const Pauli& M, int q) {
        for (int t = 0; t < W; ++t) {
            const uint64_t m = (t == W - 1) ? last_mask : ~0ULL;
            const uint64_t zq = (t == (q >> 6)) ? (1ULL << (q & 63)) : 0;
            if ((M.x[t] & m) || ((M.z[t] & m) & ~zq)) return false;
        }
        return true;
    };

    std::vector<DisentangleGate> gates;
    // From step q on, rows [0, q) are never read again (the pivot / lone-Z searches, the checks
    // and the multiply-out all read rows >= q; only the gate list is returned), so emit conjugates
    // rows [q, n) only: the same gates and the same rows read, for any input (it conjugated all n
    // rows: half the work on average). (For a commuting input those rows stay +Z_r anyway.)
    int live_from = 0;
    auto emit = [&](int op, int a, int b = -1) {
        DisentangleGate g{op, a, b};
        for (int i = live_from; i < n; ++i) conj_gate(rows[(size_t)i], g);
        gates.push_back(g);
    };

    for (int q = 0; q < n; ++q) {
        live_from = q;
        // Fast path: a remaining row already EXACTLY +-Z_q
        {
            int zrow = -1;
            for (int i = q; i < n && zrow < 0; ++i) {
                const Pauli& M = rows[i];
                if (!M.zbit(q) || M.xbit(q) || (M.phase & 1)) continue;
                if (lone_z(M, q)) zrow = i;
            }
            if (zrow >= 0) {
                if (zrow != q) {
                    std::swap(rows[q], rows[zrow]);
                    std::swap(row_of[q], row_of[zrow]);
                    std::swap(combo[q], combo[zrow]);
                }
                // Assign: original generator row_of[q] maps to qubit q.
                perm[row_of[q]] = q;
                trans[row_of[q]] = combo[q];
                if (rows[q].phase == 2) emit(DG_X, q);
                for (int i = q + 1; i < n; ++i) {
                    if (rows[i].zbit(q)) {
                        rows[i].flipz(q);              // × (+Z_q): z_q cleared, phase unchanged
                        xor_into(combo[i], combo[q]);  // track GF(2) mixing
                    }
                }
                continue;
            }
        }
        // Pivot: a remaining row with X (else Z, after an H) content at qubit q
        int piv = -1;
        for (int i = q; i < n; ++i)
            if (rows[i].xbit(q)) { piv = i; break; }
        if (piv < 0) {
            for (int i = q; i < n; ++i)
                if (rows[i].zbit(q)) { piv = i; break; }
            if (piv < 0)
                throw std::runtime_error("disentangle_from_generators: no generator touches qubit");
            emit(DG_H, q);   // Z at q -> X at q in the pivot row
        }
        if (piv != q) {
            std::swap(rows[q], rows[piv]);
            std::swap(row_of[q], row_of[piv]);
            std::swap(combo[q], combo[piv]);
        }
        // Assign: original generator row_of[q] maps to qubit q.
        perm[row_of[q]] = q;
        trans[row_of[q]] = combo[q];

        // Clear X off-pivot via word bit-scans (ascending r).
        for (int w = 0; w < W; ++w) {
            uint64_t m = rows[q].x[(size_t)w] & ((w == W - 1) ? last_mask : ~0ull);
            if (w == (q >> 6)) m &= ~(1ull << (q & 63));
            while (m) {
                const int r = (w << 6) + __builtin_ctzll(m);
                m &= m - 1;
                emit(DG_CX, q, r);
            }
        }
        if (rows[q].zbit(q)) emit(DG_S, q);  // Y_q -> +-X_q
        // Clear Z off-pivot via word bit-scans (ascending r).
        for (int w = 0; w < W; ++w) {
            uint64_t m = rows[q].z[(size_t)w] & ((w == W - 1) ? last_mask : ~0ull);
            if (w == (q >> 6)) m &= ~(1ull << (q & 63));
            while (m) {
                const int r = (w << 6) + __builtin_ctzll(m);
                m &= m - 1;
                emit(DG_CZ, q, r);
            }
        }
        emit(DG_H, q);   // +-X_q -> +-Z_q
        if (rows[q].phase == 2) emit(DG_X, q);  // -Z_q -> +Z_q

        // Defensive check: row q must now be EXACTLY +Z_q
        const bool ok = rows[q].phase == 0 && rows[q].zbit(q) && lone_z(rows[q], q);
        if (!ok) throw std::runtime_error("disentangle_from_generators: row reduction failed");

        for (int i = q + 1; i < n; ++i) {  // multiply out +Z_q from remaining rows
            if (rows[i].zbit(q)) {
                rows[i].flipz(q);              // × (+Z_q): z_q cleared, phase unchanged
                xor_into(combo[i], combo[q]);  // track GF(2) mixing
            }
        }
    }
    if (perm_out) *perm_out = perm;
    if (trans_out) *trans_out = trans;
    return gates;
}

// F2 (D): the reduction above on sparse rows (the header has the contract).
//
// Why a lone ±Z_c row is static until step c, for commuting rows: a gate emitted at step q < c acts on qubits q and
// the pivot row's support; the only gate that would change a row with Z at c alone is CX(q, c), emitted when the
// pivot has X at c — then the pivot anticommutes with Z_c, so no commuting input has both; CZ(q, c) changes rows with
// X at q or c (none here), S / H / X at q touch only rows with support at q. At step c the row equal to ±Z_c is
// unique (two such rows would be dependent), so the fast path takes it: an X(c) when its sign is −, then Z_c is
// multiplied out of every later row (Pauli::multiply by +Z_c with no X-part: the z bit cleared, the phase unchanged).
// A lone row never pivots (no X; a Z at its own qubit is the fast path first). Hence only the other rows need their
// bits, counts and positions tracked; a row that becomes a lone ±Z_q by the reduction is found through the per-qubit
// lists. Anticommuting inputs the proof excludes are detected where they would first matter (a CX onto a static
// row's qubit) and refused.
std::vector<DisentangleGate> disentangle_from_generators_sparse(std::vector<SparsePauli> in) {
    const int n = (int)in.size();
    if (n == 0) return {};
    for (const SparsePauli& s : in)
        if (s.n != n) throw std::runtime_error("disentangle_from_generators_sparse: a row's qubit count differs from the row count");

    // positions: row_at[p] = the row id at position p, pos_of[id] its position (the swaps of the dense routine)
    std::vector<int> row_at((size_t)n), pos_of((size_t)n);
    for (int i = 0; i < n; ++i) row_at[(size_t)i] = pos_of[(size_t)i] = i;

    // the static rows: lone ±Z_c (phase even), by qubit
    std::vector<int> lone_row_at((size_t)n, -1);
    std::vector<uint8_t> lone_phase((size_t)n, 0);
    // the dynamic rows: dense copies with support counts; per-qubit superset lists of the rows with X / Z there
    struct Dyn { int id; Pauli P; int cx, cz; bool done; };
    std::vector<Dyn> dyn;
    std::vector<std::vector<int>> colx((size_t)n), colz((size_t)n);
    for (int i = 0; i < n; ++i) {
        SparsePauli& s = in[(size_t)i];
        if (s.x.empty() && s.z.size() == 1 && !(s.phase & 1)) {
            const int c = s.z[0];
            if (lone_row_at[(size_t)c] >= 0)
                throw std::runtime_error("disentangle_from_generators: no generator touches qubit");   // two ±Z_c rows: dependent
            lone_row_at[(size_t)c] = i;
            lone_phase[(size_t)c] = (uint8_t)s.phase;
        } else {
            const int d = (int)dyn.size();
            dyn.push_back({i, to_dense(s), (int)s.x.size(), (int)s.z.size(), false});
            for (int32_t q : s.x) colx[(size_t)q].push_back(d);
            for (int32_t q : s.z) colz[(size_t)q].push_back(d);
        }
        std::vector<int32_t>().swap(s.x);
        std::vector<int32_t>().swap(s.z);
    }
    std::vector<SparsePauli>().swap(in);

    std::vector<DisentangleGate> gates;
    std::vector<int> stamp(dyn.size(), -1);
    int epoch = 0;
    std::vector<int> hit;      // the distinct live dynamic rows gathered from one or two lists
    auto gather = [&](int q, bool want_x, bool want_z) {
        hit.clear();
        ++epoch;
        if (want_x) for (int d : colx[(size_t)q]) if (!dyn[(size_t)d].done && dyn[(size_t)d].P.xbit(q) && stamp[(size_t)d] != epoch) { stamp[(size_t)d] = epoch; hit.push_back(d); }
        if (want_z) for (int d : colz[(size_t)q]) if (!dyn[(size_t)d].done && dyn[(size_t)d].P.zbit(q) && stamp[(size_t)d] != epoch) { stamp[(size_t)d] = epoch; hit.push_back(d); }
    };
    // conjugate one dynamic row by a gate on (a, b): counts and lists follow the bits that change at the targets
    auto conj_row = [&](Dyn& d, const DisentangleGate& g) {
        const bool xa0 = d.P.xbit(g.a), za0 = d.P.zbit(g.a);
        const bool xb0 = g.b >= 0 && d.P.xbit(g.b), zb0 = g.b >= 0 && d.P.zbit(g.b);
        conj_gate(d.P, g);
        const bool xa1 = d.P.xbit(g.a), za1 = d.P.zbit(g.a);
        const bool xb1 = g.b >= 0 && d.P.xbit(g.b), zb1 = g.b >= 0 && d.P.zbit(g.b);
        d.cx += (int)xa1 - (int)xa0 + (int)xb1 - (int)xb0;
        d.cz += (int)za1 - (int)za0 + (int)zb1 - (int)zb0;
        const int di = (int)(&d - dyn.data());
        if (xa1 && !xa0) colx[(size_t)g.a].push_back(di);
        if (za1 && !za0) colz[(size_t)g.a].push_back(di);
        if (xb1 && !xb0) colx[(size_t)g.b].push_back(di);
        if (zb1 && !zb0) colz[(size_t)g.b].push_back(di);
    };
    // emit a gate: conjugate every live row it changes (the dense routine conjugates all rows at positions >= q;
    // on the rows it leaves unchanged the conjugation is the identity)
    auto emit1 = [&](int op, int q) {
        const DisentangleGate g{op, q, -1};
        gather(q, op != DG_X, op != DG_S);          // H: X or Z at q; S: X at q; X: Z at q
        for (int d : hit) conj_row(dyn[(size_t)d], g);
        gates.push_back(g);
    };
    auto emit2 = [&](int op, int a, int b) {
        const DisentangleGate g{op, a, b};
        if (op == DG_CX) {
            if (lone_row_at[(size_t)b] >= 0)         // a static Z_b with a pivot X_b: anticommuting generators
                throw std::runtime_error("disentangle_from_generators_sparse: anticommuting generators (a lone Z row against a pivot's X)");
            gather(a, true, false);                   // X at a, or Z at b
            ++epoch;
            for (int d : hit) stamp[(size_t)d] = epoch;
            for (int d : colz[(size_t)b]) if (!dyn[(size_t)d].done && dyn[(size_t)d].P.zbit(b) && stamp[(size_t)d] != epoch) { stamp[(size_t)d] = epoch; hit.push_back(d); }
        } else {                                      // CZ: X at a or X at b
            gather(a, true, false);
            ++epoch;
            for (int d : hit) stamp[(size_t)d] = epoch;
            for (int d : colx[(size_t)b]) if (!dyn[(size_t)d].done && dyn[(size_t)d].P.xbit(b) && stamp[(size_t)d] != epoch) { stamp[(size_t)d] = epoch; hit.push_back(d); }
        }
        for (int d : hit) conj_row(dyn[(size_t)d], g);
        gates.push_back(g);
    };
    auto swap_pos = [&](int q, int id) {
        const int p = pos_of[(size_t)id];
        if (p == q) return;
        const int other = row_at[(size_t)q];
        row_at[(size_t)q] = id; pos_of[(size_t)id] = q;
        row_at[(size_t)p] = other; pos_of[(size_t)other] = p;
    };
    auto multiply_out = [&](int q, int except) {       // Z_q out of every live dynamic row with Z at q (not `except`)
        gather(q, false, true);
        for (int d : hit) {
            if (d == except) continue;
            dyn[(size_t)d].P.flipz(q);                // × (+Z_q): the z bit cleared, the phase unchanged (no X-part in Z_q)
            dyn[(size_t)d].cz -= 1;
        }
    };
    std::vector<int> supp;
    auto support = [&](const Pauli& P, bool isz) {    // ascending
        supp.clear();
        const std::vector<uint64_t>& v = isz ? P.z : P.x;
        for (size_t w = 0; w < v.size(); ++w)
            for (uint64_t bits = v[w]; bits; bits &= bits - 1) supp.push_back((int)(64 * w + __builtin_ctzll(bits)));
    };

    for (int q = 0; q < n; ++q) {
        // Fast path: the row exactly ±Z_q (static, or a dynamic row reduced to it)
        int zid = -1, zd = -1, zphase = 0;
        if (lone_row_at[(size_t)q] >= 0) { zid = lone_row_at[(size_t)q]; zphase = lone_phase[(size_t)q]; }
        gather(q, false, true);
        for (int d : hit) {
            const Dyn& D = dyn[(size_t)d];
            if (D.cx == 0 && D.cz == 1 && !(D.P.phase & 1)) {
                if (zid >= 0) throw std::runtime_error("disentangle_from_generators: no generator touches qubit");   // two ±Z_q rows: dependent
                zid = D.id; zd = d; zphase = D.P.phase;
            }
        }
        if (zid >= 0) {
            swap_pos(q, zid);
            if (zphase == 2) emit1(DG_X, q);          // the chosen row becomes +Z_q; the others with Z at q flip sign
            if (zd >= 0) dyn[(size_t)zd].done = true;
            lone_row_at[(size_t)q] = -1;
            multiply_out(q, -1);
            continue;
        }
        // Pivot: the first live row by position with X at q, else with Z at q (after an H)
        int piv = -1, best = n + 1;
        gather(q, true, false);
        for (int d : hit) if (pos_of[(size_t)dyn[(size_t)d].id] < best) { best = pos_of[(size_t)dyn[(size_t)d].id]; piv = d; }
        if (piv < 0) {
            gather(q, false, true);
            for (int d : hit) if (pos_of[(size_t)dyn[(size_t)d].id] < best) { best = pos_of[(size_t)dyn[(size_t)d].id]; piv = d; }
            if (piv < 0) throw std::runtime_error("disentangle_from_generators: no generator touches qubit");
            emit1(DG_H, q);                           // Z at q -> X at q in the pivot row
        }
        swap_pos(q, dyn[(size_t)piv].id);
        support(dyn[(size_t)piv].P, false);           // clear X off-pivot (ascending r, re-read live as the dense routine does)
        for (int r : supp) if (r != q && dyn[(size_t)piv].P.xbit(r)) emit2(DG_CX, q, r);
        if (dyn[(size_t)piv].P.zbit(q)) emit1(DG_S, q);   // Y_q -> ±X_q
        support(dyn[(size_t)piv].P, true);            // clear Z off-pivot
        for (int r : supp) if (r != q && dyn[(size_t)piv].P.zbit(r)) emit2(DG_CZ, q, r);
        emit1(DG_H, q);                               // ±X_q -> ±Z_q
        if (dyn[(size_t)piv].P.phase == 2) emit1(DG_X, q);   // -Z_q -> +Z_q
        {
            const Dyn& D = dyn[(size_t)piv];
            const bool ok = D.P.phase == 0 && D.P.zbit(q) && D.cx == 0 && D.cz == 1;
            if (!ok) throw std::runtime_error("disentangle_from_generators: row reduction failed");
        }
        dyn[(size_t)piv].done = true;
        multiply_out(q, piv);
    }
    return gates;
}

// Recover individual syndrome bits from the disentangled state.
//
// After applying the disentangle circuit, the b-offset at qubit perm[a] holds
//   b[perm[a]] = XOR_{j: trans[a][j]=1} fs[j]
// where fs[j] is the syndrome of original generator j.
//
// Because the row multiplies only affect LATER rows (i > q at step q), generator a is
// combined only with generators that were assigned to qubits BEFORE perm[a] in step order.
// This means we can recover individual syndromes by forward substitution in step order
// (processing generators in the order they were assigned, i.e., sorted by perm[a]).
//
// Step-order recovery:
//   For each generator a in ascending perm[a] order:
//     raw[a] = b[perm[a]]  (the disentangled bit)
//     fs[a]  = raw[a] XOR (XOR_{j != a: trans[a][j]=1} fs[j])
//            = raw[a] XOR (XOR_{j: trans[a][j]=1 AND j was processed before a} fs[j])
// The second form is valid because trans[a] only has bits set for generators j whose
// perm[j] < perm[a] (they were processed at earlier steps q' < q).
void recover_syndromes(int n, const AffineState& dis_ray,
                       const std::vector<int>& perm,
                       const std::vector<std::vector<uint64_t>>& trans,
                       std::vector<uint8_t>& fs) {
    fs.assign(n, 0);
    if (n == 0) return;

    // Build step_order[q] = the generator a s.t. perm[a] = q, for q = 0..n-1.
    std::vector<int> step_order(n, -1);
    for (int a = 0; a < n; ++a) {
        if (perm[a] >= 0 && perm[a] < n) step_order[perm[a]] = a;
    }

    // Forward substitution: process in order q = 0, 1, ..., n-1.
    for (int q = 0; q < n; ++q) {
        int a = step_order[q];
        if (a < 0) continue;  // shouldn't happen for a valid disentangle

        // Raw bit at qubit q in the disentangled state.
        // AffineState b-offset: b[q] is the q-th bit of the base point.
        // For a k=0 stabilizer state post-disentangle, this is deterministic.
        // Use z_expectation or directly read b.
        // z_expectation returns +1 (bit=0) or -1 (bit=1) if Z-deterministic.
        int ze = dis_ray.z_expectation(q);
        assert(ze != 0 && "recover_syndromes: non-deterministic qubit post-disentangle (invalid generator set)");
        uint8_t raw = (ze == -1) ? 1 : 0;

        // Undo contributions from generators already solved (earlier steps).
        // trans[a][j] = 1 means original gen j was mixed into this row.
        // Those j have perm[j] < q (processed earlier), so fs[j] is known.
        uint8_t xor_acc = 0;
        const std::vector<uint64_t>& row = trans[a];
        const int W = (int)row.size();
        for (int w = 0; w < W; ++w) {
            uint64_t m = row[(size_t)w];
            while (m) {
                const int j = (w << 6) + __builtin_ctzll(m);
                m &= m - 1;
                if (j < n && j != a) xor_acc ^= fs[j];
            }
        }
        fs[a] = raw ^ xor_acc;
    }
}

// Apply one DisentangleGate to an AffineState (using its public gate API).
void apply_disentangle_gate(AffineState& s, const DisentangleGate& g) {
    switch (g.op) {
        case DG_H:   s.apply_h(g.a);          break;
        case DG_S:   s.apply_s(g.a);          break;
        case DG_SDG: s.apply_sdg(g.a);        break;
        case DG_X:   s.apply_x(g.a);          break;
        case DG_Y:   s.apply_y(g.a);          break;
        case DG_Z:   s.apply_z(g.a);          break;
        case DG_CX:  s.apply_cx(g.a, g.b);   break;
        case DG_CZ:  s.apply_cz(g.a, g.b);   break;
        default: throw std::logic_error("apply_disentangle_gate: bad op");
    }
}

}  // namespace qeccore
