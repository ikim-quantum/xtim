#include "qeccore/pauli_rotation_form.hpp"
#include "qeccore/pauli_diagonalize.hpp"   // J-b1 P5: settle_even_entries synthesizes G
#include "qeccore/pauli_kernels.hpp"       // F3: the sparse rows' kernels (pmul_into / pmul_sparse, bit-identical)
#include <cstddef>
#include <memory>
#include <utility>

#include <cassert>
#include <stdexcept>

namespace qeccore {

// ---------------------------------------------------------------------------
// Pauli key (phase-independent): x words || z words.
// ---------------------------------------------------------------------------
std::string pauli_key(const Pauli& p) {
    std::string s;
    s.reserve((p.x.size() + p.z.size()) * sizeof(uint64_t));
    auto push = [&](const std::vector<uint64_t>& w) {
        for (uint64_t v : w)
            for (int b = 0; b < 8; ++b) s.push_back(char((v >> (8 * b)) & 0xff));
    };
    push(p.x);
    push(p.z);
    return s;
}

static inline int mod4(int p) { return ((p % 4) + 4) % 4; }
static inline int mod16(int c) { return ((c % 16) + 16) % 16; }

static Pauli pauliXq(int n, int q) { Pauli p(n); p.setx(q); return p; }
static Pauli pauliZq(int n, int q) { Pauli p(n); p.setz(q); return p; }

// ---------------------------------------------------------------------------
// Clifford conjugation g Q g^{-1}, returning a *signed* Pauli (phase ∈ {0,2}
// for sign on a Hermitian Pauli, or {0..3} in general). Computed exactly by
// mapping each generator X_q / Z_q of Q to its Heisenberg image under g.
// ---------------------------------------------------------------------------
struct XZImage { Pauli imgX, imgZ; };

static XZImage conj_generators(int n, GateKind g, const std::vector<int>& t) {
    XZImage r{Pauli(n), Pauli(n)};
    int a = t[0];
    switch (g) {
        case GateKind::X:  // X X X = X ; X Z X = -Z
            r.imgX = pauliXq(n, a);
            r.imgZ = pauliZq(n, a); r.imgZ.phase = 2;
            break;
        case GateKind::Z:  // Z X Z = -X ; Z Z Z = Z
            r.imgX = pauliXq(n, a); r.imgX.phase = 2;
            r.imgZ = pauliZq(n, a);
            break;
        case GateKind::Y:  // Y X Y = -X ; Y Z Y = -Z
            r.imgX = pauliXq(n, a); r.imgX.phase = 2;
            r.imgZ = pauliZq(n, a); r.imgZ.phase = 2;
            break;
        case GateKind::H:  // H X H = Z ; H Z H = X
            r.imgX = pauliZq(n, a);
            r.imgZ = pauliXq(n, a);
            break;
        case GateKind::S:  // S X S^d = Y = i XZ ; S Z S^d = Z
            r.imgX = pauliXq(n, a); r.imgX.setz(a); r.imgX.phase = 1;  // i XZ = Y
            r.imgZ = pauliZq(n, a);
            break;
        case GateKind::SDG:  // S^d X S = -Y = -i XZ ; S^d Z S = Z
            r.imgX = pauliXq(n, a); r.imgX.setz(a); r.imgX.phase = 3;  // -i XZ = -Y
            r.imgZ = pauliZq(n, a);
            break;
        default:
            throw std::logic_error("conj_generators: 2-qubit / non-Clifford handled elsewhere");
    }
    return r;
}

// Two-qubit gate generator images. control a, target b.
static Pauli img_X(int n, GateKind g, int a, int b, int q) {
    Pauli p(n);
    if (g == GateKind::CX) {
        if (q == a) { p.setx(a); p.setx(b); }   // X_a -> X_a X_b
        else        { p.setx(b); }               // X_b -> X_b
    } else { // CZ
        if (q == a) { p.setx(a); p.setz(b); }    // X_a -> X_a Z_b
        else        { p.setx(b); p.setz(a); }    // X_b -> X_b Z_a
    }
    return p;
}
static Pauli img_Z(int n, GateKind g, int a, int b, int q) {
    Pauli p(n);
    if (g == GateKind::CX) {
        if (q == a) { p.setz(a); }               // Z_a -> Z_a
        else        { p.setz(a); p.setz(b); }    // Z_b -> Z_a Z_b
    } else { // CZ : Z_a -> Z_a, Z_b -> Z_b
        p.setz(q);
    }
    return p;
}

// Conjugate a signed Pauli Q by Clifford gate g (single or two qubit): g Q g^{-1}.
static Pauli conjugate(const Pauli& Q, GateKind g, const std::vector<int>& t) {
    int n = Q.n;
    int a = t[0];
    int b = (t.size() > 1) ? t[1] : -1;
    bool twoq = (g == GateKind::CX || g == GateKind::CZ);

    Pauli result(n);
    result.phase = mod4(Q.phase);
    for (int q = 0; q < n; ++q) {
        bool xb = Q.xbit(q), zb = Q.zbit(q);
        if (!xb && !zb) continue;
        bool touched = twoq ? (q == a || q == b) : (q == a);
        if (!touched) {
            if (xb) result = Pauli::multiply(result, pauliXq(n, q));
            if (zb) result = Pauli::multiply(result, pauliZq(n, q));
            continue;
        }
        if (twoq) {
            if (xb) result = Pauli::multiply(result, img_X(n, g, a, b, q));
            if (zb) result = Pauli::multiply(result, img_Z(n, g, a, b, q));
        } else {
            XZImage im = conj_generators(n, g, t);
            if (xb) result = Pauli::multiply(result, im.imgX);
            if (zb) result = Pauli::multiply(result, im.imgZ);
        }
    }
    return result;
}

// Inverse gate kind (only S/SDG are non-self-inverse in our Clifford set).
static GateKind inverse_gate(GateKind g) {
    if (g == GateKind::S) return GateKind::SDG;
    if (g == GateKind::SDG) return GateKind::S;
    return g;  // X,Y,Z,H,CX,CZ self-inverse
}

// Conjugate a Z-string by the inverse-frame of the whole C list:
//   P = C^{-1} · Zstring · C, with C = [g_1 .. g_m] (g_1 applied first).
//   = g_1^{-1} ( g_2^{-1} ( ... ( g_m^{-1} Z g_m ) ... ) g_1 ).
// Iterate i = m..1, each step P := g_i^{-1} P g_i = conjugate(P, inv(g_i)).
static Pauli conjugate_into_zero_frame(const Pauli& Zstring,
                                       const std::vector<CliffGate>& C) {
    Pauli P = Zstring;
    for (auto it = C.rbegin(); it != C.rend(); ++it)
        P = conjugate(P, inverse_gate(it->kind), it->targets);
    return P;
}

// ---------------------------------------------------------------------------
// The production path: the inverse frame maintained INCREMENTALLY.
//
// The walk above computes φ_C(Q) = C^{-1} Q C for the list C = [g_1 .. g_m]. Appending g_{m+1}
// gives φ_{C·g}(Q) = φ_C( g^{-1} Q g ) (the walk conjugates by the newest gate first), and each
// per-gate step is an exact automorphism of the Pauli group, so φ is too. Hence it suffices to keep
// the images of the generators, X_q -> φ(X_q), Z_q -> φ(Z_q), and update only the 1-2 qubits a
// gate touches: the new image of a generator G on those qubits is φ_old applied to the gate's
// local image g^{-1} G g — computed by the walk's OWN `conjugate` on a 1-/2-qubit relabelling, so
// the gate tables are shared with the oracle — i.e. i^{phase} Π_k φ_old(X_k)^{x_k} φ_old(Z_k)^{z_k}.
// A generator image then costs one row product per support qubit (O(n/64) words) instead of a
// walk over every gate, and the Pauli representation i^phase X^x Z^z (phase mod 4) is unique,
// so the result equals the walk's bits AND phase. The images are synced lazily (a circuit with no
// magic pays nothing). A gate outside the walk's well-defined domain (wrong arity, out-of-range
// or repeated targets) disables the frame and the walk itself serves every later term.
//
// F3: this dense frame (2n dense n-bit Paulis, N²/2 bytes) is no longer the production path; it is kept verbatim
// as the ORACLE of the sparse frame below (RotationFrameRoute::Dense, the test seam).
// ---------------------------------------------------------------------------
static inline void mul_into(Pauli& acc, const Pauli& b) {
    // acc := acc · b, exactly Pauli::multiply(acc, b) without the allocation.
    int sign = 0;
    for (size_t i = 0; i < acc.x.size(); ++i) sign += __builtin_popcountll(acc.z[i] & b.x[i]);
    for (size_t i = 0; i < acc.x.size(); ++i) { acc.x[i] ^= b.x[i]; acc.z[i] ^= b.z[i]; }
    acc.phase = ((acc.phase + b.phase + 2 * (sign & 1)) % 4 + 4) % 4;
}

class DenseInverseFrame {
public:
    explicit DenseInverseFrame(int n) : n_(n) {}

    // Bring the images up to date with C (gates C[applied_..]). false ⇒ use the walk.
    bool sync(const std::vector<CliffGate>& C) {
        if (!ok_) return false;
        if (!init_) {
            X_.reserve((size_t)n_); Z_.reserve((size_t)n_);
            for (int q = 0; q < n_; ++q) { X_.push_back(pauliXq(n_, q)); Z_.push_back(pauliZq(n_, q)); }
            init_ = true;
        }
        for (; applied_ < C.size(); ++applied_)
            if (!append(C[applied_])) { ok_ = false; return false; }
        return true;
    }

    // φ(Q) for the synced list: i^{Q.phase} Π_q φ(X_q)^{x_q} φ(Z_q)^{z_q}.
    Pauli image(const Pauli& Q) const {
        Pauli r(n_);
        r.phase = mod4(Q.phase);
        for (size_t w = 0; w < Q.x.size(); ++w) {
            uint64_t m = Q.x[w] | Q.z[w];
            while (m) {
                int q = (int)(w * 64) + __builtin_ctzll(m);
                m &= m - 1;
                if (Q.xbit(q)) mul_into(r, X_[(size_t)q]);
                if (Q.zbit(q)) mul_into(r, Z_[(size_t)q]);
            }
        }
        return r;
    }

private:
    bool append(const CliffGate& gate) {
        const GateKind g = gate.kind;
        const std::vector<int>& t = gate.targets;
        const bool twoq = (g == GateKind::CX || g == GateKind::CZ);
        const int m = twoq ? 2 : 1;
        if ((int)t.size() != m) return false;
        for (int k = 0; k < m; ++k) if (t[(size_t)k] < 0 || t[(size_t)k] >= n_) return false;
        if (twoq && t[0] == t[1]) return false;
        const std::vector<int> mini = twoq ? std::vector<int>{0, 1} : std::vector<int>{0};
        const GateKind ginv = inverse_gate(g);
        Pauli nx[2], nz[2];
        for (int j = 0; j < m; ++j) {
            for (int which = 0; which < 2; ++which) {
                Pauli G = which == 0 ? pauliXq(m, j) : pauliZq(m, j);
                Pauli L = conjugate(G, ginv, mini);          // g^{-1} G g, on the relabelled qubits
                Pauli img(n_);
                img.phase = mod4(L.phase);
                for (int k = 0; k < m; ++k) {
                    if (L.xbit(k)) mul_into(img, X_[(size_t)t[(size_t)k]]);
                    if (L.zbit(k)) mul_into(img, Z_[(size_t)t[(size_t)k]]);
                }
                (which == 0 ? nx[j] : nz[j]) = std::move(img);
            }
        }
        for (int j = 0; j < m; ++j) {
            X_[(size_t)t[(size_t)j]] = std::move(nx[j]);
            Z_[(size_t)t[(size_t)j]] = std::move(nz[j]);
        }
        return true;
    }

    int n_;
    size_t applied_ = 0;
    bool init_ = false, ok_ = true;
    std::vector<Pauli> X_, Z_;
};

// ---------------------------------------------------------------------------
// F3: the same frame on rows stored by support.
//
// The dense frame above holds 2n n-bit Paulis (N²/2 bytes: 6.9 GB at windowed surface d = 13, the whole compile
// peak after F2) and pays O(n/64) words per touched row per gate whatever the row's weight. This frame holds the
// same 2n operators φ(X_q), φ(Z_q) as SparsePauli rows (ascending supports) and multiplies them with the S2-T1
// kernels, each bit-identical to the dense routine (pauli_kernels.hpp, pinned by test_sparse_pauli.cpp): a Pauli
// i^phase X^x Z^z is a unique representation, so the images — bits AND phase — equal the dense frame's exactly,
// and the form built on them is byte-identical (tests/test_f3_rotation_frame.py against both oracles).
//   * sync: a gate's new images are products of ≤ 4 of the touched wires' OLD rows (the dense frame's recipe, the
//     same operand order), O(Σ weight of the operands) each; a row the gate leaves as the same operator (a CX's
//     X_target / Z_control, a CZ's Z rows) is not rewritten. Per gate O(Σ|touched rows|), no O(n) term.
//   * image(Q): i^{Q.phase} Π_q φ(X_q)^{x_q} φ(Z_q)^{z_q} folded into one dense Pauli with pmul_into(dense, sparse):
//     the dense frame's product in the dense frame's order.
//   * the storage rule (F2 piece B's rule, per row): a row whose sparse bytes — 4·(|x| + |z|) — exceed the dense
//     row's — 16·ceil(n/64) — is held as the dense Pauli instead, the SAME operator; the exact size comparison,
//     no constant. Memory is Σ min(sparse, dense) per row: O(Σ weights) on the circuits whose images are narrow,
//     never more than the dense frame on any. A dense row is read by the dense kernel (pmul_into(dense, dense),
//     bit-identical to mul_into) and a product with a dense operand is folded densely, then stored by the rule.
// ---------------------------------------------------------------------------
class SparseInverseFrame {
public:
    explicit SparseInverseFrame(int n) : n_(n), W_((size_t)(n + 63) / 64) {}

    bool sync(const std::vector<CliffGate>& C) {
        if (!ok_) return false;
        if (!init_) {
            rows_.resize((size_t)2 * (size_t)n_);
            for (int q = 0; q < n_; ++q) {
                Row& x = rows_[idx(q, 0)]; x.s.n = n_; x.s.x.push_back(q);
                Row& z = rows_[idx(q, 1)]; z.s.n = n_; z.s.z.push_back(q);
            }
            init_ = true;
        }
        for (; applied_ < C.size(); ++applied_)
            if (!append(C[applied_])) { ok_ = false; return false; }
        return true;
    }

    Pauli image(const Pauli& Q) const {
        Pauli r(n_);
        r.phase = mod4(Q.phase);
        for (size_t w = 0; w < Q.x.size(); ++w) {
            uint64_t m = Q.x[w] | Q.z[w];
            while (m) {
                int q = (int)(w * 64) + __builtin_ctzll(m);
                m &= m - 1;
                if (Q.xbit(q)) mul_row(r, rows_[idx(q, 0)]);
                if (Q.zbit(q)) mul_row(r, rows_[idx(q, 1)]);
            }
        }
        return r;
    }

    // TEST ONLY: the rows' representation and what they allocate (RotationFormCheck).
    void rows_report(RotationFrameRows& o) const {
        o.n = n_;
        o.synced = init_;
        o.dense_bytes = (size_t)2 * (size_t)n_ * 16 * W_;
        if (!init_) return;
        o.header_bytes = rows_.size() * sizeof(Row);
        for (const Row& r : rows_) {
            const size_t w = r.weight();
            const bool dense = r.dense();
            (dense ? o.rows_dense : o.rows_sparse) += 1;
            o.row_bytes += dense ? 16 * W_ : 4 * w;
            if (dense != (4 * w > 16 * W_)) ++o.rule_violations;
            o.capacity_bytes += 4 * (r.s.x.capacity() + r.s.z.capacity());
            if (dense) { o.capacity_bytes += 8 * (r.d->x.capacity() + r.d->z.capacity()); o.header_bytes += sizeof(Pauli); }
            o.weight_sum += w;
            if (w > o.weight_max) o.weight_max = w;
        }
    }

private:
    // A row holds exactly its payload: a sparse row's vectors are right-sized copies (capacity = size; the product is
    // computed in acc_/tmp_, whose capacity stays with the scratch), a dense row is a W-word Pauli out of line. So
    // the frame's heap is Σ_row min(4·weight, 16·W) + 64 B per row (+ 56 B per dense row) — nothing circulates.
    struct Row {
        SparsePauli s;               // the row when !d (canonical: ascending, duplicate-free; empty when dense)
        std::unique_ptr<Pauli> d;    // the row when dense (the rule), else null
        bool dense() const { return (bool)d; }
        size_t weight() const {
            if (!d) return s.x.size() + s.z.size();
            size_t w = 0;
            for (uint64_t v : d->x) w += (size_t)__builtin_popcountll(v);
            for (uint64_t v : d->z) w += (size_t)__builtin_popcountll(v);
            return w;
        }
    };
    static size_t idx(int q, int which) { return (size_t)2 * (size_t)q + (size_t)which; }   // which: 0 = X, 1 = Z
    static void mul_row(Pauli& acc, const Row& r) {
        if (r.d) pmul_into(acc, *r.d); else pmul_into(acc, r.s);
    }

    // Store the operator `acc` (sparse chain result) or `accd` (dense fold) into `out` by the rule.
    void store_sparse(Row& out, const SparsePauli& acc) {
        const size_t w = acc.x.size() + acc.z.size();
        if (4 * w > 16 * W_) {
            out.d = std::make_unique<Pauli>(to_dense(acc));
            std::vector<int32_t>().swap(out.s.x); std::vector<int32_t>().swap(out.s.z);
        } else {
            out.d.reset();
            out.s.n = acc.n; out.s.phase = acc.phase;
            std::vector<int32_t>(acc.x).swap(out.s.x);   // right-sized copies: capacity = size
            std::vector<int32_t>(acc.z).swap(out.s.z);
        }
    }
    void store_dense(Row& out, Pauli& accd) {
        size_t w = 0;
        for (uint64_t v : accd.x) w += (size_t)__builtin_popcountll(v);
        for (uint64_t v : accd.z) w += (size_t)__builtin_popcountll(v);
        if (4 * w > 16 * W_) {
            if (!out.d) out.d = std::make_unique<Pauli>();
            std::swap(*out.d, accd);                     // accd's vectors are exactly W words (reset_pauli_inplace)
            std::vector<int32_t>().swap(out.s.x); std::vector<int32_t>().swap(out.s.z);
        } else {
            out.s = from_dense(accd);                    // reserves exactly the support
            out.d.reset();
        }
    }

    bool append(const CliffGate& gate) {
        const GateKind g = gate.kind;
        const std::vector<int>& t = gate.targets;
        const bool twoq = (g == GateKind::CX || g == GateKind::CZ);
        const int m = twoq ? 2 : 1;
        if ((int)t.size() != m) return false;
        for (int k = 0; k < m; ++k) if (t[(size_t)k] < 0 || t[(size_t)k] >= n_) return false;
        if (twoq && t[0] == t[1]) return false;
        // O(1) zero-allocation fast paths for H, X, Y, Z (exact same operators, exact row capacities).
        if (g == GateKind::H) {
            std::swap(rows_[idx(t[0], 0)], rows_[idx(t[0], 1)]);
            return true;
        }
        auto flip_row_sign = [](Row& r) {
            if (r.d) r.d->phase = (r.d->phase + 2) & 3;
            else r.s.phase = (r.s.phase + 2) & 3;
        };
        if (g == GateKind::X) { flip_row_sign(rows_[idx(t[0], 1)]); return true; }
        if (g == GateKind::Z) { flip_row_sign(rows_[idx(t[0], 0)]); return true; }
        if (g == GateKind::Y) {
            flip_row_sign(rows_[idx(t[0], 0)]);
            flip_row_sign(rows_[idx(t[0], 1)]);
            return true;
        }
        const LocalImages& li = local_images(g, m);
        bool changed[4] = {false, false, false, false};
        for (int j = 0; j < m; ++j) {
            for (int which = 0; which < 2; ++which) {
                const Pauli& L = li.L[2 * j + which];              // g^{-1} G g, on the relabelled qubits
                const int ph = mod4(L.phase);
                // the operands, in the dense frame's order: X_[t_k] then Z_[t_k], k ascending
                const Row* ops[4]; int nops = 0;
                for (int k = 0; k < m; ++k) {
                    if (L.xbit(k)) ops[nops++] = &rows_[idx(t[(size_t)k], 0)];
                    if (L.zbit(k)) ops[nops++] = &rows_[idx(t[(size_t)k], 1)];
                }
                const Row& self = rows_[idx(t[(size_t)j], which)];
                if (nops == 1 && ph == 0 && ops[0] == &self) continue;   // the same operator: the row stays
                Row& out = scratch_[(size_t)(2 * j + which)];
                bool any_dense = false;
                for (int k = 0; k < nops; ++k) any_dense |= ops[k]->dense();
                if (!any_dense) {
                    acc_.n = n_; acc_.phase = ph; acc_.x.clear(); acc_.z.clear();
                    for (int k = 0; k < nops; ++k) { pmul_sparse(acc_, ops[k]->s, tmp_); std::swap(acc_, tmp_); }
                    store_sparse(out, acc_);
                } else {
                    reset_pauli_inplace(accd_, n_);
                    accd_.phase = ph;
                    for (int k = 0; k < nops; ++k) mul_row(accd_, *ops[k]);
                    store_dense(out, accd_);
                }
                changed[2 * j + which] = true;
            }
        }
        for (int j = 0; j < m; ++j)
            for (int which = 0; which < 2; ++which)
                if (changed[2 * j + which]) std::swap(rows_[idx(t[(size_t)j], which)], scratch_[(size_t)(2 * j + which)]);
        return true;
    }

    // The gate's local images g^{-1} X_j g / g^{-1} Z_j g on the relabelled 1-2 qubits, computed by the walk's OWN
    // `conjugate` (the gate tables stay shared with the oracle, as in the dense frame) — once per gate kind here,
    // not once per gate: the dense frame recomputes them per gate, ~10 small allocations each, the larger part of
    // its per-gate cost on the magic corpus (|C| ~ 10³–10⁴ gates of n ~ 10³ wires).
    struct LocalImages { bool ready = false; Pauli L[4]; };   // L[2j + which], which: 0 = X_j, 1 = Z_j
    const LocalImages& local_images(GateKind g, int m) {
        LocalImages& li = local_[(size_t)g];
        if (!li.ready) {
            const std::vector<int> mini = m == 2 ? std::vector<int>{0, 1} : std::vector<int>{0};
            const GateKind ginv = inverse_gate(g);
            for (int j = 0; j < m; ++j)
                for (int which = 0; which < 2; ++which)
                    li.L[2 * j + which] = conjugate(which == 0 ? pauliXq(m, j) : pauliZq(m, j), ginv, mini);
            li.ready = true;
        }
        return li;
    }

    int n_;
    size_t W_;
    size_t applied_ = 0;
    bool init_ = false, ok_ = true;
    LocalImages local_[(size_t)GateKind::CH + 1];   // indexed by GateKind; only the 8 Clifford kinds are ever asked
    std::vector<Row> rows_;       // rows_[2q] = φ(X_q), rows_[2q + 1] = φ(Z_q)
    Row scratch_[4];              // the new rows of a gate, swapped in after all are built from the OLD rows
    SparsePauli acc_, tmp_;       // the sparse product chain
    Pauli accd_;                  // the dense fold (a dense operand)
};

// ---------------------------------------------------------------------------
// Hermitian representative of a bit pattern: i^{(#Y) mod 2} X^x Z^z.
// (Y = i XZ is Hermitian.) Stored T-layer Pauli is ALWAYS this rep (phase 0/1).
// ---------------------------------------------------------------------------
static Pauli hermitian_rep(const Pauli& bits) {
    Pauli Q = bits;
    Q.phase = Q.xz_overlap() & 1;
    return Q;
}

// Split a signed Pauli into (Hermitian rep, sign ∈ {+1,-1}): Qsigned = sign·Q_h.
static std::pair<Pauli, int> split_sign(const Pauli& Qsigned) {
    Pauli Q = hermitian_rep(Qsigned);
    int delta = mod4(Qsigned.phase - Q.phase);  // must be 0 or 2
    assert(delta == 0 || delta == 2);
    return {Q, (delta == 0) ? 1 : -1};
}

static std::string pauli_str(const Pauli& p) {
    std::string s;
    for (int q = 0; q < p.n; ++q) {
        bool xb = p.xbit(q), zb = p.zbit(q);
        if (xb && zb) s += "Y" + std::to_string(q);
        else if (xb)  s += "X" + std::to_string(q);
        else if (zb)  s += "Z" + std::to_string(q);
    }
    if (s.empty()) s = "I";
    return s;
}

// ---------------------------------------------------------------------------
// Fold a signed magic generator (coeff c along Pauli Qsigned) into the ORDERED
// T-list, WITHOUT rejecting.  The generator is the most-recently-applied magic,
// so it enters at the OUTPUT (back) end and slides toward the INPUT (front).
//
//   Scan from back -> front:
//     * same Pauli (key match): combine coeffs mod 16; erase if 0; STOP.
//     * commutes: keep scanning past it.
//     * anticommutes: STOP, INSERT here (it cannot slide past).
//   If the scan reaches the front without folding: prepend (insert at front).
// ---------------------------------------------------------------------------
static void fold_term(PauliRotationForm& f, const Pauli& Qsigned, int c) {
    auto [Q, sgn] = split_sign(Qsigned);
    int cc = mod16(c * sgn);
    if (cc == 0) return;  // trivial rotation
    // "Same Pauli" is pauli_key equality (x words || z words, phase ignored); every entry is an
    // n-qubit Pauli, so that is exactly x == x && z == z — compared in place, no key strings.

    // Walk from the back (output) toward the front (input). `pos` is the index
    // at which we would INSERT (i.e. one past the entry we just inspected,
    // moving leftward).  Start pos = size (append at back).
    int i = (int)f.terms.size() - 1;
    for (; i >= 0; --i) {
        PauliRotationForm::Entry& e = f.terms[i];
        if (e.pauli.x == Q.x && e.pauli.z == Q.z) {
            // same Pauli -> combine coeffs.
            int nc = mod16(e.coeff + cc);
            if (nc == 0) f.terms.erase(f.terms.begin() + i);
            else e.coeff = nc;
            return;  // folded (STOP)
        }
        if (Pauli::commute(Q, e.pauli)) {
            continue;  // slide past
        }
        // anticommutes -> STOP, insert AFTER this entry (to its output side).
        f.terms.insert(f.terms.begin() + (i + 1),
                       PauliRotationForm::Entry{Q, cc});
        return;
    }
    // reached the input end without folding -> prepend at front.
    f.terms.insert(f.terms.begin(), PauliRotationForm::Entry{Q, cc});
}

// ---------------------------------------------------------------------------
// Main builder (deferred fold-then-check).
// ---------------------------------------------------------------------------
static bool pauli_exact_eq(const Pauli& a, const Pauli& b) {
    return a.n == b.n && a.phase == b.phase && a.x == b.x && a.z == b.z;
}

PauliRotationForm build_pauli_rotation_form(const Circuit& circuit, RotationFrameRoute route,
                                            RotationFormCheck* check) {
    PauliRotationForm f;
    f.n = circuit.n;
    int n = circuit.n;
    // P = C^{-1} · Q · C for the Clifford list accumulated so far: the sparse frame (production), or the dense frame
    // / the walk (the oracles, test seam). In check mode both frames are synced and every image compared.
    SparseInverseFrame sparse(n);
    DenseInverseFrame dense(n);
    auto walk = [&](const Pauli& Q) { return conjugate_into_zero_frame(Q, f.cliffords); };
    auto via_sparse = [&](bool& ok) { ok = sparse.sync(f.cliffords); };
    auto via_dense = [&](bool& ok) { ok = dense.sync(f.cliffords); };
    auto to_zero_frame = [&](const Pauli& Q) -> Pauli {
        if (route == RotationFrameRoute::Walk) return walk(Q);
        bool ok = false;
        if (route == RotationFrameRoute::Dense) via_dense(ok); else via_sparse(ok);
        Pauli P = !ok ? walk(Q) : (route == RotationFrameRoute::Dense ? dense.image(Q) : sparse.image(Q));
        if (check) {
            ++check->terms_checked;
            if (ok) ++check->frame_terms;
            if (check->rows_only) return P;
            auto record = [&](const Pauli& O, const char* what) {
                if (check->first_diff.empty() && !pauli_exact_eq(P, O))
                    check->first_diff = "term " + std::to_string(check->terms_checked - 1) +
                                        " (after " + std::to_string(f.cliffords.size()) +
                                        " Cliffords): route " + std::to_string(P.phase) + ":" +
                                        pauli_str(P) + " != " + what + " " + std::to_string(O.phase) + ":" +
                                        pauli_str(O);
            };
            bool ok2 = false;
            if (route == RotationFrameRoute::Dense) { via_sparse(ok2); record(ok2 ? sparse.image(Q) : walk(Q), "sparse frame"); }
            else { via_dense(ok2); record(ok2 ? dense.image(Q) : walk(Q), "dense frame"); }
            if (check->with_walk) record(walk(Q), "walk");
        }
        return P;
    };
    struct RowsReport {   // the rows at every return of the build
        RotationFormCheck* check; const SparseInverseFrame& sparse;
        ~RowsReport() { if (check) sparse.rows_report(check->rows); }
    } rows_report{check, sparse};
    using cd = std::complex<double>;
    const double PI = 3.14159265358979323846;
    const cd e_i_pi8 = cd(std::cos(PI / 8.0), std::sin(PI / 8.0));

    for (int k = 0; k < (int)circuit.stream.size(); ++k) {
        const Instr& ins = circuit.stream[k];
        if (ins.kind != Instr::Kind::Gate) continue;
        GateKind g = ins.gate;
        const std::vector<int>& t = ins.targets;

        switch (g) {
            // ---- Clifford gates: append to C (act last). T unchanged. ----
            case GateKind::X: case GateKind::Y: case GateKind::Z:
            case GateKind::S: case GateKind::SDG: case GateKind::H:
            case GateKind::CX: case GateKind::CZ:
                f.cliffords.push_back(CliffGate{g, t});
                break;

            // ---- non-Clifford diagonal: expand to Z-string π/8 generators ----
            case GateKind::T: {
                // T = e^{iπ/8} · exp(-i(π/8) Z) : coeff -1 on Z_q, global *= e^{iπ/8}.
                f.global_phase *= e_i_pi8;
                Pauli P = to_zero_frame(pauliZq(n, t[0]));
                fold_term(f, P, -1);
                break;
            }
            case GateKind::CS: {
                // CS = exp(i(π/8)(I-Z_a)(I-Z_b))
                //    = e^{iπ/8} · exp(-iπ/8 Z_a) exp(-iπ/8 Z_b) exp(+iπ/8 Z_aZ_b).
                int a = t[0], b = t[1];
                f.global_phase *= e_i_pi8;
                Pauli Za(n); Za.setz(a);
                Pauli Zb(n); Zb.setz(b);
                Pauli Zab(n); Zab.setz(a); Zab.setz(b);
                // Fold in order (each acts as the next-most-recent magic).
                fold_term(f, to_zero_frame(Za), -1);
                fold_term(f, to_zero_frame(Zb), -1);
                fold_term(f, to_zero_frame(Zab), +1);
                break;
            }
            case GateKind::CCZ: {
                // CCZ = exp(i(π/8)(I-Z_a)(I-Z_b)(I-Z_c))
                //  = e^{iπ/8} over: Z_a:-1,Z_b:-1,Z_c:-1, ZaZb:+1,ZaZc:+1,ZbZc:+1, ZaZbZc:-1.
                int a = t[0], b = t[1], c = t[2];
                f.global_phase *= e_i_pi8;
                auto Zstr = [&](std::vector<int> qs) {
                    Pauli p(n); for (int q : qs) p.setz(q); return p;
                };
                struct GC { Pauli P; int c; };
                std::vector<GC> gens = {
                    {Zstr({a}), -1}, {Zstr({b}), -1}, {Zstr({c}), -1},
                    {Zstr({a,b}), +1}, {Zstr({a,c}), +1}, {Zstr({b,c}), +1},
                    {Zstr({a,b,c}), -1},
                };
                for (auto& gen : gens)
                    fold_term(f, to_zero_frame(gen.P), gen.c);
                break;
            }
            case GateKind::CH: {
                // CH = (I⊗R_y(π/4)_t) · CZ(c,t) · (I⊗R_y(−π/4)_t)   [rightmost applied first].
                // Time order (first→last): rot(+1, Y_t) ; CZ(c,t) ; rot(−1, Y_t).
                // R_y(θ)=exp(−iθY/2) has determinant 1 ⇒ NO global phase (unlike T/CS/CCZ).
                // KEEP IN LOCKSTEP with the propagation-side decomposition (ppr_residual.cpp,
                // case GateKind::CH): same three sub-ops, same sign convention; each side is
                // independently pinned by its dense-unitary oracle.
                int c = t[0], tgt = t[1];
                Pauli Yt(n); Yt.setx(tgt); Yt.setz(tgt); Yt.phase = 1;  // Hermitian Y = i·XZ
                fold_term(f, to_zero_frame(Yt), +1);
                f.cliffords.push_back(CliffGate{GateKind::CZ, {c, tgt}});
                fold_term(f, to_zero_frame(Yt), -1);
                break;
            }
            default:
                // Out-of-class gate (e.g. H/CH on a live magic wire, or any gate the
                // diagonal-Clifford+T form cannot represent). Reject CLEANLY carrying the
                // deferred-stream index `k`, matching the OLD sweep's reject_gate_index
                // convention (>= 0 ⇒ propagation/class reject ⇒ exit 3), instead of throwing.
                f.rejected = true;
                f.reject_gate_index = k;
                f.reject_reason = "out-of-class gate at deferred index " + std::to_string(k) +
                                  ": not representable as a diagonal-Clifford + commuting-T form";
                return f;
        }
    }

    // ---- THE SINGLE decision -------------------------------------------------
    // Even-coeff entries are Clifford and may sit BETWEEN odd entries; settling
    // them into C conjugates the odd Paulis they pass, which can change those
    // odd axes (e.g. a CLIFFORD X between two Z's rotates the right Z to Y, so the
    // two magic rotations no longer commute). So the decisive commute test must
    // be run on the odd axes AFTER conceptually settling the evens to the output
    // (right) end.  We do this on a COPY of the axes (the materialized T is left
    // intact — applyRotation handles arbitrary even entries exactly).
    //
    // Settle rule: pull the leftmost even entry E (exponent t = coeff/2 of
    // exp(iπ/4 E)) rightward.  For each entry P to its right with t ODD and
    // {E,P}=0, the axis becomes E·P (the product); otherwise unchanged. Only the
    // AXIS matters for the commute test (signs are irrelevant to commutation).
    {
        struct W { Pauli p; int coeff; };
        std::vector<W> work;
        for (const auto& e : f.terms) work.push_back({e.pauli, e.coeff});

        // repeatedly remove the leftmost even entry, conjugating entries to its
        // right.
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t p = 0; p < work.size(); ++p) {
                if (work[p].coeff % 2 == 0) {
                    Pauli E = work[p].p;
                    int t = (work[p].coeff / 2);  // exponent parity is what matters
                    bool t_odd = (t & 1);
                    for (size_t r = p + 1; r < work.size(); ++r) {
                        if (t_odd && !Pauli::commute(E, work[r].p)) {
                            // axis -> E·P (product); phase irrelevant to commute.
                            Pauli prod = Pauli::multiply(E, work[r].p);
                            prod.phase = 0;
                            work[r].p = prod;
                        }
                    }
                    work.erase(work.begin() + p);
                    changed = true;
                    break;
                }
            }
        }

        // remaining `work` entries are all odd magic; test mutual commutation.
        for (size_t i = 0; i < work.size() && !f.rejected; ++i)
            for (size_t j = i + 1; j < work.size(); ++j)
                if (!Pauli::commute(work[i].p, work[j].p)) {
                    f.rejected = true;
                    f.reject_reason = "non-commuting magic: " + pauli_str(work[i].p) +
                                      " and " + pauli_str(work[j].p) + " anticommute";
                    f.reject_terms = {work[i].p, work[j].p};
                    break;
                }
    }
    return f;
}

void settle_even_entries(PauliRotationForm& f) {
    const int n = f.n;
    std::vector<std::vector<CliffGate>> prepends;
    std::vector<uint8_t> removed(f.terms.size(), 0);
    std::vector<int> qs;
    for (int p = (int)f.terms.size() - 1; p >= 0; --p) {
        if (f.terms[(size_t)p].coeff % 2) continue;
        const Pauli E = f.terms[(size_t)p].pauli;
        const int c = f.terms[(size_t)p].coeff;                  // in (0,16), even
        const int tm = (c / 2) & 3;                              // G = exp(i (c/2) π/4 E)
        for (size_t r = (size_t)p + 1; r < f.terms.size(); ++r) {   // later entries: P -> G† P G
            if (removed[r]) continue;
            PauliRotationForm::Entry& e = f.terms[r];
            if (Pauli::commute(E, e.pauli) || tm == 0) continue;
            if (tm == 2) { e.coeff = mod16(-e.coeff); continue; }
            Pauli prod = Pauli::multiply(E, e.pauli);            // E·P
            prod.phase = mod4(prod.phase + (tm == 1 ? 3 : 1));   // ∓ i E P
            auto [Q, sgn] = split_sign(prod);
            e.pauli = std::move(Q);
            e.coeff = mod16(e.coeff * sgn);
        }
        // G as gates (first applied first): C'† · V · S-power · V · C', with C' rot(c', D) C'† = rot(c, E).
        // rs-audit E2 (REVIEW-C I3): C' is aedf8c5's diagonalize_commuting_layer (Lagrangian completion, then the
        // disentangler), so the emitted Clifford list (normal_form's output_clifford, carried_compose, output_state)
        // is aedf8c5's gate for gate. 268bc72's per-qubit H/S diagonalizer gave an equivalent but different list, and
        // no E yields the same list under both (the completion adds gates on the other qubits even for E = Z_q).
        DiagResult d = diagonalize_commuting_layer({PauliRotationForm::Entry{E, c}}, n);
        auto [D, dsg] = split_sign(d.tz.at(0).zstring);
        const int cd = mod16(d.tz[0].coeff * dsg);       // even
        std::vector<CliffGate>& cprime = d.cprime;
        std::vector<CliffGate> g;
        for (auto it = cprime.rbegin(); it != cprime.rend(); ++it) {   // C'† first
            CliffGate h = *it;
            if (h.kind == GateKind::S) h.kind = GateKind::SDG;
            else if (h.kind == GateKind::SDG) h.kind = GateKind::S;
            g.push_back(std::move(h));
        }
        qs.clear();
        for (int q = 0; q < n; ++q) if (D.zbit(q)) qs.push_back(q);
        if (!qs.empty() && cd != 0) {
            const int last = qs.back();
            for (size_t a = 0; a + 1 < qs.size(); ++a) g.push_back(CliffGate{GateKind::CX, {qs[a], last}});
            const int td = (cd / 2) & 3;                 // exp(i td π/4 Z) = e^{i td π/4} (S†)^td
            if (td == 1) g.push_back(CliffGate{GateKind::SDG, {last}});
            else if (td == 2) g.push_back(CliffGate{GateKind::Z, {last}});
            else if (td == 3) g.push_back(CliffGate{GateKind::S, {last}});
            for (size_t a = 0; a + 1 < qs.size(); ++a) g.push_back(CliffGate{GateKind::CX, {qs[a], last}});
            f.global_phase *= std::polar(1.0, M_PI / 4.0 * (cd / 2));
        } else if (qs.empty()) {                         // D = I: rot(c', I) = e^{i c' π/8}
            f.global_phase *= std::polar(1.0, M_PI / 8.0 * cd);
        }
        for (auto& h : cprime) g.push_back(std::move(h));
        prepends.push_back(std::move(g));
        removed[(size_t)p] = 1;
    }
    if (!prepends.empty()) {
        size_t total_g = f.cliffords.size();
        for (const auto& g : prepends) total_g += g.size();
        std::vector<CliffGate> merged;
        merged.reserve(total_g);
        for (auto it = prepends.rbegin(); it != prepends.rend(); ++it)
            for (auto& h : *it) merged.push_back(std::move(h));
        for (auto& h : f.cliffords) merged.push_back(std::move(h));
        f.cliffords = std::move(merged);
        size_t wr = 0;
        for (size_t i = 0; i < f.terms.size(); ++i)
            if (!removed[i]) { if (wr != i) f.terms[wr] = std::move(f.terms[i]); ++wr; }
        f.terms.resize(wr);
    }
}

}  // namespace qeccore
