#pragma once
#include <cstring>
#include <cstddef>
#include <vector>
#include "qeccore/pauli.hpp"
namespace qeccore {

struct CliffordTableau {
    int n = 0;
    std::vector<Pauli> Xrow;   // Xrow[a] = U X_a U†
    std::vector<Pauli> Zrow;   // Zrow[a] = U Z_a U†

    explicit CliffordTableau(int n_);

    // Copy skips the inverse tableau when it is STALE: every Xinv/Zinv content read is gated on
    // dual_valid_ (the gate patches return early, conjugate_single falls back to dual_image, and
    // reset_dual replaces both wholesale by move-assign without reading them), so stale contents
    // are unobservable — copying 2n Paulis of dead data was ~40% of a frame copy. Moves stay
    // defaulted (a user-declared copy ctor would otherwise suppress them).
    CliffordTableau(const CliffordTableau& o)
        : n(o.n), Xrow(o.Xrow), Zrow(o.Zrow), dual_valid_(o.dual_valid_) {
        if (o.dual_valid_) { Xinv = o.Xinv; Zinv = o.Zinv; }
    }
    CliffordTableau& operator=(const CliffordTableau& o) {
        if (this == &o) return *this;
        n = o.n; Xrow = o.Xrow; Zrow = o.Zrow; dual_valid_ = o.dual_valid_;
        if (o.dual_valid_) { Xinv = o.Xinv; Zinv = o.Zinv; }
        else { Xinv.clear(); Zinv.clear(); }
        return *this;
    }
    CliffordTableau(CliffordTableau&&) = default;
    CliffordTableau& operator=(CliffordTableau&&) = default;

    // Buffer-reusing copy (the clone_into hot path): when shapes match, Pauli contents are
    // memcpy'd straight into the destination's existing buffers — no vector bookkeeping, no
    // allocation. Falls back to operator= on any shape mismatch. Same observable result.
    void assign_from(const CliffordTableau& o) {
        if (n != o.n || Xrow.size() != o.Xrow.size() || Zrow.size() != o.Zrow.size()) {
            *this = o;
            return;
        }
        auto rows = [](std::vector<Pauli>& d, const std::vector<Pauli>& s) {
            for (size_t i = 0; i < s.size(); ++i) {
                Pauli& dp = d[i];
                const Pauli& sp = s[i];
                if (dp.x.size() != sp.x.size() || dp.z.size() != sp.z.size()) { dp = sp; continue; }
                std::memcpy(dp.x.data(), sp.x.data(), sp.x.size() * sizeof(uint64_t));
                std::memcpy(dp.z.data(), sp.z.data(), sp.z.size() * sizeof(uint64_t));
                dp.phase = sp.phase;
                dp.n = sp.n;
            }
        };
        rows(Xrow, o.Xrow);
        rows(Zrow, o.Zrow);
        dual_valid_ = o.dual_valid_;
        if (o.dual_valid_) {
            if (Xinv.size() == o.Xinv.size() && Zinv.size() == o.Zinv.size()) {
                rows(Xinv, o.Xinv);
                rows(Zinv, o.Zinv);
            } else {
                Xinv = o.Xinv;
                Zinv = o.Zinv;
            }
        } else {
            Xinv.clear();
            Zinv.clear();
        }
    }

    void left_h(int q);
    void left_s(int q);
    void left_sdg(int q);
    void left_x(int q);
    void left_y(int q);
    void left_z(int q);
    void left_cx(int c, int t);
    void left_cz(int c, int t);

    // lean L6: a recorded left-multiplication (kind 0:h 1:s 2:sdg 3:x 4:y 5:z 6:cx 7:cz; a = qubit / control,
    // b = target for cx / cz, else -1) and its batched replay. left_batch(gates) == the left_* calls in order
    // (forward rows, inverse rows and dual validity alike): a short list is replayed row by row; a long one
    // conjugates the forward rows in the TRANSPOSED form (per wire a 2n-row bitset of x bits and of z bits, the
    // phases as two bit-planes), where every gate is O(2n/64) words instead of 2n scattered bit edits, and
    // transposes back once. QW-B: the forward rows are the left_* calls' rows; a valid inverse tableau is DROPPED
    // (release_dual) instead of rebuilt — the next reader builds it on first use, and the rebuild yields the per-gate
    // patches' rows (unique U†X_aU / U†Z_aU). A short list keeps the patched dual valid, as the left_* calls do.
    struct LeftGate { uint8_t kind; int a; int b; };
    void left_batch(const std::vector<LeftGate>& gates);
    // The row-wise replay (the left_* calls in order): left_batch's path for lists under 32 gates, and the oracle
    // its transposed path is tested against (cpp/tests/test_tableau_lean.cpp).
    void left_rowwise(const std::vector<LeftGate>& gates);

    // U† P U (pullback), folding the INVERSE rows Xinv/Zinv — needs a valid dual (ensure_dual).
    // Semantically the same map as dual_image(); this one is O(weight) folds against the cached
    // inverse rows, dual_image() is an O(n²) symplectic decomposition needing forward rows only.
    Pauli conjugate(const Pauli& P) const;

    // U P U† (forward image), folding the FORWARD rows Xrow/Zrow — never needs the dual.
    // The forward counterpart of conjugate(); used e.g. to build a composed error tableau's
    // forward rows (compose_error_tableau, propagation_table.hpp).
    Pauli forward_image(const Pauli& P) const;

    // U† T U for a STANDARD Pauli T (T = i^ph X^x Z^z), computed DIRECTLY from the forward rows
    // (Xrow/Zrow) WITHOUT a materialised inverse tableau — O(n²) (one symplectic decomposition of T
    // against the forward symplectic basis). Lets the single-qubit measurement path read Q = U†PU
    // after an in-place frame edit WITHOUT an O(n³) reset_dual; requires only that the forward rows
    // form a valid symplectic frame (same precondition as reset_dual). conjugate_single(pauli,q)
    // wraps it for the single-qubit lab Pauli used by measurement.
    Pauli dual_image(const Pauli& T) const;
    Pauli conjugate_single(int pauli, int q) const;

    // Lazy inverse-tableau maintenance. A single-qubit measurement edits the forward rows in place and
    // marks the inverse tableau STALE (invalidate_dual) instead of paying an O(n³) reset_dual — the
    // measurement path itself reads Q via dual_image/conjugate_single (forward rows only). The full
    // conjugate() needs a valid inverse tableau, so it calls ensure_dual() first (a no-op when valid);
    // the left_* gates patch the dual only when it is already valid, otherwise they leave it stale for
    // the next conjugate() to rebuild lazily. Consecutive measurements thus never rebuild the tableau
    // (O(n²)/measure); the rebuild is paid once, lazily, only when a multi-qubit conjugate next needs it.
    void invalidate_dual() { dual_valid_ = false; }
    // invalidate_dual + release the inverse rows' storage (a stale dual is never read; the next reset_dual
    // reallocates it). For one-shot sites holding large frames, not per-shot paths (assign_from reuses the buffers).
    void release_dual() { dual_valid_ = false; std::vector<Pauli>().swap(Xinv); std::vector<Pauli>().swap(Zinv); }
    void ensure_dual() const { if (!dual_valid_) { const_cast<CliffordTableau*>(this)->reset_dual(); } }
    bool dual_valid() const { return dual_valid_; }   // pick conjugate (O(w·n/64) cached rows) vs
                                                      // dual_image (O(n²)) without forcing a rebuild
    // Cached inverse row U†Z_aU / U†X_aU — caller must check dual_valid() first (contents undefined,
    // possibly empty, while the dual is stale).
    const Pauli& zinv_row(int a) const { return Zinv[a]; }
    const Pauli& xinv_row(int a) const { return Xinv[a]; }

    // ── Incremental inverse-tableau maintenance under U_new = U_old · g (right-composition). ──
    // QW-B: returns the forward rows with the inverse tableau STALE (none allocated); it is built on first use.
    static CliffordTableau from_generators(const std::vector<Pauli>& gens);
    // lean L6 TEST ORACLE: the dense O(n³/64) synthesis from_generators replaced (the same unique RREF and the same
    // Gram–Schmidt sequence on dense words). Identical forward rows on every input; the oracle builds its dual
    // (reset_dual_oracle), equal to from_generators' once that one is built (ensure_dual).
    static CliffordTableau from_generators_dense_oracle(const std::vector<Pauli>& gens);
    // lean L6 TEST ORACLE: reset_dual as 2n dual_image calls (the routine the column-wise reset_dual replaced).
    void reset_dual_oracle();

    // Tensor a fresh identity qubit at column n: grow every forward row to n+1 qubits (new column
    // bit 0) and append the identity rows Xrow[n]=X_n, Zrow[n]=Z_n. The new frame is U ⊗ I_1. The
    // inverse tableau is INVALIDATED (the lazy-dual policy rebuilds it on demand). O(n) row grows.
    void grow_identity_qubit();

    // Batched grow: tensor `k` fresh identity qubits at columns n..n+k-1 in ONE pass over the existing
    // rows (single resize + n-set per row, instead of k separate full-row scans), then append the 2k
    // identity rows. Equivalent to grow_identity_qubit() called k times (same final frame, same column
    // order), but O(rows) once instead of O(k·rows). The inverse tableau is grown in step when valid
    // (mirrors grow_identity_qubit's U⊗I_k update), else left stale.
    void grow_identity_qubits(int k);

    // Tensor k product-eigenstate qubits (axes[j] in {0:X,1:Y,2:Z}, signs[j] in {0:+,1:-}) at columns
    // n..n+k-1. Equivalent to, for each j: grow_identity_qubit(); then the U_A† rotation of the new
    // column (X^sign, then H for X-axis / H·S for Y-axis). BUT only the new qubit's OWN two rows (X_q,
    // Z_q) carry a column-q bit, so the rotation is applied DIRECTLY to those 2 rows — O(k) instead of
    // the O(k·rows) cost of k·(grow + left_*) full-row scans. Bit-identical to the grow+left_* form.
    // Inverse tableau invalidated.
    void extend_with_products(const std::vector<uint8_t>& axes, const std::vector<uint8_t>& signs);

    // Recompute the dual tableau Xinv[a]=U†X_aU, Zinv[a]=U†Z_aU from the forward rows
    // (Xrow[a]=UX_aU†, Zrow[a]=UZ_aU†). Used after a measurement edits the forward tableau in
    // place (Case B). Requires the forward rows to form a valid symplectic frame: the Zrow mutually
    // commute, Xrow[a] anticommutes with Zrow[a] and commutes with Zrow[b],Xrow[b] (b≠a).
    // Phase-exact (all phases tracked via Pauli::multiply). O(n³).
    void reset_dual();

    // Forward single-Pauli conjugation rules: M ← G M G† (stateless; exact phases).
    // Public: the canonical single source of truth for conjugating a Pauli through a
    // single Clifford gate — also used by the PPR residual propagator (ppr_residual.cpp).
    static inline void conj_h(Pauli& M, int q) {
        const size_t w = (size_t)(q >> 6);
        const int sh = q & 63;
        const uint64_t x = (M.x[w] >> sh) & 1ULL;
        const uint64_t z = (M.z[w] >> sh) & 1ULL;
        const uint64_t diff = (x ^ z) << sh;
        M.x[w] ^= diff;
        M.z[w] ^= diff;
        M.phase = (M.phase + 2 * (int)(x & z)) & 3;
    }
    static inline void conj_s(Pauli& M, int q) {
        const size_t w = (size_t)(q >> 6);
        const int sh = q & 63;
        const uint64_t x = (M.x[w] >> sh) & 1ULL;
        M.z[w] ^= x << sh;
        M.phase = (M.phase + (int)x) & 3;
    }
    static inline void conj_sdg(Pauli& M, int q) {
        const size_t w = (size_t)(q >> 6);
        const int sh = q & 63;
        const uint64_t x = (M.x[w] >> sh) & 1ULL;
        M.z[w] ^= x << sh;
        M.phase = (M.phase + 3 * (int)x) & 3;
    }
    static inline void conj_x(Pauli& M, int q) {
        const uint64_t z = (M.z[(size_t)(q >> 6)] >> (q & 63)) & 1ULL;
        M.phase = (M.phase + 2 * (int)z) & 3;
    }
    static inline void conj_z(Pauli& M, int q) {
        const uint64_t x = (M.x[(size_t)(q >> 6)] >> (q & 63)) & 1ULL;
        M.phase = (M.phase + 2 * (int)x) & 3;
    }
    static inline void conj_cx(Pauli& M, int c, int t) {
        const uint64_t xc = (M.x[(size_t)(c >> 6)] >> (c & 63)) & 1ULL;
        const uint64_t zt = (M.z[(size_t)(t >> 6)] >> (t & 63)) & 1ULL;
        M.x[(size_t)(t >> 6)] ^= xc << (t & 63);
        M.z[(size_t)(c >> 6)] ^= zt << (c & 63);
    }
    static inline void conj_cz(Pauli& M, int c, int t) {
        const uint64_t xc = (M.x[(size_t)(c >> 6)] >> (c & 63)) & 1ULL;
        const uint64_t xt = (M.x[(size_t)(t >> 6)] >> (t & 63)) & 1ULL;
        M.z[(size_t)(t >> 6)] ^= xc << (t & 63);
        M.z[(size_t)(c >> 6)] ^= xt << (c & 63);
        M.phase = (M.phase + 2 * (int)(xc & xt)) & 3;
    }

  private:
    // Dual tableau: Xinv[a] = U† X_a U, Zinv[a] = U† Z_a U.
    std::vector<Pauli> Xinv;
    std::vector<Pauli> Zinv;
    bool dual_valid_ = true;   // false after an in-place forward edit until reset_dual rebuilds it

    // Shared row-fold behind conjugate()/forward_image(): i^{P.phase} · Π over P's support of
    // xr[q] (set x-bits) and zr[q] (set z-bits), ascending q, X before Z at equal q.
    Pauli fold_rows_(const Pauli& P, const std::vector<Pauli>& xr,
                     const std::vector<Pauli>& zr) const;
};

}  // namespace qeccore
