#pragma once
#include <cstdint>
#include <cstddef>
#include <optional>
#include <vector>
#include "qeccore/stab_state.hpp"

namespace qeccore {

// Word-level in-place bit compaction: remove bit l from a packed row (valid bits
// [0, nbits) with everything at/above nbits invariant-zero), shifting bits (l, ...)
// down by one. Result is bit-identical to the per-bit shift loop it replaces —
// pure data movement, no semantic content.
inline void compact_bit_out(uint64_t* r, int words, int l) {
    const int lw = l >> 6, lb = l & 63;
    const uint64_t low = lb ? (r[lw] & ((1ULL << lb) - 1)) : 0;
    const uint64_t mid = (lb == 63) ? 0 : ((r[lw] >> (lb + 1)) << lb);
    const uint64_t carry = (lw + 1 < words) ? (r[lw + 1] & 1ULL) : 0;
    r[lw] = low | mid | (carry << 63);
    for (int w = lw + 1; w < words; ++w) {
        const uint64_t nxt = (w + 1 < words) ? (r[w + 1] & 1ULL) : 0;
        r[w] = (r[w] >> 1) | (nxt << 63);
    }
}

// Row-major bit-packed n×k matrix with dynamic column count.
// Row i occupies words [i*stride_, i*stride_ + words_); bit j is word (j>>6) bit (j&63),
// LSB-first. Trailing bits beyond k_ are kept zero. words_ (the words every row loop
// runs over) grows in 64-column blocks exactly as before; the row STRIDE (storage
// capacity) grows geometrically ahead of it (kGrow), so appending columns one at a time is
// amortized O(1) per row instead of re-laying out the whole n×k matrix every 64 columns.
// Words [words_, stride_) of every row are zero (allocated zero, never written: every
// write is below words_), so raising words_ inside the stride exposes zero words — the
// same values a re-layout would have produced. A copy is compact (stride_ == words_), so
// a clone copies what it copied before. Pure storage layout: no value depends on stride_.
struct PackedMat {
    int rows_ = 0;          // n
    int cols_ = 0;          // current k
    int words_ = 0;         // uint64 words per row in use (column capacity = words_*64)
    int stride_ = 0;        // row stride in data_ (>= words_)
    std::vector<uint64_t> data_;

    PackedMat() = default;
    explicit PackedMat(int rows) : rows_(rows), cols_(0), words_(0) {}
    PackedMat(const PackedMat& o) : rows_(o.rows_), cols_(o.cols_), words_(o.words_), stride_(o.words_) {
        copy_compact_(o);
    }
    PackedMat& operator=(const PackedMat& o) {
        if (this != &o) {
            rows_ = o.rows_; cols_ = o.cols_; words_ = o.words_; stride_ = o.words_;
            copy_compact_(o);
        }
        return *this;
    }
    PackedMat(PackedMat&&) noexcept = default;
    PackedMat& operator=(PackedMat&&) noexcept = default;

    int cols() const { return cols_; }
    int words() const { return words_; }
    uint64_t* row(int i) { return data_.data() + (size_t)i * stride_; }
    const uint64_t* row(int i) const { return data_.data() + (size_t)i * stride_; }

    bool get(int i, int j) const {
        return (row(i)[j >> 6] >> (j & 63)) & 1ULL;
    }
    void set(int i, int j, uint8_t v) {
        uint64_t* r = row(i);
        uint64_t m = 1ULL << (j & 63);
        if (v) r[j >> 6] |= m; else r[j >> 6] &= ~m;
    }
    void xor_bit(int i, int j, uint8_t v) {
        if (v) row(i)[j >> 6] ^= (1ULL << (j & 63));
    }

    void reserve_words(int w) {
        if (w <= words_) return;
        if (w > stride_) {                       // re-layout to a geometrically larger stride
            const int ns = w > stride_ + stride_ / 2 ? w : stride_ + stride_ / 2;
            std::vector<uint64_t> nd((size_t)rows_ * ns, 0);
            for (int i = 0; i < rows_; ++i)
                for (int t = 0; t < words_; ++t) nd[(size_t)i * ns + t] = data_[(size_t)i * stride_ + t];
            data_.swap(nd);
            stride_ = ns;
        }
        words_ = w;                              // words [old words_, w) are zero (see the struct comment)
    }

    // Append a new column (index = old cols_) with given per-row bits (length rows_).
    void append_col(const std::vector<uint8_t>& colbits) {
        int j = cols_;
        if (((cols_ + 64) + 63) / 64 > words_) reserve_words((cols_ + 64) / 64 + 1);
        if ((j >> 6) >= words_) reserve_words((j >> 6) + 1);
        for (int i = 0; i < rows_; ++i) set(i, j, colbits[i]);
        cols_ += 1;
    }

    // Drop column l: shift columns >l down by one, decrement cols_.
    void drop_col(int l) {
        // bits [0,l) stay; bits (l,cols_) shift down by one. Word-level compaction
        // (compact_bit_out) — bit-identical to the per-bit shift, O(words) per row.
        // The vacated top position (cols_-1) receives old bit cols_, invariant-zero.
        for (int i = 0; i < rows_; ++i)
            compact_bit_out(row(i), words_, l);
        cols_ -= 1;
    }

    // Row op: row dst ^= row src (full word-wide XOR over all k columns).
    void xor_row(int dst, int src) {
        uint64_t* d = row(dst);
        const uint64_t* s = row(src);
        for (int t = 0; t < words_; ++t) d[t] ^= s[t];
    }

  private:
    void copy_compact_(const PackedMat& o) {     // this->stride_ == words_ (set by the caller)
        if (o.stride_ == o.words_) { data_ = o.data_; return; }
        data_.clear();
        data_.reserve((size_t)rows_ * words_);
        for (int i = 0; i < rows_; ++i) data_.insert(data_.end(), o.row(i), o.row(i) + words_);
    }
};

// Dynamic k×k symmetric GF(2) matrix with zero diagonal, bit-packed row-major.
// Full symmetric storage (BOTH (i,j) and (j,i) bits kept) so reads are simple and
// row XORs are word-wide. Row i occupies words [i*words_, (i+1)*words_); bit j is
// word (j>>6) bit (j&63), LSB-first. Grows/shrinks by one row+col (append_zero/drop)
// to track the affine quadratic-form J as H/drop_col change k.
//
// Row stride: as in PackedMat, rows sit stride_ words apart (stride_ >= words_), and only
// append_zero / reserve_words grow stride_ ahead of words_ (geometrically, so the AffineState
// J of an H-heavy build is not re-laid out every 64 appends); every other path keeps
// stride_ == words_, which is the layout code reading data_ directly (the DiagPauliClifford
// CZ layer B: propagation_table, the twirl-plan digest) relies on — code that sets words_ /
// data_ by hand must set stride_ = words_ too. Words [words_, stride_) are zero. A copy is
// compact (stride_ == words_).
struct SymPackedMat {
    int k_ = 0;             // dimension (rows == cols)
    int words_ = 0;         // uint64 words per row in use (capacity = words_*64)
    int stride_ = 0;        // row stride in data_ (>= words_)
    std::vector<uint64_t> data_;

    SymPackedMat() = default;
    SymPackedMat(const SymPackedMat& o) : k_(o.k_), words_(o.words_), stride_(o.words_) { copy_compact_(o); }
    SymPackedMat& operator=(const SymPackedMat& o) {
        if (this != &o) { k_ = o.k_; words_ = o.words_; stride_ = o.words_; copy_compact_(o); }
        return *this;
    }
    SymPackedMat(SymPackedMat&&) noexcept = default;
    SymPackedMat& operator=(SymPackedMat&&) noexcept = default;

    int dim() const { return k_; }
    int words() const { return words_; }
    uint64_t* row(int i) { return data_.data() + (size_t)i * stride_; }
    const uint64_t* row(int i) const { return data_.data() + (size_t)i * stride_; }

    // LAZY-ZERO invariant: words_ == 0 with k_ > 0 represents the k×k all-zero matrix
    // with NO row storage. Every word-bounded scan (`for t < words()`) is already a
    // correct no-op on it; get() reads zero; the first flip_sym() materializes rows.
    // Rationale: a DiagPauliClifford's CZ layer B is nonzero only for residuals that
    // cross a level-3 gate, yet it was allocated dense (n²) per identity()/then() —
    // the dominant compile cost on large Clifford circuits. sym_zeros() builds this
    // form; append_zero/reserve_words paths (AffineState J/R) are unaffected (they
    // always materialize as before).
    bool zero_unmaterialized() const { return words_ == 0; }
    void materialize_zero() {
        words_ = stride_ = (k_ + 63) / 64;
        data_.assign((size_t)k_ * words_, 0);
    }

    bool get(int i, int j) const {
        if (words_ == 0) return false;      // lazy all-zero
        return (row(i)[j >> 6] >> (j & 63)) & 1ULL;
    }
    // Toggle the symmetric pair (i,j) and (j,i); no-op on the diagonal (i==j).
    void flip_sym(int i, int j) {
        if (i == j) return;
        if (words_ == 0) materialize_zero();   // first write to a lazy all-zero
        row(i)[j >> 6] ^= (1ULL << (j & 63));
        row(j)[i >> 6] ^= (1ULL << (i & 63));
    }
    // row dst ^= row src (word-wide over all k columns).
    void xor_row_into(int dst, int src) {
        uint64_t* d = row(dst);
        const uint64_t* s = row(src);
        for (int t = 0; t < words_; ++t) d[t] ^= s[t];
    }

    void reserve_words(int w) {
        if (w <= words_) return;
        if (w > stride_) restride_(w > stride_ + stride_ / 2 ? w : stride_ + stride_ / 2, k_);
        words_ = w;                              // words [old words_, w) are zero
    }

    // Grow to (k_+1)×(k_+1) with the new row/col all-zero (diagonal stays 0).
    void append_zero() {
        int nk = k_ + 1;
        int need_words = (nk + 63) / 64;
        if (need_words > stride_) {
            // Re-lay out to a geometrically larger stride AND add a row, copying existing rows.
            restride_(need_words > stride_ + stride_ / 2 ? need_words : stride_ + stride_ / 2, nk);
        } else {
            // Stride unchanged: just append one zero row (std::vector growth is geometric).
            data_.resize((size_t)nk * stride_, 0);
        }
        if (need_words > words_) words_ = need_words;   // the exposed words are zero
        k_ = nk;   // new row k_-1 and new column k_-1 are already zero.
    }

    // Drop row/col l: remove row l, and bit l from every surviving row (shift the
    // higher bits down by one). Mirrors PackedMat::drop_col but on a square matrix.
    // Processed in ascending row order: surviving row i writes to dst di = i or i-1
    // (di <= i), reading src = row(i) word-by-word into the compacted dst within the
    // SAME row buffer first, then placing it — since di <= i and rows are visited
    // ascending, the source row i is never an already-overwritten destination.
    void drop(int l) {
        int nk = k_ - 1;
        if (words_ == 0) { k_ = nk; return; }    // lazy all-zero stays all-zero
        for (int i = 0; i < k_; ++i) {
            if (i == l) continue;
            const uint64_t* src = row(i);
            int di = (i < l) ? i : i - 1;     // destination row index after removal
            uint64_t* dst = data_.data() + (size_t)di * stride_;
            // Move the surviving row down (no-op when i < l: dst == src), then
            // compact bit l out in place — word-level (compact_bit_out), bit-identical
            // to the per-bit rebuild it replaces. Ascending order keeps src rows
            // unclobbered (di <= i, and di == i-1 was consumed the previous step).
            if (dst != src) for (int t = 0; t < words_; ++t) dst[t] = src[t];
            compact_bit_out(dst, words_, l);
        }
        data_.resize((size_t)nk * stride_, 0);
        k_ = nk;
    }

  private:
    // Move the first k_ rows to row stride ns (> stride_) in a fresh zeroed buffer of nrows rows.
    void restride_(int ns, int nrows) {
        std::vector<uint64_t> nd((size_t)nrows * ns, 0);
        for (int i = 0; i < k_; ++i)
            for (int t = 0; t < words_; ++t) nd[(size_t)i * ns + t] = data_[(size_t)i * stride_ + t];
        data_.swap(nd);
        stride_ = ns;
    }
    void copy_compact_(const SymPackedMat& o) {  // this->stride_ == words_ (set by the caller)
        if (o.stride_ == o.words_) { data_ = o.data_; return; }
        data_.clear();
        data_.reserve((size_t)k_ * words_);
        for (int i = 0; i < k_; ++i) data_.insert(data_.end(), o.row(i), o.row(i) + words_);
    }
};

struct PreparedAffine;   // stab_overlap.hpp: G_θ R = I_k, im R = ker H_θ of one state's R

// |ψ⟩ = ω · 2^(-k/2) Σ_y i^{Q(y)} |b ⊕ R y⟩, y ∈ 𝔽₂^k.
struct AffineState : StabState {
    int n_ = 0;
    int k_ = 0;
    std::vector<uint8_t> b;              // length n
    PackedMat R;                         // n rows × k cols (row-major bit-packed):
                                         // generator j is column R(*,j); R.xor_row is
                                         // word-wide, column ops use get/set/xor_bit.
    std::vector<int>     D;              // length k, linear part of Q, entries mod 4
    SymPackedMat         J;              // k×k symmetric, zero diagonal, quadratic part of Q
                                         // (bit-packed; full symmetric storage, both halves)
    ExactPhase omega = ExactPhase::one();

    explicit AffineState(int n) : n_(n), b(n, 0), R(n) {}  // R: n empty rows (k=0)

    int n() const override { return n_; }
    ExactPhase phase() const override { return omega; }
    std::unique_ptr<StabState> clone() const override {
        return std::make_unique<AffineState>(*this);
    }

    void apply_h(int q) override;
    void apply_s(int q) override;
    void apply_sdg(int q) override;
    void apply_x(int q) override;
    void apply_y(int q) override;
    void apply_z(int q) override;
    void apply_cx(int c, int t) override;
    void apply_cz(int c, int t) override;
    ExactPhase inner_product(const StabState& other) const override;
    // ⟨this|other⟩ for two states of ONE form — the same (R, J, D mod 2) word for word: the ray-construction
    // variants of a state (another Z-projection outcome, a Pauli applied) differ only in b, the even part of D and ω.
    // Then the joint system [R | R] has the kernel {(z, z)} and E(z) is affine with EVEN linear part (the odd parts
    // cancel), so the overlap is 0 or a unit phase, decided by the one solve R t = b ⊕ b' through `pa` (the
    // PreparedAffine of this R) in O(k²/64) words — no joint system, no kernel basis, no r_ker × r_ker bilinear.
    // Returns exactly the ExactPhase inner_product returns (its uncoupled Gauss-sum path, field for field;
    // cpp/tests/test_coset_spotcheck.cpp pins the two), or std::nullopt when the forms differ (the caller takes
    // inner_product). F1: the coset-family spot check's gauge (CanonicalStabSum::branch_gauge).
    std::optional<ExactPhase> inner_product_shared_form(const AffineState& other, const PreparedAffine& pa) const;
    // Exact amplitude ⟨bits|ψ⟩ at one computational-basis point (`bits[i]` = qubit i; coset Gauss
    // sum over y with b⊕Ry = bits). Single-state read — does NOT mutate and does NOT touch any
    // other state (used by the closed-form measurement collapse to fix per-branch gauge phases
    // without pairwise overlaps). Works for n > 64 (no uint64_t index ceiling). Returns zero if
    // `bits` is off-support.
    ExactPhase amplitude_at_bits(const std::vector<uint8_t>& bits) const;
    ExactPhase pauli_project(int pauli, int q, int outcome) override;
    int single_pauli_expectation(int pauli, int q) const override;
    std::vector<std::complex<double>> to_statevector() const override;

    // Exact ⟨Z_q⟩ ∈ {+1,−1,0}: +1/−1 if qubit q is Z-deterministic (R-row q empty),
    // else 0 (in superposition). O(k/64). Public wrapper for the file-static diag_z helper.
    int z_expectation(int q) const;

    // INVARIANT (load-bearing): between public operations R has FULL COLUMN RANK (its k_
    // generator columns are independent). canonicalize() restores it after H; CX (row op),
    // S/Sdg/CZ/X/Y/Z (R untouched) and pauli_project (eliminate = R·T, T injective) preserve
    // it. apply_h relies on it to skip canonicalize() when the old R-row q is zero, so code
    // that writes R/k_ directly must leave R full column rank. Enforced in builds defining
    // QECCORE_CHECK_INVARIANTS (the ctest build): that skip path re-checks the rank and throws
    // std::logic_error on a violation.
    void canonicalize();  // restore full column rank of R after H
};

}  // namespace qeccore
