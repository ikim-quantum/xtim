#pragma once
// Shared stateless GF(2)/Pauli leaf kernels for the stabilizer-superposition engines.
//
// These pure, allocation-conscious helpers were copy-pasted between the CanonicalStabSum oracle
// (canonical_stab_sum.cpp) and the FramedSuperposition fast path (framed_superposition.cpp) — verified byte-for-byte
// identical and lifted here so both call ONE source. They are stateless leaves operating on Pauli
// rows; the measurement BODIES and the rep structs (CanonicalStabSum vs FramedSuperposition) stay separate to
// preserve the deliberate oracle/fast-path duality.
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <string>
#include "qeccore/pauli.hpp"
#include "qeccore/scratch.hpp"
#include "qeccore/state_budget.hpp"

namespace qeccore {

// In-place GF(2) row XOR: dst ^= src, word-packed (ceil(n/64) uint64_t words). dst and src must
// be the same length.
inline void xor_into(std::vector<uint64_t>& dst, const std::vector<uint64_t>& src) {
    for (size_t w = 0; w < dst.size(); ++w) dst[w] ^= src[w];
}

// Single-qubit Pauli in the i^phase·X^x·Z^z convention (axis: 0→X, 1→Y(=i·XZ), 2→Z).
inline Pauli single_pauli(int pauli, int q, int n) {
    Pauli P(n);
    if (pauli == 0) { P.setx(q); }
    else if (pauli == 1) { P.setx(q); P.setz(q); P.phase = 1; }
    else if (pauli == 2) { P.setz(q); }
    else throw std::logic_error("pauli must be 0/1/2");
    return P;
}

// In-place acc ← acc · b (left operand = acc), bit-identical to acc = Pauli::multiply(acc, b) but
// reusing acc's storage. acc.phase, b.phase ∈ [0,3] and the crossing term is ≤2, so the sum is
// non-negative ⇒ `& 3` == the `((·%4)+4)%4` of multiply().
inline void pmul_into(Pauli& acc, const Pauli& b) {
    const size_t nw = acc.x.size();
    uint64_t* ax = acc.x.data();
    uint64_t* az = acc.z.data();
    const uint64_t* bx = b.x.data();
    const uint64_t* bz = b.z.data();
    uint64_t s = 0;
    for (size_t i = 0; i < nw; ++i) {
        const uint64_t bxi = bx[i];
        const uint64_t bzi = bz[i];
        s ^= az[i] & bxi;
        ax[i] ^= bxi;
        az[i] ^= bzi;
    }
    acc.phase = (acc.phase + b.phase + 2 * __builtin_parityll(s)) & 3;
}

// ---- SparsePauli kernels (S2-T1). Each is bit-identical to its dense routine applied to to_dense(s)
// (pinned by cpp/tests/test_sparse_pauli.cpp); cost O(|support|), not O(n/64).

// The canonical form every SparsePauli must keep (the kernels assume it and check nothing): both supports ascending,
// duplicate-free, every index < n. Debug-only use: assert(sparse_canonical(s)) where a SparsePauli is built or consumed
// (Frame, S2-T2); the shipped build defines NDEBUG.
inline bool sparse_canonical(const SparsePauli& s) {
    auto ok = [&](const std::vector<int32_t>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i] < 0 || v[i] >= s.n) return false;
            if (i && v[i - 1] >= v[i]) return false;
        }
        return true;
    };
    return ok(s.x) && ok(s.z);
}

// Pauli::anticommute_bit(d, to_dense(s)): parity of |d.z ∩ s.x| + |d.x ∩ s.z|.
inline int anticommute_bit(const Pauli& d, const SparsePauli& s) {
    int a = 0;
    for (int32_t q : s.x) a ^= (int)d.zbit(q);
    for (int32_t q : s.z) a ^= (int)d.xbit(q);
    return a;
}

// acc ← acc · b, bit-identical to pmul_into(acc, to_dense(b)) (and so to Pauli::multiply): the crossing
// term |acc.z ∩ b.x| is read before the flips.
inline void pmul_into(Pauli& acc, const SparsePauli& b) {
    int sign = 0;
    for (int32_t q : b.x) sign ^= (int)acc.zbit(q);
    acc.phase = (acc.phase + b.phase + 2 * sign) & 3;
    for (int32_t q : b.x) acc.flipx(q);
    for (int32_t q : b.z) acc.flipz(q);
}

// out ← a · b, bit-identical to from_dense(Pauli::multiply(to_dense(a), to_dense(b))): supports are the
// sorted symmetric differences, crossing term |a.z ∩ b.x|. out must not alias a or b (its storage is reused).
inline void pmul_sparse(const SparsePauli& a, const SparsePauli& b, SparsePauli& out) {
    assert(&out != &a && &out != &b && a.n == b.n);
    auto symdiff = [](const std::vector<int32_t>& u, const std::vector<int32_t>& v, std::vector<int32_t>& o) {
        o.clear();
        size_t i = 0, j = 0;
        while (i < u.size() && j < v.size()) {
            if (u[i] < v[j]) o.push_back(u[i++]);
            else if (v[j] < u[i]) o.push_back(v[j++]);
            else { ++i; ++j; }
        }
        o.insert(o.end(), u.begin() + i, u.end());
        o.insert(o.end(), v.begin() + j, v.end());
    };
    int sign = 0;
    for (size_t i = 0, j = 0; i < a.z.size() && j < b.x.size();) {
        if (a.z[i] < b.x[j]) ++i;
        else if (b.x[j] < a.z[i]) ++j;
        else { sign ^= 1; ++i; ++j; }
    }
    out.n = a.n;
    out.phase = ((a.phase + b.phase + 2 * sign) % 4 + 4) % 4;
    symdiff(a.x, b.x, out.x);
    symdiff(a.z, b.z, out.z);
}
inline SparsePauli pmul_sparse(const SparsePauli& a, const SparsePauli& b) {
    SparsePauli out; pmul_sparse(a, b, out); return out;
}

// Conjugate a Pauli M ← CX(c,t) M CX(c,t) in place (CX is self-inverse). CX rule:
// X_c→X_cX_t, Z_t→Z_cZ_t (others fixed). Closed form (S2k; replaces a pmul_into chain on
// thread_local scratch Paulis whose TLS address GCC re-materialised per iteration once inlined):
// with M = i^ph X^x Z^z, clearing (c,t) and multiplying by (X_cX_t)^xc (Z_c)^zc (X_t)^xt
// (Z_cZ_t)^zt in that order has every crossing term popcount(acc.z & b.x) = 0, so the image is
//     x_t ^= x_c,   z_c ^= z_t,   phase unchanged (reduced mod 4, as the product chain did).
// Pinned bit-for-bit against the previous implementation by an exhaustive oracle
// (cpp/tests/test_pauli_kernels.cpp). Requires c != t.
inline void conj_cx_inplace(Pauli& M, int c, int t) {
    assert(c != t);
    const uint64_t xc = (M.x[(size_t)(c >> 6)] >> (c & 63)) & 1ULL;
    const uint64_t zt = (M.z[(size_t)(t >> 6)] >> (t & 63)) & 1ULL;
    M.x[(size_t)(t >> 6)] ^= xc << (t & 63);
    M.z[(size_t)(c >> 6)] ^= zt << (c & 63);
    M.phase &= 3;
}

// Reset `p` to a fresh n-qubit identity Pauli (n=N, phase=0, x=z=W zero words) WITHOUT reallocating
// when `p` already owns the right-sized word vectors. Byte-identical to `p = Pauli(N)` downstream.
inline void reset_pauli_inplace(Pauli& p, int N) {
    const int W = (N + 63) / 64;
    if ((int)p.x.size() == W && (int)p.z.size() == W) {
        std::fill(p.x.begin(), p.x.end(), 0ull);
        std::fill(p.z.begin(), p.z.end(), 0ull);
        p.n = N; p.phase = 0;
    } else {
        p = Pauli(N);
    }
}

// The dual-image scan's deterministic WORK meter — its row-word visits (2·N·cnt·W per call: every
// one of the 2N frame rows is popcount-scanned against every target's W words). This kernel is the
// live block-collapse cost (each Case-B collapse scans its chi survivor targets), so the counter is
// the engine's own deterministic unit of collapse work: refcompile::noiseless_invariants sizes its
// shot battery by it (the per-shot work of the first noiseless shot). Per thread (a metric of the
// work this thread performed, not scratch). Read with dual_image_scan_work(); never reset (callers
// diff).
// On framed_measure_anticommuting_general's generator-image route it is a cost model in per-survivor units (kept for byte-identity of the work-sized battery and the memo credit).
inline thread_local uint64_t dual_image_work = 0;
inline uint64_t dual_image_scan_work() { return dual_image_work; }

// BATCHED dual-image U† T U for `cnt` targets against the SAME 2N frame rows (Xrow[a]=UX_aU†,
// Zrow[a]=UZ_aU†) in ONE pass, row-scan flavour. Per target the factor visit order is b ascending,
// Zrow pass then Xrow pass, with the same Z-words+phase running-product accumulation. The image's
// x/z bits come from the anticommute pattern; the running product is needed only for its phase.
// Core: the caller supplies the running products' Z-words (flat cnt×W; the crossing term reads only
// acc.z) and their phases; the caller counts the work (dual_image_work += dual_image_scan_visits)
// and charges the buffers (cnt is χ-scaled when the measurement batch-conjugates its surviving branch
// words), in that order — dual_image_rows_scan below for owned scratch.
inline uint64_t dual_image_scan_visits(int N, int cnt) {
    return 2 * (uint64_t)N * (uint64_t)cnt * (uint64_t)((N + 63) / 64);
}
inline void dual_image_rows_scan_core(const std::vector<Pauli>& Xrow, const std::vector<Pauli>& Zrow,
                                      int N, const Pauli* const* T, int cnt, Pauli* out,
                                      std::vector<uint64_t>& az, std::vector<int>& acc_phase) {
    const int W = (N + 63) / 64;
    az.assign((size_t)cnt * W, 0);
    acc_phase.assign(cnt, 0);
    for (int t = 0; t < cnt; ++t) reset_pauli_inplace(out[t], N);
    for (int b = 0; b < N; ++b) {
        const Pauli& R = Zrow[b];
        const Pauli& P = Xrow[b];
        const uint64_t* Rx = R.x.data();
        const uint64_t* Rz = R.z.data();
        const uint64_t* Px = P.x.data();
        const uint64_t* Pz = P.z.data();
        for (int t = 0; t < cnt; ++t) {
            const uint64_t* Tx = T[t]->x.data();
            const uint64_t* Tz = T[t]->z.data();
            uint64_t ac = 0;
            for (int w = 0; w < W; ++w) ac ^= (Tx[w] & Rz[w]) ^ (Tz[w] & Rx[w]);
            if (__builtin_parityll(ac)) {
                uint64_t* azt = az.data() + (size_t)t * W;
                uint64_t s = 0;
                for (int w = 0; w < W; ++w) { s ^= azt[w] & Px[w]; azt[w] ^= Pz[w]; }
                acc_phase[t] = (acc_phase[t] + P.phase + 2 * __builtin_parityll(s)) & 3;
                out[t].setx(b);
            }
        }
    }
    for (int b = 0; b < N; ++b) {
        const Pauli& R = Xrow[b];
        const Pauli& P = Zrow[b];
        const uint64_t* Rx = R.x.data();
        const uint64_t* Rz = R.z.data();
        const uint64_t* Px = P.x.data();
        const uint64_t* Pz = P.z.data();
        for (int t = 0; t < cnt; ++t) {
            const uint64_t* Tx = T[t]->x.data();
            const uint64_t* Tz = T[t]->z.data();
            uint64_t ac = 0;
            for (int w = 0; w < W; ++w) ac ^= (Tx[w] & Rz[w]) ^ (Tz[w] & Rx[w]);
            if (__builtin_parityll(ac)) {
                uint64_t* azt = az.data() + (size_t)t * W;
                uint64_t s = 0;
                for (int w = 0; w < W; ++w) { s ^= azt[w] & Px[w]; azt[w] ^= Pz[w]; }
                acc_phase[t] = (acc_phase[t] + P.phase + 2 * __builtin_parityll(s)) & 3;
                out[t].setz(b);
            }
        }
    }
    for (int t = 0; t < cnt; ++t)
        out[t].phase = ((T[t]->phase - acc_phase[t]) % 4 + 4) % 4;
}

// The scan on owned scratch: charged ("batched dual-image scratch") before the buffers grow.
inline void dual_image_rows_scan(const std::vector<Pauli>& Xrow, const std::vector<Pauli>& Zrow,
                                 int N, const Pauli* const* T, int cnt, Pauli* out, DualScanScratch& s) {
    ScratchUse use(s.busy);
    dual_image_work += dual_image_scan_visits(N, cnt);
    s.charge.need((int64_t)cnt * (8 * (int64_t)((N + 63) / 64) + 4), "batched dual-image scratch");
    dual_image_rows_scan_core(Xrow, Zrow, N, T, cnt, out, s.az, s.acc_phase);
}

// Partner-lookup crossover χ for the Born pair-sums. Below it the O(χ²) scan wins (per-shot small-χ
// path); above it the O(χ) hash. Read ONCE on first use (function-local static — NO getenv in the
// per-shot hot loop); QEC_PARTNER_HASH_MIN overrides for A/B benchmarks.
// Heap bytes one entry of a partner hash (std::unordered_map<std::string,int>, key of `key_bytes`,
// reserve(2χ)) holds: the node (next, key object, value, cached hash), the key's heap block when it
// exceeds the SSO buffer, and ~2 buckets.  Used by the χ-scaled scratch charges.
inline int64_t partner_hash_bytes_per_entry(int64_t key_bytes) {
    return heap_chunk_bytes(8 + (int64_t)sizeof(std::string) + 8 + 8) +
           (key_bytes > 15 ? heap_chunk_bytes(key_bytes + 1) : 0) + 24;
}

inline int partner_hash_chi_min() {
    static const int v = [] {
        const char* e = std::getenv("QEC_PARTNER_HASH_MIN");
        return e ? std::atoi(e) : 64;
    }();
    return v;
}

}  // namespace qeccore
