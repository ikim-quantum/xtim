// xdem_sampler.cpp — file-only sampler + status + scorer for an xdem file or a conventional DEM
// (qeccore/xdem_sampler.hpp; SPEC §1.2, §1.3, §4.7). Started as a copy of the dc-DEM v1 sampler (19f2f78): the noise
// walk, stream, chains, postselection, fast path, law cache and C table are that code's; the shot row's X-pattern words
// and the residue lookup (accumulate_E) are replaced by the per-shot gather of the fired extended lines, their sort
// into file order and the cocycle composition with a sign register (compose_ext).
#include "qeccore/xdem_sampler.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>

#include "qeccore/keyed_rng.hpp"
#if defined(__linux__)
#include <sys/mman.h>
#endif
#ifdef _WIN32
#include <process.h>   // _getpid (WorkerPool's fork check; no fork on Windows, the pid never changes)
#define XDEM_GETPID _getpid
#else
#include <unistd.h>
#define XDEM_GETPID getpid
#endif
#if defined(__BMI2__)
#include <immintrin.h>   // _pext_u64 (the span test's pivot-bit gather)
#endif
// The NEON / x86_64 SIMD kernels move u128 / uint64 words into vector lanes by memcpy and read lane 0 as the low word:
// they need little-endian aarch64 or x86_64 (review M7); big-endian targets take the portable paths. The override
// -DXDEM_SIMD=0 (setup.py: env XDEM_SIMD=0; CMake: -DXDEM_SIMD=OFF) selects the portable scalar kernels on any target,
// -DXDEM_NEON=0 on aarch64 (the same rule as xdem_file.cpp; rs-audit E1, REVIEW-C M2). QECCORE_PORTABLE only drops
// -march=native: a portable build keeps the runtime-dispatched SSE2 / AVX2 and the NEON kernels.
#if (defined(XDEM_NEON) && (XDEM_NEON + 0) == 0) || (defined(XDEM_SIMD) && (XDEM_SIMD + 0) == 0)
#undef XDEM_NEON
#define XDEM_NEON 0
#define XDEM_X86_SIMD 0
#else
#undef XDEM_NEON
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
    __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define XDEM_NEON 1
#define XDEM_X86_SIMD 0
#elif defined(__x86_64__) || defined(_M_X64)
#define XDEM_NEON 0
#define XDEM_X86_SIMD 1
#else
#define XDEM_NEON 0
#define XDEM_X86_SIMD 0
#endif
#endif
#if XDEM_NEON
#include <arm_neon.h>
#endif
#if XDEM_X86_SIMD
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#endif

#if XDEM_X86_SIMD && (defined(__GNUC__) || defined(__clang__))
#define XDEM_AVX2_FN __attribute__((target("avx2"), noinline))
#else
#define XDEM_AVX2_FN
#endif

namespace qeccore::xdem {

namespace {

#if XDEM_X86_SIMD
inline bool cpu_has_avx2() noexcept {
    static const bool has = []() -> bool {
#if defined(XDEM_TEST_FORCE_SSE2)
        // TEST-ONLY build lever (setup.py env XDEM_TEST_FORCE_SSE2=1, CMake -DXDEM_TEST_FORCE_SSE2=ON; never set for
        // a shipped build): the SSE2 kernels on an AVX2 host, so the byte gates can compare them with AVX2's.
        return false;
#elif defined(__AVX2__)
        return true;
#elif defined(_MSC_VER) && !defined(__clang__)
        int info[4] = {0, 0, 0, 0};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        int info1[4] = {0, 0, 0, 0};
        __cpuid(info1, 1);
        if ((info1[2] & (1 << 27)) == 0) return false;   // OSXSAVE
        if ((_xgetbv(0) & 0x6) != 0x6) return false;      // XMM + YMM state enabled by OS
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;                 // AVX2
#elif defined(__GNUC__) || defined(__clang__)
        return __builtin_cpu_supports("avx2");
#else
        return false;
#endif
    }();
    return has;
}

// Pure-SSE2 64-bit bit-test mask: for each 64-bit lane of `r`, all-1s iff bit `bit` (0..63) is set, else 0.
inline __m128i sse2_test_bit64(__m128i r, int bit) noexcept {
    if (bit < 32) {
        const __m128i s = _mm_srai_epi32(_mm_slli_epi32(r, 31 - bit), 31);
        return _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 2, 0, 0));
    }
    const __m128i s = _mm_srai_epi32(_mm_slli_epi32(r, 63 - bit), 31);
    return _mm_shuffle_epi32(s, _MM_SHUFFLE(3, 3, 1, 1));
}

#if defined(__SIZEOF_INT128__)
// Pure-SSE2 128-bit bit-test mask: all-1s across all 128 bits iff bit `bit` (0..127) of `r` is set, else 0.
inline __m128i sse2_test_bit128(__m128i r, int bit) noexcept {
    const __m128i s = _mm_srai_epi32(_mm_slli_epi32(r, 31 - (bit & 31)), 31);
    switch (bit >> 5) {
        case 0: return _mm_shuffle_epi32(s, _MM_SHUFFLE(0, 0, 0, 0));
        case 1: return _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 1, 1, 1));
        case 2: return _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 2, 2, 2));
        default: return _mm_shuffle_epi32(s, _MM_SHUFFLE(3, 3, 3, 3));
    }
}
#endif
#endif

inline uint64_t hash_words(const uint64_t* w, int n) noexcept {
    uint64_t h = 0x243F6A8885A308D3ull;
    for (int i = 0; i < n; ++i) h = krng::mix(h ^ (w[i] + 0x9E3779B97F4A7C15ull * (uint64_t)(i + 1)));
    return h;
}

// Fast exact-parity geometric skip for walk_chains: 32-entry table + degree-7 polynomial for ln(u) on normal
// u in [2^-53, 1.0] (max relative error < 2e-13, exact cancellation near u = 1.0 since c_31 = 2.0), with cold
// exact std::log fallback only within 1e-11 * (1 + g) of an integer boundary or the chain limit.
constexpr double kLnInvC[32] = {
    1.0,                 0.9552238805970149, 0.927536231884058,  0.9014084507042254,
    0.8767123287671232,  0.8533333333333334, 0.8311688311688312, 0.810126582278481,
    0.7901234567901234,  0.7710843373493976, 0.7529411764705882, 0.735632183908046,
    0.7191011235955056,  0.7032967032967034, 0.6881720430107527, 0.6736842105263158,
    0.6597938144329897,  0.6464646464646465, 0.6336633663366337, 0.6213592233009708,
    0.6095238095238096,  0.5981308411214953, 0.5871559633027523, 0.5765765765765766,
    0.5663716814159292,  0.5565217391304348, 0.5470085470085471, 0.5378151260504201,
    0.5289256198347108,  0.5203252032520326, 0.512,              0.5,
};
constexpr double kLnLogC[32] = {
    0.0,                 0.0458095360312942,  0.07522342123758753, 0.10379679368164356,
    0.13157635778871926, 0.15860503017663857, 0.184922338494012,   0.21056476910734964,
    0.2355660713127669,  0.25995752443692605, 0.2837681731306446,  0.3070250352949119,
    0.329753286372468,   0.3519764231571782,  0.37371640979358406, 0.394993808240869,
    0.415827895143711,   0.43623676677491807, 0.4562374334815876,  0.4758459048699639,
    0.4950772667978515,  0.5139457511022343,  0.5324647988694718,  0.5506471179526623,
    0.5685047353526688,  0.5860490450035782,  0.6032908514380843,  0.6202404097518576,
    0.6369074622370692,  0.6533012720127457,  0.6694306539426292,  0.6931471805599453,
};

inline double fma_fast(double a, double b, double c) noexcept {
#if defined(FP_FAST_FMA) || defined(__aarch64__) || defined(__FMA__)
    return std::fma(a, b, c);
#else
    return a * b + c;
#endif
}

inline double fast_ln_u01(double u) noexcept {
    uint64_t bits;
    std::memcpy(&bits, &u, sizeof bits);
    const int64_t e = (int64_t)(bits >> 52) - 1023;
    const size_t k = (size_t)((bits >> 47) & 31u);
    const uint64_t mbits = (bits & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
    double m;
    std::memcpy(&m, &mbits, sizeof m);
    const double t = fma_fast(m, kLnInvC[k], -1.0);
    const double t2 = t * t;
    const double t4 = t2 * t2;
    const double p01 = fma_fast(-0.5, t, 1.0);
    const double p23 = fma_fast(-0.25, t, 1.0 / 3.0);
    const double p45 = fma_fast(-1.0 / 6.0, t, 0.2);
    const double p03 = fma_fast(p23, t2, p01);
    const double p46 = fma_fast(1.0 / 7.0, t2, p45);
    const double ln_1pt = t * fma_fast(p46, t4, p03);
    return fma_fast((double)e, 0.693147180559945309417232121458176568, kLnLogC[k]) + ln_1pt;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline, cold))
#endif
double exact_geom_skip_cold(double u, double lp) noexcept {
    return std::floor(std::log(u) / lp);
}

inline double fast_geom_skip(double u, double inv_lp, double lp, double limit) noexcept {
    const double g_est = fast_ln_u01(u) * inv_lp;
    const double tol = fma_fast(1e-11, g_est, 1e-11);
    if (g_est >= limit + tol) return limit;
    const double f = std::floor(g_est);
    const double frac = g_est - f;
    if (frac > tol && (1.0 - frac) > tol) return f;
    return exact_geom_skip_cold(u, lp);
}

#if XDEM_X86_SIMD
template <int VN>
XDEM_AVX2_FN void compose_ext_dense_avx2(const uint32_t* seq, uint32_t n, int wa, const uint64_t* xa_e,
                                         const uint64_t* xa_t, const uint32_t* ext_pk, uint64_t* plo, uint64_t* phi,
                                         uint64_t* pdirty) noexcept {
    constexpr size_t kEStride = (size_t)(4 * VN);
    constexpr size_t kTStride = (size_t)(2 * VN);
    constexpr int NV4 = VN / 2;
    constexpr bool HAS_TAIL = (VN & 1) != 0;
    const __m256i zero256 = _mm256_setzero_si256();
    const __m128i zero128 = _mm_setzero_si128();
    const uint32_t p0 = ext_pk[seq[0]];
    const uint64_t* e0_ptr = xa_e + (size_t)(p0 & 0xffffu) * kEStride;
    size_t prev_tid = (size_t)(p0 >> 16);
    __m256i lo[NV4 ? NV4 : 1], hi[NV4 ? NV4 : 1], sg[NV4 ? NV4 : 1];
    for (int k = 0; k < NV4; ++k) {
        lo[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e0_ptr + (size_t)(k * 4)));
        hi[k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(e0_ptr + (size_t)(2 * VN + k * 4)));
        sg[k] = zero256;
    }
    // (the 128-bit tail lanes: read only when VN is odd; rs-audit W1: no -Wunused-but-set-variable for even VN)
    [[maybe_unused]] __m128i lo_t = zero128, hi_t = zero128, sg_t = zero128;
    if constexpr (HAS_TAIL) {
        lo_t = _mm_loadu_si128(reinterpret_cast<const __m128i*>(e0_ptr + (size_t)(NV4 * 4)));
        hi_t = _mm_loadu_si128(reinterpret_cast<const __m128i*>(e0_ptr + (size_t)(2 * VN + NV4 * 4)));
    }
    for (uint32_t s = 1; s < n; ++s) {
        const uint32_t pk = ext_pk[seq[s]];
        const uint64_t* ep = xa_e + (size_t)(pk & 0xffffu) * kEStride;
        const uint64_t* tp = xa_t + prev_tid * kTStride;
        prev_tid = (size_t)(pk >> 16);
        for (int k = 0; k < NV4; ++k) {
            sg[k] = _mm256_xor_si256(sg[k], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tp + (size_t)(k * 4))));
            const __m256i e0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ep + (size_t)(k * 4)));
            const __m256i e1 = _mm256_xor_si256(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ep + (size_t)(2 * VN + k * 4))),
                _mm256_and_si256(e0, sg[k]));
            const __m256i c = _mm256_and_si256(lo[k], e0);
            lo[k] = _mm256_xor_si256(lo[k], e0);
            hi[k] = _mm256_xor_si256(hi[k], _mm256_xor_si256(e1, c));
        }
        if constexpr (HAS_TAIL) {
            sg_t = _mm_xor_si128(sg_t, _mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + (size_t)(NV4 * 4))));
            const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep + (size_t)(NV4 * 4)));
            const __m128i e1 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep + (size_t)(2 * VN + NV4 * 4))),
                _mm_and_si128(e0, sg_t));
            const __m128i c = _mm_and_si128(lo_t, e0);
            lo_t = _mm_xor_si128(lo_t, e0);
            hi_t = _mm_xor_si128(hi_t, _mm_xor_si128(e1, c));
        }
    }
    for (int k = 0; k < NV4; ++k) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(plo + (size_t)(k * 4)), lo[k]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(phi + (size_t)(k * 4)), hi[k]);
    }
    if constexpr (HAS_TAIL) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(plo + (size_t)(NV4 * 4)), lo_t);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(phi + (size_t)(NV4 * 4)), hi_t);
    }
    *pdirty |= (1ull << wa) - 1;
}
#endif

// Dense register-resident compose_ext for WA_ <= 16 (VN = ceil(WA_ / 2) in 1..8) using split deduplicated
// (xa_e_, xa_t_) tables indexed by ext_pk_[ord] = (t_id << 16) | e_id. Keeps lo/hi/sg in registers across the
// shot's entire fired extended-line sequence.
template <int VN>
inline void compose_ext_dense(const uint32_t* seq, uint32_t n, int wa, const uint64_t* xa_e, const uint64_t* xa_t,
                              const uint32_t* ext_pk, uint64_t* plo, uint64_t* phi, uint64_t* pdirty) noexcept {
    constexpr size_t kEStride = (size_t)(4 * VN);
    constexpr size_t kTStride = (size_t)(2 * VN);
#if XDEM_NEON
    const uint64x2_t zero = vdupq_n_u64(0);
    const uint32_t p0 = ext_pk[seq[0]];
    const uint64_t* e0_ptr = xa_e + (size_t)(p0 & 0xffffu) * kEStride;
    size_t prev_tid = (size_t)(p0 >> 16);
    uint64x2_t lo[VN], hi[VN], sg[VN];
    for (int k = 0; k < VN; ++k) {
        lo[k] = vld1q_u64(e0_ptr + (size_t)(k * 2));
        hi[k] = vld1q_u64(e0_ptr + (size_t)((VN + k) * 2));
        sg[k] = zero;
    }
    for (uint32_t s = 1; s < n; ++s) {
        const uint32_t pk = ext_pk[seq[s]];
        const uint64_t* ep = xa_e + (size_t)(pk & 0xffffu) * kEStride;
        const uint64_t* tp = xa_t + prev_tid * kTStride;
        prev_tid = (size_t)(pk >> 16);
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (VN >= 4) {
            if (s + 1 < n) {
                const uint32_t npk = ext_pk[seq[s + 1]];
                const char* nep = reinterpret_cast<const char*>(xa_e + (size_t)(npk & 0xffffu) * kEStride);
                const char* ntp = reinterpret_cast<const char*>(xa_t + prev_tid * kTStride);
                constexpr size_t kStep =
#if defined(__APPLE__)
                    128;
#else
                    64;
#endif
                for (size_t off = 0; off < kEStride * sizeof(uint64_t); off += kStep)
                    __builtin_prefetch(nep + off, 0, 3);
                for (size_t off = 0; off < kTStride * sizeof(uint64_t); off += kStep)
                    __builtin_prefetch(ntp + off, 0, 3);
            }
        }
#endif
        for (int k = 0; k < VN; ++k) {
            sg[k] = veorq_u64(sg[k], vld1q_u64(tp + (size_t)(k * 2)));
            const uint64x2_t e0 = vld1q_u64(ep + (size_t)(k * 2));
            const uint64x2_t e1 = veorq_u64(vld1q_u64(ep + (size_t)((VN + k) * 2)), vandq_u64(e0, sg[k]));
            const uint64x2_t c = vandq_u64(lo[k], e0);
            lo[k] = veorq_u64(lo[k], e0);
            hi[k] = veorq_u64(hi[k], veorq_u64(e1, c));
        }
    }
    for (int k = 0; k < VN; ++k) {
        vst1q_u64(plo + (size_t)(k * 2), lo[k]);
        vst1q_u64(phi + (size_t)(k * 2), hi[k]);
    }
    *pdirty |= (1ull << wa) - 1;
#elif XDEM_X86_SIMD
    if constexpr (VN >= 2) {
        if (cpu_has_avx2()) {
            compose_ext_dense_avx2<VN>(seq, n, wa, xa_e, xa_t, ext_pk, plo, phi, pdirty);
            return;
        }
    }
    const __m128i zero = _mm_setzero_si128();
    const uint32_t p0 = ext_pk[seq[0]];
    const uint64_t* e0_ptr = xa_e + (size_t)(p0 & 0xffffu) * kEStride;
    size_t prev_tid = (size_t)(p0 >> 16);
    __m128i lo[VN], hi[VN], sg[VN];
    for (int k = 0; k < VN; ++k) {
        lo[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(e0_ptr + (size_t)(k * 2)));
        hi[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(e0_ptr + (size_t)((VN + k) * 2)));
        sg[k] = zero;
    }
    for (uint32_t s = 1; s < n; ++s) {
        const uint32_t pk = ext_pk[seq[s]];
        const uint64_t* ep = xa_e + (size_t)(pk & 0xffffu) * kEStride;
        const uint64_t* tp = xa_t + prev_tid * kTStride;
        prev_tid = (size_t)(pk >> 16);
        for (int k = 0; k < VN; ++k) {
            sg[k] = _mm_xor_si128(sg[k], _mm_loadu_si128(reinterpret_cast<const __m128i*>(tp + (size_t)(k * 2))));
            const __m128i e0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep + (size_t)(k * 2)));
            const __m128i e1 = _mm_xor_si128(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(ep + (size_t)((VN + k) * 2))),
                _mm_and_si128(e0, sg[k]));
            const __m128i c = _mm_and_si128(lo[k], e0);
            lo[k] = _mm_xor_si128(lo[k], e0);
            hi[k] = _mm_xor_si128(hi[k], _mm_xor_si128(e1, c));
        }
    }
    for (int k = 0; k < VN; ++k) {
        _mm_storeu_si128(reinterpret_cast<__m128i*>(plo + (size_t)(k * 2)), lo[k]);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(phi + (size_t)(k * 2)), hi[k]);
    }
    *pdirty |= (1ull << wa) - 1;
#else
    constexpr int W2 = 2 * VN;
    const uint32_t p0 = ext_pk[seq[0]];
    const uint64_t* e0_ptr = xa_e + (size_t)(p0 & 0xffffu) * kEStride;
    size_t prev_tid = (size_t)(p0 >> 16);
    uint64_t lo[W2], hi[W2], sg[W2];
    for (int k = 0; k < W2; ++k) {
        lo[k] = e0_ptr[k];
        hi[k] = e0_ptr[W2 + k];
        sg[k] = 0;
    }
    for (uint32_t s = 1; s < n; ++s) {
        const uint32_t pk = ext_pk[seq[s]];
        const uint64_t* ep = xa_e + (size_t)(pk & 0xffffu) * kEStride;
        const uint64_t* tp = xa_t + prev_tid * kTStride;
        prev_tid = (size_t)(pk >> 16);
        for (int k = 0; k < W2; ++k) {
            sg[k] ^= tp[k];
            const uint64_t e0 = ep[k];
            const uint64_t e1 = ep[W2 + k] ^ (e0 & sg[k]);
            const uint64_t c = lo[k] & e0;
            lo[k] ^= e0;
            hi[k] ^= e1 ^ c;
        }
    }
    for (int k = 0; k < W2; ++k) {
        plo[k] = lo[k];
        phi[k] = hi[k];
    }
    *pdirty |= (1ull << wa) - 1;
#endif
}

// The C tables' hash of a canonical form (internal; never an output): four multiply-xorshift lanes over the words,
// one mix at the end.
inline uint64_t hash_c(const uint64_t* w, size_t n) noexcept {
    uint64_t a = 0x243F6A8885A308D3ull ^ (uint64_t)n;
    uint64_t b = 0x13198A2E03707344ull;
    uint64_t c = 0xA4093822299F31D0ull;
    uint64_t d = 0x082EFA98EC4E6C89ull;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a = (a ^ w[i]) * 0x9E3779B97F4A7C15ull;
        b = (b ^ w[i + 1]) * 0xC2B2AE3D27D4EB4Full;
        c = (c ^ w[i + 2]) * 0x94D049BB133111EBull;
        d = (d ^ w[i + 3]) * 0xBF58476D1CE4E5B9ull;
        a ^= a >> 29;
        b ^= b >> 29;
        c ^= c >> 29;
        d ^= d >> 29;
    }
    for (; i + 2 <= n; i += 2) {
        a = (a ^ w[i]) * 0x9E3779B97F4A7C15ull;
        b = (b ^ w[i + 1]) * 0xC2B2AE3D27D4EB4Full;
        a ^= a >> 29;
        b ^= b >> 29;
    }
    if (i < n) {
        a = (a ^ w[i]) * 0x9E3779B97F4A7C15ull;
        a ^= a >> 29;
    }
    const uint64_t ab = a ^ (b * 0xD6E8FEB86659FD93ull);
    const uint64_t cd = c ^ (d * 0x9E3779B97F4A7C15ull);
    const uint64_t cd_rot = (cd << 31) | (cd >> 33);
    return krng::mix(ab ^ cd_rot);
}

inline int highest(const uint64_t* w, int n) {
    for (int i = n; i-- > 0;)
        if (w[i]) return i * 64 + 63 - __builtin_clzll(w[i]);
    return -1;
}

// rows[0, n) (cw words each; NW > 0: cw = NW) in place -> their fully reduced echelon (pivot = highest bit), the rows
// taken in order and the independent ones compacted to rows[0, k); pm (cw words) <- the pivot mask, pidx[p] = the row
// of pivot p. Returns k. A row is reduced by XOR-ing the row of each pivot bit it holds (the rows are fully reduced, so
// one XOR never changes another pivot bit).
template <int NW>
inline int rref_high(uint64_t* rows, int n, int cw_rt, uint64_t* pm, int* pidx) {
    const int cw = NW ? NW : cw_rt;
    for (int q = 0; q < cw; ++q) pm[q] = 0;
    int k = 0;
    for (int j = 0; j < n; ++j) {
        uint64_t* v = rows + (size_t)j * cw;
        for (int u = 0; u < cw; ++u)
            for (uint64_t y = v[u] & pm[u]; y; y &= y - 1) {
                const uint64_t* c = rows + (size_t)pidx[u * 64 + __builtin_ctzll(y)] * cw;
                for (int q = 0; q < cw; ++q) v[q] ^= c[q];
            }
        int p = -1;
        for (int u = cw; u-- > 0;)
            if (v[u]) {
                p = u * 64 + 63 - __builtin_clzll(v[u]);
                break;
            }
        if (p < 0) continue;
        const uint64_t pb = 1ull << (p & 63);
        for (int i = 0; i < k; ++i) {
            uint64_t* c = rows + (size_t)i * cw;
            if (c[p >> 6] & pb)
                for (int q = 0; q < cw; ++q) c[q] ^= v[q];
        }
        if (j != k) std::copy(v, v + cw, rows + (size_t)k * cw);
        pidx[p] = k;
        pm[p >> 6] |= pb;
        ++k;
    }
    return k;
}

// the rows of rref_high's echelon in descending pivot order (ord[0, k))
inline void rows_desc(const uint64_t* pm, int cw, const int* pidx, int* ord) {
    int n = 0;
    for (int u = cw; u-- > 0;)
        for (uint64_t y = pm[u]; y;) {
            const int b = 63 - __builtin_clzll(y);
            ord[n++] = pidx[u * 64 + b];
            y ^= 1ull << b;
        }
}

// The pivot-indexed reduction of v (cw words; NW > 0: cw = NW) by an echelon of independent vectors whose pivot is
// their LOWEST bit (pm: the pivot bits, pidx[p] = the vector of pivot p; vectors pv / combinations pc, cw words each),
// tracking the combination c: XOR the vector owning v's lowest pivot bit until none is left. Every vector's bits lie at
// or above its pivot, so the lowest pivot bit of v only rises. The result (v reduced to no pivot bit, c) is unique
// (the vectors restricted to the pivot bits are triangular), so it equals any other order's, e.g. the scan over every
// earlier pivot in insertion order that this replaces. pc = nullptr: no combination.
template <int NW>
inline void reduce_low(uint64_t* v, uint64_t* c, int cw_rt, const uint64_t* pm, const int* pidx, const uint64_t* pv,
                       const uint64_t* pc) {
    const int cw = NW ? NW : cw_rt;
    for (int u = 0; u < cw;) {
        const uint64_t h = v[u] & pm[u];
        if (!h) {
            ++u;
            continue;
        }
        const size_t q = (size_t)pidx[u * 64 + __builtin_ctzll(h)];
        const uint64_t* a = pv + q * (size_t)cw;
        for (int w = u; w < cw; ++w) v[w] ^= a[w];
        if (pc) {
            const uint64_t* b = pc + q * (size_t)cw;
            for (int w = 0; w < cw; ++w) c[w] ^= b[w];
        }
    }
}

// one-word reduce_low: pmask = the pivot bits, pidx[b] = the vector of pivot bit b
inline void reduce_low1(uint64_t& v, uint64_t& c, uint64_t pmask, const int* pidx, const uint64_t* pv,
                        const uint64_t* pc) {
    for (uint64_t h; (h = v & pmask) != 0;) {
        const int q = pidx[__builtin_ctzll(h)];
        v ^= pv[q];
        c ^= pc[q];
    }
}

#if XDEM_X86_SIMD
XDEM_AVX2_FN void elim_single64_avx2(uint64_t* rows, int len, uint64_t pb, uint64_t pv) noexcept {
    const __m256i q_pv = _mm256_set1_epi64x((long long)pv);
    const __m256i bmask = _mm256_set1_epi64x((long long)pb);
    int i = 0;
    for (; i + 16 <= len; i += 16) {
        __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i));
        __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 4));
        __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 8));
        __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 12));
        const __m256i m0 = _mm256_cmpeq_epi64(_mm256_and_si256(r0, bmask), bmask);
        const __m256i m1 = _mm256_cmpeq_epi64(_mm256_and_si256(r1, bmask), bmask);
        const __m256i m2 = _mm256_cmpeq_epi64(_mm256_and_si256(r2, bmask), bmask);
        const __m256i m3 = _mm256_cmpeq_epi64(_mm256_and_si256(r3, bmask), bmask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i), _mm256_xor_si256(r0, _mm256_and_si256(q_pv, m0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 4), _mm256_xor_si256(r1, _mm256_and_si256(q_pv, m1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 8), _mm256_xor_si256(r2, _mm256_and_si256(q_pv, m2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 12), _mm256_xor_si256(r3, _mm256_and_si256(q_pv, m3)));
    }
    for (; i + 4 <= len; i += 4) {
        const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i));
        const __m256i m = _mm256_cmpeq_epi64(_mm256_and_si256(r, bmask), bmask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i), _mm256_xor_si256(r, _mm256_and_si256(q_pv, m)));
    }
    for (; i < len; ++i) {
        const uint64_t v = rows[i];
        rows[i] = v ^ (pv & (0ull - (uint64_t)((v & pb) != 0)));
    }
}

XDEM_AVX2_FN void elim_pair64_avx2(uint64_t* vs, uint64_t* cs, int len, uint64_t pb, uint64_t tv,
                                   uint64_t tc) noexcept {
    const __m256i q_tv = _mm256_set1_epi64x((long long)tv);
    const __m256i q_tc = _mm256_set1_epi64x((long long)tc);
    const __m256i bmask = _mm256_set1_epi64x((long long)pb);
    int i = 0;
    for (; i + 16 <= len; i += 16) {
        const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i));
        const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 4));
        const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 8));
        const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 12));
        const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i));
        const __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 4));
        const __m256i c2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 8));
        const __m256i c3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 12));
        const __m256i m0 = _mm256_cmpeq_epi64(_mm256_and_si256(v0, bmask), bmask);
        const __m256i m1 = _mm256_cmpeq_epi64(_mm256_and_si256(v1, bmask), bmask);
        const __m256i m2 = _mm256_cmpeq_epi64(_mm256_and_si256(v2, bmask), bmask);
        const __m256i m3 = _mm256_cmpeq_epi64(_mm256_and_si256(v3, bmask), bmask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i), _mm256_xor_si256(v0, _mm256_and_si256(q_tv, m0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 4), _mm256_xor_si256(v1, _mm256_and_si256(q_tv, m1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 8), _mm256_xor_si256(v2, _mm256_and_si256(q_tv, m2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 12), _mm256_xor_si256(v3, _mm256_and_si256(q_tv, m3)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i), _mm256_xor_si256(c0, _mm256_and_si256(q_tc, m0)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 4), _mm256_xor_si256(c1, _mm256_and_si256(q_tc, m1)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 8), _mm256_xor_si256(c2, _mm256_and_si256(q_tc, m2)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 12), _mm256_xor_si256(c3, _mm256_and_si256(q_tc, m3)));
    }
    for (; i + 4 <= len; i += 4) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i));
        const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i));
        const __m256i m = _mm256_cmpeq_epi64(_mm256_and_si256(v, bmask), bmask);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i), _mm256_xor_si256(v, _mm256_and_si256(q_tv, m)));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i), _mm256_xor_si256(c, _mm256_and_si256(q_tc, m)));
    }
    for (; i < len; ++i) {
        const uint64_t v = vs[i];
        const uint64_t m = 0ull - (uint64_t)((v & pb) != 0);
        vs[i] = v ^ (tv & m);
        cs[i] ^= tc & m;
    }
}
#endif

// Branchless SIMD / portable elimination of `bit` using `pv` across `rows[0..len]` (uint64_t).
inline void elim_single64(uint64_t* rows, int len, int bit, uint64_t pv) noexcept {
    const uint64_t pb = 1ull << bit;
#if XDEM_NEON
    const uint64x2_t q_pv = vdupq_n_u64(pv);
    const uint64x2_t bmask = vdupq_n_u64(pb);
    int i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t* p0 = rows + i;
        uint64_t* p1 = rows + i + 2;
        uint64_t* p2 = rows + i + 4;
        uint64_t* p3 = rows + i + 6;
        const uint64x2_t r0 = vld1q_u64(p0);
        const uint64x2_t r1 = vld1q_u64(p1);
        const uint64x2_t r2 = vld1q_u64(p2);
        const uint64x2_t r3 = vld1q_u64(p3);
        vst1q_u64(p0, veorq_u64(r0, vandq_u64(q_pv, vtstq_u64(r0, bmask))));
        vst1q_u64(p1, veorq_u64(r1, vandq_u64(q_pv, vtstq_u64(r1, bmask))));
        vst1q_u64(p2, veorq_u64(r2, vandq_u64(q_pv, vtstq_u64(r2, bmask))));
        vst1q_u64(p3, veorq_u64(r3, vandq_u64(q_pv, vtstq_u64(r3, bmask))));
    }
    for (; i + 2 <= len; i += 2) {
        uint64_t* p = rows + i;
        const uint64x2_t r = vld1q_u64(p);
        vst1q_u64(p, veorq_u64(r, vandq_u64(q_pv, vtstq_u64(r, bmask))));
    }
    if (i < len) {
        const uint64_t v = rows[i];
        rows[i] = v ^ (pv & (0ull - (uint64_t)((v & pb) != 0)));
    }
#elif XDEM_X86_SIMD
    if (len >= 4 && cpu_has_avx2()) {
        elim_single64_avx2(rows, len, pb, pv);
        return;
    }
    const __m128i q_pv = _mm_set1_epi64x((long long)pv);
    int i = 0;
    for (; i + 2 <= len; i += 2) {
        const __m128i r = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rows + i));
        const __m128i m = sse2_test_bit64(r, bit);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(rows + i), _mm_xor_si128(r, _mm_and_si128(q_pv, m)));
    }
    if (i < len) {
        const uint64_t v = rows[i];
        rows[i] = v ^ (pv & (0ull - (uint64_t)((v & pb) != 0)));
    }
#else
    for (int i = 0; i < len; ++i) {
        const uint64_t v = rows[i];
        rows[i] = v ^ (pv & (0ull - (uint64_t)((v & pb) != 0)));
    }
#endif
}

// Branchless SIMD / portable paired elimination of `bit` across `vs[0..len]` and `cs[0..len]` (uint64_t).
inline void elim_pair64(uint64_t* vs, uint64_t* cs, int len, int bit, uint64_t tv, uint64_t tc) noexcept {
    const uint64_t pb = 1ull << bit;
#if XDEM_NEON
    const uint64x2_t q_tv = vdupq_n_u64(tv);
    const uint64x2_t q_tc = vdupq_n_u64(tc);
    const uint64x2_t bmask = vdupq_n_u64(pb);
    int i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t* vp0 = vs + i;
        uint64_t* vp1 = vs + i + 2;
        uint64_t* vp2 = vs + i + 4;
        uint64_t* vp3 = vs + i + 6;
        uint64_t* cp0 = cs + i;
        uint64_t* cp1 = cs + i + 2;
        uint64_t* cp2 = cs + i + 4;
        uint64_t* cp3 = cs + i + 6;
        const uint64x2_t v0 = vld1q_u64(vp0);
        const uint64x2_t v1 = vld1q_u64(vp1);
        const uint64x2_t v2 = vld1q_u64(vp2);
        const uint64x2_t v3 = vld1q_u64(vp3);
        const uint64x2_t c0 = vld1q_u64(cp0);
        const uint64x2_t c1 = vld1q_u64(cp1);
        const uint64x2_t c2 = vld1q_u64(cp2);
        const uint64x2_t c3 = vld1q_u64(cp3);
        const uint64x2_t m0 = vtstq_u64(v0, bmask);
        const uint64x2_t m1 = vtstq_u64(v1, bmask);
        const uint64x2_t m2 = vtstq_u64(v2, bmask);
        const uint64x2_t m3 = vtstq_u64(v3, bmask);
        vst1q_u64(vp0, veorq_u64(v0, vandq_u64(q_tv, m0)));
        vst1q_u64(vp1, veorq_u64(v1, vandq_u64(q_tv, m1)));
        vst1q_u64(vp2, veorq_u64(v2, vandq_u64(q_tv, m2)));
        vst1q_u64(vp3, veorq_u64(v3, vandq_u64(q_tv, m3)));
        vst1q_u64(cp0, veorq_u64(c0, vandq_u64(q_tc, m0)));
        vst1q_u64(cp1, veorq_u64(c1, vandq_u64(q_tc, m1)));
        vst1q_u64(cp2, veorq_u64(c2, vandq_u64(q_tc, m2)));
        vst1q_u64(cp3, veorq_u64(c3, vandq_u64(q_tc, m3)));
    }
    for (; i + 2 <= len; i += 2) {
        uint64_t* vp = vs + i;
        uint64_t* cp = cs + i;
        const uint64x2_t v = vld1q_u64(vp);
        const uint64x2_t c = vld1q_u64(cp);
        const uint64x2_t m = vtstq_u64(v, bmask);
        vst1q_u64(vp, veorq_u64(v, vandq_u64(q_tv, m)));
        vst1q_u64(cp, veorq_u64(c, vandq_u64(q_tc, m)));
    }
    if (i < len) {
        const uint64_t v = vs[i];
        const uint64_t m = 0ull - (uint64_t)((v & pb) != 0);
        vs[i] = v ^ (tv & m);
        cs[i] ^= tc & m;
    }
#elif XDEM_X86_SIMD
    if (len >= 4 && cpu_has_avx2()) {
        elim_pair64_avx2(vs, cs, len, pb, tv, tc);
        return;
    }
    const __m128i q_tv = _mm_set1_epi64x((long long)tv);
    const __m128i q_tc = _mm_set1_epi64x((long long)tc);
    int i = 0;
    for (; i + 2 <= len; i += 2) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(vs + i));
        const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cs + i));
        const __m128i m = sse2_test_bit64(v, bit);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(vs + i), _mm_xor_si128(v, _mm_and_si128(q_tv, m)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(cs + i), _mm_xor_si128(c, _mm_and_si128(q_tc, m)));
    }
    if (i < len) {
        const uint64_t v = vs[i];
        const uint64_t m = 0ull - (uint64_t)((v & pb) != 0);
        vs[i] = v ^ (tv & m);
        cs[i] ^= tc & m;
    }
#else
    for (int i = 0; i < len; ++i) {
        const uint64_t v = vs[i];
        const uint64_t m = 0ull - (uint64_t)((v & pb) != 0);
        vs[i] = v ^ (tv & m);
        cs[i] ^= tc & m;
    }
#endif
}

// Native uint64_t fully reduced RREF (pivot = highest bit), compacted to rows[0..k), using seen_mask to skip
// back-reduction when no earlier row contains the new pivot bit, and 2-wide NEON otherwise.
inline int rref_high64(uint64_t* rows, int n, uint64_t& pm, int* pidx) noexcept {
    pm = 0;
    uint64_t seen_mask = 0;
    int k = 0;
    for (int j = 0; j < n; ++j) {
        uint64_t vj = rows[j];
        for (uint64_t y = vj & pm; y; y &= y - 1) vj ^= rows[pidx[__builtin_ctzll(y)]];
        if (!vj) continue;
        const int pu = 63 - __builtin_clzll(vj);
        const uint64_t pb = 1ull << pu;
        if (k > 0 && (seen_mask & pb)) elim_single64(rows, k, pu, vj);
        rows[k] = vj;
        pidx[pu] = k;
        pm |= pb;
        seen_mask |= vj;
        ++k;
    }
    return k;
}

// Right-looking 2-wide NEON uint64_t graph-state kernel + W-phase solver (post_fast hot path).
// Skips zero columns, skips zero-hit pivots via suf_or | piv_or, and emits ker_tc[0..nker_nz) directly.
inline void law_kernel1_rl(const uint64_t* col, int r_dim, int split, uint64_t d1, uint64_t lin, uint64_t* ker_tc,
                           int* depj_nz, int* pcol, int& npv, int& npv_d, int& nker_nz, uint64_t& omega) noexcept {
    alignas(16) uint64_t vs[64], cs[64];
    int js[64];
    uint64_t suf[65];
    const uint64_t d1_xor_lin = d1 ^ lin;
    omega = 0;
    int nc = 0, nc_d = 0;
    for (int j = 0; j < r_dim; ++j) {
        if (j == split) nc_d = nc;
        const uint64_t v = col[j];
        if (!v) {
            if ((d1_xor_lin >> j) & 1ull) omega |= 1ull << j;
        } else {
            vs[nc] = v;
            cs[nc] = 1ull << j;
            js[nc] = j;
            ++nc;
        }
    }
    if (split >= r_dim) nc_d = nc;
    uint64_t s_or = 0;
    suf[nc] = 0;
    for (int i = nc; i-- > 0;) {
        s_or |= vs[i];
        suf[i] = s_or;
    }
    npv = npv_d = nker_nz = 0;
    uint64_t piv_or = 0;
    for (int idx = 0; idx < nc; ++idx) {
        if (idx == nc_d) npv_d = npv;
        const uint64_t tv = vs[idx];
        const uint64_t tc = cs[idx];
        const int j = js[idx];
        if (tv) {
            pcol[npv++] = j;
            const int rem = nc - (idx + 1);
            if (rem) {
                const int bit = __builtin_ctzll(tv);
                if (((suf[idx + 1] | piv_or) >> bit) & 1ull) {
                    elim_pair64(vs + idx + 1, cs + idx + 1, rem, bit, tv, tc);
                    piv_or |= tv;
                }
            }
        } else {
            ker_tc[nker_nz] = tc;
            depj_nz[nker_nz] = j;
            // Mod-4 carry-save sum of col[i] over i in tc: since XOR_{i in tc} col[i] == 0, s0 == 0 at loop end
            // and ((sum popcnt(col[i] & tc)) / 2) mod 2 == popcnt(s1 & tc) mod 2.
            uint64_t s0 = 0, s1 = 0;
            for (uint64_t y = tc; y; y &= y - 1) {
                const uint64_t v = col[__builtin_ctzll(y)];
                s1 ^= s0 & v;
                s0 ^= v;
            }
            if (__builtin_parityll((s1 ^ d1_xor_lin) & tc)) omega |= 1ull << j;
            ++nker_nz;
        }
    }
    if (nc_d == nc) npv_d = npv;
}

#if XDEM_X86_SIMD
template <bool TC_EQ_KG>
XDEM_AVX2_FN void build_g64_gather_pass1_avx2(int wa, uint64_t* plo, uint64_t* phi, uint64_t* akv,
                                              const uint64_t* tc_p, const uint64_t* kg_p, const uint64_t* bb_p,
                                              uint64_t& d1_out, uint64_t& lin_out, uint64_t& u_mask_out,
                                              uint64_t& zhi_out) noexcept {
    const __m256i b0123 = _mm256_set_epi64x(8, 4, 2, 1);
    const __m256i zero = _mm256_setzero_si256();
    __m256i d0_a = zero, d1_a = zero, d0_b = zero, d1_b = zero;
    __m256i u_a = zero, u_b = zero, z_a = zero, z_b = zero;
    uint64_t lin = 0, zhi_s = 0;
    for (int w = 0; w < wa; ++w) {
        const uint64_t lo_w = plo[w], hi_w = phi[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (!lo_w) {
            std::memset(akv + base, 0, 64 * sizeof(uint64_t));
            for (uint64_t hw = hi_w; hw; hw &= hw - 1) zhi_s ^= tc_p[base + (size_t)__builtin_ctzll(hw)];
            continue;
        }
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= tc_p[base + (size_t)__builtin_ctzll(bw)];
        uint64_t lw = lo_w, hw = hi_w;
        const uint64_t* tp = tc_p + base;
        const uint64_t* kp = kg_p + base;
        uint64_t* ap = akv + base;
        for (int q = 0; q < 8; ++q) {
            const __m256i m0 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)lw), b0123), b0123);
            lw >>= 4;
            const __m256i m1 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)lw), b0123), b0123);
            lw >>= 4;
            const __m256i h0 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)hw), b0123), b0123);
            hw >>= 4;
            const __m256i h1 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)hw), b0123), b0123);
            hw >>= 4;
            const __m256i g0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tp));
            const __m256i g1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tp + 4));
            tp += 8;
            const __m256i a0 = _mm256_and_si256(g0, m0);
            const __m256i a1 = _mm256_and_si256(g1, m1);
            if constexpr (TC_EQ_KG) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 4), a1);
            } else {
                const __m256i k0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp));
                const __m256i k1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + 4));
                kp += 8;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_and_si256(k0, m0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 4), _mm256_and_si256(k1, m1));
            }
            ap += 8;
            d1_a = _mm256_xor_si256(d1_a, _mm256_and_si256(d0_a, a0));
            d0_a = _mm256_xor_si256(d0_a, a0);
            d1_b = _mm256_xor_si256(d1_b, _mm256_and_si256(d0_b, a1));
            d0_b = _mm256_xor_si256(d0_b, a1);
            u_a = _mm256_or_si256(u_a, a0);
            u_b = _mm256_or_si256(u_b, a1);
            z_a = _mm256_xor_si256(z_a, _mm256_and_si256(g0, h0));
            z_b = _mm256_xor_si256(z_b, _mm256_and_si256(g1, h1));
        }
    }
    const __m256i s0_v = _mm256_xor_si256(d0_a, d0_b);
    const __m256i s1_v = _mm256_xor_si256(_mm256_xor_si256(d1_a, d1_b), _mm256_and_si256(d0_a, d0_b));
    alignas(32) uint64_t s0_arr[4], s1_arr[4], u_arr[4], z_arr[4];
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(s0_arr), s0_v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(s1_arr), s1_v);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(u_arr), _mm256_or_si256(u_a, u_b));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(z_arr), _mm256_xor_si256(z_a, z_b));
    const uint64_t s0_01 = s0_arr[0] ^ s0_arr[1], s1_01 = s1_arr[0] ^ s1_arr[1] ^ (s0_arr[0] & s0_arr[1]);
    const uint64_t s0_23 = s0_arr[2] ^ s0_arr[3], s1_23 = s1_arr[2] ^ s1_arr[3] ^ (s0_arr[2] & s0_arr[3]);
    d1_out = s1_01 ^ s1_23 ^ (s0_01 & s0_23);
    lin_out = lin;
    u_mask_out = u_arr[0] | u_arr[1] | u_arr[2] | u_arr[3];
    zhi_out = zhi_s ^ z_arr[0] ^ z_arr[1] ^ z_arr[2] ^ z_arr[3];
}
#endif

// Branchless SIMD Pass 1 (active_kv64 + d1/lin/zhi) and Pass 2 (4-accumulator L1 gather over CSR S_j)
// for cw == 0 (post_fast).
template <bool TC_EQ_KG>
inline void build_g64_gather_inner(int wa, int r_dim, uint64_t* plo, uint64_t* phi, uint64_t* pdirty, uint64_t* akv,
                                   const uint64_t* tc_p, const uint64_t* kg_p, const uint64_t* bb_p,
                                   const uint32_t* sj_off, const uint16_t* sj_ax, uint64_t* col_p, uint64_t& d1_out,
                                   uint64_t& lin_out, uint64_t& zhi_out) noexcept {
    for (int di = 0; di * 64 < wa; ++di) pdirty[di] = 0;
    uint64_t lin = 0;
#if XDEM_NEON
    const uint64_t b01_arr[2] = {1ull, 2ull};
    const uint64_t b23_arr[2] = {4ull, 8ull};
    const uint64x2_t b01 = vld1q_u64(b01_arr);
    const uint64x2_t b23 = vld1q_u64(b23_arr);
    const uint64x2_t zero = vdupq_n_u64(0);
    uint64x2_t d0_a = zero, d1_a = zero, d0_b = zero, d1_b = zero;
    uint64x2_t u_a = zero, u_b = zero, z_a = zero, z_b = zero;
    for (int w = 0; w < wa; ++w) {
        const uint64_t lo_w = plo[w], hi_w = phi[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (!lo_w) {
            std::memset(akv + base, 0, 64 * sizeof(uint64_t));
            for (uint64_t hw = hi_w; hw; hw &= hw - 1) {
                const uint64_t tv = tc_p[base + (size_t)__builtin_ctzll(hw)];
                z_a = veorq_u64(z_a, vcombine_u64(vdup_n_u64(tv), vdup_n_u64(0)));
            }
            continue;
        }
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= tc_p[base + (size_t)__builtin_ctzll(bw)];
        uint64_t lw = lo_w, hw = hi_w;
        const uint64_t* tp = tc_p + base;
        uint64_t* ap = akv + base;
        if constexpr (TC_EQ_KG) {
            for (int q = 0; q < 16; ++q) {
                const uint64x2_t v_lw = vdupq_n_u64(lw);
                lw >>= 4;
                const uint64x2_t m01 = vtstq_u64(v_lw, b01);
                const uint64x2_t m23 = vtstq_u64(v_lw, b23);
                const uint64x2_t v_hw = vdupq_n_u64(hw);
                hw >>= 4;
                const uint64x2_t h01 = vtstq_u64(v_hw, b01);
                const uint64x2_t h23 = vtstq_u64(v_hw, b23);
                const uint64x2_t g01 = vld1q_u64(tp);
                const uint64x2_t g23 = vld1q_u64(tp + 2);
                tp += 4;
                const uint64x2_t a01 = vandq_u64(g01, m01);
                const uint64x2_t a23 = vandq_u64(g23, m23);
                vst1q_u64(ap, a01);
                vst1q_u64(ap + 2, a23);
                ap += 4;
                d1_a = veorq_u64(d1_a, vandq_u64(d0_a, a01));
                d0_a = veorq_u64(d0_a, a01);
                d1_b = veorq_u64(d1_b, vandq_u64(d0_b, a23));
                d0_b = veorq_u64(d0_b, a23);
                u_a = vorrq_u64(u_a, a01);
                u_b = vorrq_u64(u_b, a23);
                z_a = veorq_u64(z_a, vandq_u64(g01, h01));
                z_b = veorq_u64(z_b, vandq_u64(g23, h23));
            }
        } else {
            const uint64_t* kp = kg_p + base;
            for (int q = 0; q < 16; ++q) {
                const uint64x2_t v_lw = vdupq_n_u64(lw);
                lw >>= 4;
                const uint64x2_t m01 = vtstq_u64(v_lw, b01);
                const uint64x2_t m23 = vtstq_u64(v_lw, b23);
                const uint64x2_t v_hw = vdupq_n_u64(hw);
                hw >>= 4;
                const uint64x2_t h01 = vtstq_u64(v_hw, b01);
                const uint64x2_t h23 = vtstq_u64(v_hw, b23);
                const uint64x2_t g01 = vld1q_u64(tp);
                const uint64x2_t g23 = vld1q_u64(tp + 2);
                tp += 4;
                const uint64x2_t a01 = vandq_u64(g01, m01);
                const uint64x2_t a23 = vandq_u64(g23, m23);
                vst1q_u64(ap, vandq_u64(vld1q_u64(kp), m01));
                vst1q_u64(ap + 2, vandq_u64(vld1q_u64(kp + 2), m23));
                kp += 4;
                ap += 4;
                d1_a = veorq_u64(d1_a, vandq_u64(d0_a, a01));
                d0_a = veorq_u64(d0_a, a01);
                d1_b = veorq_u64(d1_b, vandq_u64(d0_b, a23));
                d0_b = veorq_u64(d0_b, a23);
                u_a = vorrq_u64(u_a, a01);
                u_b = vorrq_u64(u_b, a23);
                z_a = veorq_u64(z_a, vandq_u64(g01, h01));
                z_b = veorq_u64(z_b, vandq_u64(g23, h23));
            }
        }
    }
    const uint64x2_t s0_ab = veorq_u64(d0_a, d0_b);
    const uint64x2_t s1_ab = veorq_u64(veorq_u64(d1_a, d1_b), vandq_u64(d0_a, d0_b));
    const uint64_t s0_0 = vgetq_lane_u64(s0_ab, 0), s0_1 = vgetq_lane_u64(s0_ab, 1);
    const uint64_t s1_0 = vgetq_lane_u64(s1_ab, 0), s1_1 = vgetq_lane_u64(s1_ab, 1);
    d1_out = s1_0 ^ s1_1 ^ (s0_0 & s0_1);
    const uint64x2_t u_ab = vorrq_u64(u_a, u_b);
    const uint64_t u_mask = vgetq_lane_u64(u_ab, 0) | vgetq_lane_u64(u_ab, 1);
    const uint64x2_t z_ab = veorq_u64(z_a, z_b);
    zhi_out = vgetq_lane_u64(z_ab, 0) ^ vgetq_lane_u64(z_ab, 1);
    lin_out = lin;
#else
    uint64_t u_mask = 0;
#if XDEM_X86_SIMD
    if (cpu_has_avx2()) {
        build_g64_gather_pass1_avx2<TC_EQ_KG>(wa, plo, phi, akv, tc_p, kg_p, bb_p, d1_out, lin_out, u_mask, zhi_out);
    } else
#endif
    {
        uint64_t d0 = 0, d1 = 0, zhi = 0;
        for (int w = 0; w < wa; ++w) {
            const uint64_t lo_w = plo[w], hi_w = phi[w];
            plo[w] = 0;
            phi[w] = 0;
            const size_t base = (size_t)w * 64;
            if (!lo_w) {
                std::memset(akv + base, 0, 64 * sizeof(uint64_t));
                for (uint64_t hw = hi_w; hw; hw &= hw - 1) zhi ^= tc_p[base + (size_t)__builtin_ctzll(hw)];
                continue;
            }
            for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= tc_p[base + (size_t)__builtin_ctzll(bw)];
            uint64_t lw = lo_w, hw = hi_w;
            for (size_t b = 0; b < 64; ++b) {
                const size_t idx = base + b;
                const uint64_t m = 0ull - (lw & 1ull);
                const uint64_t h = 0ull - (hw & 1ull);
                lw >>= 1;
                hw >>= 1;
                const uint64_t g = tc_p[idx];
                const uint64_t a = g & m;
                if constexpr (TC_EQ_KG) akv[idx] = a;
                else akv[idx] = kg_p[idx] & m;
                d1 ^= d0 & a;
                d0 ^= a;
                u_mask |= a;
                zhi ^= g & h;
            }
        }
        d1_out = d1;
        lin_out = lin;
        zhi_out = zhi;
    }
#endif
    for (int j = 0; j < r_dim; ++j) {
        if (!((u_mask >> j) & 1ull)) {
            col_p[j] = 0;
            continue;
        }
        size_t k = sj_off[j];
        const size_t end = sj_off[j + 1];
        uint64_t acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (; k + 4 <= end; k += 4) {
            acc0 ^= akv[sj_ax[k]];
            acc1 ^= akv[sj_ax[k + 1]];
            acc2 ^= akv[sj_ax[k + 2]];
            acc3 ^= akv[sj_ax[k + 3]];
        }
        uint64_t acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
        for (; k < end; ++k) acc ^= akv[sj_ax[k]];
        col_p[j] = acc;
    }
}

inline void build_g64_gather(int wa, int r_dim, bool tc_eq_kg, uint64_t* plo, uint64_t* phi, uint64_t* pdirty,
                             uint64_t* akv, const uint64_t* tc_p, const uint64_t* kg_p, const uint64_t* bb_p,
                             const uint32_t* sj_off, const uint16_t* sj_ax, uint64_t* col_p, uint64_t& d1,
                             uint64_t& lin, uint64_t& zhi) noexcept {
    if (tc_eq_kg)
        build_g64_gather_inner<true>(wa, r_dim, plo, phi, pdirty, akv, tc_p, kg_p, bb_p, sj_off, sj_ax, col_p, d1, lin,
                                     zhi);
    else
        build_g64_gather_inner<false>(wa, r_dim, plo, phi, pdirty, akv, tc_p, kg_p, bb_p, sj_off, sj_ax, col_p, d1,
                                      lin, zhi);
}

// 5-bucket popcnt-bucketed chunked-2/4 scatter buildG, one portable kernel over the lane type (fix round 1, review
// M10): V = uint64_t for cw == 0 (post_fast, r_dim <= 64; the column zhi), V = u128 for CW_ == 2 (post_multi128; the
// column zg, plus the odd axes' OR u_mask when UMASK). 5 exact popcnt buckets (1..2, 3..4, 5..6, 7..8, >= 9; a >= 9
// axis has >= 3 packed groups) and a 4-bit nibble lookup for the hi plane (table layout: 16 entries per nibble, 256 per
// word; nibbles 2q and 2q + 1 into two accumulators). col_p needs NB + 4 slots, NB = the lane bits (64 or 128): slots
// NB..NB + 3 are distinct dummy sinks. EQ: the gauge columns equal the image columns (kg_p unread).
template <class V, bool EQ, bool UMASK>
inline void build_chunks4_scatter(int wa, int r_dim, uint64_t* plo, uint64_t* phi, uint64_t* pdirty, const V* gc_p,
                                  const V* kg_p, const V* nib_p, const uint64_t* bb_p, const uint64_t* ch4_m12,
                                  const uint64_t* ch4_m34, const uint64_t* ch4_m56, const uint64_t* ch4_m78,
                                  const uint64_t* ch4_m9p, const uint64_t* ch4_fix, const uint32_t* ch4_off,
                                  const uint32_t* ch4_bits, V* col_p, V& d1_out, V& lin_out, V& u_mask_out,
                                  V& zg_out) noexcept {
    constexpr size_t NB = 8 * sizeof(V);
    std::memset(col_p, 0, (size_t)r_dim * sizeof(V));
    std::memset(col_p + NB, 0, 4 * sizeof(V));
    for (int di = 0; di * 64 < wa; ++di) pdirty[di] = 0;
    auto xor2 = [&](uint32_t pk, V kv) {
        col_p[pk & 0xffu] ^= kv;
        col_p[(pk >> 8) & 0xffu] ^= kv;
    };
    auto xor4 = [&](uint32_t pk, V kv) {
        col_p[pk & 0xffu] ^= kv;
        col_p[(pk >> 8) & 0xffu] ^= kv;
        col_p[(pk >> 16) & 0xffu] ^= kv;
        col_p[pk >> 24] ^= kv;
    };
    V d0 = 0, d1 = 0, lin = 0, u_mask = 0, zg0 = 0, zg1 = 0;
    // one odd axis a: its column into d (mod 4) and u_mask; kv = its gauge column, scattered by the caller's bucket
    auto axis = [&](size_t a) -> V {
        const V g = gc_p[a];
        if constexpr (UMASK) u_mask |= g;
        d1 ^= d0 & g;
        d0 ^= g;
        return EQ ? g : kg_p[a];
    };
    for (int w = 0; w < wa; ++w) {
        uint64_t hw = phi[w];
        const uint64_t lo_w = plo[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (hw) {
            if (nib_p) {
                const V* tp = nib_p + (size_t)w * 256;
                for (int q = 0; q < 8; ++q) {
                    const size_t n0 = (size_t)(hw & 15u);
                    const size_t n1 = (size_t)((hw >> 4) & 15u);
                    hw >>= 8;
                    zg0 ^= tp[n0];
                    zg1 ^= tp[16 + n1];
                    tp += 32;
                }
            } else {
                for (; hw; hw &= hw - 1) zg0 ^= gc_p[base + (size_t)__builtin_ctzll(hw)];
            }
        }
        if (!lo_w) continue;
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= gc_p[base + (size_t)__builtin_ctzll(bw)];
        for (uint64_t lw = lo_w & ch4_m12[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            xor2((uint32_t)ch4_fix[a], axis(a));
        }
        for (uint64_t lw = lo_w & ch4_m34[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            xor4((uint32_t)ch4_fix[a], axis(a));
        }
        for (uint64_t lw = lo_w & ch4_m56[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const V kv = axis(a);
            const uint64_t pk64 = ch4_fix[a];
            xor4((uint32_t)pk64, kv);
            xor2((uint32_t)(pk64 >> 32), kv);
        }
        for (uint64_t lw = lo_w & ch4_m78[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const V kv = axis(a);
            const uint64_t pk64 = ch4_fix[a];
            xor4((uint32_t)pk64, kv);
            xor4((uint32_t)(pk64 >> 32), kv);
        }
        for (uint64_t lw = lo_w & ch4_m9p[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const V kv = axis(a);
            size_t c0 = ch4_off[a];
            const size_t c1 = ch4_off[a + 1];
            xor4(ch4_bits[c0], kv);
            xor4(ch4_bits[c0 + 1], kv);
            xor4(ch4_bits[c0 + 2], kv);
            for (c0 += 3; c0 < c1; ++c0) xor4(ch4_bits[c0], kv);
        }
    }
    d1_out = d1;
    lin_out = lin;
    u_mask_out = u_mask;
    zg_out = zg0 ^ zg1;
}

inline void build_g64_chunks4(int wa, int r_dim, bool tc_eq_kg, uint64_t* plo, uint64_t* phi, uint64_t* pdirty,
                              const uint64_t* tc_p, const uint64_t* kg_p, const uint64_t* tc_nib_p,
                              const uint64_t* bb_p, const uint64_t* ch4_m12, const uint64_t* ch4_m34,
                              const uint64_t* ch4_m56, const uint64_t* ch4_m78, const uint64_t* ch4_m9p,
                              const uint64_t* ch4_fix, const uint32_t* ch4_off, const uint32_t* ch4_bits,
                              uint64_t* col_p, uint64_t& d1, uint64_t& lin, uint64_t& zhi) noexcept {
    uint64_t u_unused = 0;
    if (tc_eq_kg)
        build_chunks4_scatter<uint64_t, true, false>(wa, r_dim, plo, phi, pdirty, tc_p, kg_p, tc_nib_p, bb_p, ch4_m12,
                                                     ch4_m34, ch4_m56, ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits,
                                                     col_p, d1, lin, u_unused, zhi);
    else
        build_chunks4_scatter<uint64_t, false, false>(wa, r_dim, plo, phi, pdirty, tc_p, kg_p, tc_nib_p, bb_p,
                                                      ch4_m12, ch4_m34, ch4_m56, ch4_m78, ch4_m9p, ch4_fix, ch4_off,
                                                      ch4_bits, col_p, d1, lin, u_unused, zhi);
}

#if defined(__SIZEOF_INT128__)
using u128 = XdemU128;

inline uint64_t u128_lo(u128 x) noexcept { return (uint64_t)x; }
inline uint64_t u128_hi(u128 x) noexcept { return (uint64_t)(x >> 64); }
inline u128 make_u128(uint64_t lo, uint64_t hi) noexcept { return ((u128)hi << 64) | (u128)lo; }
inline int ctz128(u128 x) noexcept {
    const uint64_t lo = (uint64_t)x;
    return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll((uint64_t)(x >> 64));
}
inline int clz128(u128 x) noexcept {
    const uint64_t hi = (uint64_t)(x >> 64);
    return hi ? __builtin_clzll(hi) : 64 + __builtin_clzll((uint64_t)x);
}
inline unsigned popcnt128(u128 x) noexcept {
    return (unsigned)__builtin_popcountll((uint64_t)x) + (unsigned)__builtin_popcountll((uint64_t)(x >> 64));
}

#if XDEM_NEON
inline uint64x2_t u128_to_q(u128 x) noexcept {
    uint64x2_t v;
    std::memcpy(&v, &x, sizeof v);
    return v;
}
inline u128 q_to_u128(uint64x2_t v) noexcept {
    u128 x;
    std::memcpy(&x, &v, sizeof x);
    return x;
}
inline uint64x2_t load_q(const u128* p) noexcept {
    uint64x2_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
inline void store_q(u128* p, uint64x2_t v) noexcept { std::memcpy(p, &v, sizeof v); }
inline void xor2_q_u16(u128* col, uint32_t pk, uint64x2_t kv) noexcept {
    u128* p0 = col + (pk & 0xffu);
    u128* p1 = col + ((pk >> 8) & 0xffu);
    store_q(p0, veorq_u64(load_q(p0), kv));
    store_q(p1, veorq_u64(load_q(p1), kv));
}
inline void xor4_q_u32(u128* col, uint32_t pk, uint64x2_t kv) noexcept {
    u128* p0 = col + (pk & 0xffu);
    u128* p1 = col + ((pk >> 8) & 0xffu);
    u128* p2 = col + ((pk >> 16) & 0xffu);
    u128* p3 = col + (pk >> 24);
    store_q(p0, veorq_u64(load_q(p0), kv));
    store_q(p1, veorq_u64(load_q(p1), kv));
    store_q(p2, veorq_u64(load_q(p2), kv));
    store_q(p3, veorq_u64(load_q(p3), kv));
}
#elif XDEM_X86_SIMD
inline __m128i u128_to_x(u128 x) noexcept {
    __m128i v;
    std::memcpy(&v, &x, sizeof v);
    return v;
}
inline u128 x_to_u128(__m128i v) noexcept {
    u128 x;
    std::memcpy(&x, &v, sizeof x);
    return x;
}
inline __m128i load_x(const u128* p) noexcept { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
inline void store_x(u128* p, __m128i v) noexcept { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
inline void xor2_x_u16(u128* col, uint32_t pk, __m128i kv) noexcept {
    u128* p0 = col + (pk & 0xffu);
    u128* p1 = col + ((pk >> 8) & 0xffu);
    store_x(p0, _mm_xor_si128(load_x(p0), kv));
    store_x(p1, _mm_xor_si128(load_x(p1), kv));
}
inline void xor4_x_u32(u128* col, uint32_t pk, __m128i kv) noexcept {
    u128* p0 = col + (pk & 0xffu);
    u128* p1 = col + ((pk >> 8) & 0xffu);
    u128* p2 = col + ((pk >> 16) & 0xffu);
    u128* p3 = col + (pk >> 24);
    store_x(p0, _mm_xor_si128(load_x(p0), kv));
    store_x(p1, _mm_xor_si128(load_x(p1), kv));
    store_x(p2, _mm_xor_si128(load_x(p2), kv));
    store_x(p3, _mm_xor_si128(load_x(p3), kv));
}

XDEM_AVX2_FN void elim_single128_avx2(u128* rows, int len, int bit, u128 pv) noexcept {
    const __m128i x_pv = u128_to_x(pv);
    const __m256i q_pv = _mm256_broadcastsi128_si256(x_pv);
    const __m256i bmask = _mm256_set1_epi64x((long long)(1ull << (bit & 63)));
    int i = 0;
    if (bit < 64) {
        for (; i + 8 <= len; i += 8) {
            const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i));
            const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 2));
            const __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 4));
            const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 6));
            const __m256i m0 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r0, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            const __m256i m1 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r1, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            const __m256i m2 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r2, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            const __m256i m3 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r3, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i), _mm256_xor_si256(r0, _mm256_and_si256(q_pv, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 2), _mm256_xor_si256(r1, _mm256_and_si256(q_pv, m1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 4), _mm256_xor_si256(r2, _mm256_and_si256(q_pv, m2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 6), _mm256_xor_si256(r3, _mm256_and_si256(q_pv, m3)));
        }
        for (; i + 2 <= len; i += 2) {
            const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i));
            const __m256i m = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i), _mm256_xor_si256(r, _mm256_and_si256(q_pv, m)));
        }
    } else {
        for (; i + 8 <= len; i += 8) {
            const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i));
            const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 2));
            const __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 4));
            const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i + 6));
            const __m256i m0 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r0, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            const __m256i m1 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r1, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            const __m256i m2 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r2, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            const __m256i m3 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r3, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i), _mm256_xor_si256(r0, _mm256_and_si256(q_pv, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 2), _mm256_xor_si256(r1, _mm256_and_si256(q_pv, m1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 4), _mm256_xor_si256(r2, _mm256_and_si256(q_pv, m2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i + 6), _mm256_xor_si256(r3, _mm256_and_si256(q_pv, m3)));
        }
        for (; i + 2 <= len; i += 2) {
            const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rows + i));
            const __m256i m = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(r, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(rows + i), _mm256_xor_si256(r, _mm256_and_si256(q_pv, m)));
        }
    }
    if (i < len) {
        const __m128i r = load_x(rows + i);
        const __m128i m = sse2_test_bit128(r, bit);
        store_x(rows + i, _mm_xor_si128(r, _mm_and_si128(x_pv, m)));
    }
}

XDEM_AVX2_FN void elim_pair128_avx2(u128* vs, u128* cs, int len, int bit, u128 tv, u128 tc) noexcept {
    const __m128i x_tv = u128_to_x(tv), x_tc = u128_to_x(tc);
    const __m256i q_tv = _mm256_broadcastsi128_si256(x_tv);
    const __m256i q_tc = _mm256_broadcastsi128_si256(x_tc);
    const __m256i bmask = _mm256_set1_epi64x((long long)(1ull << (bit & 63)));
    int i = 0;
    if (bit < 64) {
        for (; i + 8 <= len; i += 8) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 2));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 4));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 6));
            const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i));
            const __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 2));
            const __m256i c2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 4));
            const __m256i c3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 6));
            const __m256i m0 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v0, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            const __m256i m1 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v1, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            const __m256i m2 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v2, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            const __m256i m3 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v3, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i), _mm256_xor_si256(v0, _mm256_and_si256(q_tv, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 2), _mm256_xor_si256(v1, _mm256_and_si256(q_tv, m1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 4), _mm256_xor_si256(v2, _mm256_and_si256(q_tv, m2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 6), _mm256_xor_si256(v3, _mm256_and_si256(q_tv, m3)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i), _mm256_xor_si256(c0, _mm256_and_si256(q_tc, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 2), _mm256_xor_si256(c1, _mm256_and_si256(q_tc, m1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 4), _mm256_xor_si256(c2, _mm256_and_si256(q_tc, m2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 6), _mm256_xor_si256(c3, _mm256_and_si256(q_tc, m3)));
        }
        for (; i + 2 <= len; i += 2) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i));
            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i));
            const __m256i m = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v, bmask), bmask), _MM_SHUFFLE(1, 0, 1, 0));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i), _mm256_xor_si256(v, _mm256_and_si256(q_tv, m)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i), _mm256_xor_si256(c, _mm256_and_si256(q_tc, m)));
        }
    } else {
        for (; i + 8 <= len; i += 8) {
            const __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i));
            const __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 2));
            const __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 4));
            const __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i + 6));
            const __m256i c0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i));
            const __m256i c1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 2));
            const __m256i c2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 4));
            const __m256i c3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i + 6));
            const __m256i m0 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v0, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            const __m256i m1 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v1, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            const __m256i m2 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v2, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            const __m256i m3 = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v3, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i), _mm256_xor_si256(v0, _mm256_and_si256(q_tv, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 2), _mm256_xor_si256(v1, _mm256_and_si256(q_tv, m1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 4), _mm256_xor_si256(v2, _mm256_and_si256(q_tv, m2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i + 6), _mm256_xor_si256(v3, _mm256_and_si256(q_tv, m3)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i), _mm256_xor_si256(c0, _mm256_and_si256(q_tc, m0)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 2), _mm256_xor_si256(c1, _mm256_and_si256(q_tc, m1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 4), _mm256_xor_si256(c2, _mm256_and_si256(q_tc, m2)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i + 6), _mm256_xor_si256(c3, _mm256_and_si256(q_tc, m3)));
        }
        for (; i + 2 <= len; i += 2) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vs + i));
            const __m256i c = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cs + i));
            const __m256i m = _mm256_shuffle_epi32(_mm256_cmpeq_epi64(_mm256_and_si256(v, bmask), bmask), _MM_SHUFFLE(3, 2, 3, 2));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(vs + i), _mm256_xor_si256(v, _mm256_and_si256(q_tv, m)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(cs + i), _mm256_xor_si256(c, _mm256_and_si256(q_tc, m)));
        }
    }
    if (i < len) {
        const __m128i v = load_x(vs + i), c = load_x(cs + i);
        const __m128i m = sse2_test_bit128(v, bit);
        store_x(vs + i, _mm_xor_si128(v, _mm_and_si128(x_tv, m)));
        store_x(cs + i, _mm_xor_si128(c, _mm_and_si128(x_tc, m)));
    }
}
#endif

// Branchless 4-way unrolled NEON / portable elimination of bit `bit` using pivot `pv` across rows[0..len].
inline void elim_single128(u128* rows, int len, int bit, u128 pv) noexcept {
#if XDEM_NEON
    const uint64x2_t q_pv = u128_to_q(pv);
    int i = 0;
    if (bit < 64) {
        const uint64x2_t bmask = vdupq_n_u64(1ull << bit);
        for (; i + 4 <= len; i += 4) {
            const uint64x2_t r0 = load_q(rows + i);
            const uint64x2_t r1 = load_q(rows + i + 1);
            const uint64x2_t r2 = load_q(rows + i + 2);
            const uint64x2_t r3 = load_q(rows + i + 3);
            const uint64x2_t m0 = vdupq_laneq_u64(vtstq_u64(r0, bmask), 0);
            const uint64x2_t m1 = vdupq_laneq_u64(vtstq_u64(r1, bmask), 0);
            const uint64x2_t m2 = vdupq_laneq_u64(vtstq_u64(r2, bmask), 0);
            const uint64x2_t m3 = vdupq_laneq_u64(vtstq_u64(r3, bmask), 0);
            store_q(rows + i, veorq_u64(r0, vandq_u64(q_pv, m0)));
            store_q(rows + i + 1, veorq_u64(r1, vandq_u64(q_pv, m1)));
            store_q(rows + i + 2, veorq_u64(r2, vandq_u64(q_pv, m2)));
            store_q(rows + i + 3, veorq_u64(r3, vandq_u64(q_pv, m3)));
        }
        for (; i < len; ++i) {
            const uint64x2_t r = load_q(rows + i);
            const uint64x2_t m = vdupq_laneq_u64(vtstq_u64(r, bmask), 0);
            store_q(rows + i, veorq_u64(r, vandq_u64(q_pv, m)));
        }
    } else {
        const uint64x2_t bmask = vdupq_n_u64(1ull << (bit - 64));
        for (; i + 4 <= len; i += 4) {
            const uint64x2_t r0 = load_q(rows + i);
            const uint64x2_t r1 = load_q(rows + i + 1);
            const uint64x2_t r2 = load_q(rows + i + 2);
            const uint64x2_t r3 = load_q(rows + i + 3);
            const uint64x2_t m0 = vdupq_laneq_u64(vtstq_u64(r0, bmask), 1);
            const uint64x2_t m1 = vdupq_laneq_u64(vtstq_u64(r1, bmask), 1);
            const uint64x2_t m2 = vdupq_laneq_u64(vtstq_u64(r2, bmask), 1);
            const uint64x2_t m3 = vdupq_laneq_u64(vtstq_u64(r3, bmask), 1);
            store_q(rows + i, veorq_u64(r0, vandq_u64(q_pv, m0)));
            store_q(rows + i + 1, veorq_u64(r1, vandq_u64(q_pv, m1)));
            store_q(rows + i + 2, veorq_u64(r2, vandq_u64(q_pv, m2)));
            store_q(rows + i + 3, veorq_u64(r3, vandq_u64(q_pv, m3)));
        }
        for (; i < len; ++i) {
            const uint64x2_t r = load_q(rows + i);
            const uint64x2_t m = vdupq_laneq_u64(vtstq_u64(r, bmask), 1);
            store_q(rows + i, veorq_u64(r, vandq_u64(q_pv, m)));
        }
    }
#elif XDEM_X86_SIMD
    if (len >= 2 && cpu_has_avx2()) {
        elim_single128_avx2(rows, len, bit, pv);
        return;
    }
    const __m128i x_pv = u128_to_x(pv);
    for (int i = 0; i < len; ++i) {
        const __m128i r = load_x(rows + i);
        const __m128i m = sse2_test_bit128(r, bit);
        store_x(rows + i, _mm_xor_si128(r, _mm_and_si128(x_pv, m)));
    }
#else
    const u128 pb = (u128)1 << bit;
    for (int i = 0; i < len; ++i) {
        const u128 v = rows[i];
        const u128 m = (u128)0 - (u128)((v & pb) != 0);
        rows[i] = v ^ (pv & m);
    }
#endif
}

// Branchless 4-way unrolled SIMD / portable paired elimination of bit `bit` using (tv, tc) across vs[0..len], cs[0..len].
inline void elim_pair128(u128* vs, u128* cs, int len, int bit, u128 tv, u128 tc) noexcept {
#if XDEM_NEON
    const uint64x2_t q_tv = u128_to_q(tv);
    const uint64x2_t q_tc = u128_to_q(tc);
    int i = 0;
    if (bit < 64) {
        const uint64x2_t bmask = vdupq_n_u64(1ull << bit);
        for (; i + 4 <= len; i += 4) {
            const uint64x2_t v0 = load_q(vs + i), v1 = load_q(vs + i + 1), v2 = load_q(vs + i + 2), v3 = load_q(vs + i + 3);
            const uint64x2_t c0 = load_q(cs + i), c1 = load_q(cs + i + 1), c2 = load_q(cs + i + 2), c3 = load_q(cs + i + 3);
            const uint64x2_t m0 = vdupq_laneq_u64(vtstq_u64(v0, bmask), 0);
            const uint64x2_t m1 = vdupq_laneq_u64(vtstq_u64(v1, bmask), 0);
            const uint64x2_t m2 = vdupq_laneq_u64(vtstq_u64(v2, bmask), 0);
            const uint64x2_t m3 = vdupq_laneq_u64(vtstq_u64(v3, bmask), 0);
            store_q(vs + i, veorq_u64(v0, vandq_u64(q_tv, m0)));
            store_q(vs + i + 1, veorq_u64(v1, vandq_u64(q_tv, m1)));
            store_q(vs + i + 2, veorq_u64(v2, vandq_u64(q_tv, m2)));
            store_q(vs + i + 3, veorq_u64(v3, vandq_u64(q_tv, m3)));
            store_q(cs + i, veorq_u64(c0, vandq_u64(q_tc, m0)));
            store_q(cs + i + 1, veorq_u64(c1, vandq_u64(q_tc, m1)));
            store_q(cs + i + 2, veorq_u64(c2, vandq_u64(q_tc, m2)));
            store_q(cs + i + 3, veorq_u64(c3, vandq_u64(q_tc, m3)));
        }
        for (; i < len; ++i) {
            const uint64x2_t v = load_q(vs + i), c = load_q(cs + i);
            const uint64x2_t m = vdupq_laneq_u64(vtstq_u64(v, bmask), 0);
            store_q(vs + i, veorq_u64(v, vandq_u64(q_tv, m)));
            store_q(cs + i, veorq_u64(c, vandq_u64(q_tc, m)));
        }
    } else {
        const uint64x2_t bmask = vdupq_n_u64(1ull << (bit - 64));
        for (; i + 4 <= len; i += 4) {
            const uint64x2_t v0 = load_q(vs + i), v1 = load_q(vs + i + 1), v2 = load_q(vs + i + 2), v3 = load_q(vs + i + 3);
            const uint64x2_t c0 = load_q(cs + i), c1 = load_q(cs + i + 1), c2 = load_q(cs + i + 2), c3 = load_q(cs + i + 3);
            const uint64x2_t m0 = vdupq_laneq_u64(vtstq_u64(v0, bmask), 1);
            const uint64x2_t m1 = vdupq_laneq_u64(vtstq_u64(v1, bmask), 1);
            const uint64x2_t m2 = vdupq_laneq_u64(vtstq_u64(v2, bmask), 1);
            const uint64x2_t m3 = vdupq_laneq_u64(vtstq_u64(v3, bmask), 1);
            store_q(vs + i, veorq_u64(v0, vandq_u64(q_tv, m0)));
            store_q(vs + i + 1, veorq_u64(v1, vandq_u64(q_tv, m1)));
            store_q(vs + i + 2, veorq_u64(v2, vandq_u64(q_tv, m2)));
            store_q(vs + i + 3, veorq_u64(v3, vandq_u64(q_tv, m3)));
            store_q(cs + i, veorq_u64(c0, vandq_u64(q_tc, m0)));
            store_q(cs + i + 1, veorq_u64(c1, vandq_u64(q_tc, m1)));
            store_q(cs + i + 2, veorq_u64(c2, vandq_u64(q_tc, m2)));
            store_q(cs + i + 3, veorq_u64(c3, vandq_u64(q_tc, m3)));
        }
        for (; i < len; ++i) {
            const uint64x2_t v = load_q(vs + i), c = load_q(cs + i);
            const uint64x2_t m = vdupq_laneq_u64(vtstq_u64(v, bmask), 1);
            store_q(vs + i, veorq_u64(v, vandq_u64(q_tv, m)));
            store_q(cs + i, veorq_u64(c, vandq_u64(q_tc, m)));
        }
    }
#elif XDEM_X86_SIMD
    if (len >= 2 && cpu_has_avx2()) {
        elim_pair128_avx2(vs, cs, len, bit, tv, tc);
        return;
    }
    const __m128i x_tv = u128_to_x(tv), x_tc = u128_to_x(tc);
    for (int i = 0; i < len; ++i) {
        const __m128i v = load_x(vs + i), c = load_x(cs + i);
        const __m128i m = sse2_test_bit128(v, bit);
        store_x(vs + i, _mm_xor_si128(v, _mm_and_si128(x_tv, m)));
        store_x(cs + i, _mm_xor_si128(c, _mm_and_si128(x_tc, m)));
    }
#else
    const u128 pb = (u128)1 << bit;
    for (int i = 0; i < len; ++i) {
        const u128 v = vs[i];
        const u128 m = (u128)0 - (u128)((v & pb) != 0);
        vs[i] = v ^ (tv & m);
        cs[i] ^= tc & m;
    }
#endif
}

// Branchless 4-pivot M4RI NEON / portable elimination of {bits[0..3]} using mutually reduced pivots (pv, pc).
inline void elim_m4ri4_128(u128* vs, u128* cs, int len, const int bits[4], const u128 pv[4],
                           const u128 pc[4]) noexcept {
    const int w0 = bits[0] >> 6, s0 = bits[0] & 63;
    const int w1 = bits[1] >> 6, s1 = bits[1] & 63;
    const int w2 = bits[2] >> 6, s2 = bits[2] & 63;
    const int w3 = bits[3] >> 6, s3 = bits[3] & 63;
#if XDEM_NEON
    const uint64x2_t zero = vdupq_n_u64(0);
    const uint64x2_t v0 = u128_to_q(pv[0]), v1 = u128_to_q(pv[1]), v2 = u128_to_q(pv[2]), v3 = u128_to_q(pv[3]);
    const uint64x2_t v01 = veorq_u64(v0, v1), v02 = veorq_u64(v0, v2), v12 = veorq_u64(v1, v2), v012 = veorq_u64(v01, v2);
    const uint64x2_t tab_v[16] = {
        zero, v0, v1, v01, v2, v02, v12, v012,
        v3, veorq_u64(v3, v0), veorq_u64(v3, v1), veorq_u64(v3, v01),
        veorq_u64(v3, v2), veorq_u64(v3, v02), veorq_u64(v3, v12), veorq_u64(v3, v012),
    };
    const uint64x2_t c0 = u128_to_q(pc[0]), c1 = u128_to_q(pc[1]), c2 = u128_to_q(pc[2]), c3 = u128_to_q(pc[3]);
    const uint64x2_t c01 = veorq_u64(c0, c1), c02 = veorq_u64(c0, c2), c12 = veorq_u64(c1, c2), c012 = veorq_u64(c01, c2);
    const uint64x2_t tab_c[16] = {
        zero, c0, c1, c01, c2, c02, c12, c012,
        c3, veorq_u64(c3, c0), veorq_u64(c3, c1), veorq_u64(c3, c01),
        veorq_u64(c3, c2), veorq_u64(c3, c02), veorq_u64(c3, c12), veorq_u64(c3, c012),
    };
    int i = 0;
    if ((w0 | w1 | w2 | w3) == 0) {
        for (; i + 4 <= len; i += 4) {
            const uint64_t x0 = u128_lo(vs[i]), x1 = u128_lo(vs[i + 1]);
            const uint64_t x2 = u128_lo(vs[i + 2]), x3 = u128_lo(vs[i + 3]);
            const size_t k0 = (size_t)(((x0 >> s0) & 1ull) | (((x0 >> s1) & 1ull) << 1) |
                                       (((x0 >> s2) & 1ull) << 2) | (((x0 >> s3) & 1ull) << 3));
            const size_t k1 = (size_t)(((x1 >> s0) & 1ull) | (((x1 >> s1) & 1ull) << 1) |
                                       (((x1 >> s2) & 1ull) << 2) | (((x1 >> s3) & 1ull) << 3));
            const size_t k2 = (size_t)(((x2 >> s0) & 1ull) | (((x2 >> s1) & 1ull) << 1) |
                                       (((x2 >> s2) & 1ull) << 2) | (((x2 >> s3) & 1ull) << 3));
            const size_t k3 = (size_t)(((x3 >> s0) & 1ull) | (((x3 >> s1) & 1ull) << 1) |
                                       (((x3 >> s2) & 1ull) << 2) | (((x3 >> s3) & 1ull) << 3));
            store_q(vs + i, veorq_u64(load_q(vs + i), tab_v[k0]));
            store_q(cs + i, veorq_u64(load_q(cs + i), tab_c[k0]));
            store_q(vs + i + 1, veorq_u64(load_q(vs + i + 1), tab_v[k1]));
            store_q(cs + i + 1, veorq_u64(load_q(cs + i + 1), tab_c[k1]));
            store_q(vs + i + 2, veorq_u64(load_q(vs + i + 2), tab_v[k2]));
            store_q(cs + i + 2, veorq_u64(load_q(cs + i + 2), tab_c[k2]));
            store_q(vs + i + 3, veorq_u64(load_q(vs + i + 3), tab_v[k3]));
            store_q(cs + i + 3, veorq_u64(load_q(cs + i + 3), tab_c[k3]));
        }
        for (; i < len; ++i) {
            const uint64_t x = u128_lo(vs[i]);
            const size_t k = (size_t)(((x >> s0) & 1ull) | (((x >> s1) & 1ull) << 1) |
                                      (((x >> s2) & 1ull) << 2) | (((x >> s3) & 1ull) << 3));
            store_q(vs + i, veorq_u64(load_q(vs + i), tab_v[k]));
            store_q(cs + i, veorq_u64(load_q(cs + i), tab_c[k]));
        }
    } else {
        for (; i + 2 <= len; i += 2) {
            const u128 a0 = vs[i], a1 = vs[i + 1];
            const uint64_t lo0 = u128_lo(a0), hi0 = u128_hi(a0);
            const uint64_t lo1 = u128_lo(a1), hi1 = u128_hi(a1);
            const size_t k0 = (size_t)((((w0 ? hi0 : lo0) >> s0) & 1ull) |
                                       ((((w1 ? hi0 : lo0) >> s1) & 1ull) << 1) |
                                       ((((w2 ? hi0 : lo0) >> s2) & 1ull) << 2) |
                                       ((((w3 ? hi0 : lo0) >> s3) & 1ull) << 3));
            const size_t k1 = (size_t)((((w0 ? hi1 : lo1) >> s0) & 1ull) |
                                       ((((w1 ? hi1 : lo1) >> s1) & 1ull) << 1) |
                                       ((((w2 ? hi1 : lo1) >> s2) & 1ull) << 2) |
                                       ((((w3 ? hi1 : lo1) >> s3) & 1ull) << 3));
            store_q(vs + i, veorq_u64(load_q(vs + i), tab_v[k0]));
            store_q(cs + i, veorq_u64(load_q(cs + i), tab_c[k0]));
            store_q(vs + i + 1, veorq_u64(load_q(vs + i + 1), tab_v[k1]));
            store_q(cs + i + 1, veorq_u64(load_q(cs + i + 1), tab_c[k1]));
        }
        if (i < len) {
            const u128 a = vs[i];
            const uint64_t lo = u128_lo(a), hi = u128_hi(a);
            const size_t k = (size_t)((((w0 ? hi : lo) >> s0) & 1ull) |
                                      ((((w1 ? hi : lo) >> s1) & 1ull) << 1) |
                                      ((((w2 ? hi : lo) >> s2) & 1ull) << 2) |
                                      ((((w3 ? hi : lo) >> s3) & 1ull) << 3));
            store_q(vs + i, veorq_u64(load_q(vs + i), tab_v[k]));
            store_q(cs + i, veorq_u64(load_q(cs + i), tab_c[k]));
        }
    }
#elif XDEM_X86_SIMD
    const __m128i zero = _mm_setzero_si128();
    const __m128i v0 = u128_to_x(pv[0]), v1 = u128_to_x(pv[1]), v2 = u128_to_x(pv[2]), v3 = u128_to_x(pv[3]);
    const __m128i v01 = _mm_xor_si128(v0, v1), v02 = _mm_xor_si128(v0, v2), v12 = _mm_xor_si128(v1, v2),
                  v012 = _mm_xor_si128(v01, v2);
    const __m128i tab_v[16] = {
        zero, v0, v1, v01, v2, v02, v12, v012,
        v3, _mm_xor_si128(v3, v0), _mm_xor_si128(v3, v1), _mm_xor_si128(v3, v01),
        _mm_xor_si128(v3, v2), _mm_xor_si128(v3, v02), _mm_xor_si128(v3, v12), _mm_xor_si128(v3, v012),
    };
    const __m128i c0 = u128_to_x(pc[0]), c1 = u128_to_x(pc[1]), c2 = u128_to_x(pc[2]), c3 = u128_to_x(pc[3]);
    const __m128i c01 = _mm_xor_si128(c0, c1), c02 = _mm_xor_si128(c0, c2), c12 = _mm_xor_si128(c1, c2),
                  c012 = _mm_xor_si128(c01, c2);
    const __m128i tab_c[16] = {
        zero, c0, c1, c01, c2, c02, c12, c012,
        c3, _mm_xor_si128(c3, c0), _mm_xor_si128(c3, c1), _mm_xor_si128(c3, c01),
        _mm_xor_si128(c3, c2), _mm_xor_si128(c3, c02), _mm_xor_si128(c3, c12), _mm_xor_si128(c3, c012),
    };
    int i = 0;
    if ((w0 | w1 | w2 | w3) == 0) {
        for (; i + 4 <= len; i += 4) {
            const uint64_t x0 = u128_lo(vs[i]), x1 = u128_lo(vs[i + 1]);
            const uint64_t x2 = u128_lo(vs[i + 2]), x3 = u128_lo(vs[i + 3]);
            const size_t k0 = (size_t)(((x0 >> s0) & 1ull) | (((x0 >> s1) & 1ull) << 1) |
                                       (((x0 >> s2) & 1ull) << 2) | (((x0 >> s3) & 1ull) << 3));
            const size_t k1 = (size_t)(((x1 >> s0) & 1ull) | (((x1 >> s1) & 1ull) << 1) |
                                       (((x1 >> s2) & 1ull) << 2) | (((x1 >> s3) & 1ull) << 3));
            const size_t k2 = (size_t)(((x2 >> s0) & 1ull) | (((x2 >> s1) & 1ull) << 1) |
                                       (((x2 >> s2) & 1ull) << 2) | (((x2 >> s3) & 1ull) << 3));
            const size_t k3 = (size_t)(((x3 >> s0) & 1ull) | (((x3 >> s1) & 1ull) << 1) |
                                       (((x3 >> s2) & 1ull) << 2) | (((x3 >> s3) & 1ull) << 3));
            store_x(vs + i, _mm_xor_si128(load_x(vs + i), tab_v[k0]));
            store_x(cs + i, _mm_xor_si128(load_x(cs + i), tab_c[k0]));
            store_x(vs + i + 1, _mm_xor_si128(load_x(vs + i + 1), tab_v[k1]));
            store_x(cs + i + 1, _mm_xor_si128(load_x(cs + i + 1), tab_c[k1]));
            store_x(vs + i + 2, _mm_xor_si128(load_x(vs + i + 2), tab_v[k2]));
            store_x(cs + i + 2, _mm_xor_si128(load_x(cs + i + 2), tab_c[k2]));
            store_x(vs + i + 3, _mm_xor_si128(load_x(vs + i + 3), tab_v[k3]));
            store_x(cs + i + 3, _mm_xor_si128(load_x(cs + i + 3), tab_c[k3]));
        }
        for (; i < len; ++i) {
            const uint64_t x = u128_lo(vs[i]);
            const size_t k = (size_t)(((x >> s0) & 1ull) | (((x >> s1) & 1ull) << 1) |
                                      (((x >> s2) & 1ull) << 2) | (((x >> s3) & 1ull) << 3));
            store_x(vs + i, _mm_xor_si128(load_x(vs + i), tab_v[k]));
            store_x(cs + i, _mm_xor_si128(load_x(cs + i), tab_c[k]));
        }
    } else {
        for (; i < len; ++i) {
            const u128 a = vs[i];
            const uint64_t lo = u128_lo(a), hi = u128_hi(a);
            const size_t k = (size_t)((((w0 ? hi : lo) >> s0) & 1ull) | ((((w1 ? hi : lo) >> s1) & 1ull) << 1) |
                                      ((((w2 ? hi : lo) >> s2) & 1ull) << 2) | ((((w3 ? hi : lo) >> s3) & 1ull) << 3));
            store_x(vs + i, _mm_xor_si128(load_x(vs + i), tab_v[k]));
            store_x(cs + i, _mm_xor_si128(load_x(cs + i), tab_c[k]));
        }
    }
#else
    u128 tab_v[16] = {}, tab_c[16] = {};
    for (int m = 1; m < 16; ++m) {
        const int b = __builtin_ctz((unsigned)m);
        const int p = m & (m - 1);
        tab_v[m] = tab_v[p] ^ pv[b];
        tab_c[m] = tab_c[p] ^ pc[b];
    }
    for (int i = 0; i < len; ++i) {
        const u128 a = vs[i];
        const uint64_t lo = u128_lo(a), hi = u128_hi(a);
        const size_t k = (size_t)((((w0 ? hi : lo) >> s0) & 1ull) |
                                  ((((w1 ? hi : lo) >> s1) & 1ull) << 1) |
                                  ((((w2 ? hi : lo) >> s2) & 1ull) << 2) |
                                  ((((w3 ? hi : lo) >> s3) & 1ull) << 3));
        vs[i] = a ^ tab_v[k];
        cs[i] ^= tab_c[k];
    }
#endif
}

// Native u128 fully reduced RREF (pivot = highest bit), compacted to rows[0..k), using seen_mask + NEON.
inline int rref_high128(u128* rows, int n, u128& pm, int* pidx) noexcept {
    pm = 0;
    u128 seen_mask = 0;
    int k = 0;
    for (int j = 0; j < n; ++j) {
        u128 vj = rows[j];
        const u128 y = vj & pm;
        if (y) {
            for (uint64_t y_lo = u128_lo(y); y_lo; y_lo &= y_lo - 1) vj ^= rows[pidx[__builtin_ctzll(y_lo)]];
            for (uint64_t y_hi = u128_hi(y); y_hi; y_hi &= y_hi - 1) vj ^= rows[pidx[64 + __builtin_ctzll(y_hi)]];
        }
        if (!vj) continue;
        const int pu = 127 - clz128(vj);
        const u128 pb = (u128)1 << pu;
        if (k > 0 && (seen_mask & pb)) elim_single128(rows, k, pu, vj);
        rows[k] = vj;
        pidx[pu] = k;
        pm |= pb;
        seen_mask |= vj;
        ++k;
    }
    return k;
}

inline int rows_desc128(u128 pm, const int* pidx, int* ord) noexcept {
    int n = 0;
    for (uint64_t hi = u128_hi(pm); hi;) {
        const int b = 63 - __builtin_clzll(hi);
        ord[n++] = pidx[64 + b];
        hi ^= 1ull << b;
    }
    for (uint64_t lo = u128_lo(pm); lo;) {
        const int b = 63 - __builtin_clzll(lo);
        ord[n++] = pidx[b];
        lo ^= 1ull << b;
    }
    return n;
}

#if XDEM_NEON
// build_chunks4_scatter<u128, GC_EQ_KG, true> in NEON registers (CW_ == 2, e.g. bt81): the same buckets, order and
// outputs. Requires col_p length >= 132 (dummy slots 128..131).
template <bool GC_EQ_KG>
inline void build_g128_chunks4_inner(int wa, int r_dim, uint64_t* plo, uint64_t* phi, uint64_t* pdirty,
                                     const u128* gc_p, const u128* kg_p, const u128* gc_nib_p, const uint64_t* bb_p,
                                     const uint64_t* ch4_m12, const uint64_t* ch4_m34, const uint64_t* ch4_m56,
                                     const uint64_t* ch4_m78, const uint64_t* ch4_m9p, const uint64_t* ch4_fix,
                                     const uint32_t* ch4_off, const uint32_t* ch4_bits, u128* col_p, u128& d1_out,
                                     u128& lin_out, u128& u_mask_out, u128& zg_out) noexcept {
    std::memset(col_p, 0, (size_t)r_dim * sizeof(u128));
    std::memset(col_p + 128, 0, 4 * sizeof(u128));
    for (int di = 0; di * 64 < wa; ++di) pdirty[di] = 0;
    const uint64x2_t zero = vdupq_n_u64(0);
    uint64x2_t d0 = zero, d1 = zero, lin = zero, u_mask = zero, zg0 = zero, zg1 = zero;
    for (int w = 0; w < wa; ++w) {
        uint64_t hw = phi[w];
        const uint64_t lo_w = plo[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (hw) {
            if (gc_nib_p) {
                const u128* tp = gc_nib_p + (size_t)w * 256;
                for (int q = 0; q < 8; ++q) {
                    const size_t n0 = (size_t)(hw & 15u);
                    const size_t n1 = (size_t)((hw >> 4) & 15u);
                    hw >>= 8;
                    zg0 = veorq_u64(zg0, load_q(tp + n0));
                    zg1 = veorq_u64(zg1, load_q(tp + 16 + n1));
                    tp += 32;
                }
            } else {
                for (; hw; hw &= hw - 1) zg0 = veorq_u64(zg0, load_q(gc_p + base + (size_t)__builtin_ctzll(hw)));
            }
        }
        if (!lo_w) continue;
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1)
            lin = veorq_u64(lin, load_q(gc_p + base + (size_t)__builtin_ctzll(bw)));
        for (uint64_t lw = lo_w & ch4_m12[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const uint64x2_t g = load_q(gc_p + a);
            const uint64x2_t kv = GC_EQ_KG ? g : load_q(kg_p + a);
            u_mask = vorrq_u64(u_mask, g);
            d1 = veorq_u64(d1, vandq_u64(d0, g));
            d0 = veorq_u64(d0, g);
            xor2_q_u16(col_p, (uint32_t)ch4_fix[a], kv);
        }
        for (uint64_t lw = lo_w & ch4_m34[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const uint64x2_t g = load_q(gc_p + a);
            const uint64x2_t kv = GC_EQ_KG ? g : load_q(kg_p + a);
            u_mask = vorrq_u64(u_mask, g);
            d1 = veorq_u64(d1, vandq_u64(d0, g));
            d0 = veorq_u64(d0, g);
            xor4_q_u32(col_p, (uint32_t)ch4_fix[a], kv);
        }
        for (uint64_t lw = lo_w & ch4_m56[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const uint64x2_t g = load_q(gc_p + a);
            const uint64x2_t kv = GC_EQ_KG ? g : load_q(kg_p + a);
            u_mask = vorrq_u64(u_mask, g);
            d1 = veorq_u64(d1, vandq_u64(d0, g));
            d0 = veorq_u64(d0, g);
            const uint64_t pk64 = ch4_fix[a];
            xor4_q_u32(col_p, (uint32_t)pk64, kv);
            xor2_q_u16(col_p, (uint32_t)(pk64 >> 32), kv);
        }
        for (uint64_t lw = lo_w & ch4_m78[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const uint64x2_t g = load_q(gc_p + a);
            const uint64x2_t kv = GC_EQ_KG ? g : load_q(kg_p + a);
            u_mask = vorrq_u64(u_mask, g);
            d1 = veorq_u64(d1, vandq_u64(d0, g));
            d0 = veorq_u64(d0, g);
            const uint64_t pk64 = ch4_fix[a];
            xor4_q_u32(col_p, (uint32_t)pk64, kv);
            xor4_q_u32(col_p, (uint32_t)(pk64 >> 32), kv);
        }
        for (uint64_t lw = lo_w & ch4_m9p[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const uint64x2_t g = load_q(gc_p + a);
            const uint64x2_t kv = GC_EQ_KG ? g : load_q(kg_p + a);
            u_mask = vorrq_u64(u_mask, g);
            d1 = veorq_u64(d1, vandq_u64(d0, g));
            d0 = veorq_u64(d0, g);
            size_t c0 = ch4_off[a];
            const size_t c1 = ch4_off[a + 1];
            xor4_q_u32(col_p, ch4_bits[c0], kv);
            xor4_q_u32(col_p, ch4_bits[c0 + 1], kv);
            xor4_q_u32(col_p, ch4_bits[c0 + 2], kv);
            for (c0 += 3; c0 < c1; ++c0) xor4_q_u32(col_p, ch4_bits[c0], kv);
        }
    }
    d1_out = q_to_u128(d1);
    lin_out = q_to_u128(lin);
    u_mask_out = q_to_u128(u_mask);
    zg_out = q_to_u128(veorq_u64(zg0, zg1));
}
#elif XDEM_X86_SIMD
template <bool GC_EQ_KG>
inline void build_g128_chunks4_inner(int wa, int r_dim, uint64_t* plo, uint64_t* phi, uint64_t* pdirty,
                                     const u128* gc_p, const u128* kg_p, const u128* gc_nib_p, const uint64_t* bb_p,
                                     const uint64_t* ch4_m12, const uint64_t* ch4_m34, const uint64_t* ch4_m56,
                                     const uint64_t* ch4_m78, const uint64_t* ch4_m9p, const uint64_t* ch4_fix,
                                     const uint32_t* ch4_off, const uint32_t* ch4_bits, u128* col_p, u128& d1_out,
                                     u128& lin_out, u128& u_mask_out, u128& zg_out) noexcept {
    std::memset(col_p, 0, (size_t)r_dim * sizeof(u128));
    std::memset(col_p + 128, 0, 4 * sizeof(u128));
    for (int di = 0; di * 64 < wa; ++di) pdirty[di] = 0;
    const __m128i zero = _mm_setzero_si128();
    __m128i d0 = zero, d1 = zero, lin = zero, u_mask = zero, zg0 = zero, zg1 = zero;
    for (int w = 0; w < wa; ++w) {
        uint64_t hw = phi[w];
        const uint64_t lo_w = plo[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (hw) {
            if (gc_nib_p) {
                const u128* tp = gc_nib_p + (size_t)w * 256;
                for (int q = 0; q < 8; ++q) {
                    const size_t n0 = (size_t)(hw & 15u);
                    const size_t n1 = (size_t)((hw >> 4) & 15u);
                    hw >>= 8;
                    zg0 = _mm_xor_si128(zg0, load_x(tp + n0));
                    zg1 = _mm_xor_si128(zg1, load_x(tp + 16 + n1));
                    tp += 32;
                }
            } else {
                for (; hw; hw &= hw - 1) zg0 = _mm_xor_si128(zg0, load_x(gc_p + base + (size_t)__builtin_ctzll(hw)));
            }
        }
        if (!lo_w) continue;
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1)
            lin = _mm_xor_si128(lin, load_x(gc_p + base + (size_t)__builtin_ctzll(bw)));
        for (uint64_t lw = lo_w & ch4_m12[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const __m128i g = load_x(gc_p + a);
            const __m128i kv = GC_EQ_KG ? g : load_x(kg_p + a);
            u_mask = _mm_or_si128(u_mask, g);
            d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
            d0 = _mm_xor_si128(d0, g);
            xor2_x_u16(col_p, (uint32_t)ch4_fix[a], kv);
        }
        for (uint64_t lw = lo_w & ch4_m34[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const __m128i g = load_x(gc_p + a);
            const __m128i kv = GC_EQ_KG ? g : load_x(kg_p + a);
            u_mask = _mm_or_si128(u_mask, g);
            d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
            d0 = _mm_xor_si128(d0, g);
            xor4_x_u32(col_p, (uint32_t)ch4_fix[a], kv);
        }
        for (uint64_t lw = lo_w & ch4_m56[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const __m128i g = load_x(gc_p + a);
            const __m128i kv = GC_EQ_KG ? g : load_x(kg_p + a);
            u_mask = _mm_or_si128(u_mask, g);
            d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
            d0 = _mm_xor_si128(d0, g);
            const uint64_t pk64 = ch4_fix[a];
            xor4_x_u32(col_p, (uint32_t)pk64, kv);
            xor2_x_u16(col_p, (uint32_t)(pk64 >> 32), kv);
        }
        for (uint64_t lw = lo_w & ch4_m78[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const __m128i g = load_x(gc_p + a);
            const __m128i kv = GC_EQ_KG ? g : load_x(kg_p + a);
            u_mask = _mm_or_si128(u_mask, g);
            d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
            d0 = _mm_xor_si128(d0, g);
            const uint64_t pk64 = ch4_fix[a];
            xor4_x_u32(col_p, (uint32_t)pk64, kv);
            xor4_x_u32(col_p, (uint32_t)(pk64 >> 32), kv);
        }
        for (uint64_t lw = lo_w & ch4_m9p[w]; lw; lw &= lw - 1) {
            const size_t a = base + (size_t)__builtin_ctzll(lw);
            const __m128i g = load_x(gc_p + a);
            const __m128i kv = GC_EQ_KG ? g : load_x(kg_p + a);
            u_mask = _mm_or_si128(u_mask, g);
            d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
            d0 = _mm_xor_si128(d0, g);
            size_t c0 = ch4_off[a];
            const size_t c1 = ch4_off[a + 1];
            xor4_x_u32(col_p, ch4_bits[c0], kv);
            xor4_x_u32(col_p, ch4_bits[c0 + 1], kv);
            xor4_x_u32(col_p, ch4_bits[c0 + 2], kv);
            for (c0 += 3; c0 < c1; ++c0) xor4_x_u32(col_p, ch4_bits[c0], kv);
        }
    }
    d1_out = x_to_u128(d1);
    lin_out = x_to_u128(lin);
    u_mask_out = x_to_u128(u_mask);
    zg_out = x_to_u128(_mm_xor_si128(zg0, zg1));
}
#else
// portable: the shared kernel
template <bool GC_EQ_KG>
inline void build_g128_chunks4_inner(int wa, int r_dim, uint64_t* plo, uint64_t* phi, uint64_t* pdirty,
                                     const u128* gc_p, const u128* kg_p, const u128* gc_nib_p, const uint64_t* bb_p,
                                     const uint64_t* ch4_m12, const uint64_t* ch4_m34, const uint64_t* ch4_m56,
                                     const uint64_t* ch4_m78, const uint64_t* ch4_m9p, const uint64_t* ch4_fix,
                                     const uint32_t* ch4_off, const uint32_t* ch4_bits, u128* col_p, u128& d1_out,
                                     u128& lin_out, u128& u_mask_out, u128& zg_out) noexcept {
    build_chunks4_scatter<u128, GC_EQ_KG, true>(wa, r_dim, plo, phi, pdirty, gc_p, kg_p, gc_nib_p, bb_p, ch4_m12,
                                                ch4_m34, ch4_m56, ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits, col_p,
                                                d1_out, lin_out, u_mask_out, zg_out);
}
#endif

inline void build_g128_chunks4(int wa, int r_dim, bool gc_eq_kg, uint64_t* plo, uint64_t* phi, uint64_t* pdirty,
                               const u128* gc_p, const u128* kg_p, const u128* gc_nib_p, const uint64_t* bb_p,
                               const uint64_t* ch4_m12, const uint64_t* ch4_m34, const uint64_t* ch4_m56,
                               const uint64_t* ch4_m78, const uint64_t* ch4_m9p, const uint64_t* ch4_fix,
                               const uint32_t* ch4_off, const uint32_t* ch4_bits, u128* col_p, u128& d1, u128& lin,
                               u128& u_mask, u128& zg) noexcept {
    if (gc_eq_kg)
        build_g128_chunks4_inner<true>(wa, r_dim, plo, phi, pdirty, gc_p, kg_p, gc_nib_p, bb_p, ch4_m12, ch4_m34,
                                       ch4_m56, ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits, col_p, d1, lin, u_mask,
                                       zg);
    else
        build_g128_chunks4_inner<false>(wa, r_dim, plo, phi, pdirty, gc_p, kg_p, gc_nib_p, bb_p, ch4_m12, ch4_m34,
                                        ch4_m56, ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits, col_p, d1, lin, u_mask,
                                        zg);
}

#if XDEM_X86_SIMD
template <bool GC_EQ_KG>
XDEM_AVX2_FN void build_g128_gather_pass1_avx2(int wa, uint64_t* plo, uint64_t* phi, u128* akv, const u128* gc_p,
                                               const u128* kg_p, const uint64_t* bb_p, u128& d1_out, u128& lin_out,
                                               u128& u_mask_out, u128& zg_out) noexcept {
    const __m256i b01 = _mm256_set_epi64x(2, 2, 1, 1);
    const __m256i zero = _mm256_setzero_si256();
    __m256i d0_a = zero, d1_a = zero, d0_b = zero, d1_b = zero;
    __m256i u_a = zero, u_b = zero, z_a = zero, z_b = zero;
    u128 lin = 0, zg_s = 0;
    for (int w = 0; w < wa; ++w) {
        const uint64_t lo_w = plo[w], hi_w = phi[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (!lo_w) {
            std::memset(akv + base, 0, 64 * sizeof(u128));
            for (uint64_t hw = hi_w; hw; hw &= hw - 1) zg_s ^= gc_p[base + (size_t)__builtin_ctzll(hw)];
            continue;
        }
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= gc_p[base + (size_t)__builtin_ctzll(bw)];
        uint64_t lw = lo_w, hw = hi_w;
        const u128* gp = gc_p + base;
        const u128* kp = kg_p + base;
        u128* ap = akv + base;
        for (int q = 0; q < 16; ++q) {
            const __m256i m0 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)lw), b01), b01);
            lw >>= 2;
            const __m256i m1 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)lw), b01), b01);
            lw >>= 2;
            const __m256i h0 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)hw), b01), b01);
            hw >>= 2;
            const __m256i h1 = _mm256_cmpeq_epi64(_mm256_and_si256(_mm256_set1_epi64x((long long)hw), b01), b01);
            hw >>= 2;
            const __m256i g0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gp));
            const __m256i g1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gp + 2));
            gp += 4;
            const __m256i a0 = _mm256_and_si256(g0, m0);
            const __m256i a1 = _mm256_and_si256(g1, m1);
            if constexpr (GC_EQ_KG) {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), a0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 2), a1);
            } else {
                const __m256i k0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp));
                const __m256i k1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(kp + 2));
                kp += 4;
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap), _mm256_and_si256(k0, m0));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(ap + 2), _mm256_and_si256(k1, m1));
            }
            ap += 4;
            d1_a = _mm256_xor_si256(d1_a, _mm256_and_si256(d0_a, a0));
            d0_a = _mm256_xor_si256(d0_a, a0);
            d1_b = _mm256_xor_si256(d1_b, _mm256_and_si256(d0_b, a1));
            d0_b = _mm256_xor_si256(d0_b, a1);
            u_a = _mm256_or_si256(u_a, a0);
            u_b = _mm256_or_si256(u_b, a1);
            z_a = _mm256_xor_si256(z_a, _mm256_and_si256(g0, h0));
            z_b = _mm256_xor_si256(z_b, _mm256_and_si256(g1, h1));
        }
    }
    const __m256i s0_v = _mm256_xor_si256(d0_a, d0_b);
    const __m256i s1_v = _mm256_xor_si256(_mm256_xor_si256(d1_a, d1_b), _mm256_and_si256(d0_a, d0_b));
    const __m128i s0_lo = _mm256_castsi256_si128(s0_v), s0_hi = _mm256_extracti128_si256(s0_v, 1);
    const __m128i s1_lo = _mm256_castsi256_si128(s1_v), s1_hi = _mm256_extracti128_si256(s1_v, 1);
    const __m128i d1_x = _mm_xor_si128(_mm_xor_si128(s1_lo, s1_hi), _mm_and_si128(s0_lo, s0_hi));
    const __m256i u_v = _mm256_or_si256(u_a, u_b);
    const __m128i u_x = _mm_or_si128(_mm256_castsi256_si128(u_v), _mm256_extracti128_si256(u_v, 1));
    const __m256i z_v = _mm256_xor_si256(z_a, z_b);
    const __m128i z_x = _mm_xor_si128(_mm256_castsi256_si128(z_v), _mm256_extracti128_si256(z_v, 1));
    d1_out = x_to_u128(d1_x);
    lin_out = lin;
    u_mask_out = x_to_u128(u_x);
    zg_out = zg_s ^ x_to_u128(z_x);
}
#endif

// Spill-free SIMD Pass 1 + split 0..64 / 64..r_dim 4-accumulator Pass 2 gather buildG for CW_ == 2
// when CSR S_j is compact (tot <= 2048, e.g. merlin_bh100).
template <bool GC_EQ_KG>
inline void build_g128_gather_inner(int wa, int r_dim, uint64_t* plo, uint64_t* phi, uint64_t* pdirty, u128* akv,
                                    const u128* gc_p, const u128* kg_p, const uint64_t* bb_p, const uint32_t* sj_off,
                                    const uint16_t* sj_ax, u128* col_p, u128& d1_out, u128& lin_out,
                                    u128& u_mask_out, u128& zg_out) noexcept {
    for (int di = 0; di * 64 < wa; ++di) pdirty[di] = 0;
    u128 lin = 0;
#if XDEM_NEON
    auto gather_col = [&](int j, uint64x2_t zero) {
        size_t k = sj_off[j];
        const size_t end = sj_off[j + 1];
        uint64x2_t acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
        for (; k + 4 <= end; k += 4) {
            acc0 = veorq_u64(acc0, load_q(akv + sj_ax[k]));
            acc1 = veorq_u64(acc1, load_q(akv + sj_ax[k + 1]));
            acc2 = veorq_u64(acc2, load_q(akv + sj_ax[k + 2]));
            acc3 = veorq_u64(acc3, load_q(akv + sj_ax[k + 3]));
        }
        uint64x2_t acc = veorq_u64(veorq_u64(acc0, acc1), veorq_u64(acc2, acc3));
        for (; k < end; ++k) acc = veorq_u64(acc, load_q(akv + sj_ax[k]));
        store_q(col_p + j, acc);
    };
    const uint64_t b01_arr[2] = {1ull, 2ull};
    const uint64x2_t b01 = vld1q_u64(b01_arr);
    const uint64x2_t zero = vdupq_n_u64(0);
    uint64x2_t d0_0 = zero, d1_0 = zero, d0_1 = zero, d1_1 = zero;
    uint64x2_t u0 = zero, u1 = zero, zg0 = zero, zg1 = zero;
    for (int w = 0; w < wa; ++w) {
        const uint64_t lo_w = plo[w], hi_w = phi[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (!lo_w) {
            std::memset(akv + base, 0, 64 * sizeof(u128));
            for (uint64_t hw = hi_w; hw; hw &= hw - 1)
                zg0 = veorq_u64(zg0, load_q(gc_p + base + (size_t)__builtin_ctzll(hw)));
            continue;
        }
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= gc_p[base + (size_t)__builtin_ctzll(bw)];
        uint64_t lw = lo_w, hw = hi_w;
        const u128* gp = gc_p + base;
        u128* ap = akv + base;
        if constexpr (GC_EQ_KG) {
            for (int q = 0; q < 32; ++q) {
                const uint64x2_t t01 = vtstq_u64(vdupq_n_u64(lw), b01);
                lw >>= 2;
                const uint64x2_t m0 = vdupq_laneq_u64(t01, 0), m1 = vdupq_laneq_u64(t01, 1);
                const uint64x2_t h01 = vtstq_u64(vdupq_n_u64(hw), b01);
                hw >>= 2;
                const uint64x2_t h0 = vdupq_laneq_u64(h01, 0), h1 = vdupq_laneq_u64(h01, 1);
                const uint64x2_t g0 = load_q(gp), g1 = load_q(gp + 1);
                gp += 2;
                const uint64x2_t a0 = vandq_u64(g0, m0), a1 = vandq_u64(g1, m1);
                store_q(ap, a0);
                store_q(ap + 1, a1);
                ap += 2;
                d1_0 = veorq_u64(d1_0, vandq_u64(d0_0, a0));
                d0_0 = veorq_u64(d0_0, a0);
                d1_1 = veorq_u64(d1_1, vandq_u64(d0_1, a1));
                d0_1 = veorq_u64(d0_1, a1);
                u0 = vorrq_u64(u0, a0);
                u1 = vorrq_u64(u1, a1);
                zg0 = veorq_u64(zg0, vandq_u64(g0, h0));
                zg1 = veorq_u64(zg1, vandq_u64(g1, h1));
            }
        } else {
            const u128* kp = kg_p + base;
            for (int q = 0; q < 32; ++q) {
                const uint64x2_t t01 = vtstq_u64(vdupq_n_u64(lw), b01);
                lw >>= 2;
                const uint64x2_t m0 = vdupq_laneq_u64(t01, 0), m1 = vdupq_laneq_u64(t01, 1);
                const uint64x2_t h01 = vtstq_u64(vdupq_n_u64(hw), b01);
                hw >>= 2;
                const uint64x2_t h0 = vdupq_laneq_u64(h01, 0), h1 = vdupq_laneq_u64(h01, 1);
                const uint64x2_t g0 = load_q(gp), g1 = load_q(gp + 1);
                gp += 2;
                const uint64x2_t a0 = vandq_u64(g0, m0), a1 = vandq_u64(g1, m1);
                store_q(ap, vandq_u64(load_q(kp), m0));
                store_q(ap + 1, vandq_u64(load_q(kp + 1), m1));
                kp += 2;
                ap += 2;
                d1_0 = veorq_u64(d1_0, vandq_u64(d0_0, a0));
                d0_0 = veorq_u64(d0_0, a0);
                d1_1 = veorq_u64(d1_1, vandq_u64(d0_1, a1));
                d0_1 = veorq_u64(d0_1, a1);
                u0 = vorrq_u64(u0, a0);
                u1 = vorrq_u64(u1, a1);
                zg0 = veorq_u64(zg0, vandq_u64(g0, h0));
                zg1 = veorq_u64(zg1, vandq_u64(g1, h1));
            }
        }
    }
    const u128 d1 = q_to_u128(veorq_u64(veorq_u64(d1_0, d1_1), vandq_u64(d0_0, d0_1)));
    const u128 u_mask = q_to_u128(vorrq_u64(u0, u1));
    const u128 zg = q_to_u128(veorq_u64(zg0, zg1));
    const uint64_t u_lo = u128_lo(u_mask), u_hi = u128_hi(u_mask);
    const int n_lo = std::min(r_dim, 64);
    for (int j = 0; j < n_lo; ++j) {
        if (!((u_lo >> j) & 1ull)) {
            store_q(col_p + j, zero);
            continue;
        }
        gather_col(j, zero);
    }
    for (int j = 64; j < r_dim; ++j) {
        if (!((u_hi >> (j - 64)) & 1ull)) {
            store_q(col_p + j, zero);
            continue;
        }
        gather_col(j, zero);
    }
    d1_out = d1;
    lin_out = lin;
    u_mask_out = u_mask;
    zg_out = zg;
#elif XDEM_X86_SIMD
    u128 d1 = 0, u_mask = 0, zg = 0;
    if (cpu_has_avx2()) {
        build_g128_gather_pass1_avx2<GC_EQ_KG>(wa, plo, phi, akv, gc_p, kg_p, bb_p, d1, lin, u_mask, zg);
    } else {
        u128 d0_0 = 0, d1_0 = 0, d0_1 = 0, d1_1 = 0;
        u128 u0 = 0, u1 = 0, zg0 = 0, zg1 = 0;
        for (int w = 0; w < wa; ++w) {
            const uint64_t lo_w = plo[w], hi_w = phi[w];
            plo[w] = 0;
            phi[w] = 0;
            const size_t base = (size_t)w * 64;
            if (!lo_w) {
                std::memset(akv + base, 0, 64 * sizeof(u128));
                for (uint64_t hw = hi_w; hw; hw &= hw - 1) zg0 ^= gc_p[base + (size_t)__builtin_ctzll(hw)];
                continue;
            }
            for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= gc_p[base + (size_t)__builtin_ctzll(bw)];
            uint64_t lw = lo_w, hw = hi_w;
            for (size_t b = 0; b < 64; b += 2) {
                const size_t idx = base + b;
                const u128 m0 = (u128)0 - (u128)(lw & 1ull);
                const u128 m1 = (u128)0 - (u128)((lw >> 1) & 1ull);
                lw >>= 2;
                const u128 h0 = (u128)0 - (u128)(hw & 1ull);
                const u128 h1 = (u128)0 - (u128)((hw >> 1) & 1ull);
                hw >>= 2;
                const u128 g0 = gc_p[idx], g1 = gc_p[idx + 1];
                const u128 a0 = g0 & m0, a1 = g1 & m1;
                if constexpr (GC_EQ_KG) { akv[idx] = a0; akv[idx + 1] = a1; }
                else { akv[idx] = kg_p[idx] & m0; akv[idx + 1] = kg_p[idx + 1] & m1; }
                d1_0 ^= d0_0 & a0; d0_0 ^= a0;
                d1_1 ^= d0_1 & a1; d0_1 ^= a1;
                u0 |= a0; u1 |= a1;
                zg0 ^= g0 & h0; zg1 ^= g1 & h1;
            }
        }
        d1 = d1_0 ^ d1_1 ^ (d0_0 & d0_1);
        u_mask = u0 | u1;
        zg = zg0 ^ zg1;
    }
    const __m128i zero = _mm_setzero_si128();
    auto gather_col = [&](int j) {
        size_t k = sj_off[j];
        const size_t end = sj_off[j + 1];
        __m128i acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
        for (; k + 4 <= end; k += 4) {
            acc0 = _mm_xor_si128(acc0, load_x(akv + sj_ax[k]));
            acc1 = _mm_xor_si128(acc1, load_x(akv + sj_ax[k + 1]));
            acc2 = _mm_xor_si128(acc2, load_x(akv + sj_ax[k + 2]));
            acc3 = _mm_xor_si128(acc3, load_x(akv + sj_ax[k + 3]));
        }
        __m128i acc = _mm_xor_si128(_mm_xor_si128(acc0, acc1), _mm_xor_si128(acc2, acc3));
        for (; k < end; ++k) acc = _mm_xor_si128(acc, load_x(akv + sj_ax[k]));
        store_x(col_p + j, acc);
    };
    const uint64_t u_lo = u128_lo(u_mask), u_hi = u128_hi(u_mask);
    const int n_lo = std::min(r_dim, 64);
    for (int j = 0; j < n_lo; ++j) {
        if (!((u_lo >> j) & 1ull)) { store_x(col_p + j, zero); continue; }
        gather_col(j);
    }
    for (int j = 64; j < r_dim; ++j) {
        if (!((u_hi >> (j - 64)) & 1ull)) { store_x(col_p + j, zero); continue; }
        gather_col(j);
    }
    d1_out = d1;
    lin_out = lin;
    u_mask_out = u_mask;
    zg_out = zg;
#else
    u128 d0_0 = 0, d1_0 = 0, d0_1 = 0, d1_1 = 0, d0_2 = 0, d1_2 = 0, d0_3 = 0, d1_3 = 0;
    u128 u0 = 0, u1 = 0, u2 = 0, u3 = 0, zg0 = 0, zg1 = 0, zg2 = 0, zg3 = 0;
    for (int w = 0; w < wa; ++w) {
        const uint64_t lo_w = plo[w], hi_w = phi[w];
        plo[w] = 0;
        phi[w] = 0;
        const size_t base = (size_t)w * 64;
        if (!lo_w) {
            std::memset(akv + base, 0, 64 * sizeof(u128));
            for (uint64_t hw = hi_w; hw; hw &= hw - 1) zg0 ^= gc_p[base + (size_t)__builtin_ctzll(hw)];
            continue;
        }
        for (uint64_t bw = lo_w & bb_p[w]; bw; bw &= bw - 1) lin ^= gc_p[base + (size_t)__builtin_ctzll(bw)];
        uint64_t lw = lo_w, hw = hi_w;
        size_t idx = base;
        for (int q = 0; q < 16; ++q, idx += 4) {
            const u128 m0 = (u128)0 - (u128)(lw & 1ull);
            const u128 m1 = (u128)0 - (u128)((lw >> 1) & 1ull);
            const u128 m2 = (u128)0 - (u128)((lw >> 2) & 1ull);
            const u128 m3 = (u128)0 - (u128)((lw >> 3) & 1ull);
            lw >>= 4;
            const u128 h0 = (u128)0 - (u128)(hw & 1ull);
            const u128 h1 = (u128)0 - (u128)((hw >> 1) & 1ull);
            const u128 h2 = (u128)0 - (u128)((hw >> 2) & 1ull);
            const u128 h3 = (u128)0 - (u128)((hw >> 3) & 1ull);
            hw >>= 4;
            const u128 g0 = gc_p[idx], g1 = gc_p[idx + 1], g2 = gc_p[idx + 2], g3 = gc_p[idx + 3];
            const u128 a0 = g0 & m0, a1 = g1 & m1, a2 = g2 & m2, a3 = g3 & m3;
            if constexpr (GC_EQ_KG) {
                akv[idx] = a0;
                akv[idx + 1] = a1;
                akv[idx + 2] = a2;
                akv[idx + 3] = a3;
            } else {
                akv[idx] = kg_p[idx] & m0;
                akv[idx + 1] = kg_p[idx + 1] & m1;
                akv[idx + 2] = kg_p[idx + 2] & m2;
                akv[idx + 3] = kg_p[idx + 3] & m3;
            }
            d1_0 ^= d0_0 & a0; d0_0 ^= a0;
            d1_1 ^= d0_1 & a1; d0_1 ^= a1;
            d1_2 ^= d0_2 & a2; d0_2 ^= a2;
            d1_3 ^= d0_3 & a3; d0_3 ^= a3;
            u0 |= a0; u1 |= a1; u2 |= a2; u3 |= a3;
            zg0 ^= g0 & h0; zg1 ^= g1 & h1; zg2 ^= g2 & h2; zg3 ^= g3 & h3;
        }
    }
    const u128 s0_01 = d0_0 ^ d0_1, s1_01 = d1_0 ^ d1_1 ^ (d0_0 & d0_1);
    const u128 s0_23 = d0_2 ^ d0_3, s1_23 = d1_2 ^ d1_3 ^ (d0_2 & d0_3);
    const u128 d1 = s1_01 ^ s1_23 ^ (s0_01 & s0_23);
    const u128 u_mask = (u0 | u1) | (u2 | u3);
    const u128 zg = (zg0 ^ zg1) ^ (zg2 ^ zg3);
    auto gather_col = [&](int j) {
        size_t k = sj_off[j];
        const size_t end = sj_off[j + 1];
        u128 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
        for (; k + 4 <= end; k += 4) {
            acc0 ^= akv[sj_ax[k]];
            acc1 ^= akv[sj_ax[k + 1]];
            acc2 ^= akv[sj_ax[k + 2]];
            acc3 ^= akv[sj_ax[k + 3]];
        }
        u128 acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
        for (; k < end; ++k) acc ^= akv[sj_ax[k]];
        col_p[j] = acc;
    };
    const uint64_t u_lo = u128_lo(u_mask), u_hi = u128_hi(u_mask);
    const int n_lo = std::min(r_dim, 64);
    for (int j = 0; j < n_lo; ++j) {
        if (!((u_lo >> j) & 1ull)) { col_p[j] = 0; continue; }
        gather_col(j);
    }
    for (int j = 64; j < r_dim; ++j) {
        if (!((u_hi >> (j - 64)) & 1ull)) { col_p[j] = 0; continue; }
        gather_col(j);
    }
    d1_out = d1;
    lin_out = lin;
    u_mask_out = u_mask;
    zg_out = zg;
#endif
}

inline void build_g128_gather(int wa, int r_dim, bool gc_eq_kg, uint64_t* plo, uint64_t* phi, uint64_t* pdirty,
                              u128* akv, const u128* gc_p, const u128* kg_p, const uint64_t* bb_p,
                              const uint32_t* sj_off, const uint16_t* sj_ax, u128* col_p, u128& d1, u128& lin,
                              u128& u_mask, u128& zg) noexcept {
    if (gc_eq_kg)
        build_g128_gather_inner<true>(wa, r_dim, plo, phi, pdirty, akv, gc_p, kg_p, bb_p, sj_off, sj_ax, col_p, d1,
                                      lin, u_mask, zg);
    else
        build_g128_gather_inner<false>(wa, r_dim, plo, phi, pdirty, akv, gc_p, kg_p, bb_p, sj_off, sj_ax, col_p, d1,
                                       lin, u_mask, zg);
}

// Right-looking 4-pivot M4RI NEON u128 graph-state kernel + W-phase solver (CW_ == 2 hot path).
inline void law_kernel128_rl(u128 u_mask, const u128* col_p, u128 d1, u128 lin, u128* ker_tc, int* depj_nz, int* pcol,
                             u128& om, int& npv_out, int& nker_out, u128& u_nz_out) noexcept {
    alignas(16) u128 vs[128], cs[128], suf[129];
    int js[128];
    u128 u_nz = u_mask;
    const u128 d1_xor_lin = d1 ^ lin;
    int nc = 0;
    for (uint64_t hi = u128_hi(u_mask); hi;) {
        const int b = 63 - __builtin_clzll(hi);
        hi ^= 1ull << b;
        const int j = 64 + b;
        const u128 v = col_p[j];
        if (!v) {
            u_nz ^= (u128)1 << j;
            if ((d1_xor_lin >> j) & 1u) om ^= (u128)1 << j;
        } else {
            vs[nc] = v;
            cs[nc] = (u128)1 << j;
            js[nc] = j;
            ++nc;
        }
    }
    for (uint64_t lo = u128_lo(u_mask); lo;) {
        const int j = 63 - __builtin_clzll(lo);
        lo ^= 1ull << j;
        const u128 v = col_p[j];
        if (!v) {
            u_nz ^= (u128)1 << j;
            if ((d1_xor_lin >> j) & 1u) om ^= (u128)1 << j;
        } else {
            vs[nc] = v;
            cs[nc] = (u128)1 << j;
            js[nc] = j;
            ++nc;
        }
    }
    u128 s_or = 0;
    suf[nc] = 0;
    for (int i = nc; i-- > 0;) {
        s_or |= vs[i];
        suf[i] = s_or;
    }
    int npv = 0, nker_nz = 0;
    u128 piv_or = 0;
    u128 blk_v[4] = {}, blk_c[4] = {}, blk_bm[4] = {};
    int blk_b[4] = {};
    int k_blk = 0;
    for (int idx = 0; idx < nc;) {
        u128 tv = vs[idx];
        u128 tc = cs[idx];
        const int j = js[idx];
        for (int q = 0; q < k_blk; ++q) {
            const u128 m = (u128)0 - (u128)((tv & blk_bm[q]) != 0);
            tv ^= blk_v[q] & m;
            tc ^= blk_c[q] & m;
        }
        if (tv) {
            pcol[npv++] = j;
            const int bit = ctz128(tv);
            const u128 bm = (u128)1 << bit;
            for (int q = 0; q < k_blk; ++q) {
                const u128 m = (u128)0 - (u128)((blk_v[q] & bm) != 0);
                blk_v[q] ^= tv & m;
                blk_c[q] ^= tc & m;
            }
            blk_v[k_blk] = tv;
            blk_c[k_blk] = tc;
            blk_bm[k_blk] = bm;
            blk_b[k_blk] = bit;
            ++k_blk;
            ++idx;
            if (k_blk == 4 && idx < nc) {
                const int rem = nc - idx;
                const u128 bmask = blk_bm[0] | blk_bm[1] | blk_bm[2] | blk_bm[3];
                const u128 hit = (suf[idx] | piv_or) & bmask;
                if (hit) {
                    if (popcnt128(hit) == 1 || rem < 8) {
                        for (int q = 0; q < 4; ++q) {
                            if (hit & blk_bm[q]) {
                                elim_pair128(vs + idx, cs + idx, rem, blk_b[q], blk_v[q], blk_c[q]);
                                piv_or |= blk_v[q];
                            }
                        }
                    } else {
                        elim_m4ri4_128(vs + idx, cs + idx, rem, blk_b, blk_v, blk_c);
                        for (int q = 0; q < 4; ++q)
                            if (hit & blk_bm[q]) piv_or |= blk_v[q];
                    }
                }
                k_blk = 0;
            }
        } else {
            ker_tc[nker_nz] = tc;
            depj_nz[nker_nz] = j;
            // Mod-4 carry-save sum of col[i] over i in tc: since XOR_{i in tc} col[i] == 0, s0 == 0 at loop end
            // and ((x_acc >> 1) ^ l_acc) & 1 == popcnt((s1 ^ d1 ^ lin) & tc) & 1.
            u128 s1_u128;
#if XDEM_NEON
            const uint64x2_t zero = vdupq_n_u64(0);
            uint64x2_t s0_a = zero, s1_a = zero, s0_b = zero, s1_b = zero;
            uint64_t y_lo = u128_lo(tc), y_hi = u128_hi(tc);
            while (y_lo && y_hi) {
                const int i0 = __builtin_ctzll(y_lo);
                y_lo &= y_lo - 1;
                const int i1 = 64 + __builtin_ctzll(y_hi);
                y_hi &= y_hi - 1;
                const uint64x2_t v0 = load_q(col_p + i0);
                const uint64x2_t v1 = load_q(col_p + i1);
                s1_a = veorq_u64(s1_a, vandq_u64(s0_a, v0));
                s0_a = veorq_u64(s0_a, v0);
                s1_b = veorq_u64(s1_b, vandq_u64(s0_b, v1));
                s0_b = veorq_u64(s0_b, v1);
            }
            while (y_lo) {
                const int i0 = __builtin_ctzll(y_lo);
                y_lo &= y_lo - 1;
                const uint64x2_t v0 = load_q(col_p + i0);
                s1_a = veorq_u64(s1_a, vandq_u64(s0_a, v0));
                s0_a = veorq_u64(s0_a, v0);
            }
            while (y_hi) {
                const int i1 = 64 + __builtin_ctzll(y_hi);
                y_hi &= y_hi - 1;
                const uint64x2_t v1 = load_q(col_p + i1);
                s1_b = veorq_u64(s1_b, vandq_u64(s0_b, v1));
                s0_b = veorq_u64(s0_b, v1);
            }
            s1_u128 = q_to_u128(veorq_u64(veorq_u64(s1_a, s1_b), vandq_u64(s0_a, s0_b)));
#elif XDEM_X86_SIMD
            const __m128i zero = _mm_setzero_si128();
            __m128i s0_a = zero, s1_a = zero, s0_b = zero, s1_b = zero;
            uint64_t y_lo = u128_lo(tc), y_hi = u128_hi(tc);
            while (y_lo && y_hi) {
                const int i0 = __builtin_ctzll(y_lo);
                y_lo &= y_lo - 1;
                const int i1 = 64 + __builtin_ctzll(y_hi);
                y_hi &= y_hi - 1;
                const __m128i v0 = load_x(col_p + i0);
                const __m128i v1 = load_x(col_p + i1);
                s1_a = _mm_xor_si128(s1_a, _mm_and_si128(s0_a, v0));
                s0_a = _mm_xor_si128(s0_a, v0);
                s1_b = _mm_xor_si128(s1_b, _mm_and_si128(s0_b, v1));
                s0_b = _mm_xor_si128(s0_b, v1);
            }
            while (y_lo) {
                const int i0 = __builtin_ctzll(y_lo);
                y_lo &= y_lo - 1;
                const __m128i v0 = load_x(col_p + i0);
                s1_a = _mm_xor_si128(s1_a, _mm_and_si128(s0_a, v0));
                s0_a = _mm_xor_si128(s0_a, v0);
            }
            while (y_hi) {
                const int i1 = 64 + __builtin_ctzll(y_hi);
                y_hi &= y_hi - 1;
                const __m128i v1 = load_x(col_p + i1);
                s1_b = _mm_xor_si128(s1_b, _mm_and_si128(s0_b, v1));
                s0_b = _mm_xor_si128(s0_b, v1);
            }
            s1_u128 = x_to_u128(_mm_xor_si128(_mm_xor_si128(s1_a, s1_b), _mm_and_si128(s0_a, s0_b)));
#else
            u128 s0_a = 0, s1_a = 0, s0_b = 0, s1_b = 0;
            for (uint64_t y_lo = u128_lo(tc); y_lo; y_lo &= y_lo - 1) {
                const u128 v = col_p[__builtin_ctzll(y_lo)];
                s1_a ^= s0_a & v;
                s0_a ^= v;
            }
            for (uint64_t y_hi = u128_hi(tc); y_hi; y_hi &= y_hi - 1) {
                const u128 v = col_p[64 + __builtin_ctzll(y_hi)];
                s1_b ^= s0_b & v;
                s0_b ^= v;
            }
            s1_u128 = s1_a ^ s1_b ^ (s0_a & s0_b);
#endif
            if (popcnt128((s1_u128 ^ d1_xor_lin) & tc) & 1u) om ^= (u128)1 << j;
            ++nker_nz;
            ++idx;
        }
    }
    npv_out = npv;
    nker_out = nker_nz;
    u_nz_out = u_nz;
}

inline void xor_gamma128(uint64_t* row, u128 z, const uint64_t* gtab, const uint64_t* gbasis, int WF) noexcept {
    if (gtab) {
        for (size_t t = 0; z; z >>= 8, ++t) {
            const size_t v = (size_t)(z & 255u);
            if (!v) continue;
            const uint64_t* src = gtab + (t * 256 + v) * (size_t)WF;
            for (int w = 0; w < WF; ++w) row[w] ^= src[w];
        }
    } else {
        for (uint64_t lo = u128_lo(z); lo; lo &= lo - 1) {
            const uint64_t* src = gbasis + (size_t)__builtin_ctzll(lo) * (size_t)WF;
            for (int w = 0; w < WF; ++w) row[w] ^= src[w];
        }
        for (uint64_t hi = u128_hi(z); hi; hi &= hi - 1) {
            const uint64_t* src = gbasis + (size_t)(64 + __builtin_ctzll(hi)) * (size_t)WF;
            for (int w = 0; w < WF; ++w) row[w] ^= src[w];
        }
    }
}

#if XDEM_NEON
inline uint8x16_t load_u8q(const u128* p) noexcept {
    uint8x16_t v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

inline void neon_bit_transpose_8x8(const uint8x16_t v[8], uint8x16_t out[8]) noexcept {
    const uint8x16_t m55 = vdupq_n_u8(0x55);
    const uint8x16_t m33 = vdupq_n_u8(0x33);

    // Stage 1: swap bit 0 of vector index with bit 0 of bit index (stride 1).
    const uint8x16_t a0 = vbslq_u8(m55, v[0], vshlq_n_u8(v[1], 1));
    const uint8x16_t a1 = vbslq_u8(m55, vshrq_n_u8(v[0], 1), v[1]);
    const uint8x16_t a2 = vbslq_u8(m55, v[2], vshlq_n_u8(v[3], 1));
    const uint8x16_t a3 = vbslq_u8(m55, vshrq_n_u8(v[2], 1), v[3]);
    const uint8x16_t a4 = vbslq_u8(m55, v[4], vshlq_n_u8(v[5], 1));
    const uint8x16_t a5 = vbslq_u8(m55, vshrq_n_u8(v[4], 1), v[5]);
    const uint8x16_t a6 = vbslq_u8(m55, v[6], vshlq_n_u8(v[7], 1));
    const uint8x16_t a7 = vbslq_u8(m55, vshrq_n_u8(v[6], 1), v[7]);

    // Stage 2: swap bit 1 of vector index with bit 1 of bit index (stride 2).
    const uint8x16_t b0 = vbslq_u8(m33, a0, vshlq_n_u8(a2, 2));
    const uint8x16_t b2 = vbslq_u8(m33, vshrq_n_u8(a0, 2), a2);
    const uint8x16_t b1 = vbslq_u8(m33, a1, vshlq_n_u8(a3, 2));
    const uint8x16_t b3 = vbslq_u8(m33, vshrq_n_u8(a1, 2), a3);
    const uint8x16_t b4 = vbslq_u8(m33, a4, vshlq_n_u8(a6, 2));
    const uint8x16_t b6 = vbslq_u8(m33, vshrq_n_u8(a4, 2), a6);
    const uint8x16_t b5 = vbslq_u8(m33, a5, vshlq_n_u8(a7, 2));
    const uint8x16_t b7 = vbslq_u8(m33, vshrq_n_u8(a5, 2), a7);

    // Stage 3: swap bit 2 of vector index with bit 2 of bit index (stride 4) via SLI/SRI.
    out[0] = vsliq_n_u8(b0, b4, 4);
    out[1] = vsliq_n_u8(b1, b5, 4);
    out[2] = vsliq_n_u8(b2, b6, 4);
    out[3] = vsliq_n_u8(b3, b7, 4);
    out[4] = vsriq_n_u8(b4, b0, 4);
    out[5] = vsriq_n_u8(b5, b1, 4);
    out[6] = vsriq_n_u8(b6, b2, 4);
    out[7] = vsriq_n_u8(b7, b3, 4);
}

inline void neon_byte_transpose_8x8(const uint8x16_t v[8], uint8x16_t out[8]) noexcept {
    const uint16x8_t a0 = vreinterpretq_u16_u8(vtrn1q_u8(v[0], v[1]));
    const uint16x8_t a1 = vreinterpretq_u16_u8(vtrn2q_u8(v[0], v[1]));
    const uint16x8_t a2 = vreinterpretq_u16_u8(vtrn1q_u8(v[2], v[3]));
    const uint16x8_t a3 = vreinterpretq_u16_u8(vtrn2q_u8(v[2], v[3]));
    const uint16x8_t a4 = vreinterpretq_u16_u8(vtrn1q_u8(v[4], v[5]));
    const uint16x8_t a5 = vreinterpretq_u16_u8(vtrn2q_u8(v[4], v[5]));
    const uint16x8_t a6 = vreinterpretq_u16_u8(vtrn1q_u8(v[6], v[7]));
    const uint16x8_t a7 = vreinterpretq_u16_u8(vtrn2q_u8(v[6], v[7]));

    const uint32x4_t b0 = vreinterpretq_u32_u16(vtrn1q_u16(a0, a2));
    const uint32x4_t b2 = vreinterpretq_u32_u16(vtrn2q_u16(a0, a2));
    const uint32x4_t b1 = vreinterpretq_u32_u16(vtrn1q_u16(a1, a3));
    const uint32x4_t b3 = vreinterpretq_u32_u16(vtrn2q_u16(a1, a3));
    const uint32x4_t b4 = vreinterpretq_u32_u16(vtrn1q_u16(a4, a6));
    const uint32x4_t b6 = vreinterpretq_u32_u16(vtrn2q_u16(a4, a6));
    const uint32x4_t b5 = vreinterpretq_u32_u16(vtrn1q_u16(a5, a7));
    const uint32x4_t b7 = vreinterpretq_u32_u16(vtrn2q_u16(a5, a7));

    out[0] = vreinterpretq_u8_u32(vtrn1q_u32(b0, b4));
    out[1] = vreinterpretq_u8_u32(vtrn1q_u32(b1, b5));
    out[2] = vreinterpretq_u8_u32(vtrn1q_u32(b2, b6));
    out[3] = vreinterpretq_u8_u32(vtrn1q_u32(b3, b7));
    out[4] = vreinterpretq_u8_u32(vtrn2q_u32(b0, b4));
    out[5] = vreinterpretq_u8_u32(vtrn2q_u32(b1, b5));
    out[6] = vreinterpretq_u8_u32(vtrn2q_u32(b2, b6));
    out[7] = vreinterpretq_u8_u32(vtrn2q_u32(b3, b7));
}
#elif XDEM_X86_SIMD
inline void sse2_bit_transpose_8x8(const __m128i v[8], __m128i out[8]) noexcept {
    const __m128i m55 = _mm_set1_epi8(0x55);
    const __m128i mAA = _mm_set1_epi8((char)0xAA);
    const __m128i m33 = _mm_set1_epi8(0x33);
    const __m128i mCC = _mm_set1_epi8((char)0xCC);
    const __m128i m0F = _mm_set1_epi8(0x0F);
    const __m128i mF0 = _mm_set1_epi8((char)0xF0);

    const __m128i a0 = _mm_or_si128(_mm_and_si128(v[0], m55), _mm_slli_epi16(_mm_and_si128(v[1], m55), 1));
    const __m128i a1 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(v[0], mAA), 1), _mm_and_si128(v[1], mAA));
    const __m128i a2 = _mm_or_si128(_mm_and_si128(v[2], m55), _mm_slli_epi16(_mm_and_si128(v[3], m55), 1));
    const __m128i a3 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(v[2], mAA), 1), _mm_and_si128(v[3], mAA));
    const __m128i a4 = _mm_or_si128(_mm_and_si128(v[4], m55), _mm_slli_epi16(_mm_and_si128(v[5], m55), 1));
    const __m128i a5 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(v[4], mAA), 1), _mm_and_si128(v[5], mAA));
    const __m128i a6 = _mm_or_si128(_mm_and_si128(v[6], m55), _mm_slli_epi16(_mm_and_si128(v[7], m55), 1));
    const __m128i a7 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(v[6], mAA), 1), _mm_and_si128(v[7], mAA));

    const __m128i b0 = _mm_or_si128(_mm_and_si128(a0, m33), _mm_slli_epi16(_mm_and_si128(a2, m33), 2));
    const __m128i b2 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(a0, mCC), 2), _mm_and_si128(a2, mCC));
    const __m128i b1 = _mm_or_si128(_mm_and_si128(a1, m33), _mm_slli_epi16(_mm_and_si128(a3, m33), 2));
    const __m128i b3 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(a1, mCC), 2), _mm_and_si128(a3, mCC));
    const __m128i b4 = _mm_or_si128(_mm_and_si128(a4, m33), _mm_slli_epi16(_mm_and_si128(a6, m33), 2));
    const __m128i b6 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(a4, mCC), 2), _mm_and_si128(a6, mCC));
    const __m128i b5 = _mm_or_si128(_mm_and_si128(a5, m33), _mm_slli_epi16(_mm_and_si128(a7, m33), 2));
    const __m128i b7 = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(a5, mCC), 2), _mm_and_si128(a7, mCC));

    out[0] = _mm_or_si128(_mm_and_si128(b0, m0F), _mm_slli_epi16(_mm_and_si128(b4, m0F), 4));
    out[1] = _mm_or_si128(_mm_and_si128(b1, m0F), _mm_slli_epi16(_mm_and_si128(b5, m0F), 4));
    out[2] = _mm_or_si128(_mm_and_si128(b2, m0F), _mm_slli_epi16(_mm_and_si128(b6, m0F), 4));
    out[3] = _mm_or_si128(_mm_and_si128(b3, m0F), _mm_slli_epi16(_mm_and_si128(b7, m0F), 4));
    out[4] = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(b0, mF0), 4), _mm_and_si128(b4, mF0));
    out[5] = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(b1, mF0), 4), _mm_and_si128(b5, mF0));
    out[6] = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(b2, mF0), 4), _mm_and_si128(b6, mF0));
    out[7] = _mm_or_si128(_mm_srli_epi16(_mm_and_si128(b3, mF0), 4), _mm_and_si128(b7, mF0));
}

inline void sse2_byte_transpose_8x8(const __m128i v[8], __m128i out[8]) noexcept {
    const __m128i p0 = _mm_unpacklo_epi8(v[0], v[1]), q0 = _mm_unpackhi_epi8(v[0], v[1]);
    const __m128i p1 = _mm_unpacklo_epi8(v[2], v[3]), q1 = _mm_unpackhi_epi8(v[2], v[3]);
    const __m128i p2 = _mm_unpacklo_epi8(v[4], v[5]), q2 = _mm_unpackhi_epi8(v[4], v[5]);
    const __m128i p3 = _mm_unpacklo_epi8(v[6], v[7]), q3 = _mm_unpackhi_epi8(v[6], v[7]);

    const __m128i la0 = _mm_unpacklo_epi16(p0, p1), la1 = _mm_unpackhi_epi16(p0, p1);
    const __m128i lb0 = _mm_unpacklo_epi16(p2, p3), lb1 = _mm_unpackhi_epi16(p2, p3);
    const __m128i ha0 = _mm_unpacklo_epi16(q0, q1), ha1 = _mm_unpackhi_epi16(q0, q1);
    const __m128i hb0 = _mm_unpacklo_epi16(q2, q3), hb1 = _mm_unpackhi_epi16(q2, q3);

    const __m128i lc01 = _mm_unpacklo_epi32(la0, lb0), lc23 = _mm_unpackhi_epi32(la0, lb0);
    const __m128i lc45 = _mm_unpacklo_epi32(la1, lb1), lc67 = _mm_unpackhi_epi32(la1, lb1);
    const __m128i hc01 = _mm_unpacklo_epi32(ha0, hb0), hc23 = _mm_unpackhi_epi32(ha0, hb0);
    const __m128i hc45 = _mm_unpacklo_epi32(ha1, hb1), hc67 = _mm_unpackhi_epi32(ha1, hb1);

    out[0] = _mm_unpacklo_epi64(lc01, hc01);
    out[1] = _mm_unpackhi_epi64(lc01, hc01);
    out[2] = _mm_unpacklo_epi64(lc23, hc23);
    out[3] = _mm_unpackhi_epi64(lc23, hc23);
    out[4] = _mm_unpacklo_epi64(lc45, hc45);
    out[5] = _mm_unpackhi_epi64(lc45, hc45);
    out[6] = _mm_unpacklo_epi64(lc67, hc67);
    out[7] = _mm_unpackhi_epi64(lc67, hc67);
}
#else
inline uint64_t transpose_8x8_u64(uint64_t x) noexcept {
    uint64_t t = (x ^ (x >> 7)) & 0x00AA00AA00AA00AAull;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000CCCC0000CCCCull;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000F0F0F0F0ull;
    return x ^ t ^ (t << 28);
}
#endif

// Transpose 128 shots of a 64-bit word (src[s * src_stride]) into 64 bit-sliced 128-shot masks dst[0..64).
inline void transpose_128x64_to_64x128(const uint64_t* src, size_t src_stride, u128* dst) noexcept {
#if XDEM_NEON
    uint8x16_t tmp[8][8];
    for (size_t q = 0; q < 8; ++q) {
        uint8x16_t v[8], d[8];
        for (size_t c = 0; c < 8; ++c) {
            const size_t s0 = 8 * q + c;
            const size_t s1 = 64 + s0;
            v[c] = vreinterpretq_u8_u64(vcombine_u64(vld1_u64(src + s0 * src_stride), vld1_u64(src + s1 * src_stride)));
        }
        neon_byte_transpose_8x8(v, d);
        for (size_t k = 0; k < 8; ++k) tmp[k][q] = d[k];
    }
    for (size_t k = 0; k < 8; ++k) {
        uint8x16_t y[8], out[8];
        neon_byte_transpose_8x8(tmp[k], y);
        neon_bit_transpose_8x8(y, out);
        for (size_t b0 = 0; b0 < 8; ++b0) store_q(dst + 8 * k + b0, vreinterpretq_u64_u8(out[b0]));
    }
#elif XDEM_X86_SIMD
    __m128i tmp[8][8];
    for (size_t q = 0; q < 8; ++q) {
        __m128i v[8], d[8];
        for (size_t c = 0; c < 8; ++c) {
            const size_t s0 = 8 * q + c;
            const size_t s1 = 64 + s0;
            v[c] = _mm_set_epi64x((long long)src[s1 * src_stride], (long long)src[s0 * src_stride]);
        }
        sse2_byte_transpose_8x8(v, d);
        for (size_t k = 0; k < 8; ++k) tmp[k][q] = d[k];
    }
    for (size_t k = 0; k < 8; ++k) {
        __m128i y[8], out[8];
        sse2_byte_transpose_8x8(tmp[k], y);
        sse2_bit_transpose_8x8(y, out);
        for (size_t b0 = 0; b0 < 8; ++b0) store_x(dst + 8 * k + b0, out[b0]);
    }
#else
    uint64_t lo_out[64] = {}, hi_out[64] = {};
    for (size_t half = 0; half < 2; ++half) {
        uint64_t* out_half = half == 0 ? lo_out : hi_out;
        for (size_t q = 0; q < 8; ++q) {
            uint64_t s[8];
            for (size_t c = 0; c < 8; ++c) s[c] = src[(64 * half + 8 * q + c) * src_stride];
            const size_t sh = 8 * q;
            for (size_t k = 0; k < 8; ++k) {
                const size_t ks = 8 * k;
                const uint64_t packed = ((s[0] >> ks) & 0xFFull) | (((s[1] >> ks) & 0xFFull) << 8) |
                                        (((s[2] >> ks) & 0xFFull) << 16) | (((s[3] >> ks) & 0xFFull) << 24) |
                                        (((s[4] >> ks) & 0xFFull) << 32) | (((s[5] >> ks) & 0xFFull) << 40) |
                                        (((s[6] >> ks) & 0xFFull) << 48) | (((s[7] >> ks) & 0xFFull) << 56);
                const uint64_t tr = transpose_8x8_u64(packed);
                for (size_t b0 = 0; b0 < 8; ++b0) out_half[8 * k + b0] |= ((tr >> (8 * b0)) & 0xFFull) << sh;
            }
        }
    }
    for (size_t b = 0; b < 64; ++b) dst[b] = make_u128(lo_out[b], hi_out[b]);
#endif
}

// Transpose m (0..64) bit-sliced 128-shot masks src[0..m) into 128 uint64_t words dst[s * dst_stride].
inline void transpose_mx128_to_128x64(const u128* src, size_t m, uint8_t blk_mask, uint64_t* dst,
                                      size_t dst_stride) noexcept {
    const size_t nk = (m + 7) >> 3;
    const uint8_t valid_mask = nk >= 8 ? (uint8_t)0xFFu : (uint8_t)((1u << nk) - 1u);
    const uint8_t bm = (uint8_t)(blk_mask & valid_mask);
    if (!bm) {
        for (size_t s = 0; s < 128; ++s) dst[s * dst_stride] = 0;
        return;
    }
#if XDEM_NEON
    const uint8x16_t zero = vdupq_n_u8(0);
    uint8x16_t tmp[8][8];
    for (size_t q = 0; q < 8; ++q)
        for (size_t k = 0; k < 8; ++k) tmp[q][k] = zero;
    const size_t full_k = m >> 3;
    for (size_t k = 0; k < nk; ++k) {
        if (!((bm >> k) & 1u)) continue;
        const size_t base = k * 8;
        uint8x16_t v[8], y[8], d[8];
        if (k < full_k) {
            for (size_t i = 0; i < 8; ++i) v[i] = load_u8q(src + base + i);
        } else {
            for (size_t i = 0; i < 8; ++i) v[i] = zero;
            for (size_t i = 0; i < m - base; ++i) v[i] = load_u8q(src + base + i);
        }
        neon_bit_transpose_8x8(v, y);
        neon_byte_transpose_8x8(y, d);
        for (size_t q = 0; q < 8; ++q) tmp[q][k] = d[q];
    }
    if (dst_stride == 1) {
        for (size_t q = 0; q < 8; ++q) {
            uint8x16_t o[8];
            neon_byte_transpose_8x8(tmp[q], o);
            const uint64x2_t o0 = vreinterpretq_u64_u8(o[0]), o1 = vreinterpretq_u64_u8(o[1]);
            const uint64x2_t o2 = vreinterpretq_u64_u8(o[2]), o3 = vreinterpretq_u64_u8(o[3]);
            const uint64x2_t o4 = vreinterpretq_u64_u8(o[4]), o5 = vreinterpretq_u64_u8(o[5]);
            const uint64x2_t o6 = vreinterpretq_u64_u8(o[6]), o7 = vreinterpretq_u64_u8(o[7]);
            const size_t b0 = 8 * q, b1 = 64 + b0;
            vst1q_u64(dst + b0, vtrn1q_u64(o0, o1));
            vst1q_u64(dst + b0 + 2, vtrn1q_u64(o2, o3));
            vst1q_u64(dst + b0 + 4, vtrn1q_u64(o4, o5));
            vst1q_u64(dst + b0 + 6, vtrn1q_u64(o6, o7));
            vst1q_u64(dst + b1, vtrn2q_u64(o0, o1));
            vst1q_u64(dst + b1 + 2, vtrn2q_u64(o2, o3));
            vst1q_u64(dst + b1 + 4, vtrn2q_u64(o4, o5));
            vst1q_u64(dst + b1 + 6, vtrn2q_u64(o6, o7));
        }
    } else {
        for (size_t q = 0; q < 8; ++q) {
            uint8x16_t o[8];
            neon_byte_transpose_8x8(tmp[q], o);
            for (size_t c = 0; c < 8; ++c) {
                const uint64x2_t oc = vreinterpretq_u64_u8(o[c]);
                vst1q_lane_u64(dst + (8 * q + c) * dst_stride, oc, 0);
                vst1q_lane_u64(dst + (64 + 8 * q + c) * dst_stride, oc, 1);
            }
        }
    }
#elif XDEM_X86_SIMD
    const __m128i zero = _mm_setzero_si128();
    __m128i tmp[8][8];
    for (size_t q = 0; q < 8; ++q)
        for (size_t k = 0; k < 8; ++k) tmp[q][k] = zero;
    const size_t full_k = m >> 3;
    for (size_t k = 0; k < nk; ++k) {
        if (!((bm >> k) & 1u)) continue;
        const size_t base = k * 8;
        __m128i v[8], y[8], d[8];
        if (k < full_k) {
            for (size_t i = 0; i < 8; ++i) v[i] = load_x(src + base + i);
        } else {
            for (size_t i = 0; i < 8; ++i) v[i] = zero;
            for (size_t i = 0; i < m - base; ++i) v[i] = load_x(src + base + i);
        }
        sse2_bit_transpose_8x8(v, y);
        sse2_byte_transpose_8x8(y, d);
        for (size_t q = 0; q < 8; ++q) tmp[q][k] = d[q];
    }
    if (dst_stride == 1) {
        for (size_t q = 0; q < 8; ++q) {
            __m128i o[8];
            sse2_byte_transpose_8x8(tmp[q], o);
            const size_t b0 = 8 * q, b1 = 64 + b0;
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b0), _mm_unpacklo_epi64(o[0], o[1]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b0 + 2), _mm_unpacklo_epi64(o[2], o[3]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b0 + 4), _mm_unpacklo_epi64(o[4], o[5]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b0 + 6), _mm_unpacklo_epi64(o[6], o[7]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b1), _mm_unpackhi_epi64(o[0], o[1]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b1 + 2), _mm_unpackhi_epi64(o[2], o[3]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b1 + 4), _mm_unpackhi_epi64(o[4], o[5]));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + b1 + 6), _mm_unpackhi_epi64(o[6], o[7]));
        }
    } else {
        for (size_t q = 0; q < 8; ++q) {
            __m128i o[8];
            sse2_byte_transpose_8x8(tmp[q], o);
            for (size_t c = 0; c < 8; ++c) {
                uint64_t pair[2];
                _mm_storeu_si128(reinterpret_cast<__m128i*>(pair), o[c]);
                dst[(8 * q + c) * dst_stride] = pair[0];
                dst[(64 + 8 * q + c) * dst_stride] = pair[1];
            }
        }
    }
#else
    uint64_t out[128] = {};
    for (size_t k = 0; k < nk; ++k) {
        if (!((bm >> k) & 1u)) continue;
        const size_t base = k * 8;
        uint64_t r_lo[8] = {}, r_hi[8] = {};
        const size_t lim = std::min<size_t>(m - base, 8);
        for (size_t i = 0; i < lim; ++i) {
            const u128 v = src[base + i];
            r_lo[i] = u128_lo(v);
            r_hi[i] = u128_hi(v);
        }
        const size_t sh = 8 * k;
        for (size_t half = 0; half < 2; ++half) {
            const uint64_t* r = half == 0 ? r_lo : r_hi;
            for (size_t q = 0; q < 8; ++q) {
                const size_t qs = 8 * q;
                const uint64_t packed = ((r[0] >> qs) & 0xFFull) | (((r[1] >> qs) & 0xFFull) << 8) |
                                        (((r[2] >> qs) & 0xFFull) << 16) | (((r[3] >> qs) & 0xFFull) << 24) |
                                        (((r[4] >> qs) & 0xFFull) << 32) | (((r[5] >> qs) & 0xFFull) << 40) |
                                        (((r[6] >> qs) & 0xFFull) << 48) | (((r[7] >> qs) & 0xFFull) << 56);
                const uint64_t tr = transpose_8x8_u64(packed);
                const size_t sb = 64 * half + 8 * q;
                for (size_t c = 0; c < 8; ++c) out[sb + c] |= ((tr >> (8 * c)) & 0xFFull) << sh;
            }
        }
    }
    for (size_t s = 0; s < 128; ++s) dst[s * dst_stride] = out[s];
#endif
}

// Transpose m (0..128) bit-sliced 128-shot masks src[0..m) into 128 u128 words dst[s * dst_stride].
inline void transpose_mx128_to_128x128(const u128* src, size_t m, uint16_t blk_mask, u128* dst,
                                       size_t dst_stride) noexcept {
    const size_t nk = (m + 7) >> 3;
    const uint16_t valid_mask = nk >= 16 ? (uint16_t)0xFFFFu : (uint16_t)((1u << nk) - 1u);
    const uint16_t bm = (uint16_t)(blk_mask & valid_mask);
    if (!bm) {
        for (size_t s = 0; s < 128; ++s) dst[s * dst_stride] = 0;
        return;
    }
#if XDEM_NEON
    const uint8x16_t zero = vdupq_n_u8(0);
    const uint64x2_t zero64 = vdupq_n_u64(0);
    const bool has_lo = (bm & 0x00FFu) != 0;
    const bool has_hi = (bm & 0xFF00u) != 0;
    uint8x16_t tmp_lo[8][8], tmp_hi[8][8];
    for (size_t q = 0; q < 8; ++q)
        for (size_t k = 0; k < 8; ++k) {
            tmp_lo[q][k] = zero;
            tmp_hi[q][k] = zero;
        }
    const size_t full_k = m >> 3;
    if (has_lo) {
        const size_t k_lim = std::min<size_t>(nk, 8);
        for (size_t k = 0; k < k_lim; ++k) {
            if (!((bm >> k) & 1u)) continue;
            const size_t base = k * 8;
            uint8x16_t v[8], y[8], d[8];
            if (k < full_k) {
                for (size_t i = 0; i < 8; ++i) v[i] = load_u8q(src + base + i);
            } else {
                for (size_t i = 0; i < 8; ++i) v[i] = zero;
                for (size_t i = 0; i < m - base; ++i) v[i] = load_u8q(src + base + i);
            }
            neon_bit_transpose_8x8(v, y);
            neon_byte_transpose_8x8(y, d);
            for (size_t q = 0; q < 8; ++q) tmp_lo[q][k] = d[q];
        }
    }
    if (has_hi) {
        for (size_t k = 8; k < nk; ++k) {
            if (!((bm >> k) & 1u)) continue;
            const size_t base = k * 8;
            uint8x16_t v[8], y[8], d[8];
            if (k < full_k) {
                for (size_t i = 0; i < 8; ++i) v[i] = load_u8q(src + base + i);
            } else {
                for (size_t i = 0; i < 8; ++i) v[i] = zero;
                for (size_t i = 0; i < m - base; ++i) v[i] = load_u8q(src + base + i);
            }
            neon_bit_transpose_8x8(v, y);
            neon_byte_transpose_8x8(y, d);
            const size_t kh = k - 8;
            for (size_t q = 0; q < 8; ++q) tmp_hi[q][kh] = d[q];
        }
    }
    if (has_lo && has_hi) {
        for (size_t q = 0; q < 8; ++q) {
            uint8x16_t lo[8], hi[8];
            neon_byte_transpose_8x8(tmp_lo[q], lo);
            neon_byte_transpose_8x8(tmp_hi[q], hi);
            for (size_t c = 0; c < 8; ++c) {
                const uint64x2_t lc = vreinterpretq_u64_u8(lo[c]);
                const uint64x2_t hc = vreinterpretq_u64_u8(hi[c]);
                store_q(dst + (8 * q + c) * dst_stride, vtrn1q_u64(lc, hc));
                store_q(dst + (64 + 8 * q + c) * dst_stride, vtrn2q_u64(lc, hc));
            }
        }
    } else if (has_lo) {
        for (size_t q = 0; q < 8; ++q) {
            uint8x16_t lo[8];
            neon_byte_transpose_8x8(tmp_lo[q], lo);
            for (size_t c = 0; c < 8; ++c) {
                const uint64x2_t lc = vreinterpretq_u64_u8(lo[c]);
                store_q(dst + (8 * q + c) * dst_stride, vtrn1q_u64(lc, zero64));
                store_q(dst + (64 + 8 * q + c) * dst_stride, vtrn2q_u64(lc, zero64));
            }
        }
    } else {
        for (size_t q = 0; q < 8; ++q) {
            uint8x16_t hi[8];
            neon_byte_transpose_8x8(tmp_hi[q], hi);
            for (size_t c = 0; c < 8; ++c) {
                const uint64x2_t hc = vreinterpretq_u64_u8(hi[c]);
                store_q(dst + (8 * q + c) * dst_stride, vtrn1q_u64(zero64, hc));
                store_q(dst + (64 + 8 * q + c) * dst_stride, vtrn2q_u64(zero64, hc));
            }
        }
    }
#elif XDEM_X86_SIMD
    const __m128i zero = _mm_setzero_si128();
    const bool has_lo = (bm & 0x00FFu) != 0;
    const bool has_hi = (bm & 0xFF00u) != 0;
    __m128i tmp_lo[8][8], tmp_hi[8][8];
    for (size_t q = 0; q < 8; ++q)
        for (size_t k = 0; k < 8; ++k) {
            tmp_lo[q][k] = zero;
            tmp_hi[q][k] = zero;
        }
    const size_t full_k = m >> 3;
    if (has_lo) {
        const size_t k_lim = std::min<size_t>(nk, 8);
        for (size_t k = 0; k < k_lim; ++k) {
            if (!((bm >> k) & 1u)) continue;
            const size_t base = k * 8;
            __m128i v[8], y[8], d[8];
            if (k < full_k) {
                for (size_t i = 0; i < 8; ++i) v[i] = load_x(src + base + i);
            } else {
                for (size_t i = 0; i < 8; ++i) v[i] = zero;
                for (size_t i = 0; i < m - base; ++i) v[i] = load_x(src + base + i);
            }
            sse2_bit_transpose_8x8(v, y);
            sse2_byte_transpose_8x8(y, d);
            for (size_t q = 0; q < 8; ++q) tmp_lo[q][k] = d[q];
        }
    }
    if (has_hi) {
        for (size_t k = 8; k < nk; ++k) {
            if (!((bm >> k) & 1u)) continue;
            const size_t base = k * 8;
            __m128i v[8], y[8], d[8];
            if (k < full_k) {
                for (size_t i = 0; i < 8; ++i) v[i] = load_x(src + base + i);
            } else {
                for (size_t i = 0; i < 8; ++i) v[i] = zero;
                for (size_t i = 0; i < m - base; ++i) v[i] = load_x(src + base + i);
            }
            sse2_bit_transpose_8x8(v, y);
            sse2_byte_transpose_8x8(y, d);
            const size_t kh = k - 8;
            for (size_t q = 0; q < 8; ++q) tmp_hi[q][kh] = d[q];
        }
    }
    if (has_lo && has_hi) {
        for (size_t q = 0; q < 8; ++q) {
            __m128i lo[8], hi[8];
            sse2_byte_transpose_8x8(tmp_lo[q], lo);
            sse2_byte_transpose_8x8(tmp_hi[q], hi);
            for (size_t c = 0; c < 8; ++c) {
                store_x(dst + (8 * q + c) * dst_stride, _mm_unpacklo_epi64(lo[c], hi[c]));
                store_x(dst + (64 + 8 * q + c) * dst_stride, _mm_unpackhi_epi64(lo[c], hi[c]));
            }
        }
    } else if (has_lo) {
        for (size_t q = 0; q < 8; ++q) {
            __m128i lo[8];
            sse2_byte_transpose_8x8(tmp_lo[q], lo);
            for (size_t c = 0; c < 8; ++c) {
                store_x(dst + (8 * q + c) * dst_stride, _mm_unpacklo_epi64(lo[c], zero));
                store_x(dst + (64 + 8 * q + c) * dst_stride, _mm_unpackhi_epi64(lo[c], zero));
            }
        }
    } else {
        for (size_t q = 0; q < 8; ++q) {
            __m128i hi[8];
            sse2_byte_transpose_8x8(tmp_hi[q], hi);
            for (size_t c = 0; c < 8; ++c) {
                store_x(dst + (8 * q + c) * dst_stride, _mm_unpacklo_epi64(zero, hi[c]));
                store_x(dst + (64 + 8 * q + c) * dst_stride, _mm_unpackhi_epi64(zero, hi[c]));
            }
        }
    }
#else
    uint64_t out_lo[128] = {}, out_hi[128] = {};
    for (size_t k = 0; k < nk; ++k) {
        if (!((bm >> k) & 1u)) continue;
        const size_t base = k * 8;
        uint64_t r_lo[8] = {}, r_hi[8] = {};
        const size_t lim = std::min<size_t>(m - base, 8);
        for (size_t i = 0; i < lim; ++i) {
            const u128 v = src[base + i];
            r_lo[i] = u128_lo(v);
            r_hi[i] = u128_hi(v);
        }
        uint64_t* out_w = k < 8 ? out_lo : out_hi;
        const size_t sh = 8 * (k & 7);
        for (size_t half = 0; half < 2; ++half) {
            const uint64_t* r = half == 0 ? r_lo : r_hi;
            for (size_t q = 0; q < 8; ++q) {
                const size_t qs = 8 * q;
                const uint64_t packed = ((r[0] >> qs) & 0xFFull) | (((r[1] >> qs) & 0xFFull) << 8) |
                                        (((r[2] >> qs) & 0xFFull) << 16) | (((r[3] >> qs) & 0xFFull) << 24) |
                                        (((r[4] >> qs) & 0xFFull) << 32) | (((r[5] >> qs) & 0xFFull) << 40) |
                                        (((r[6] >> qs) & 0xFFull) << 48) | (((r[7] >> qs) & 0xFFull) << 56);
                const uint64_t tr = transpose_8x8_u64(packed);
                const size_t sb = 64 * half + 8 * q;
                for (size_t c = 0; c < 8; ++c) out_w[sb + c] |= ((tr >> (8 * c)) & 0xFFull) << sh;
            }
        }
    }
    for (size_t s = 0; s < 128; ++s) dst[s * dst_stride] = make_u128(out_lo[s], out_hi[s]);
#endif
}

template <class P1, class P2, class P3, class P4IJ>
inline void build_g_bitsliced128_core(size_t wa, size_t wa_stride, size_t r_dim, const uint64_t* plo_batch,
                                      const uint64_t* phi_batch, const uint32_t* sj_off, const uint16_t* sj_ax,
                                      const uint32_t* bb_off, const uint16_t* bb_ax, const P1* p1, size_t n1,
                                      const P2* p2, size_t n2, const P3* p3, size_t n3, const P4IJ* p4_ij, size_t n4,
                                      const uint32_t* p4_off, const uint16_t* p4_ax, u128* p_bs, u128* h_bs,
                                      u128* g_bs, u128* zg_bs, u128* d1_bs, u128* lin_bs, u128* u_bs) noexcept {
    for (size_t w = 0; w < wa; ++w) {
        transpose_128x64_to_64x128(plo_batch + w, wa_stride, p_bs + w * 64);
        transpose_128x64_to_64x128(phi_batch + w, wa_stride, h_bs + w * 64);
    }
#if XDEM_NEON
    const uint64x2_t zero = vdupq_n_u64(0);
    // Pass A: per-row single-axis accumulations (zg, d0=diag(G), d1, u_mask, lin).
    for (size_t j = 0; j < r_dim; ++j) {
        size_t k = sj_off[j];
        const size_t end = sj_off[j + 1];
        uint64x2_t d0_0 = zero, d1_0 = zero, d0_1 = zero, d1_1 = zero;
        uint64x2_t d0_2 = zero, d1_2 = zero, d0_3 = zero, d1_3 = zero;
        uint64x2_t u0 = zero, u1 = zero, z0 = zero, z1 = zero;
        for (; k + 4 <= end; k += 4) {
            const size_t a0 = sj_ax[k], a1 = sj_ax[k + 1], a2 = sj_ax[k + 2], a3 = sj_ax[k + 3];
            const uint64x2_t x0 = load_q(p_bs + a0), x1 = load_q(p_bs + a1);
            const uint64x2_t x2 = load_q(p_bs + a2), x3 = load_q(p_bs + a3);
            d1_0 = veorq_u64(d1_0, vandq_u64(d0_0, x0)); d0_0 = veorq_u64(d0_0, x0);
            d1_1 = veorq_u64(d1_1, vandq_u64(d0_1, x1)); d0_1 = veorq_u64(d0_1, x1);
            d1_2 = veorq_u64(d1_2, vandq_u64(d0_2, x2)); d0_2 = veorq_u64(d0_2, x2);
            d1_3 = veorq_u64(d1_3, vandq_u64(d0_3, x3)); d0_3 = veorq_u64(d0_3, x3);
            u0 = vorrq_u64(u0, vorrq_u64(x0, x1));
            u1 = vorrq_u64(u1, vorrq_u64(x2, x3));
            const uint64x2_t y0 = load_q(h_bs + a0), y1 = load_q(h_bs + a1);
            const uint64x2_t y2 = load_q(h_bs + a2), y3 = load_q(h_bs + a3);
            z0 = veorq_u64(z0, veorq_u64(y0, y1));
            z1 = veorq_u64(z1, veorq_u64(y2, y3));
        }
        const uint64x2_t s01 = veorq_u64(d0_0, d0_1);
        const uint64x2_t c01 = veorq_u64(veorq_u64(d1_0, d1_1), vandq_u64(d0_0, d0_1));
        const uint64x2_t s23 = veorq_u64(d0_2, d0_3);
        const uint64x2_t c23 = veorq_u64(veorq_u64(d1_2, d1_3), vandq_u64(d0_2, d0_3));
        uint64x2_t d0 = veorq_u64(s01, s23);
        uint64x2_t d1 = veorq_u64(veorq_u64(c01, c23), vandq_u64(s01, s23));
        uint64x2_t u = vorrq_u64(u0, u1);
        uint64x2_t z = veorq_u64(z0, z1);
        for (; k < end; ++k) {
            const size_t a = sj_ax[k];
            const uint64x2_t x = load_q(p_bs + a);
            d1 = veorq_u64(d1, vandq_u64(d0, x));
            d0 = veorq_u64(d0, x);
            u = vorrq_u64(u, x);
            z = veorq_u64(z, load_q(h_bs + a));
        }
        store_q(g_bs + j * r_dim + j, d0);
        store_q(d1_bs + j, d1);
        store_q(u_bs + j, u);
        store_q(zg_bs + j, z);

        size_t bk = bb_off[j];
        const size_t bend = bb_off[j + 1];
        uint64x2_t l0 = zero, l1 = zero;
        for (; bk + 2 <= bend; bk += 2) {
            l0 = veorq_u64(l0, load_q(p_bs + bb_ax[bk]));
            l1 = veorq_u64(l1, load_q(p_bs + bb_ax[bk + 1]));
        }
        uint64x2_t lin = veorq_u64(l0, l1);
        if (bk < bend) lin = veorq_u64(lin, load_q(p_bs + bb_ax[bk]));
        store_q(lin_bs + j, lin);
    }
    // Pass B: symmetric upper-triangle pairs grouped by intersection length (1, 2, 3, 4+).
    for (size_t i = 0; i < n1; ++i) {
        const uint64x2_t v = load_q(p_bs + p1[i].a0);
        store_q(g_bs + p1[i].ij0, v);
        store_q(g_bs + p1[i].ij1, v);
    }
    for (size_t i = 0; i < n2; ++i) {
        const uint64x2_t v = veorq_u64(load_q(p_bs + p2[i].a0), load_q(p_bs + p2[i].a1));
        store_q(g_bs + p2[i].ij0, v);
        store_q(g_bs + p2[i].ij1, v);
    }
    for (size_t i = 0; i < n3; ++i) {
        const uint64x2_t v =
            veorq_u64(veorq_u64(load_q(p_bs + p3[i].a0), load_q(p_bs + p3[i].a1)), load_q(p_bs + p3[i].a2));
        store_q(g_bs + p3[i].ij0, v);
        store_q(g_bs + p3[i].ij1, v);
    }
    for (size_t idx = 0; idx < n4; ++idx) {
        size_t k = p4_off[idx];
        const size_t end = p4_off[idx + 1];
        uint64x2_t v0 = load_q(p_bs + p4_ax[k]);
        uint64x2_t v1 = load_q(p_bs + p4_ax[k + 1]);
        uint64x2_t v2 = load_q(p_bs + p4_ax[k + 2]);
        uint64x2_t v3 = load_q(p_bs + p4_ax[k + 3]);
        for (k += 4; k + 4 <= end; k += 4) {
            v0 = veorq_u64(v0, load_q(p_bs + p4_ax[k]));
            v1 = veorq_u64(v1, load_q(p_bs + p4_ax[k + 1]));
            v2 = veorq_u64(v2, load_q(p_bs + p4_ax[k + 2]));
            v3 = veorq_u64(v3, load_q(p_bs + p4_ax[k + 3]));
        }
        uint64x2_t v = veorq_u64(veorq_u64(v0, v1), veorq_u64(v2, v3));
        for (; k < end; ++k) v = veorq_u64(v, load_q(p_bs + p4_ax[k]));
        store_q(g_bs + p4_ij[idx].ij0, v);
        store_q(g_bs + p4_ij[idx].ij1, v);
    }
#elif XDEM_X86_SIMD
    const __m128i zero = _mm_setzero_si128();
    for (size_t j = 0; j < r_dim; ++j) {
        size_t k = sj_off[j];
        const size_t end = sj_off[j + 1];
        __m128i d0_0 = zero, d1_0 = zero, d0_1 = zero, d1_1 = zero;
        __m128i d0_2 = zero, d1_2 = zero, d0_3 = zero, d1_3 = zero;
        __m128i u0 = zero, u1 = zero, z0 = zero, z1 = zero;
        for (; k + 4 <= end; k += 4) {
            const size_t a0 = sj_ax[k], a1 = sj_ax[k + 1], a2 = sj_ax[k + 2], a3 = sj_ax[k + 3];
            const __m128i x0 = load_x(p_bs + a0), x1 = load_x(p_bs + a1);
            const __m128i x2 = load_x(p_bs + a2), x3 = load_x(p_bs + a3);
            d1_0 = _mm_xor_si128(d1_0, _mm_and_si128(d0_0, x0)); d0_0 = _mm_xor_si128(d0_0, x0);
            d1_1 = _mm_xor_si128(d1_1, _mm_and_si128(d0_1, x1)); d0_1 = _mm_xor_si128(d0_1, x1);
            d1_2 = _mm_xor_si128(d1_2, _mm_and_si128(d0_2, x2)); d0_2 = _mm_xor_si128(d0_2, x2);
            d1_3 = _mm_xor_si128(d1_3, _mm_and_si128(d0_3, x3)); d0_3 = _mm_xor_si128(d0_3, x3);
            u0 = _mm_or_si128(u0, _mm_or_si128(x0, x1));
            u1 = _mm_or_si128(u1, _mm_or_si128(x2, x3));
            const __m128i y0 = load_x(h_bs + a0), y1 = load_x(h_bs + a1);
            const __m128i y2 = load_x(h_bs + a2), y3 = load_x(h_bs + a3);
            z0 = _mm_xor_si128(z0, _mm_xor_si128(y0, y1));
            z1 = _mm_xor_si128(z1, _mm_xor_si128(y2, y3));
        }
        const __m128i s01 = _mm_xor_si128(d0_0, d0_1);
        const __m128i c01 = _mm_xor_si128(_mm_xor_si128(d1_0, d1_1), _mm_and_si128(d0_0, d0_1));
        const __m128i s23 = _mm_xor_si128(d0_2, d0_3);
        const __m128i c23 = _mm_xor_si128(_mm_xor_si128(d1_2, d1_3), _mm_and_si128(d0_2, d0_3));
        __m128i d0 = _mm_xor_si128(s01, s23);
        __m128i d1 = _mm_xor_si128(_mm_xor_si128(c01, c23), _mm_and_si128(s01, s23));
        __m128i u = _mm_or_si128(u0, u1);
        __m128i z = _mm_xor_si128(z0, z1);
        for (; k < end; ++k) {
            const size_t a = sj_ax[k];
            const __m128i x = load_x(p_bs + a);
            d1 = _mm_xor_si128(d1, _mm_and_si128(d0, x));
            d0 = _mm_xor_si128(d0, x);
            u = _mm_or_si128(u, x);
            z = _mm_xor_si128(z, load_x(h_bs + a));
        }
        store_x(g_bs + j * r_dim + j, d0);
        store_x(d1_bs + j, d1);
        store_x(u_bs + j, u);
        store_x(zg_bs + j, z);

        size_t bk = bb_off[j];
        const size_t bend = bb_off[j + 1];
        __m128i l0 = zero, l1 = zero;
        for (; bk + 2 <= bend; bk += 2) {
            l0 = _mm_xor_si128(l0, load_x(p_bs + bb_ax[bk]));
            l1 = _mm_xor_si128(l1, load_x(p_bs + bb_ax[bk + 1]));
        }
        __m128i lin = _mm_xor_si128(l0, l1);
        if (bk < bend) lin = _mm_xor_si128(lin, load_x(p_bs + bb_ax[bk]));
        store_x(lin_bs + j, lin);
    }
    for (size_t i = 0; i < n1; ++i) {
        const __m128i v = load_x(p_bs + p1[i].a0);
        store_x(g_bs + p1[i].ij0, v);
        store_x(g_bs + p1[i].ij1, v);
    }
    for (size_t i = 0; i < n2; ++i) {
        const __m128i v = _mm_xor_si128(load_x(p_bs + p2[i].a0), load_x(p_bs + p2[i].a1));
        store_x(g_bs + p2[i].ij0, v);
        store_x(g_bs + p2[i].ij1, v);
    }
    for (size_t i = 0; i < n3; ++i) {
        const __m128i v = _mm_xor_si128(_mm_xor_si128(load_x(p_bs + p3[i].a0), load_x(p_bs + p3[i].a1)),
                                        load_x(p_bs + p3[i].a2));
        store_x(g_bs + p3[i].ij0, v);
        store_x(g_bs + p3[i].ij1, v);
    }
    for (size_t idx = 0; idx < n4; ++idx) {
        size_t k = p4_off[idx];
        const size_t end = p4_off[idx + 1];
        __m128i v0 = load_x(p_bs + p4_ax[k]);
        __m128i v1 = load_x(p_bs + p4_ax[k + 1]);
        __m128i v2 = load_x(p_bs + p4_ax[k + 2]);
        __m128i v3 = load_x(p_bs + p4_ax[k + 3]);
        for (k += 4; k + 4 <= end; k += 4) {
            v0 = _mm_xor_si128(v0, load_x(p_bs + p4_ax[k]));
            v1 = _mm_xor_si128(v1, load_x(p_bs + p4_ax[k + 1]));
            v2 = _mm_xor_si128(v2, load_x(p_bs + p4_ax[k + 2]));
            v3 = _mm_xor_si128(v3, load_x(p_bs + p4_ax[k + 3]));
        }
        __m128i v = _mm_xor_si128(_mm_xor_si128(v0, v1), _mm_xor_si128(v2, v3));
        for (; k < end; ++k) v = _mm_xor_si128(v, load_x(p_bs + p4_ax[k]));
        store_x(g_bs + p4_ij[idx].ij0, v);
        store_x(g_bs + p4_ij[idx].ij1, v);
    }
#else
    for (size_t j = 0; j < r_dim; ++j) {
        u128 d0 = 0, d1 = 0, u = 0, z = 0;
        for (size_t k = sj_off[j], end = sj_off[j + 1]; k < end; ++k) {
            const size_t a = sj_ax[k];
            const u128 x = p_bs[a];
            d1 ^= d0 & x;
            d0 ^= x;
            u |= x;
            z ^= h_bs[a];
        }
        g_bs[j * r_dim + j] = d0;
        d1_bs[j] = d1;
        u_bs[j] = u;
        zg_bs[j] = z;
        u128 lin = 0;
        for (size_t bk = bb_off[j], bend = bb_off[j + 1]; bk < bend; ++bk) lin ^= p_bs[bb_ax[bk]];
        lin_bs[j] = lin;
    }
    for (size_t i = 0; i < n1; ++i) {
        const u128 v = p_bs[p1[i].a0];
        g_bs[p1[i].ij0] = v;
        g_bs[p1[i].ij1] = v;
    }
    for (size_t i = 0; i < n2; ++i) {
        const u128 v = p_bs[p2[i].a0] ^ p_bs[p2[i].a1];
        g_bs[p2[i].ij0] = v;
        g_bs[p2[i].ij1] = v;
    }
    for (size_t i = 0; i < n3; ++i) {
        const u128 v = p_bs[p3[i].a0] ^ p_bs[p3[i].a1] ^ p_bs[p3[i].a2];
        g_bs[p3[i].ij0] = v;
        g_bs[p3[i].ij1] = v;
    }
    for (size_t idx = 0; idx < n4; ++idx) {
        u128 v = 0;
        for (size_t k = p4_off[idx], end = p4_off[idx + 1]; k < end; ++k) v ^= p_bs[p4_ax[k]];
        g_bs[p4_ij[idx].ij0] = v;
        g_bs[p4_ij[idx].ij1] = v;
    }
#endif
}

template <class P1, class P2, class P3, class P4IJ>
inline void build_g64_bitsliced128(size_t wa, size_t wa_stride, size_t r_dim, const uint64_t* plo_batch,
                                   const uint64_t* phi_batch, const uint32_t* sj_off, const uint16_t* sj_ax,
                                   const uint32_t* bb_off, const uint16_t* bb_ax, const P1* p1, size_t n1,
                                   const P2* p2, size_t n2, const P3* p3, size_t n3, const P4IJ* p4_ij, size_t n4,
                                   const uint32_t* p4_off, const uint16_t* p4_ax, const uint16_t* row_blk_mask,
                                   u128* p_bs, u128* h_bs, u128* g_bs, uint64_t* col_batch, size_t col_stride,
                                   uint64_t* d1_out, uint64_t* lin_out, uint64_t* u_out, uint64_t* zhi_out) noexcept {
    alignas(16) u128 zg_bs[64] = {}, d1_bs[64] = {}, lin_bs[64] = {}, u_bs[64] = {};
    build_g_bitsliced128_core(wa, wa_stride, r_dim, plo_batch, phi_batch, sj_off, sj_ax, bb_off, bb_ax, p1, n1, p2, n2,
                              p3, n3, p4_ij, n4, p4_off, p4_ax, p_bs, h_bs, g_bs, zg_bs, d1_bs, lin_bs, u_bs);
    transpose_mx128_to_128x64(zg_bs, r_dim, 0xFFu, zhi_out, 1);
    transpose_mx128_to_128x64(d1_bs, r_dim, 0xFFu, d1_out, 1);
    transpose_mx128_to_128x64(lin_bs, r_dim, 0xFFu, lin_out, 1);
    transpose_mx128_to_128x64(u_bs, r_dim, 0xFFu, u_out, 1);
    // 8-row L1-resident cache-line tiling (8 KiB stack tile -> contiguous 64 B writes per shot).
    alignas(64) uint64_t tile[8 * 128];
    for (size_t i0 = 0; i0 < r_dim;) {
        const size_t cnt = std::min<size_t>(r_dim - i0, 8);
        for (size_t bi = 0; bi < cnt; ++bi)
            transpose_mx128_to_128x64(g_bs + (i0 + bi) * r_dim, r_dim, (uint8_t)row_blk_mask[i0 + bi], tile + bi, 8);
        for (size_t s = 0; s < 128; ++s)
            std::memcpy(col_batch + s * col_stride + i0, tile + s * 8, cnt * sizeof(uint64_t));
        i0 += cnt;
    }
}

template <class P1, class P2, class P3, class P4IJ>
inline void build_g128_bitsliced128(size_t wa, size_t wa_stride, size_t r_dim, const uint64_t* plo_batch,
                                    const uint64_t* phi_batch, const uint32_t* sj_off, const uint16_t* sj_ax,
                                    const uint32_t* bb_off, const uint16_t* bb_ax, const P1* p1, size_t n1,
                                    const P2* p2, size_t n2, const P3* p3, size_t n3, const P4IJ* p4_ij, size_t n4,
                                    const uint32_t* p4_off, const uint16_t* p4_ax, const uint16_t* row_blk_mask,
                                    u128* p_bs, u128* h_bs, u128* g_bs, u128* col_batch, size_t col_stride,
                                    u128* d1_out, u128* lin_out, u128* u_out, u128* zg_out) noexcept {
    alignas(16) u128 zg_bs[128] = {}, d1_bs[128] = {}, lin_bs[128] = {}, u_bs[128] = {};
    build_g_bitsliced128_core(wa, wa_stride, r_dim, plo_batch, phi_batch, sj_off, sj_ax, bb_off, bb_ax, p1, n1, p2, n2,
                              p3, n3, p4_ij, n4, p4_off, p4_ax, p_bs, h_bs, g_bs, zg_bs, d1_bs, lin_bs, u_bs);
    transpose_mx128_to_128x128(zg_bs, r_dim, 0xFFFFu, zg_out, 1);
    transpose_mx128_to_128x128(d1_bs, r_dim, 0xFFFFu, d1_out, 1);
    transpose_mx128_to_128x128(lin_bs, r_dim, 0xFFFFu, lin_out, 1);
    transpose_mx128_to_128x128(u_bs, r_dim, 0xFFFFu, u_out, 1);
    // 8-row L1-resident cache-line tiling (16 KiB stack tile -> contiguous 128 B writes per shot).
    alignas(64) u128 tile[8 * 128];
    for (size_t i0 = 0; i0 < r_dim;) {
        const size_t cnt = std::min<size_t>(r_dim - i0, 8);
        for (size_t bi = 0; bi < cnt; ++bi)
            transpose_mx128_to_128x128(g_bs + (i0 + bi) * r_dim, r_dim, row_blk_mask[i0 + bi], tile + bi, 8);
        for (size_t s = 0; s < 128; ++s)
            std::memcpy(col_batch + s * col_stride + i0, tile + s * 8, cnt * sizeof(u128));
        i0 += cnt;
    }
}
#endif   // __SIZEOF_INT128__

// Fully reduced RREF (pivot = highest bit, rows by descending pivot) of `rows` (each nw words), in place.
void rref_desc(std::vector<std::vector<uint64_t>>& rows, int nw, std::vector<int>& piv) {
    std::vector<std::vector<uint64_t>> B;
    std::vector<int> P;
    for (auto& v : rows) {
        for (size_t i = 0; i < B.size(); ++i)
            if ((v[(size_t)P[i] >> 6] >> (P[i] & 63)) & 1ull)
                for (int w = 0; w < nw; ++w) v[(size_t)w] ^= B[i][(size_t)w];
        const int p = highest(v.data(), nw);
        if (p < 0) continue;
        for (size_t i = 0; i < B.size(); ++i)
            if ((B[i][(size_t)p >> 6] >> (p & 63)) & 1ull)
                for (int w = 0; w < nw; ++w) B[i][(size_t)w] ^= v[(size_t)w];
        B.push_back(v);
        P.push_back(p);
    }
    std::vector<size_t> ord(B.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return P[a] > P[b]; });
    rows.clear();
    piv.clear();
    for (size_t i : ord) {
        rows.push_back(std::move(B[i]));
        piv.push_back(P[i]);
    }
}

// A shot's fired ids (or extended-record offsets, increasing with the id) into ascending (file) order: branchless
// sorting networks for len <= 8, hybrid 8-network + insertion sort for 9..32, std::sort above 32.
template <class V>
inline void cswap_ids(V* p, size_t i, size_t j) noexcept {
    const V a = p[i], b = p[j];
    p[i] = a < b ? a : b;
    p[j] = a < b ? b : a;
}
template <class V>
inline void sort_net4(V* p) noexcept {
    cswap_ids(p, 0, 1); cswap_ids(p, 2, 3);
    cswap_ids(p, 0, 2); cswap_ids(p, 1, 3);
    cswap_ids(p, 1, 2);
}
template <class V>
inline void sort_net8(V* p) noexcept {
    cswap_ids(p, 0, 1); cswap_ids(p, 2, 3); cswap_ids(p, 4, 5); cswap_ids(p, 6, 7);
    cswap_ids(p, 0, 2); cswap_ids(p, 1, 3); cswap_ids(p, 4, 6); cswap_ids(p, 5, 7);
    cswap_ids(p, 1, 2); cswap_ids(p, 5, 6);
    cswap_ids(p, 0, 4); cswap_ids(p, 1, 5); cswap_ids(p, 2, 6); cswap_ids(p, 3, 7);
    cswap_ids(p, 2, 4); cswap_ids(p, 3, 5);
    cswap_ids(p, 1, 2); cswap_ids(p, 3, 4); cswap_ids(p, 5, 6);
}
template <class V>
inline void sort_ids(V* v, uint32_t len) {
    switch (len) {
        case 0:
        case 1: return;
        case 2: cswap_ids(v, 0, 1); return;
        case 3: cswap_ids(v, 0, 1); cswap_ids(v, 1, 2); cswap_ids(v, 0, 1); return;
        case 4: sort_net4(v); return;
        case 5:
            cswap_ids(v, 0, 1); cswap_ids(v, 3, 4);
            cswap_ids(v, 2, 4); cswap_ids(v, 2, 3);
            cswap_ids(v, 1, 4); cswap_ids(v, 0, 3);
            cswap_ids(v, 0, 2); cswap_ids(v, 1, 3);
            cswap_ids(v, 1, 2);
            return;
        case 6:
            cswap_ids(v, 1, 2); cswap_ids(v, 4, 5);
            cswap_ids(v, 0, 2); cswap_ids(v, 3, 5);
            cswap_ids(v, 0, 1); cswap_ids(v, 3, 4);
            cswap_ids(v, 2, 5); cswap_ids(v, 0, 3);
            cswap_ids(v, 1, 4); cswap_ids(v, 2, 4);
            cswap_ids(v, 1, 3); cswap_ids(v, 2, 3);
            return;
        case 7:
            cswap_ids(v, 1, 2); cswap_ids(v, 3, 4); cswap_ids(v, 5, 6);
            cswap_ids(v, 0, 2); cswap_ids(v, 3, 5); cswap_ids(v, 4, 6);
            cswap_ids(v, 0, 1); cswap_ids(v, 4, 5); cswap_ids(v, 2, 6);
            cswap_ids(v, 0, 4); cswap_ids(v, 1, 5);
            cswap_ids(v, 0, 3); cswap_ids(v, 2, 5);
            cswap_ids(v, 1, 3); cswap_ids(v, 2, 4);
            cswap_ids(v, 2, 3);
            return;
        case 8: sort_net8(v); return;
        default:
            if (len <= 32) {
                sort_net8(v);
                for (uint32_t i = 8; i < len; ++i) {
                    const V key = v[i];
                    uint32_t j = i;
                    while (j > 0 && v[j - 1] > key) {
                        v[j] = v[j - 1];
                        --j;
                    }
                    v[j] = key;
                }
            } else {
                std::sort(v, v + len);
            }
            return;
    }
}

// The scorer's two refusals, shared by its one-word and multiword loops (same exception, same text on both).
[[noreturn]] void refuse_score_id(int id, size_t s) {
    throw std::out_of_range("XdemSampler.score: cspace id " + std::to_string(id) + " at shot " + std::to_string(s) +
                            " is not in this sampler's table");
}
[[noreturn]] void refuse_score_flip() { throw std::invalid_argument("XdemSampler.score: flips must be 0 or 1"); }

// GSL: the kernel and the W phase of a law in graph-state form, shared by post_fast / post_multi (the per-shot law)
// and the optimal correction's law of [T, K]. The law matrix's columns col_j (j < R) hold, in their R low bits, row j
// of the symmetric G = sum_{items} t t^T (kappa in image coordinates), above them the completing gauge part; its
// kernel is the law's W. The columns are eliminated in a fixed order, each reduced by the pivot owning the lowest
// pivot bit it holds until it holds none (an XOR adds bits above that bit only): the residual and the combination are
// the unique ones of the sequential reduction, so the kernel basis sigma_q (Kt[j] bit q = sigma_q[j], depj[q] = its
// dependent column) is the old mask-select one. The W phase of sigma, |{items : t.sigma odd}| / 2 + lin.sigma (mod 2)
// with |{...}| = sum_{i in sigma} d_i + 2 sum_{i < j in sigma} G_ij (mod 4) (d_i = |{items : t bit i}|; d1 its 2-bit
// plane, G_ii = its 1-bit plane): X = 2 |sigma & d1| + sum_{i in sigma} |G_i & sigma|, f = X / 2 + lin.sigma, taken as
// each kernel vector appears; omega gets bit depj[q] when f(sigma_q) = 1.
struct Law1 {   // one word per vector
    uint64_t Kt[64], omega;
    int depj[64], npv, nker, npvD;   // npvD: the pivots among the columns below `split`
};
inline void law_kernel1(const uint64_t* col, int R, int split, uint64_t d1, uint64_t lin, Law1& L) {
    uint64_t pv_vec[64], pv_cmb[64], pmask = 0;
    int pidx[64];
    L.npv = L.nker = L.npvD = 0;
    L.omega = 0;
    for (int j = 0; j < R; ++j) L.Kt[j] = 0;
    for (int j = 0; j < R; ++j) {
        if (j == split) L.npvD = L.npv;
        uint64_t v = col[j], c = 1ull << j;
        for (uint64_t h; (h = v & pmask) != 0;) {
            const int q = pidx[__builtin_ctzll(h)];
            v ^= pv_vec[q];
            c ^= pv_cmb[q];
        }
        if (v) {
            pv_vec[L.npv] = v;
            pv_cmb[L.npv] = c;
            pidx[__builtin_ctzll(v)] = L.npv;
            pmask |= v & (0 - v);
            ++L.npv;
            continue;
        }
        for (uint64_t cc = c; cc; cc &= cc - 1) L.Kt[__builtin_ctzll(cc)] |= 1ull << L.nker;
        unsigned X = 2u * (unsigned)__builtin_popcountll(c & d1);
        for (uint64_t y = c; y; y &= y - 1) X += (unsigned)__builtin_popcountll(col[__builtin_ctzll(y)] & c);
        if (((X >> 1) ^ (unsigned)__builtin_parityll(c & lin)) & 1u) L.omega |= 1ull << j;
        L.depj[L.nker++] = j;
    }
}
// cw words per vector (NW > 0: cw = NW); columns R - 1 .. 0 when desc, else 0 .. R - 1; pcol[i] = pivot i's column.
// Scratch: tv, tc, pmk (cw words), pvv, pvc (R x cw), pidx (64 cw), sw (cw). Kt (R x cw) is cleared here; om (cw
// words) gets the phase bits XOR-ed in.
template <int NW>
inline void law_kernelw(int cw_rt, int R, bool desc, const uint64_t* col, const uint64_t* d1, const uint64_t* lin,
                        uint64_t* tv, uint64_t* tc, uint64_t* pmk, uint64_t* pvv, uint64_t* pvc, int* pidx, int* sw,
                        uint64_t* Kt, int* depj, int* pcol, int& npv, int& nker, uint64_t* om) {
    const int cw = NW ? NW : cw_rt;
    npv = nker = 0;
    std::fill(Kt, Kt + (size_t)R * cw, 0ull);
    for (int q = 0; q < cw; ++q) pmk[q] = 0;
    for (int s = 0; s < R; ++s) {
        const int j = desc ? R - 1 - s : s;
        std::copy(col + (size_t)j * cw, col + (size_t)(j + 1) * cw, tv);
        for (int q = 0; q < cw; ++q) tc[q] = 0;
        tc[j >> 6] = 1ull << (j & 63);
        for (int u = 0; u < cw;) {   // the lowest pivot bit tv holds (words below u hold none)
            const uint64_t h = tv[u] & pmk[u];
            if (!h) {
                ++u;
                continue;
            }
            const int q = pidx[u * 64 + __builtin_ctzll(h)];
            const uint64_t* pv = pvv + (size_t)q * cw;
            const uint64_t* pc = pvc + (size_t)q * cw;
            for (int w = 0; w < cw; ++w) {
                tv[w] ^= pv[w];
                tc[w] ^= pc[w];
            }
        }
        int lw = -1;
        for (int q = 0; q < cw && lw < 0; ++q)
            if (tv[q]) lw = q;
        if (lw >= 0) {
            std::copy(tv, tv + cw, pvv + (size_t)npv * cw);
            std::copy(tc, tc + cw, pvc + (size_t)npv * cw);
            pidx[lw * 64 + __builtin_ctzll(tv[lw])] = npv;
            pmk[lw] |= tv[lw] & (0 - tv[lw]);
            pcol[npv++] = j;
            continue;
        }
        unsigned X = 0, L = 0;
        int ns = 0;   // sw <- the words sigma (tc) occupies: |G_i & sigma| reads only those
        for (int u = 0; u < cw; ++u) {
            if (!tc[u]) continue;
            sw[ns++] = u;
            X += 2u * (unsigned)__builtin_popcountll(tc[u] & d1[u]);
            L += (unsigned)__builtin_popcountll(tc[u] & lin[u]);
        }
        for (int a = 0; a < ns; ++a) {
            const int u = sw[a];
            for (uint64_t y = tc[u]; y; y &= y - 1) {
                const size_t i = (size_t)(u * 64 + __builtin_ctzll(y));
                Kt[i * cw + (size_t)(nker >> 6)] |= 1ull << (nker & 63);
                const uint64_t* g = col + i * cw;
                for (int b = 0; b < ns; ++b) X += (unsigned)__builtin_popcountll(g[sw[b]] & tc[sw[b]]);
            }
        }
        if (((X >> 1) ^ L) & 1u) om[j >> 6] ^= 1ull << (j & 63);
        depj[nker++] = j;
    }
}

// Sparse zero-Kt right-looking multi-word kernel + mod-4 carry-save W-phase solver (cw >= 3 hot path).
// Iterates only active columns in u_nz (descending), skipping structurally zero columns in O(1),
// emitting ker_tc[0..nker_nz) directly instead of scattering an R x CW Kt matrix. s1: cw words of scratch (the W phase's
// carry plane; the caller's slot scratch, so no allocation per shot at any cw: review M5).
template <int NW>
inline void law_kernelw_sparse(int cw_rt, uint64_t* u_nz, const uint64_t* col, const uint64_t* d1,
                               const uint64_t* lin, uint64_t* tv, uint64_t* tc, uint64_t* s1, uint64_t* pmk,
                               uint64_t* pvv, uint64_t* pvc, int* pidx, uint64_t* ker_tc, int* depj_nz, int* pcol,
                               int& npv_out, int& nker_out, uint64_t* om) {
    const int cw = NW ? NW : cw_rt;
    for (int q = 0; q < cw; ++q) pmk[q] = 0;
    int npv = 0, nker_nz = 0;
    for (int uw = cw; uw-- > 0;) {
        for (uint64_t um = u_nz[uw]; um;) {
            const int b = 63 - __builtin_clzll(um);
            const uint64_t bit_u = 1ull << b;
            um ^= bit_u;
            const int j = uw * 64 + b;
            const uint64_t* cj = col + (size_t)j * (size_t)cw;
            uint64_t nz = 0;
            for (int w = 0; w < cw; ++w) {
                const uint64_t v = cj[w];
                tv[w] = v;
                tc[w] = 0;
                nz |= v;
            }
            if (!nz) {
                u_nz[uw] ^= bit_u;
                if (((d1[uw] ^ lin[uw]) >> b) & 1ull) om[uw] ^= bit_u;
                continue;
            }
            tc[uw] = bit_u;
            for (int u = 0; u < cw;) {
                const uint64_t h = tv[u] & pmk[u];
                if (!h) {
                    ++u;
                    continue;
                }
                const int q = pidx[u * 64 + __builtin_ctzll(h)];
                const uint64_t* pv = pvv + (size_t)q * (size_t)cw;
                const uint64_t* pc = pvc + (size_t)q * (size_t)cw;
                for (int w = 0; w < cw; ++w) {
                    tv[w] ^= pv[w];
                    tc[w] ^= pc[w];
                }
            }
            int lw = -1;
            for (int q = 0; q < cw && lw < 0; ++q)
                if (tv[q]) lw = q;
            if (lw >= 0) {
                uint64_t* dst_v = pvv + (size_t)npv * (size_t)cw;
                uint64_t* dst_c = pvc + (size_t)npv * (size_t)cw;
                for (int w = 0; w < cw; ++w) {
                    dst_v[w] = tv[w];
                    dst_c[w] = tc[w];
                }
                const uint64_t tw = tv[lw];
                pidx[lw * 64 + __builtin_ctzll(tw)] = npv;
                pmk[lw] |= tw & (0ull - tw);
                pcol[npv++] = j;
                continue;
            }
            // Kernel vector: emit ker_tc[nker_nz] and evaluate W-phase via mod-4 carry-save (reuse zeroed tv as s0).
            uint64_t* dst_k = ker_tc + (size_t)nker_nz * (size_t)cw;
            for (int w = 0; w < cw; ++w) {
                dst_k[w] = tc[w];
                s1[w] = 0;
            }
            for (int u = 0; u < cw; ++u) {
                for (uint64_t y = tc[u]; y; y &= y - 1) {
                    const size_t i = (size_t)(u * 64 + __builtin_ctzll(y));
                    const uint64_t* g = col + i * (size_t)cw;
                    for (int w = 0; w < cw; ++w) {
                        const uint64_t v = g[w];
                        const uint64_t s0w = tv[w];
                        s1[w] ^= s0w & v;
                        tv[w] = s0w ^ v;
                    }
                }
            }
            unsigned par = 0;
            for (int w = 0; w < cw; ++w) par ^= (unsigned)__builtin_popcountll((s1[w] ^ d1[w] ^ lin[w]) & tc[w]);
            if (par & 1u) om[uw] ^= bit_u;
            depj_nz[nker_nz++] = j;
        }
    }
    npv_out = npv;
    nker_out = nker_nz;
}

// GSL: the completing gauge coordinates S of the image coordinates (image_kappa, k_fast_rebase). Generators g in
// [0, n) of a space V of kappa vectors (kw words) with image coordinates t = L kappa over a basis beta (tb + g * bw, bw
// words); creator[j] (j < R) = a generator whose tb has highest bit j. Then kappa -> (t | kappa restricted to S) is
// injective on V iff S is injective on N = V & ker L. The creators are an echelon (pivot = highest bit) with no
// reduction; every other generator reduces to t = 0 on them, carrying kappa (kap(g, x): x ^= generator g's kappa),
// and leaves a residual in N; these span N. S (ascending) = the pivots (lowest bits) of a pivot-indexed echelon of the
// residuals (a nonzero vector of N holds the lowest pivot of the rows it combines); maxS >= dim N bounds it (the pass
// stops there).
template <class Kap>
std::vector<int> gauge_completion(int n, const uint64_t* tb, size_t bw, size_t kw, const std::vector<int>& creator,
                                  int maxS, Kap&& kap) {
    std::vector<int> S;
    if (maxS <= 0) return S;
    std::vector<uint8_t> made((size_t)n, 0);
    for (int g : creator) made[(size_t)g] = 1;
    std::vector<uint64_t> wb((size_t)maxS * kw + bw + 2 * kw, 0);
    uint64_t* e3 = wb.data();
    uint64_t* vt = e3 + (size_t)maxS * kw;
    uint64_t* x = vt + bw;
    uint64_t* m3 = x + kw;
    std::vector<int> p3(64 * kw);
    int n3 = 0;
    for (int g = 0; g < n && n3 < maxS; ++g) {
        if (made[(size_t)g]) continue;
        std::copy(tb + (size_t)g * bw, tb + (size_t)(g + 1) * bw, vt);
        std::fill(x, x + kw, 0ull);
        kap(g, x);
        for (size_t u = bw; u-- > 0;)   // t by the creators (the highest bit held; words above u hold none)
            while (vt[u]) {
                const int c = creator[u * 64 + 63 - (size_t)__builtin_clzll(vt[u])];
                const uint64_t* tc = tb + (size_t)c * bw;
                for (size_t q = 0; q <= u; ++q) vt[q] ^= tc[q];
                kap(c, x);
            }
        for (size_t q = 0; q < kw;) {   // x in N by the echelon (the lowest pivot bit held)
            const uint64_t h = x[q] & m3[q];
            if (!h) {
                ++q;
                continue;
            }
            const uint64_t* row = e3 + (size_t)p3[q * 64 + (size_t)__builtin_ctzll(h)] * kw;
            for (size_t z = 0; z < kw; ++z) x[z] ^= row[z];
        }
        size_t u = 0;
        while (u < kw && !x[u]) ++u;
        if (u == kw) continue;
        const int p = (int)(u * 64) + __builtin_ctzll(x[u]);
        p3[(size_t)p] = n3;
        m3[u] |= x[u] & (0 - x[u]);
        std::copy(x, x + kw, e3 + (size_t)n3++ * kw);
        S.push_back(p);
    }
    std::sort(S.begin(), S.end());
    return S;
}

// kappa'' = (t | kappa restricted to S) for an ascending S, as a word gather: mask[u] = S's bits in kappa word u,
// off[u] = the output bit of its first one (R + the S members below word u). Uses PextPlan for branchless O(1)
// bit-compression on non-BMI2 CPUs.
struct GaugeSelect {
    std::vector<PextPlan> plans;
    std::vector<size_t> off;
    GaugeSelect(const std::vector<int>& S, size_t kw, int R) : plans(kw), off(kw, 0) {
        std::vector<uint64_t> mask(kw, 0);
        for (int g : S) mask[(size_t)g >> 6] |= 1ull << (g & 63);
        size_t o = (size_t)R;
        for (size_t u = 0; u < kw; ++u) {
            plans[u] = PextPlan::make(mask[u]);
            off[u] = o;
            o += (size_t)__builtin_popcountll(mask[u]);
        }
    }
    // out (ow words) <- t (tw words), then the selected bits of kappa (kw words)
    void operator()(const uint64_t* t, size_t tw, const uint64_t* kappa, size_t kw, uint64_t* out, size_t ow) const {
        std::fill(out, out + ow, 0ull);
        std::copy(t, t + tw, out);
        for (size_t u = 0; u < kw && u < plans.size(); ++u) {
            if (!plans[u].mask) continue;
            const uint64_t g = plans[u].apply(kappa[u]);
            const size_t b = off[u], w = b >> 6, sh = b & 63;
            out[w] |= g << sh;
            if (sh && (g >> (64 - sh))) out[w + 1] |= g >> (64 - sh);
        }
    }
};

// Packed 64-bit C-table open-addressing slot: upper 32 bits = hash tag, lower 32 bits = id.
// Empty sentinel UINT64_MAX never collides with any valid id < 2^31.
constexpr uint64_t kCSlotEmpty = UINT64_MAX;
constexpr uint64_t kCSlotTagMask = 0xFFFFFFFF00000000ull;
inline uint64_t pack_cslot(uint64_t h, int32_t id) noexcept {
    return (h & kCSlotTagMask) | (uint64_t)(uint32_t)id;
}
inline int32_t cslot_id(uint64_t entry) noexcept { return (int32_t)(uint32_t)entry; }

// Maximum byte size for build_multi's byte lookup table gtab_; larger files fall back to gbasis_ (rho_ * WF_ words).
constexpr size_t kGtabMaxBytes = size_t(16) << 20;

}  // namespace

// Persistent scoped worker pool owned by XdemSampler: caller executes worker 0 immediately (zero wakeup latency),
// and nt - 1 warm background workers execute 1..nt-1. Preserves exact concurrent participation required by
// run_blocks()'s fixed-count fired barrier.
// Fork safety (rs-audit T2, REVIEW-C I1): a child process made by fork() has none of the parent's workers, and the
// parent's mutex / condition variable may hold waiters that never existed in the child (glibc's
// pthread_cond_destroy then waits forever; joining or destroying the parent's std::thread handles hangs or
// terminates). So all the shared state lives in a heap Core tagged with the creating process's pid: in another
// process, execute() abandons that Core (leaked on purpose, never touched again) and starts a fresh one, and the
// destructor leaves it alone. The same rule as the process-wide ThreadPool (thread_pool.cpp).
struct XdemSampler::WorkerPool {
    struct Core {
        std::mutex mu;
        std::condition_variable cv;
        uint64_t gen = 0;
        int active = 0;
        int done = 0;
        bool shutdown = false;
        void (*fn)(const void*, int) = nullptr;
        const void* ctx = nullptr;
        std::exception_ptr worker_err;
        std::vector<std::thread> handles;
    };
    Core* c = new Core();              // owned in the creating process; abandoned (leaked) in a forked child
    long pid = (long)XDEM_GETPID();

    WorkerPool() = default;
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;
    ~WorkerPool() {
        if (pid != (long)XDEM_GETPID()) return;   // a forked child: the parent's Core is left untouched (see above)
        {
            std::lock_guard<std::mutex> lk(c->mu);
            c->shutdown = true;
        }
        c->cv.notify_all();
        for (auto& h : c->handles)
            if (h.joinable()) h.join();
        delete c;
    }

    // A forked child: abandon the parent's Core (its workers do not exist here) and start afresh.
    void renew_if_forked() {
        const long now = (long)XDEM_GETPID();
        if (pid == now) return;
        c = new Core();
        pid = now;
    }

    void ensure_workers(int need) {
        Core* const k = c;
        while ((int)k->handles.size() < need) {
            const int wid = (int)k->handles.size() + 1;
            k->handles.emplace_back([k, wid]() {
                uint64_t my_gen = 0;
                for (;;) {
                    void (*job_fn)(const void*, int) = nullptr;
                    const void* job_ctx = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(k->mu);
                        k->cv.wait(lk, [&] { return k->gen != my_gen || k->shutdown; });
                        if (k->shutdown) return;
                        my_gen = k->gen;
                        if (wid <= k->active) {
                            job_fn = k->fn;
                            job_ctx = k->ctx;
                        }
                    }
                    if (job_fn) {
                        std::exception_ptr e;
                        try {
                            job_fn(job_ctx, wid);
                        } catch (...) {
                            e = std::current_exception();
                        }
                        std::lock_guard<std::mutex> lk(k->mu);
                        if (e && !k->worker_err) k->worker_err = e;
                        if (++k->done == k->active) k->cv.notify_all();
                    }
                }
            });
        }
    }

    template <class Fn>
    void execute(int nt, const Fn& f) {
        if (nt <= 1) {
            f(0);
            return;
        }
        renew_if_forked();
        Core* const k = c;
        const int workers = nt - 1;
        ensure_workers(workers);
        {
            std::lock_guard<std::mutex> lk(k->mu);
            k->fn = [](const void* p, int wid) { (*static_cast<const Fn*>(p))(wid); };
            k->ctx = &f;
            k->worker_err = nullptr;
            k->active = workers;
            k->done = 0;
            ++k->gen;
        }
        k->cv.notify_all();
        std::exception_ptr err;
        {
            // Always wait for all workers before unwinding so &f never outlives worker dereferences.
            struct WaitGuard {
                Core* self;
                int workers;
                std::exception_ptr& out_err;
                ~WaitGuard() {
                    std::unique_lock<std::mutex> lk(self->mu);
                    self->cv.wait(lk, [&] { return self->done == workers; });
                    self->fn = nullptr;
                    self->ctx = nullptr;
                    if (!out_err && self->worker_err) out_err = self->worker_err;
                    self->worker_err = nullptr;
                }
            } wg{k, workers, err};
            try {
                f(0);
            } catch (...) {
                err = std::current_exception();
            }
        }
        if (err) std::rethrow_exception(err);
    }
};

void* huge_alloc(size_t bytes) {
    constexpr size_t kAlign = size_t(1) << 21;
    if (bytes > SIZE_MAX - (kAlign - 1)) throw std::bad_alloc();
    const size_t r = (bytes + kAlign - 1) / kAlign * kAlign;
    void* p = xdem_aligned_malloc(kAlign, r);
    if (!p) throw std::bad_alloc();
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    ::madvise(p, r, MADV_HUGEPAGE);   // advice only: a refusal changes nothing but the fault count
#endif
    return p;
}

void huge_free(void* p) noexcept { xdem_aligned_free(p); }

size_t XdemSampler::VecHash::operator()(const std::vector<uint64_t>& v) const noexcept {
    return (size_t)hash_words(v.data(), (int)v.size());
}

struct alignas(64) XdemSampler::ThreadState {   // own cache lines (see XdemLineAlloc)
    struct Entry {
        size_t data_off;   // q (WF words) then rank coin rows (WF words each), internal layout
        int rank;
        int tuid;
    };
    std::vector<uint64_t> buf;
    std::vector<int32_t> table;
    uint64_t mask = 0;
    std::vector<uint64_t> keys;   // entries * WA (odd-axis set bitmasks)
    std::vector<uint64_t> data;
    std::vector<Entry> entries;
    // Flat local C-space arena (SCF): keys in ckeys[ckoff[id]..ckoff[id+1]), values in cvals[cvoff[id]..cvoff[id+1])
    // when y_is_id_ == false on the fast path (when y_is_id_ or general path, ckeys holds the values directly).
    std::vector<uint64_t> ckeys, cvals, chash;
    std::vector<size_t> ckoff, cvoff;
    std::vector<uint64_t> cslot;
    size_t cmask = 0;
    std::vector<int> remap;        // local id -> global id (-1 = not yet merged)
    std::vector<uint32_t> stamp;   // local id -> last block (stamp_ctr) it appeared in
    uint32_t stamp_ctr = 0;
    size_t local_len() const noexcept { return chash.size(); }
    void reset_local_cspace() {
        ckeys.clear();
        cvals.clear();
        ckoff.assign(2, 0);
        cvoff.assign(2, 0);
        chash.assign(1, hash_c(nullptr, 0));
        cslot.assign(64, kCSlotEmpty);
        cmask = 63;
        cslot[chash[0] & cmask] = pack_cslot(chash[0], 0);
        remap.assign(1, 0);
        stamp.assign(1, 0);
    }
    uint64_t shots = 0, ext_shots = 0, coin_shots = 0, hits = 0, misses = 0, clears = 0;
    // per-shot scratch of compose_ext / resolve / post_fast: the composite's eta mod 4 as two bit planes over the
    // axes (WA words each; eta_a = 2 phi[a] + plo[a]), the dirty-word bitmap of the planes (bit w: word w may be
    // nonzero), the sign register sgn (bit a = parity of the earlier lines' tau on a); all zero between shots.
    XdemLineWords plo, phi, pdirty, sgn;
    XdemLineWords keybuf;
    std::vector<int, XdemLineAlloc<int>> odd;            // fast path: odd axes of the shot
    XdemLineWords ckey;              // fast path: the shot's C in canonical form (y-RREF, yW_ words per row)
    // general path, per-miss scratch of lookup() (reused buffers; no state carried between misses)
    Composed lcmp;
    LawScratch lsc;
    std::vector<uint64_t> lR, lv;
    std::vector<int> lP;
    // postselection: the span test's scratch (XdemSpanTest::words()), shots of the current call it rejected early
    std::vector<uint64_t> ps_scratch;
    uint64_t ps_early = 0;
    // the block's fired extended lines: the walk's (shot << 32 | record offset) pairs, then their per-shot CSR (sort_ext:
    // exo, epos; walk order, each shot's list sorted into file order where it is composed)
    std::vector<uint64_t> epair;
    std::vector<uint32_t> epos, exo, ecum;
    // fired lines (KEEP): the walk's (shot << 32 | line) pairs of the current block, its per-shot CSR scratch, and
    // the call's output so far from this slot (the ids, ascending per shot, blocks in this slot's order)
    std::vector<uint64_t> fpair;
    std::vector<uint32_t> fpos, fmulti;
    std::vector<int32_t> fsort;
    std::vector<uint32_t> fcnt;     // PS: per survivor, its end relative to its block's first id
    std::vector<int32_t, XdemUninitAlloc<int32_t>> fids;
    int64_t* foff = nullptr;        // !PS: the current block's rows of the call's offsets (row s + 1 of the block);
                                    // nullptr outside a call
    // law_of (post_fast<LAW>): the kernel basis of N_O (lkt[j] bit q = sigma_q[j]), rank N_O and its pivots among the
    // beta_D coordinates; law_dim's general-path echelon (detector-pivot rows of WF words, C rows of WO words)
    uint64_t lkt[64];
    int lnpv = 0, lnpvD = 0;
    std::vector<uint64_t> ldr, lcr, lq;
    std::vector<int> ldp, lcp;
    // score_lines' word scratch (beta_d_coords: WD + 1 words; law_has: WO + 1 words)
    std::vector<uint64_t> ld, lx;
    // score_lines' fast-path law memo (law_list), content-keyed by the composite's eta planes (lo then hi, 2 WA words):
    // the law is offset = flips ^ g(eta) and the kernel basis Kt(eta). Per entry: the key, g (WF words), Kt (rho words),
    // npv, npvD, kind. Cleared when full (bounded memory); never changes an output. Bypassed for the rest of a call
    // whose first 4096 lookups hit less than 1 in 4 (diverse composites: its upkeep would cost).
    std::vector<int32_t> mtab;
    uint64_t mmask = 0;
    std::vector<uint64_t> mkey, mg, mkt, mtmp;
    std::vector<int32_t> mnpv, mnpvD;
    std::vector<int8_t> mkind;
    uint64_t mhits = 0, mmiss = 0;
    bool mbypass = false;
    // Cached L-echelon for law_given (avoids O(rhoL^2) Gaussian elimination per shot)
    int l_memo_id = -1;
    bool l_ech_ok = false;
    uint64_t l_ech_pmask = 0;
    uint64_t l_ech_pv[64] = {}, l_ech_pc[64] = {};
    int l_ech_pidx[64] = {};
    std::vector<uint8_t> m_lech_ok, m_lech_np;
    std::vector<uint64_t> m_lech_pmask, m_lech_pv, m_lech_pc;
    std::vector<size_t> m_lech_off;
    // Multi-word cached L-echelon (dedicated buffers, never aliased with lrw)
    bool l_ech_w_valid = false;
    std::vector<uint64_t> lech_pm, lech_lv, lech_lc;
    std::vector<int> lech_pidx;
    // Per-thread r2b_k scratch (enables multi-threaded score_lines)
    std::vector<uint64_t> k_lo, k_hi, k_sg, k_dm;
    // post_multi's per-shot scratch (CW_ >= 2; mw_words() words, 3 rho + 65 CW_ ints); no state between shots
    XdemLineWords mws;
    std::vector<int, XdemLineAlloc<int>> mwi;
    XdemLineWords active_kv64;   // post_fast build_g64_gather scratch (WA_ * 64 words)
#if defined(__SIZEOF_INT128__)
    XdemLineU128 active_kv;      // post_multi128 build_g128_gather scratch (WA_ * 64 u128s)
    // 128-shot bit-sliced buildG scratch: allocated on the slot's first bit-sliced batch (alloc_bitsliced; fix round
    // 1, review M4: a slot used only by sample_ps, law or a sparse file keeps none), only when has_bitsliced_.
    XdemLineWords bs_plo, bs_phi, bs_col64;
    XdemLineU128 bs_p, bs_h, bs_g, bs_col128;
    std::vector<uint32_t, XdemLineAlloc<uint32_t>> bs_shots;
#endif
    // path_counts() (test hook, review I3): bit-sliced batches, their sparse fallbacks, cw >= 3 dual / primal status C
    uint64_t pc_bs_batches = 0, pc_bs_fallbacks = 0, pc_cw3_dual = 0, pc_cw3_primal = 0;
    // the multi-word law (post_multi<LAW>, kind 3): lktW[j] (CW_ words) bit q = sigma_q's beta coordinate j (rho
    // vectors), dim C in lnpv (lnpvD = 0); lrw: the law readers' scratch (law_given / law_has / law_in_c)
    std::vector<uint64_t> lktW, lrw;
    std::vector<int> lrp;
    int lnk = 0;                          // the multi-word law's kernel dimension (lktW's bits per row)
    std::vector<uint64_t> mko;            // law_list memo, multi-word: entry e's Kt at mkt[mko[e]], mkw[e] words/row
    std::vector<int32_t> mkw;
    bool do_cspace = true;                // per-call toggle set by run_blocks (false -> skip status C)
    bool do_fast_dual_m = false;          // per-call snapshot of fast_dual_m_ set by run_blocks
};

// The law of [T, K] for one odd set (SPEC §4.3 step 6), in the internal row layout: offset q at flip 0 with every odd
// exponent taken as 1 (an exponent 3 is 1 plus the axis' image, added per shot), the coins (rank rows of WF words,
// fully reduced; piv = each row's pivot bit, its highest), and dim C (the observable coins given the detectors).
// fast (Task 8 fix round 1): the same law in the one-word coordinates z over beta' (KFast): the coin span is W^perp,
// W = ker N' with the private-pivot basis sigma_q (Kt[j] bit q = sigma_q[j]); an outcome v is in the law iff v - q has
// beta' coordinates z with XOR_{j : z_j} Kt[j] = 0; lv / llow: an echelon of the Kt[j] on the non-beta_D coordinates
// (j >= rho_D), so dim C = (rho' - rho_D) - its rank, and the detector support test is r0 in its span. Stored packed
// in fw (rho' + 2 nl words).
struct XdemSampler::XLaw {
    std::vector<uint64_t> q, coins;
    std::vector<int> piv;
    int kdim = 0;
    std::vector<uint64_t> eD;   // the coins' detector parts, fully reduced (pivot eP = lowest bit): the detector support
    std::vector<int> eP;
    bool fast = false;
    std::vector<uint64_t> fw;   // fast: Kt (rho' words), then lv (nl words), then llow (nl words)
    int nl = 0;
    // fast in cw words per vector (KFast::cw > 0): fw = Kt (rho' x cw words), then lv (nl x cw words); lp = lv's
    // pivots (bit index, lowest bit)
    int cw = 0;
    std::vector<int> lp;
    const uint64_t* Kt() const { return fw.data(); }
    const uint64_t* lv(int rho) const { return fw.data() + rho; }
    const uint64_t* llow(int rho) const { return fw.data() + rho + nl; }
};

// One memo entry of the optimal correction (SPEC §4.3, §4.7): everything K needs that depends on h alone. K depends
// on h only through its composite's eta and its tau on the rotated axes (S_k lies in Od), so the entry is keyed by
// that content (k_key: eta's two bit planes and tau, 3 WA words), a function of the sorted cancelled id list; h's
// flips f_h enter only through the eps term f.G, so the entry keeps e0 = eps's exponent without f.G; per shot
// frame_k = (d ^ f_h)|_D . P_k ^ f_h[L_k] ^ e0_k ^ y_k.
struct XdemSampler::KEntry {
    struct Row {
        uint8_t lossy = 0, y = 0, e0 = 0, ts = 0;   // ts = tau_h(S_k) (the same-composite sign of K's strings)
        uint32_t p0 = 0, p1 = 0, s0 = 0, s1 = 0, w0 = 0, w1 = 0;   // P_k = P[p0, p1), S_k = S[s0, s1), Sw[w0, w1)
    };
    std::vector<Row> rows;                          // one per observable
    std::vector<int32_t> P, S;                      // pivot detector ids, axis ids (ascending per row)
    std::vector<uint64_t> Sw;                       // S_k as (axis word, mask) pairs
    bool lossy = false;                             // some observable is lossy
    // K's strings as extra axes (step 6), nx of them: their images in the internal layout (nx * WF words), kappa (nx *
    // nwK), sigma (nx * nwH, hidden-syndrome qubit bits), delta (nx * WO: the observable bits of kappa' = [kappa |
    // delta], k_build step 4), exponents (1..3) and the observable whose tau_T(S_k) signs them (-1: Z_{L_k}, unsigned).
    // Derived on first use: File-layout axes (b = 0) for the generic law_into (xax; force_general and k_optimal), or
    // the beta' coordinates and kappa' words for the fast law (xT, xK: one word, or KFast::cw words, per string).
    std::vector<uint64_t> ximg, xkap, xhid, xdl;
    std::vector<uint8_t> xe;
    std::vector<int32_t> xk;
    bool xax_built = false, xfast_built = false;
    std::vector<Axis> xax;
    std::vector<uint64_t> xT, xK;
    // law(h)'s detector support at flip 0 (offset g_D, WD words, + span of eD, fully reduced, pivot eP = lowest bit);
    // built on first use (k_support) from h's eta: a shot whose T has h's composite reads it from the law of [T, K]
    std::vector<std::pair<int, int>> eta;
    bool sup_built = false;
    std::vector<uint64_t> gD, eD;
    std::vector<int> eP;
    // the law of [T, K] when T's extended lines are h's: built on first use; q includes the eta in {2, 3} images
    bool same_built = false;
    XLaw same;
    // ERRATA E4: the frame on the lossy observables is a point of the support of law([h, K]) restricted to them, given
    // d (k_lossy_setup / k_lossy_frames). lmask: the lossy observables (WO words). Built on first use from `same` (or,
    // in k_optimal, from a generic law of the same composite): lfq = its offset (WF words); its coins in a fully
    // reduced echelon (pivot = lowest bit), split into the rows with a detector pivot (lfD, WF words each, pivots
    // lfDP) and the rows with none (zero detector part), whose lossy parts form a second fully reduced echelon (lfL,
    // WO words each, pivots lfLP, lowest bit).
    std::vector<uint64_t> lmask;
    bool lf_built = false;
    std::vector<uint64_t> lfq, lfD, lfL;
    std::vector<int> lfDP, lfLP;
};

// k_build's reusable buffers (eta and colpos are all 0 / -1 between calls)
struct XdemSampler::KScratch {
    std::vector<uint8_t> eta;
    std::vector<int> colpos, od, two, cols, elead;
    std::vector<uint64_t> colv, ev, ec, v, cmb, Pm, phiI, phiK, phiH, Aimg, zl, tk;
    std::vector<int> lkoff, lk, lkpos;
    // the file axes' kappa (A * nwK words), sigma (A * nwH, as bits) and bhat, flat (built on first use)
    std::vector<uint64_t> axK, axH;
    std::vector<uint8_t> axB;
};

// The fast law's coordinates (Task 8 fix round 1): beta' = beta (beta_D, then beta_L; the sampler's fast-path basis)
// followed by nn new vectors, the observable unit vectors' residuals modulo span(beta) (an echelon, pivot = highest
// bit, each reduced by beta_L and the earlier ones in build order). ecoord[o] = e_{L_o}'s beta' coordinates. ok: the
// sampler is on its fast path (every file but force_general). cw = 0: one word per vector (one-word coordinates,
// rho' <= 64 and r + O <= 64: kappa' in one word); cw > 0 (XFM fix round 1): cw = ceil(max(rho', r + O) / 64) words,
// ecW (O x cw) the coordinates, TcB / KcB (A x cw) the file axes' beta' coordinates and kappa''. Same law either way.
// GSL: kappa' = [kappa | delta] is re-expressed once in image coordinates (k_fast_rebase): the law of [T, K] is in
// graph-state form too (law_kernel1 / law_kernelw).
struct XdemSampler::KFast {
    bool ok = false;
    bool built = false;
    int rhoX = 0, nn = 0;
    std::vector<uint64_t> ecoord, nv, nvI;   // O words; nn * WO (observable words); nn * WF (internal layout)
    std::vector<int> np;                     // pivot (observable bit) of new vector t
    std::vector<int> nobs;                   // the observable whose residual made new vector t
    int cw = 0;
    std::vector<uint64_t> ecW, TcB, KcB;
    // GSL (k_fast_rebase): kappa' in image coordinates, kappa'' = (t' | kappa' restricted to S), S over the r + O
    // bits of kappa' = [kappa | delta]; the file axes' kappa'' (KcB: cw words per axis; Kc1: one word)
    std::vector<int> S;
    std::vector<uint64_t> Kc1;
};

// The memo (cache_cap entries, cleared when full) and the extended-law cache, content-keyed by (entry id, the odd file-
// axis set of T's composite), cap cache_cap, cleared when full and with the memo. Both are only ever read under mu_.
struct XdemSampler::KMemo {
    std::unordered_map<std::vector<uint64_t>, int, VecHash> index;   // k_key content -> entry
    std::vector<KEntry> entries;
    std::unordered_map<std::vector<uint64_t>, int, VecHash> lawidx;
    std::vector<XLaw> laws;
    uint64_t clears = 0, law_clears = 0, fast_laws = 0;   // clear_all (memo + law cache); the law cache alone (full)
    KScratch ks;
    KFast kf;
    std::vector<uint64_t> item_T, item_K;   // the fast law's odd items (file axes, then K's strings)
    std::vector<uint8_t> item_b;
    // per-shot scratch: canonical lists, h's flips, the row, the frame bits, the law cache key, h's / T's composite
    // keys (k_key), an image accumulator, signs per observable
    std::vector<int32_t> hbuf, tbuf;
    std::vector<uint64_t> fh, row, fobs, lkey, hkey, tkey, acc;
    std::vector<uint8_t> sg;
    std::vector<uint64_t> lfu;   // k_lossy_frames' scratch (WF + WO words)
};

XdemSpanTest::XdemSpanTest(int D, const uint8_t* flags, const uint64_t* vecs, size_t nvec, size_t stride) {
    const size_t WD = ((size_t)D + 63) / 64;
    std::vector<uint64_t> m(WD, 0);
    int bits = 0;
    for (int d = 0; d < D; ++d)
        if (flags[d]) {
            m[(size_t)d >> 6] |= 1ull << (d & 63);
            ++bits;
        }
    for (size_t w = 0; w < WD; ++w)
        if (m[w]) {
            widx_.push_back((uint32_t)w);
            wmask_.push_back(m[w]);
        }
    const size_t nw = widx_.size();
    if (!nw) return;
    // fully reduced echelon basis of the restricted vectors (pivot = lowest bit; no other basis vector has it)
    std::vector<uint64_t> v(nw);
    for (size_t i = 0; i < nvec && rank_ < bits; ++i) {
        const uint64_t* src = vecs + i * stride;
        uint64_t any = 0;
        for (size_t k = 0; k < nw; ++k) any |= v[k] = src[widx_[k]] & wmask_[k];
        if (!any) continue;
        for (int b = 0; b < rank_; ++b)
            if (v[pk_[(size_t)b]] & pb_[(size_t)b])
                for (size_t k = 0; k < nw; ++k) v[k] ^= basis_[(size_t)b * nw + k];
        size_t kk = 0;
        while (kk < nw && !v[kk]) ++kk;
        if (kk == nw) continue;
        const uint64_t bit = v[kk] & (0 - v[kk]);
        for (int b = 0; b < rank_; ++b)
            if (basis_[(size_t)b * nw + kk] & bit)
                for (size_t k = 0; k < nw; ++k) basis_[(size_t)b * nw + k] ^= v[k];
        basis_.insert(basis_.end(), v.begin(), v.end());
        pk_.push_back((uint32_t)kk);
        pb_.push_back(bit);
        ps_.push_back((uint8_t)__builtin_ctzll(bit));
        ++rank_;
    }
    if (rank_ > 64 || nw > 4) return;
    // selector table path: basis sorted by pivot (word, bit), so the pivot bits of d gathered word by word (pext) are
    // the selector in basis order; tab_[t][v] = XOR of basis 8t + bits of v (nw words)
    std::vector<int> ord((size_t)rank_);
    for (int b = 0; b < rank_; ++b) ord[(size_t)b] = b;
    std::sort(ord.begin(), ord.end(), [&](int x, int y) {
        return pk_[(size_t)x] != pk_[(size_t)y] ? pk_[(size_t)x] < pk_[(size_t)y] : pb_[(size_t)x] < pb_[(size_t)y];
    });
    pm_.assign(nw, 0);
    for (int b = 0; b < rank_; ++b) pm_[pk_[(size_t)b]] |= pb_[(size_t)b];
    pext_plans_.resize(nw);
    pm_off_.resize(nw);
    uint32_t off = 0;
    for (size_t k = 0; k < nw; ++k) {
        pext_plans_[k] = PextPlan::make(pm_[k]);
        pm_off_[k] = off;
        off += (uint32_t)__builtin_popcountll(pm_[k]);
        if (off >= 64) off = 63;
    }
    ntab_ = (rank_ + 7) / 8;
    tab_.assign((size_t)ntab_ * 256 * nw, 0);
    for (int t = 0; t < ntab_; ++t)
        for (int v = 1; v < 256; ++v) {
            const int j = t * 8 + __builtin_ctz((unsigned)v);
            uint64_t* dst = &tab_[((size_t)t * 256 + (size_t)v) * nw];
            const uint64_t* prev = &tab_[((size_t)t * 256 + (size_t)(v & (v - 1))) * nw];
            for (size_t k = 0; k < nw; ++k)
                dst[k] = prev[k] ^ (j < rank_ ? basis_[(size_t)ord[(size_t)j] * nw + k] : 0ull);
        }
}

namespace {
// the table path (rank <= 64, NW <= 4 words): selector = d's pivot bits in basis order, ceil(rank / 8) lookups
template <int NW>
inline bool span_table(const uint64_t* d, const uint32_t* widx, const uint64_t* wmask, const PextPlan* plans,
                       const uint32_t* pm_off, const uint64_t* tab, int ntab) {
    uint64_t v[NW], sel = 0;
    for (int k = 0; k < NW; ++k) {
        const uint64_t x = d[widx[k]];
        v[k] = x & wmask[k];
        sel |= plans[k].apply(x) << pm_off[k];
    }
    for (int t = 0; t < ntab; ++t) {
        const uint64_t* row = tab + ((size_t)t * 256 + (size_t)((sel >> (8 * t)) & 255u)) * NW;
        for (int k = 0; k < NW; ++k) v[k] ^= row[k];
    }
    uint64_t acc = 0;
    for (int k = 0; k < NW; ++k) acc |= v[k];
    return acc == 0;
}

// d_M in V_M for a row of NW compressed words (NW > 0: fixed; 0: nw at run time). Every basis vector's selector
// (d's bit at its pivot) depends on d alone, so the masked XORs are independent: no chain through the residual.
template <int NW>
inline bool span_reduce(const uint64_t* d, const uint32_t* widx, const uint64_t* wmask, size_t nw_rt, int rank,
                        const uint64_t* basis, const uint32_t* pk, const uint8_t* ps, uint64_t* r) {
    const size_t nw = NW ? (size_t)NW : nw_rt;
    uint64_t x[NW ? NW : 1];
    uint64_t* v = NW ? x : r;
    for (size_t k = 0; k < nw; ++k) v[k] = d[widx[k]] & wmask[k];
    for (int b = 0; b < rank; ++b) {
        const uint64_t msk = 0 - ((d[widx[pk[b]]] >> ps[b]) & 1ull);
        const uint64_t* bv = basis + (size_t)b * nw;
        for (size_t k = 0; k < nw; ++k) v[k] ^= bv[k] & msk;
    }
    uint64_t acc = 0;
    for (size_t k = 0; k < nw; ++k) acc |= v[k];
    return acc == 0;
}
}  // namespace

bool XdemSpanTest::in_span(const uint64_t* d, uint64_t* r) const {
    // the basis is fully reduced, so d_M is in V_M iff d_M = XOR of the basis vectors whose pivot bit d_M has (XOR-ing
    // one never changes another pivot bit): one masked XOR per basis vector, selected by the pivot bits of d itself
    if (!pm_.empty()) {
        const uint64_t *W = wmask_.data(), *T = tab_.data();
        const PextPlan* PL = pext_plans_.data();
        const uint32_t* PO = pm_off_.data();
        switch (widx_.size()) {
            case 1: return span_table<1>(d, widx_.data(), W, PL, PO, T, ntab_);
            case 2: return span_table<2>(d, widx_.data(), W, PL, PO, T, ntab_);
            case 3: return span_table<3>(d, widx_.data(), W, PL, PO, T, ntab_);
            default: return span_table<4>(d, widx_.data(), W, PL, PO, T, ntab_);
        }
    }
    const uint64_t* B = basis_.data();
    switch (widx_.size()) {
        case 1: return span_reduce<1>(d, widx_.data(), wmask_.data(), 1, rank_, B, pk_.data(), ps_.data(), r);
        case 2: return span_reduce<2>(d, widx_.data(), wmask_.data(), 2, rank_, B, pk_.data(), ps_.data(), r);
        case 3: return span_reduce<3>(d, widx_.data(), wmask_.data(), 3, rank_, B, pk_.data(), ps_.data(), r);
        case 4: return span_reduce<4>(d, widx_.data(), wmask_.data(), 4, rank_, B, pk_.data(), ps_.data(), r);
        default:
            return span_reduce<0>(d, widx_.data(), wmask_.data(), widx_.size(), rank_, B, pk_.data(), ps_.data(), r);
    }
}

XdemSampler::XdemSampler(File F, size_t cache_cap, bool force_general) : F_(std::move(F)), cap_(cache_cap) {
    try {
        construct(force_general);
    } catch (const std::bad_alloc&) {   // sizes the file declares (no cap here: the failure is reported by name)
        throw XdemCapacityError("xdem: out of memory building the sampler (" + std::to_string(F_.D) + " detectors, " +
                                std::to_string(F_.O) + " observables, gauge " + std::to_string(F_.r) + ", hidden " +
                                std::to_string(F_.m) + ", " + std::to_string(F_.axes.size()) + " axes, " +
                                std::to_string(L_) + " error lines)");   // L_: set first; F_'s lines are freed
    }
}

XdemSampler::XdemSampler(SamplerOnlyTag, size_t cache_cap) : cap_(cache_cap), sampler_only_(true) {}

void XdemSampler::require_full_mode(const char* who) const {
    // XdemFileError: the binding maps it to XtimXdemError, the refusal type of the xdem API (review M1)
    if (sampler_only_)
        throw XdemFileError(std::string(who) +
                            ": unavailable on a sampler_only XdemSampler (the streaming loader does not build it; "
                            "load with the full loader: XdemSampler.from_file(path) / XdemSampler(text), C++ "
                            "XdemSampler(parse(text)))");
}

const std::vector<int>& XdemSampler::late_axes() const {
    require_full_mode("XdemSampler.late_axes");
    return late_axes_;
}

const std::pair<bool, std::string>& XdemSampler::r2b_available() const {
    require_full_mode("XdemSampler.r2b_available");
    return r2b_;
}

int XdemSampler::invisible_residues() const {
    require_full_mode("XdemSampler.invisible_residues");
    return inv_;
}

void XdemSampler::set_test_merge_failure(int nth) {
    std::lock_guard<std::mutex> lk(mu_);
    test_merge_fail_ = nth > 0 ? nth : 0;
}

void XdemSampler::merge_alloc_point() {
    if (test_merge_fail_ > 0 && --test_merge_fail_ == 0) throw std::bad_alloc();
}

void XdemSampler::set_fast_dual_m(bool enabled) {
    std::lock_guard<std::mutex> lk(mu_);
    if (enabled && CW_ >= 2 && rhoL_ > 0 && !ax_dual_built_) build_ax_dual_m();
    fast_dual_m_ = enabled;
}

bool XdemSampler::fast_dual_m() const {
    std::lock_guard<std::mutex> lk(mu_);
    return fast_dual_m_;
}

namespace {

// The full loader on the rest of `in` (its whole text): parse(), then the constructor, each naming its own
// out-of-memory stage. Used for a plain Stim DEM, a repeat block or a refused input (from_stream_sampler_only) and for
// a refusal the parallel loader is certain of (from_file_sampler_only).
std::unique_ptr<XdemSampler> load_full_text(std::istream& in, size_t cache_cap, bool force_general) {
    std::string text;
    try {
        std::ostringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    } catch (const std::bad_alloc&) {
        throw XdemCapacityError("xdem: out of memory reading the file (its whole text, for the full loader)");
    }
    File F = parse(text);
    std::string().swap(text);
    try {
        return std::make_unique<XdemSampler>(std::move(F), cache_cap, force_general);
    } catch (const std::bad_alloc&) {   // the object itself (the constructor converts its own)
        throw XdemCapacityError("xdem: out of memory building the sampler");
    }
}

// TEST ONLY (set_test_loader_spawn_failure): the countdown to the worker-thread creation that fails (0: off) and
// how it fails; test_last_parallel_result: the last parallel loader outcome in this process (-1: none yet).
std::atomic<int> g_test_spawn_countdown{0};
std::atomic<int> g_test_spawn_kind{0};
std::atomic<int> g_test_last_par{-1};

// one worker-thread creation of the parallel loader: throws when the test countdown reaches it (one shot)
void test_spawn_point() {
    if (g_test_spawn_countdown.load(std::memory_order_relaxed) <= 0) return;
    if (g_test_spawn_countdown.fetch_sub(1) != 1) return;
    if (g_test_spawn_kind.load() == XdemSampler::kSpawnFailBadAlloc) throw std::bad_alloc();
    throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
}

}   // namespace

void XdemSampler::set_test_loader_spawn_failure(int nth, int kind) {
    g_test_spawn_kind.store(kind);
    g_test_spawn_countdown.store(nth > 0 ? nth : 0);
}

int XdemSampler::test_last_parallel_result() { return g_test_last_par.load(); }

namespace {
std::atomic<bool> g_test_gtab_off{false};   // TEST ONLY (set_test_gtab_off): build_multi skips gtab_
}  // namespace
void XdemSampler::set_test_gtab_off(bool off) { g_test_gtab_off.store(off); }

std::unique_ptr<XdemSampler> XdemSampler::from_stream_sampler_only(std::istream& in, size_t cache_cap,
                                                                   bool force_general) {
    if (cache_cap < 1) throw std::invalid_argument("XdemSampler: cache_cap must be >= 1");
    const std::streampos start_pos = in.tellg();
    // Out of memory anywhere here is XdemCapacityError (fix round 1, review M3), never a bare std::bad_alloc, with the
    // full loader's text: "reading the file" (the stream parser, xdem_file.cpp, and the text read for parse()) or
    // "building the sampler" (the same fields as XdemSampler(File)).
    std::unique_ptr<XdemSampler> sp;
    auto building = [&]() {
        const XdemSampler* s = sp.get();
        return XdemCapacityError("xdem: out of memory building the sampler (" + std::to_string(s ? s->F_.D : 0) +
                                 " detectors, " + std::to_string(s ? s->F_.O : 0) + " observables, gauge " +
                                 std::to_string(s ? s->F_.r : 0) + ", hidden " + std::to_string(s ? s->F_.m : 0) +
                                 ", " + std::to_string(s ? s->F_.axes.size() : 0) + " axes, " +
                                 std::to_string(s ? s->L_ : 0) + " error lines)");
    };
    auto full_loader = [&]() { return load_full_text(in, cache_cap, force_general); };
    bool streamed = false;
    try {
        try {
            sp.reset(new XdemSampler(SamplerOnlyTag{}, cache_cap));
        } catch (const std::bad_alloc&) {
            throw building();
        }
        sp->construct_from_stream(in, force_general, streamed);
    } catch (const XdemLimitError&) {
        throw;   // a storage limit: the file is huge, not re-read (the full loader has the same limits)
    } catch (const XdemFileError&) {
        // Review I5: a refused input gets the full loader's refusal (parse(), then construct()), never the stream's own
        // text: the two readers check in different orders, so they can name different lines or causes. Only refusals
        // take this route (no cost on an accepted file), at the full loader's memory cost (the text is read whole).
        // A stream that cannot be rewound keeps the stream's refusal.
        if (start_pos == std::streampos(-1)) throw;
        sp.reset();
        in.clear();
        in.seekg(start_pos);
        if (!in) throw;
        // throws parse()'s or construct()'s refusal; if both accept, the full sampler (sampler_only() false)
        return full_loader();
    } catch (const std::bad_alloc&) {
        throw building();
    }
    if (streamed) return sp;
    // Plain Stim DEM or repeat block: rewind and fall back to full parse().
    sp.reset();
    in.clear();
    if (start_pos != std::streampos(-1)) in.seekg(start_pos);
    return full_loader();
}

std::unique_ptr<XdemSampler> XdemSampler::from_file_sampler_only(const std::string& path, size_t cache_cap,
                                                                 bool force_general, int threads) {
    if (cache_cap < 1) throw std::invalid_argument("XdemSampler: cache_cap must be >= 1");
    if (threads < 1) throw std::invalid_argument("XdemSampler: threads must be >= 1");
    // io_buf MUST outlive f (destroyed after f closes) and pubsetbuf must run before open().
    std::vector<char> io_buf;
    try {
        io_buf.resize(64 * 1024);
    } catch (const std::bad_alloc&) {
        throw XdemCapacityError("xdem: out of memory reading the file (its 64 KiB read buffer)");
    }
    std::ifstream f;
    f.rdbuf()->pubsetbuf(io_buf.data(), (std::streamsize)io_buf.size());
    f.open(path, std::ios::binary);
    if (!f) throw XdemFileError("xdem: cannot open file '" + path + "'");
    // Files of 512 KiB or more: the parallel chunked dense byte loader (construct_from_file_parallel_dense). A speed
    // switch only: it builds the stream loader's sampler, byte for byte, or hands the file to it (from the start) on
    // any construct off its fast path (fix round 1: review I1 / I2 / M6). A refusal it is certain of goes straight to
    // the full loader, which gives the refusal text (the stream loader would refuse and re-read with it too).
    f.seekg(0, std::ios::end);
    const std::streampos end_pos = f.tellg();
    f.clear();
    f.seekg(0, std::ios::beg);
    if (!force_general && end_pos != std::streampos(-1) && (uint64_t)end_pos >= 512ull * 1024ull) {
        std::unique_ptr<XdemSampler> sp;
        auto building = [&]() {
            const XdemSampler* s = sp.get();
            return XdemCapacityError("xdem: out of memory building the sampler (" + std::to_string(s ? s->F_.D : 0) +
                                     " detectors, " + std::to_string(s ? s->F_.O : 0) + " observables, gauge " +
                                     std::to_string(s ? s->F_.r : 0) + ", hidden " + std::to_string(s ? s->F_.m : 0) +
                                     ", " + std::to_string(s ? s->F_.axes.size() : 0) + " axes, " +
                                     std::to_string(s ? s->L_ : 0) + " error lines)");
        };
        int got = kParFallback;
        try {
            g_test_last_par.store(-1);
            sp.reset(new XdemSampler(SamplerOnlyTag{}, cache_cap));
            got = sp->construct_from_file_parallel_dense(f, (size_t)end_pos, force_general, threads);
            g_test_last_par.store(got);
            if (got == kParLoaded) return sp;
        } catch (const XdemLimitError&) {
            throw;
        } catch (const XdemCapacityError&) {
            throw;
        } catch (const std::bad_alloc&) {
            throw building();
        }
        sp.reset();
        f.clear();
        f.seekg(0, std::ios::beg);
        if (got == kParRefused) return load_full_text(f, cache_cap, force_general);
    }
    return from_stream_sampler_only(f, cache_cap, force_general);
}

// The parallel loader (from_file_sampler_only, files >= 512 KiB; fix round 1 notes):
//  * Output: the stream loader's sampler (construct_from_stream + build_dense_xa), byte for byte, on every file it
//    keeps; every other file goes to the stream loader from the start (kParFallback) or, on a line the stream loader
//    certainly refuses, to the full loader for the refusal text (kParRefused: a refused file is then read twice, not
//    three times). The stream loader's grammar is the reference; the chunk parser accepts a subset of it (one line
//    shape: error(p) targets [x ...] [rot ...] [late ...], single spaces) and shares its spacing rule
//    (spacing_fault, review I2).
//  * Dense tables only (WA <= 16, fewer than 65536 distinct exponent and tau records per table, as build_dense_xa):
//    65536 is the dense ids' uint16 range and build_dense_xa's own switch to the sparse xa_, so crossing it (counted
//    before the unrotated-axis mask, a superset of build_dense_xa's count) only hands the file to the stream loader:
//    a speed switch. No other size cap (review M6).
//  * Threads: the caller's `threads` (default 1: the calling thread only, no worker is started; rs-audit T1, owner
//    rule "no unrequested threads"), independent of a sampling call's threads= (the output never depends on the
//    worker count or the chunk size: chunk results merge in file order). Workers are respawned per round of
//    n_workers chunks (<= 1 MiB each). A failed thread creation (std::system_error) falls back to the stream loader
//    (review M1).
//  * Limits (review M7, unreachable in practice): the line (2^31 - 1) and flip-entry (2^32 - 1) limits are checked per
//    chunk at the merge, lines first, so a chunk crossing both names the line limit where the stream (per line) could
//    name the other; the stream's 2^32 - 1-word xa_ limit (its distinct sparse records) has no counterpart here, so a
//    file the stream refuses for it (more than 32 GiB of distinct records, tens of millions of distinct extended
//    lines) could load here.
//  * Out of memory while reading: the stream's "reading the file at line N" text (the lines consumed so far, the
//    header's counts); after the merge, from_file_sampler_only's "building the sampler" text (review M2).
int XdemSampler::construct_from_file_parallel_dense(std::istream& in, size_t file_len, bool force_general,
                                                    int threads) {
    ParProgress pg;
    try {
        return construct_from_file_parallel_dense_impl(in, file_len, force_general, threads, pg);
    } catch (const std::bad_alloc&) {
        if (pg.merged) throw;   // building the tables: from_file_sampler_only's "building the sampler" text
        throw XdemCapacityError("xdem: out of memory reading the file at line " + std::to_string(pg.text_lines + 1) +
                                " (" + std::to_string(pg.D) + " detectors, " + std::to_string(pg.O) +
                                " observables, " + std::to_string(pg.axes) + " axes, " +
                                std::to_string(pg.error_lines) + " error lines so far, repeat blocks unrolled)");
    }
}

int XdemSampler::construct_from_file_parallel_dense_impl(std::istream& in, size_t file_len, bool force_general,
                                                         int threads, ParProgress& pg) {
    XdemV1Header hdr;
    if (!parse_xdem_v1_header(in, hdr)) return kParFallback;
    const int D = hdr.D, O = hdr.O, r = hdr.r, m = hdr.m;
    const int64_t tc = hdr.tc;
    const size_t A = hdr.axes.size();
    pg.D = D;
    pg.O = O;
    pg.axes = A;
    pg.text_lines = (size_t)hdr.lines_read;
    const int WA = (int)((A + 63) / 64);
    if (WA <= 0 || WA > 16) return kParFallback;
    const int vn = (WA + 1) / 2;
    const size_t e_u64 = (size_t)(4 * vn);
    const size_t t_u64 = (size_t)(2 * vn);
    const int WD = (D + 63) / 64;
    const int WO = (O + 63) / 64;
    const int WF = WD + WO;
    const uint32_t padO = (uint32_t)(64LL * WD - D);
    const size_t op_kw = hdr.op_kw;
    const std::vector<uint64_t>& op_member = hdr.op_member;

    struct DenseTable {
        XdemLineWords data;
        size_t stride = 0;
        std::vector<int32_t> slots;
        std::vector<uint64_t> hashes;
        size_t count = 1;
        DenseTable() = default;
        DenseTable(size_t s, size_t init_cap) : stride(s) {
            size_t cap = 64;
            while (cap < init_cap * 2) cap <<= 1;
            data.reserve((init_cap + 1) * s);
            data.resize(s, 0ull);
            slots.assign(cap, -1);
            hashes.reserve(init_cap + 1);
            hashes.push_back(0ull);
        }
        int intern(const uint64_t* key, bool& is_new) {
            const uint64_t h = hash_c(key, stride);
            if (2 * (count + 1) > slots.size()) {
                std::vector<int32_t> ns(slots.size() * 2, -1);
                const size_t mask_n = ns.size() - 1;
                for (int32_t x : slots)
                    if (x >= 0) {
                        size_t j = (size_t)hashes[(size_t)x] & mask_n;
                        while (ns[j] >= 0) j = (j + 1) & mask_n;
                        ns[j] = x;
                    }
                slots.swap(ns);
            }
            const size_t mask = slots.size() - 1;
            size_t i = (size_t)h & mask;
            const uint64_t* dp = data.data();
            for (;;) {
                const int32_t x = slots[i];
                if (x < 0) {
                    if (count >= 65536) return -1;
                    const size_t id = count++;
                    data.insert(data.end(), key, key + stride);
                    hashes.push_back(h);
                    slots[i] = (int32_t)id;
                    is_new = true;
                    return (int)id;
                }
                const size_t xu = (size_t)x;
                if (hashes[xu] == h && std::memcmp(dp + xu * stride, key, stride * sizeof(uint64_t)) == 0) {
                    is_new = false;
                    return x;
                }
                i = (i + 1) & mask;
            }
        }
    };

    // Fast open-addressed u64 -> chain index map with 1-entry MRU cache (first-seen order).
    struct ChainMap {
        std::vector<uint64_t> keys;
        std::vector<uint32_t> vals;
        size_t mask = 255, used = 0;
        uint64_t last_k = 0;
        int last_v = 0;
        bool has_last = false;
        ChainMap() : keys(256, 0ull), vals(256, UINT32_MAX) {}
        int get_or_insert(uint64_t pb, double p, std::vector<Chain>& chains) {
            if (has_last && last_k == pb) return last_v;
            const uint64_t h = pb * 0x9E3779B97F4A7C15ull;
            size_t i = (size_t)(h ^ (h >> 32)) & mask;
            for (;;) {
                const uint32_t v = vals[i];
                if (v == UINT32_MAX) {
                    const int idx = (int)chains.size();
                    Chain ch;
                    ch.p = p;
                    ch.always = p == 1.0;
                    ch.lp = ch.always ? 0.0 : std::log1p(-p);
                    ch.inv_lp = ch.always ? 0.0 : 1.0 / ch.lp;
                    chains.push_back(std::move(ch));
                    keys[i] = pb;
                    vals[i] = (uint32_t)idx;
                    if (2 * (++used) > vals.size()) {
                        const size_t nc = vals.size() * 2, nm = nc - 1;
                        std::vector<uint64_t> nk(nc, 0ull);
                        std::vector<uint32_t> nv(nc, UINT32_MAX);
                        for (size_t j = 0; j < vals.size(); ++j)
                            if (vals[j] != UINT32_MAX) {
                                const uint64_t kj = keys[j];
                                const uint64_t hj = kj * 0x9E3779B97F4A7C15ull;
                                size_t s = (size_t)(hj ^ (hj >> 32)) & nm;
                                while (nv[s] != UINT32_MAX) s = (s + 1) & nm;
                                nk[s] = kj;
                                nv[s] = vals[j];
                            }
                        keys.swap(nk);
                        vals.swap(nv);
                        mask = nm;
                    }
                    last_k = pb;
                    last_v = idx;
                    has_last = true;
                    return idx;
                }
                if (keys[i] == pb) {
                    last_k = pb;
                    last_v = (int)v;
                    has_last = true;
                    return (int)v;
                }
                i = (i + 1) & mask;
            }
        }
    };

    struct ChunkLine {
        double p;
        uint32_t flip_cnt;
        uint16_t e_id, t_id;
    };
    struct ChunkOut {
        bool ok = false;
        bool refuse = false;    // !ok: the line that stopped the chunk is one the stream loader certainly refuses
        size_t text_lines = 0;  // text lines read (blank and comment lines included; the out-of-memory text's count)
        std::vector<LineEnt> lent;
        std::vector<ChunkLine> lines;
        DenseTable e_tab, t_tab;
        uint64_t rotated[16] = {};
        size_t num_rotating = 0;
    };

    auto parse_u32_canon = [](const char* p, size_t n, size_t& out_v) noexcept -> bool {
        if (n == 0 || (n > 1 && p[0] == '0')) return false;
        uint64_t v = 0;
        for (size_t i = 0; i < n; ++i) {
            const unsigned d = (unsigned)(unsigned char)p[i] - (unsigned)'0';
            if (d > 9u) return false;
            v = v * 10 + d;
            if (v > (uint64_t)INT32_MAX) return false;
        }
        out_v = (size_t)v;
        return true;
    };

    // stim_args' reading of one probability (xdem_file.cpp): blanks trimmed; an empty item reads as 0 (as stim; fix
    // round 1, review M8: `error()` is accepted with p = 0 by parse() and the stream loader); otherwise at most 63
    // characters of [0-9.eE+-] that strtod reads whole. Range [0, 1] here; anything else falls back.
    auto parse_prob_strict = [](const char* p, size_t n, double& out_p) noexcept -> bool {
        size_t s = 0, e = n;
        while (s < e && (p[s] == ' ' || p[s] == '\t')) ++s;
        while (e > s && (p[e - 1] == ' ' || p[e - 1] == '\t')) --e;
        const size_t len = e - s;
        if (len == 0) {
            out_p = 0.0;
            return true;
        }
        if (len > 63) return false;
        char buf[64];
        for (size_t i = 0; i < len; ++i) {
            const char c = p[s + i];
            if (!((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-')) return false;
            buf[i] = c;
        }
        buf[len] = '\0';
        char* end = nullptr;
        const double v = std::strtod(buf, &end);
        if (end != buf + len || !(v >= 0.0 && v <= 1.0) || !std::isfinite(v)) return false;
        out_p = v;
        return true;
    };

    auto parse_chunk = [&](const std::vector<char>& chunk) -> ChunkOut {
        ChunkOut out;
        out.ok = true;
        out.lent.reserve(chunk.size() / 64 + 64);
        out.lines.reserve(chunk.size() / 256 + 64);
        out.e_tab = DenseTable(e_u64, 512);
        out.t_tab = DenseTable(t_u64, 512);

        // 64-slot direct-mapped exact-bytes float cache (avoids >99% of strtod calls).
        uint8_t p_cache_len[64] = {};
        char p_cache_buf[64][32];
        double p_cache_val[64] = {};

        std::vector<int32_t> tgt, tau_tmp;
        tgt.reserve(16);
        tau_tmp.reserve(256);
        std::vector<uint64_t> op_acc(op_kw, 0ull);
        uint64_t e_buf[32], t_buf[16];

        const char* bytes = chunk.data();
        const size_t total = chunk.size();
        size_t pos = 0;
        while (pos < total) {
            const size_t start = pos;
            const void* nl_p = std::memchr(bytes + pos, '\n', total - pos);
            const size_t nl = nl_p ? (size_t)((const char*)nl_p - bytes) : total;
            pos = nl < total ? nl + 1 : total;
            ++out.text_lines;
            size_t end = nl;
            if (end > start && bytes[end - 1] == '\r') --end;
            size_t b = start;
            while (b < end && bytes[b] == ' ') ++b;
            if (b == end || bytes[b] == '#') continue;
            if (bytes[b] == '\t') { out.ok = false; return out; }
            const char* line = bytes + b;
            const size_t llen = end - b;
            if (llen < 7 || std::memcmp(line, "error(", 6) != 0) { out.ok = false; return out; }
            const void* rp_p = std::memchr(line + 6, ')', llen - 6);
            if (!rp_p) { out.ok = false; return out; }
            const size_t rp_rel = (size_t)((const char*)rp_p - (line + 6));
            const char* p_bytes = line + 6;
            double p = 0.0;
            if (rp_rel == 0) {
                p = 0.0;   // `error()`: an empty item reads as 0 (stim_args; review M8), never through the cache
            } else if (rp_rel <= 32) {
                uint64_t h = (uint64_t)rp_rel;
                for (size_t i = 0; i < rp_rel; ++i) h = h * 31ull + (uint64_t)(unsigned char)p_bytes[i];
                const size_t sl = (size_t)h & 63u;
                if (p_cache_len[sl] == rp_rel && std::memcmp(p_cache_buf[sl], p_bytes, rp_rel) == 0) {
                    p = p_cache_val[sl];
                } else {
                    if (!parse_prob_strict(p_bytes, rp_rel, p)) { out.ok = false; return out; }
                    p_cache_len[sl] = (uint8_t)rp_rel;
                    std::memcpy(p_cache_buf[sl], p_bytes, rp_rel);
                    p_cache_val[sl] = p;
                }
            } else {
                if (!parse_prob_strict(p_bytes, rp_rel, p)) { out.ok = false; return out; }
            }

            const char* rest = line + 7 + rp_rel;
            const size_t rn = llen - (7 + rp_rel);
            tgt.clear();
            tau_tmp.clear();
            bool asc = true, has_e = false, has_t = false, line_rot = false, saw_late = false;
            int32_t prev_tgt = -1;

            if (rn > 0) {
                if (rest[0] != ' ' || rest[rn - 1] == ' ') { out.ok = false; return out; }
                size_t idx = 1, cnt = 0;
                bool in_fields = false;
                int cur = -1, next_field = 0;
                int64_t prev_ax = -1;

                while (idx < rn) {
                    const size_t t0 = idx;
                    while (idx < rn && rest[idx] != ' ') {
                        const char c = rest[idx];
                        if (c == '\t' || c == '#') { out.ok = false; return out; }
                        ++idx;
                    }
                    if (idx == t0) { out.ok = false; return out; }   // double space
                    const char* tok = rest + t0;
                    const size_t tlen = idx - t0;
                    if (idx < rn) ++idx;
                    const char b0 = tok[0];
                    int kw = -1;
                    if (b0 == 'x' && tlen == 1) kw = 0;
                    else if (b0 == 'r' && tlen == 3 && tok[1] == 'o' && tok[2] == 't') kw = 1;
                    else if (b0 == 'l' && tlen == 4 && std::memcmp(tok, "late", 4) == 0) kw = 2;

                    if (!in_fields) {
                        if (kw >= 0) {
                            // An extended line's canonical spacing (the stream's check_spacing, the same function;
                            // review I2). The body is "error(p)" + rest, and ')' is no space, so its faults are those
                            // of the head line[0, 7 + rp_rel) and those of rest. rest's own (a tab, a double or
                            // trailing space) already fall back in this tokenizer; a fault in the head is in the
                            // stream's body whatever follows (a comment only cuts after it): a certain refusal.
                            if (spacing_fault(line, 7 + rp_rel) != kSpacingOk) {
                                out.refuse = true;
                                out.ok = false;
                                return out;
                            }
                            in_fields = true;
                            cur = kw;
                            next_field = kw + 1;
                            cnt = 0;
                            prev_ax = -1;
                            continue;
                        }
                        if (tlen < 2) { out.ok = false; return out; }
                        int32_t col = 0;
                        // certain refusals below: the stream reads the same tokens before this one without a fault
                        // and refuses this one ("undeclared ..."; in a field: its token, order or range rules)
                        if (b0 == 'D' || b0 == 'd') {
                            size_t j = 0;
                            if (!parse_u32_canon(tok + 1, tlen - 1, j)) { out.ok = false; return out; }
                            if (j >= (size_t)D) { out.refuse = true; out.ok = false; return out; }
                            col = (int32_t)j;
                        } else if (b0 == 'L' || b0 == 'l') {
                            size_t j = 0;
                            if (!parse_u32_canon(tok + 1, tlen - 1, j)) { out.ok = false; return out; }
                            if (j >= (size_t)O) { out.refuse = true; out.ok = false; return out; }
                            col = (int32_t)((size_t)D + j);
                        } else {
                            out.ok = false;
                            return out;
                        }
                        if (col <= prev_tgt) asc = false;
                        prev_tgt = col;
                        tgt.push_back(col);
                        continue;
                    }

                    if (kw >= 0) {
                        if ((cur >= 0 && cnt == 0) || kw < next_field) { out.refuse = true; out.ok = false; return out; }
                        cur = kw;
                        next_field = kw + 1;
                        cnt = 0;
                        prev_ax = -1;
                        continue;
                    }

                    if (cur == 0) {
                        size_t a = 0;
                        if (tlen < 2 || b0 != 'Q' || !parse_u32_canon(tok + 1, tlen - 1, a) || a >= A ||
                            (int64_t)a <= prev_ax) {
                            out.refuse = true;
                            out.ok = false;
                            return out;
                        }
                        prev_ax = (int64_t)a;
                        ++cnt;
                        if (!has_t) {
                            std::memset(t_buf, 0, t_u64 * sizeof(uint64_t));
                            has_t = true;
                        }
                        t_buf[a >> 6] |= 1ull << (a & 63);
                        tau_tmp.push_back((int32_t)a);
                    } else {
                        size_t a = 0;
                        if (tlen < 3 || (b0 != '+' && b0 != '-') || tok[1] != 'Q' ||
                            !parse_u32_canon(tok + 2, tlen - 2, a) || a >= A || (int64_t)a <= prev_ax) {
                            out.refuse = true;
                            out.ok = false;
                            return out;
                        }
                        prev_ax = (int64_t)a;
                        ++cnt;
                        line_rot = true;
                        const size_t w = a >> 6;
                        const uint64_t bit = 1ull << (a & 63);
                        out.rotated[w] |= bit;
                        if (!has_e) {
                            std::memset(e_buf, 0, e_u64 * sizeof(uint64_t));
                            has_e = true;
                        }
                        if (cur == 1) {
                            e_buf[w] |= bit;
                            if (b0 == '-') e_buf[(size_t)(2 * vn) + w] |= bit;
                        } else {
                            saw_late = true;
                            const uint64_t old0 = e_buf[w] & bit;
                            const uint64_t add1 = b0 == '-' ? bit : 0ull;
                            e_buf[w] ^= bit;
                            e_buf[(size_t)(2 * vn) + w] ^= add1 ^ old0;
                        }
                    }
                }
                if (in_fields && cur >= 0 && cnt == 0) { out.refuse = true; out.ok = false; return out; }
            }

            if (line_rot) ++out.num_rotating;
            if (saw_late && has_e) {
                uint64_t nz = 0;
                for (size_t i = 0; i < e_u64; ++i) nz |= e_buf[i];
                has_e = nz != 0;
            }

            uint16_t t_id = 0;
            if (has_t) {
                bool is_new = false;
                const int tid = out.t_tab.intern(t_buf, is_new);
                if (tid < 0) { out.ok = false; return out; }
                if (is_new && op_kw > 0) {
                    if (op_member_xor_nonzero(op_member.data(), op_kw, tau_tmp.data(), tau_tmp.size(), op_acc.data())) {
                        out.refuse = true;
                        out.ok = false;
                        return out;
                    }
                }
                t_id = (uint16_t)tid;
            }

            uint16_t e_id = 0;
            if (has_e) {
                bool is_new = false;
                const int eid = out.e_tab.intern(e_buf, is_new);
                if (eid < 0) { out.ok = false; return out; }
                e_id = (uint16_t)eid;
            }

            const size_t first_l = out.lent.size();
            auto push_col = [&](int32_t c) {
                const uint32_t j = (uint32_t)c;
                const uint32_t k = j < (uint32_t)D ? j : j + padO;
                const uint64_t kw = (uint64_t)(k >> 6);
                const uint64_t km = 1ull << (k & 63);
                if (out.lent.size() > first_l && out.lent.back().word == kw) out.lent.back().mask ^= km;
                else out.lent.push_back(LineEnt{km, kw});
            };
            if (asc) {
                for (int32_t c : tgt) push_col(c);
            } else {
                std::sort(tgt.begin(), tgt.end());
                for (size_t ti = 0; ti < tgt.size();) {
                    size_t tj = ti + 1;
                    while (tj < tgt.size() && tgt[tj] == tgt[ti]) ++tj;
                    if ((tj - ti) & 1u) push_col(tgt[ti]);
                    ti = tj;
                }
            }
            out.lines.push_back(ChunkLine{p, (uint32_t)(out.lent.size() - first_l), e_id, t_id});
        }
        return out;
    };

    // the caller's threads (rs-audit T1: 1 = no worker thread); a speed choice only (chunks merge in file order)
    const size_t n_workers = threads > 1 ? (size_t)threads : 1u;
    const size_t chunk_target = std::clamp<size_t>((file_len + n_workers - 1) / n_workers, 64 * 1024, 1024 * 1024);

    std::vector<std::vector<char>> chunk_bufs(n_workers);
    for (auto& cb : chunk_bufs) cb.reserve(chunk_target + 4096);

    DenseTable g_e(e_u64, 1024), g_t(t_u64, 1024);
    uint64_t global_rotated[16] = {};
    size_t num_lines = 0, num_rotating = 0;
    lent_.clear();
    lent_.reserve(std::min<size_t>(file_len / 256, size_t(1) << 22));
    loff_.assign(1, 0ull);
    ext_pk_.assign(1, 0u);
    ext_ord_of_.clear();
    chains_.clear();
    ChainMap chain_map;
    std::vector<double> line_p;
    double mean_fired = 0.0, mean_ext = 0.0;

    std::string pending_first = std::move(hdr.first_body_line);
    bool eof = false;
    std::vector<uint16_t> e_map, t_map;
    std::string tail_line;

    while (!eof) {
        size_t n_batch = 0;
        for (size_t w = 0; w < n_workers; ++w) {
            std::vector<char>& buf = chunk_bufs[w];
            buf.clear();
            if (!pending_first.empty()) {
                buf.insert(buf.end(), pending_first.begin(), pending_first.end());
                pending_first.clear();
            }
            const size_t rem_want = chunk_target > buf.size() ? chunk_target - buf.size() : 0;
            if (rem_want > 0) {
                const size_t prev_len = buf.size();
                buf.resize(prev_len + rem_want);
                in.read(buf.data() + prev_len, (std::streamsize)rem_want);
                const size_t got = (size_t)in.gcount();
                buf.resize(prev_len + got);
                if (got < rem_want) {
                    eof = true;
                } else if (buf.size() > prev_len && buf.back() != '\n') {
                    tail_line.clear();
                    if (std::getline(in, tail_line)) {
                        buf.insert(buf.end(), tail_line.begin(), tail_line.end());
                        if (!in.eof()) buf.push_back('\n');
                        else eof = true;
                    } else {
                        eof = true;
                    }
                }
            }
            if (!buf.empty()) ++n_batch;
            if (eof) break;
        }
        if (n_batch == 0) break;

        std::vector<ChunkOut> results(n_batch);
        std::vector<std::exception_ptr> werr(n_batch);
        if (n_batch == 1) {
            results[0] = parse_chunk(chunk_bufs[0]);
        } else {
            std::vector<std::thread> workers;
            workers.reserve(n_batch - 1);
            // Any exception while starting workers or parsing chunk 0 (fix round 1, FIX-REVIEW Important-1): every
            // started worker is joined first (a joinable std::thread must never be destroyed). Then a failed thread
            // creation (std::system_error, EAGAIN) falls back to the stream loader (review M1); anything else (a
            // std::bad_alloc from the std::thread constructor's state, or from parse_chunk) is rethrown, and the
            // wrapper names it ("out of memory reading the file at line N").
            std::exception_ptr spawn_err;
            bool spawn_failed = false;
            try {
                for (size_t w = 1; w < n_batch; ++w) {
                    test_spawn_point();
                    workers.emplace_back([&, w]() {
                        try {
                            results[w] = parse_chunk(chunk_bufs[w]);
                        } catch (...) {
                            werr[w] = std::current_exception();
                        }
                    });
                }
            } catch (const std::system_error&) {
                spawn_failed = true;
            } catch (...) {
                spawn_err = std::current_exception();
            }
            if (!spawn_failed && !spawn_err) {
                try {
                    results[0] = parse_chunk(chunk_bufs[0]);
                } catch (...) {
                    spawn_err = std::current_exception();
                }
            }
            for (std::thread& th : workers)
                if (th.joinable()) th.join();
            if (spawn_err) std::rethrow_exception(spawn_err);
            if (spawn_failed) return kParFallback;
            for (std::exception_ptr& ep : werr)
                if (ep) std::rethrow_exception(ep);
        }

        for (ChunkOut& res : results) {
            if (!res.ok) return res.refuse ? kParRefused : kParFallback;
            if (num_lines + res.lines.size() > (size_t)INT32_MAX)
                throw XdemLimitError("xdem: error lines exceed the sampler's limit of 2^31 - 1 lines");
            if (lent_.size() + res.lent.size() > (size_t)UINT32_MAX)
                throw XdemLimitError("xdem: the flip entries exceed the sampler's limit of 2^32 - 1 entries");

            e_map.clear();
            e_map.push_back(0u);
            for (size_t id = 1; id < res.e_tab.count; ++id) {
                bool is_new = false;
                const int gid = g_e.intern(res.e_tab.data.data() + id * e_u64, is_new);
                if (gid < 0) return kParFallback;
                e_map.push_back((uint16_t)gid);
            }
            t_map.clear();
            t_map.push_back(0u);
            for (size_t id = 1; id < res.t_tab.count; ++id) {
                bool is_new = false;
                const int gid = g_t.intern(res.t_tab.data.data() + id * t_u64, is_new);
                if (gid < 0) return kParFallback;
                t_map.push_back((uint16_t)gid);
            }

            for (int w = 0; w < WA; ++w) global_rotated[w] |= res.rotated[w];
            num_rotating += res.num_rotating;

            size_t lent_cursor = lent_.size();
            lent_.insert(lent_.end(), res.lent.begin(), res.lent.end());
            loff_.reserve(loff_.size() + res.lines.size());
            ext_ord_of_.reserve(ext_ord_of_.size() + res.lines.size());
            line_p.reserve(line_p.size() + res.lines.size());

            for (const ChunkLine& cl : res.lines) {
                const size_t line_idx = num_lines++;
                const uint16_t ge = e_map[cl.e_id];
                const uint16_t gt = t_map[cl.t_id];
                const uint32_t pk = ((uint32_t)gt << 16) | (uint32_t)ge;
                uint32_t ord = 0;
                if (pk) {
                    ord = (uint32_t)ext_pk_.size();
                    ext_pk_.push_back(pk);
                }
                ext_ord_of_.push_back(ord);
                line_p.push_back(cl.p);
                const uint32_t beg = (uint32_t)lent_cursor;
                lent_cursor += cl.flip_cnt;
                loff_.push_back(lent_cursor);

                if (cl.p != 0.0) {
                    mean_fired += cl.p;
                    if (pk) mean_ext += cl.p;
                    uint64_t pb;
                    std::memcpy(&pb, &cl.p, sizeof pb);
                    const int c = chain_map.get_or_insert(pb, cl.p, chains_);
                    chains_[(size_t)c].mem.push_back(Member{beg, cl.flip_cnt, ord});
                    chains_[(size_t)c].lines.push_back((int)line_idx);
                }
            }
            pg.text_lines += res.text_lines;
            pg.error_lines = num_lines;
        }
    }
    pg.merged = true;
    std::vector<std::vector<char>>().swap(chunk_bufs);
    std::vector<uint64_t>().swap(hdr.op_member);

    if (tc > (int64_t)num_lines) return kParRefused;   // the stream's "tc ... out of range" (every line was read)

    // the file's counts first: an out-of-memory error from here on names them ("building the sampler"; review M2)
    F_.extended = true;
    F_.D = D;
    F_.O = O;
    F_.r = r;
    F_.m = m;
    F_.tc = tc;
    F_.axes = std::move(hdr.axes);
    D_ = D;
    O_ = O;
    WD_ = WD;
    WO_ = WO;
    WF_ = WF;
    W_ = WF;
    A_ = (int)A;
    WA_ = WA;
    nbD_ = (size_t)(D + 7) / 8;
    nbO_ = (size_t)(O + 7) / 8;
    L_ = num_lines;
    n_rot_ = num_rotating;
    mean_fired_ = mean_fired;

    bool any_unrot = false;
    for (size_t a = 0; a < A; ++a)
        if (!((global_rotated[a >> 6] >> (a & 63)) & 1ull)) {
            any_unrot = true;
            break;
        }
    if (any_unrot) {
        DenseTable g_t2(t_u64, std::max<size_t>(g_t.count, 64));
        std::vector<uint16_t> remap_t;
        remap_t.reserve(g_t.count);
        remap_t.push_back(0u);
        uint64_t masked[16];
        for (size_t id = 1; id < g_t.count; ++id) {
            std::memset(masked, 0, t_u64 * sizeof(uint64_t));
            uint64_t nz = 0;
            const uint64_t* src = g_t.data.data() + id * t_u64;
            for (int w = 0; w < WA; ++w) {
                masked[w] = src[w] & global_rotated[w];
                nz |= masked[w];
            }
            if (!nz) {
                remap_t.push_back(0u);
            } else {
                bool is_new = false;
                const int nid = g_t2.intern(masked, is_new);
                if (nid < 0) return kParFallback;   // unreachable: the masked records are at most the unmasked ones
                remap_t.push_back((uint16_t)nid);
            }
        }
        g_t = std::move(g_t2);
        std::vector<uint32_t> old_pk;
        old_pk.swap(ext_pk_);
        ext_pk_.assign(1, 0u);
        mean_ext = 0.0;
        for (size_t i = 0; i < num_lines; ++i) {
            const uint32_t old_ord = ext_ord_of_[i];
            if (!old_ord) continue;
            const uint32_t pk = old_pk[old_ord];
            const uint32_t ge = pk & 0xffffu;
            const uint32_t gt = remap_t[pk >> 16];
            const uint32_t npk = (gt << 16) | ge;
            if (npk) {
                const uint32_t ord = (uint32_t)ext_pk_.size();
                ext_pk_.push_back(npk);
                ext_ord_of_[i] = ord;
                if (line_p[i] != 0.0) mean_ext += line_p[i];
            } else {
                ext_ord_of_[i] = 0u;
            }
        }
        for (Chain& ch : chains_)
            for (size_t mi = 0; mi < ch.mem.size(); ++mi) ch.mem[mi].xo = ext_ord_of_[(size_t)ch.lines[mi]];
    }
    std::vector<double>().swap(line_p);
    mean_ext_ = mean_ext;

    if (ext_pk_.size() > 1) {
        xa_dense_vn_ = vn;
        xa_e_ = std::move(g_e.data);
        xa_t_ = std::move(g_t.data);
        xa_e_.shrink_to_fit();
        xa_t_.shrink_to_fit();
        ext_pk_.shrink_to_fit();
        xa_.clear();
        xo_of_.clear();
    } else {
        // no extended line: the stream loader's state exactly (construct_from_stream with xa_ = {0}): xo_of_ holds L
        // zeros (canonical_ids reads it when there is no dense table; review I1), no ext_ord_of_
        xa_dense_vn_ = 0;
        xa_e_.clear();
        xa_t_.clear();
        ext_pk_.clear();
        ext_ord_of_.clear();
        xa_.assign(1, 0ull);
        xo_of_.assign(L_, 0u);
        for (Chain& ch : chains_)
            for (Member& mb : ch.mem) mb.xo = 0u;
    }

    lent_.resize(lent_.size() + kEntPad, LineEnt{0, 0});
    lent_.shrink_to_fit();
    loff_.shrink_to_fit();
    r2b_ = {false, "sampler-only mode"};

    img_.assign(A * (size_t)WF, 0ull);
    for (size_t a = 0; a < A; ++a) {
        const Bits& b = F_.axes[a].img;
        uint64_t* out_img = &img_[a * (size_t)WF];
        for (size_t wi = 0; wi < b.w.size(); ++wi)
            for (uint64_t x = b.w[wi]; x; x &= x - 1) {
                const long long j = 64LL * (long long)wi + __builtin_ctzll(x);
                const long long k = j < D ? j : 64LL * WD + (j - D);
                out_img[k >> 6] ^= 1ull << (k & 63);
            }
    }
    build_beta(force_general);
    if (!fast_) build_law_axes();
    if (fast_) build_ycoords();
    cchunks_.clear();
    cchunks_.emplace_back();
    centries_.push_back(CEntry{0, 0, 0});
    cdim_.push_back(0);
    chash_.push_back(hash_c(nullptr, 0));
    cslot_.assign(1024, kCSlotEmpty);
    cslot_mask_ = cslot_.size() - 1;
    cslot_[chash_[0] & cslot_mask_] = pack_cslot(chash_[0], 0);
    load_path_ = kLoadParallel;
    return kParLoaded;
}

void XdemSampler::construct_from_stream(std::istream& in, bool force_general, bool& streamed) {
    struct StreamBuild final : XdemStreamSink {
        XdemSampler& S;
        uint32_t padO = 0;
        std::vector<uint8_t> rotated;
        std::vector<double> line_p;
        std::map<uint64_t, int> chain_of;
        struct DedupSlot { uint32_t off, len; uint64_t h; };
        std::vector<DedupSlot> dedup_slots;
        size_t dedup_mask = 1023, dedup_used = 0;
        std::vector<uint64_t> rec;

        explicit StreamBuild(XdemSampler& s) : S(s), dedup_slots(1024, DedupSlot{0, 0, 0}) {}

        uint32_t intern_rec() {
            const uint64_t h = hash_c(rec.data(), rec.size());
            const uint32_t rlen = (uint32_t)rec.size();
            size_t sl = (size_t)h & dedup_mask;
            for (;;) {
                const DedupSlot d = dedup_slots[sl];
                if (d.off == 0) {
                    if (S.xa_.size() + rec.size() > (size_t)UINT32_MAX)
                        throw XdemLimitError("xdem: the extended lines' exponent and tau entries exceed the sampler's "
                                             "limit of 2^32 - 1 words");
                    const uint32_t off = (uint32_t)S.xa_.size();
                    S.xa_.insert(S.xa_.end(), rec.begin(), rec.end());
                    dedup_slots[sl] = DedupSlot{off, rlen, h};
                    if (2 * (++dedup_used) > dedup_slots.size()) {
                        const size_t ncap = dedup_slots.size() * 2;
                        const size_t nm = ncap - 1;
                        std::vector<DedupSlot> ns(ncap, DedupSlot{0, 0, 0});
                        for (const DedupSlot& e : dedup_slots)
                            if (e.off) {
                                size_t j = (size_t)e.h & nm;
                                while (ns[j].off) j = (j + 1) & nm;
                                ns[j] = e;
                            }
                        dedup_slots.swap(ns);
                        dedup_mask = nm;
                    }
                    return off;
                }
                if (d.h == h && d.len == rlen &&
                    std::memcmp(S.xa_.data() + d.off, rec.data(), (size_t)rlen * sizeof(uint64_t)) == 0)
                    return d.off;
                sl = (sl + 1) & dedup_mask;
            }
        }

        void on_axes(int D, int O, int r, int m, int64_t tc, std::vector<Axis> axes) override {
            S.F_.extended = true;
            S.F_.D = D;
            S.F_.O = O;
            S.F_.r = r;
            S.F_.m = m;
            S.F_.tc = tc;
            S.F_.axes = std::move(axes);
            S.D_ = D;
            S.O_ = O;
            S.WD_ = (D + 63) / 64;
            S.WO_ = (O + 63) / 64;
            S.WF_ = S.WD_ + S.WO_;
            S.W_ = S.WF_;
            S.A_ = (int)S.F_.axes.size();
            S.WA_ = (S.A_ + 63) / 64;
            S.nbD_ = (size_t)(D + 7) / 8;
            S.nbO_ = (size_t)(O + 7) / 8;
            padO = (uint32_t)(64LL * S.WD_ - D);
            rotated.assign((size_t)S.A_, 0u);
            S.xa_.assign(1, 0ull);
            S.loff_.assign(1, 0ull);
        }

        void on_error(int /*lineno*/, double p, const int32_t* flips, size_t nflips, const int32_t* tau, size_t ntau,
                      const Rot* rot, size_t nrot, const Rot* late, size_t nlate) override {
            const size_t i = S.L_;
            if (i >= (size_t)INT32_MAX)
                throw XdemLimitError("xdem: error lines exceed the sampler's limit of 2^31 - 1 lines");
            S.L_ = i + 1;
            if (nrot || nlate) ++S.n_rot_;
            for (size_t k = 0; k < nrot; ++k) rotated[(size_t)rot[k].axis] = 1;
            for (size_t k = 0; k < nlate; ++k) rotated[(size_t)late[k].axis] = 1;

            rec.clear();
            rec.push_back(0ull);
            uint64_t nE = 0, nT = 0;
            size_t a0 = 0, b0 = 0;
            while (a0 < nrot || b0 < nlate) {
                int ax;
                unsigned e = 0;
                if (b0 >= nlate || (a0 < nrot && rot[a0].axis <= late[b0].axis)) {
                    ax = rot[a0].axis;
                    e += rot[a0++].e;
                    if (b0 < nlate && late[b0].axis == ax) e += late[b0++].e;
                } else {
                    ax = late[b0].axis;
                    e += late[b0++].e;
                }
                if (!(e & 3u)) continue;
                const uint64_t w = (uint64_t)(ax >> 6);
                if (!nE || rec[rec.size() - 3] != w) {
                    rec.push_back(w);
                    rec.push_back(0ull);
                    rec.push_back(0ull);
                    ++nE;
                }
                rec[rec.size() - 2] |= (uint64_t)(e & 1u) << (ax & 63);
                rec[rec.size() - 1] |= (uint64_t)((e >> 1) & 1u) << (ax & 63);
            }
            for (size_t k = 0; k < ntau; ++k) {
                const int ax = tau[k];
                const uint64_t w = (uint64_t)(ax >> 6);
                if (!nT || rec[rec.size() - 2] != w) {
                    rec.push_back(w);
                    rec.push_back(0ull);
                    ++nT;
                }
                rec.back() |= 1ull << (ax & 63);
            }
            uint32_t xo = 0;
            if (nE || nT) {
                rec[0] = nE | (nT << 32);
                xo = intern_rec();
            }
            S.xo_of_.push_back(xo);
            line_p.push_back(p);

            const size_t first = S.lent_.size();
            for (size_t k = 0; k < nflips; ++k) {
                const uint32_t j = (uint32_t)flips[k];
                const uint32_t col = j < (uint32_t)S.D_ ? j : j + padO;
                const uint64_t kw = (uint64_t)(col >> 6);
                const uint64_t km = 1ull << (col & 63);
                if (S.lent_.size() > first && S.lent_.back().word == kw) S.lent_.back().mask ^= km;
                else S.lent_.push_back(LineEnt{km, kw});
            }
            if (S.lent_.size() > (size_t)UINT32_MAX)
                throw XdemLimitError("xdem: the flip entries exceed the sampler's limit of 2^32 - 1 entries");
            const uint32_t cnt = (uint32_t)(S.lent_.size() - first);
            S.loff_.push_back(S.lent_.size());

            if (p != 0.0) {
                S.mean_fired_ += p;
                if (xo) S.mean_ext_ += p;
                uint64_t pb;
                std::memcpy(&pb, &p, sizeof pb);
                auto it = chain_of.find(pb);
                int c;
                if (it == chain_of.end()) {
                    c = (int)S.chains_.size();
                    chain_of.emplace(pb, c);
                    Chain ch;
                    ch.p = p;
                    ch.always = p == 1.0;
                    ch.lp = ch.always ? 0.0 : std::log1p(-p);
                    ch.inv_lp = ch.always ? 0.0 : 1.0 / ch.lp;
                    S.chains_.push_back(std::move(ch));
                } else {
                    c = it->second;
                }
                S.chains_[(size_t)c].mem.push_back(Member{(uint32_t)first, cnt, xo});
                S.chains_[(size_t)c].lines.push_back((int)i);
            }
        }
    };

    StreamBuild sb(*this);
    streamed = parse_xdem_v1_stream(in, sb);
    if (!streamed) return;
    load_path_ = kLoadStream;

    // If any declared axis was never rotated, mask unrotated bits out of tau records so xa_, xo_of_, and mean_ext_
    // match full construct() bit-for-bit.
    bool any_unrot = false;
    for (uint8_t r : sb.rotated) any_unrot |= (r == 0);
    if (any_unrot) {
        std::vector<uint64_t> rmask((size_t)WA_, 0ull);
        for (int a = 0; a < A_; ++a)
            if (sb.rotated[(size_t)a]) rmask[(size_t)a >> 6] |= 1ull << (a & 63);
        std::vector<uint64_t> old_xa(1, 0ull);
        old_xa.swap(xa_);
        std::vector<uint32_t> old_xo(L_, 0u);
        old_xo.swap(xo_of_);
        sb.dedup_slots.assign(1024, StreamBuild::DedupSlot{0, 0, 0});
        sb.dedup_mask = 1023;
        sb.dedup_used = 0;
        mean_ext_ = 0.0;
        for (size_t i = 0; i < L_; ++i) {
            const uint32_t xo = old_xo[i];
            if (!xo) continue;
            const uint64_t hdr = old_xa[xo];
            const uint64_t nE = hdr & 0xffffffffu;
            const uint64_t nT = hdr >> 32;
            sb.rec.clear();
            sb.rec.push_back(0ull);
            sb.rec.insert(sb.rec.end(), old_xa.begin() + (long)(xo + 1), old_xa.begin() + (long)(xo + 1 + 3 * nE));
            uint64_t new_nT = 0;
            const size_t base = (size_t)xo + 1 + (size_t)(3 * nE);
            for (uint64_t k = 0; k < nT; ++k) {
                const uint64_t w = old_xa[base + (size_t)(2 * k)];
                const uint64_t masked = old_xa[base + (size_t)(2 * k + 1)] & rmask[(size_t)w];
                if (masked) {
                    sb.rec.push_back(w);
                    sb.rec.push_back(masked);
                    ++new_nT;
                }
            }
            if (nE || new_nT) {
                sb.rec[0] = nE | (new_nT << 32);
                const uint32_t off = sb.intern_rec();
                xo_of_[i] = off;
                if (sb.line_p[i] != 0.0) mean_ext_ += sb.line_p[i];
            }
        }
    }
    std::vector<StreamBuild::DedupSlot>().swap(sb.dedup_slots);
    std::vector<double>().swap(sb.line_p);
    std::vector<uint8_t>().swap(sb.rotated);
    xa_.shrink_to_fit();

    build_dense_xa();
    if (xa_dense_vn_) {
        for (Chain& ch : chains_)
            for (size_t m = 0; m < ch.mem.size(); ++m) ch.mem[m].xo = ext_ord_of_[(size_t)ch.lines[m]];
        // Sampler-only mode: release sparse xa_ and xo_of_ once dense tables are built.
        std::vector<uint64_t>().swap(xa_);
        std::vector<uint32_t>().swap(xo_of_);
    } else if (xa_.size() > 1) {
        // Sparse fallback with deduplicated xa_: assign strictly chronological 1-based ordinals in ext_ord_of_
        // mapping through ext_xo_[ord] -> xa_ offset so sort_ids() always preserves file order.
        ext_ord_of_.assign(L_, 0u);
        ext_xo_.assign(1, 0u);
        for (size_t i = 0; i < L_; ++i) {
            if (!xo_of_[i]) continue;
            ext_ord_of_[i] = (uint32_t)ext_xo_.size();
            ext_xo_.push_back(xo_of_[i]);
        }
        ext_xo_.shrink_to_fit();
        for (Chain& ch : chains_)
            for (size_t m = 0; m < ch.mem.size(); ++m) ch.mem[m].xo = ext_ord_of_[(size_t)ch.lines[m]];
        std::vector<uint32_t>().swap(xo_of_);
    } else {
        for (Chain& ch : chains_)
            for (size_t m = 0; m < ch.mem.size(); ++m) ch.mem[m].xo = 0u;
    }

    lent_.resize(lent_.size() + kEntPad, LineEnt{0, 0});
    lent_.shrink_to_fit();
    loff_.shrink_to_fit();
    r2b_ = {false, "sampler-only mode"};

    img_.assign((size_t)A_ * (size_t)WF_, 0ull);
    for (int a = 0; a < A_; ++a) {
        const Bits& b = F_.axes[(size_t)a].img;
        uint64_t* out = &img_[(size_t)a * WF_];
        for (size_t wi = 0; wi < b.w.size(); ++wi)
            for (uint64_t x = b.w[wi]; x; x &= x - 1) {
                const long long j = 64LL * (long long)wi + __builtin_ctzll(x);
                const long long k = j < D_ ? j : 64LL * WD_ + (j - D_);
                out[k >> 6] ^= 1ull << (k & 63);
            }
    }
    build_beta(force_general);
    if (!fast_) build_law_axes();
    if (fast_) build_ycoords();
    cchunks_.clear();
    cchunks_.emplace_back();
    centries_.push_back(CEntry{0, 0, 0});
    cdim_.push_back(0);
    chash_.push_back(hash_c(nullptr, 0));
    cslot_.assign(1024, kCSlotEmpty);
    cslot_mask_ = cslot_.size() - 1;
    cslot_[chash_[0] & cslot_mask_] = pack_cslot(chash_[0], 0);
}

void XdemSampler::construct(bool force_general) {
    if (cap_ < 1) throw std::invalid_argument("XdemSampler: cache_cap must be >= 1");
    D_ = F_.D;
    O_ = F_.O;
    // int arithmetic on D_ / O_ is safe: the reader bounds D + O by 2^31 - 1 (kMaxColumns), so 64 WF_ <= 2^32
    WD_ = (D_ + 63) / 64;
    WO_ = (O_ + 63) / 64;
    WF_ = WD_ + WO_;
    W_ = WF_;   // the shot row is the readout bits only (no X-pattern words)
    A_ = (int)F_.axes.size();
    WA_ = (A_ + 63) / 64;
    const size_t L = F_.num_lines();
    L_ = L;
    // line ids are int32 in the fired output
    if (L > (size_t)INT32_MAX)
        throw XdemFileError("xdem: " + std::to_string(L) + " error lines exceed the sampler's limit of 2^31 - 1 lines");
    img_.assign((size_t)A_ * (size_t)WF_, 0);
    nbD_ = (size_t)(D_ + 7) / 8;
    nbO_ = (size_t)(O_ + 7) / 8;
    // score_lines (Task 7): read file facts up front before freeing F_'s arrays
    late_axes_ = qeccore::xdem::late_axes(F_);
    r2b_ = qeccore::xdem::r2b_available(F_);
    inv_ = qeccore::xdem::invisible_residues(F_);
    // Trim doubling slack on F_.tau_ax (the only large vector kept as tau_full_) before allocating xa_.
    if (F_.tau_ax.capacity() > F_.tau_ax.size() + (F_.tau_ax.size() >> 3) + 1024) F_.tau_ax.shrink_to_fit();
    // the rotated axes (some line's rot or late field holds them): tau elsewhere is never read
    std::vector<uint8_t> rotated((size_t)A_, 0);
    for (const Rot& x : F_.rot) rotated[(size_t)x.axis] = 1;
    for (const Rot& x : F_.late) rotated[(size_t)x.axis] = 1;
    // Exact pre-count of xa_ words avoids power-of-2 doubling peak RSS on large files.
    size_t xa_words = 1;
    for (size_t i = 0; i < L; ++i) {
        uint64_t a0 = F_.rot_off[i], a1 = F_.rot_off[i + 1], b0 = F_.late_off[i], b1 = F_.late_off[i + 1];
        size_t nE = 0, nT = 0;
        int last_ew = -1;
        while (a0 < a1 || b0 < b1) {
            int ax;
            unsigned e = 0;
            if (b0 >= b1 || (a0 < a1 && F_.rot[a0].axis <= F_.late[b0].axis)) {
                ax = F_.rot[a0].axis;
                e += F_.rot[a0++].e;
                if (b0 < b1 && F_.late[b0].axis == ax) e += F_.late[b0++].e;
            } else {
                ax = F_.late[b0].axis;
                e += F_.late[b0++].e;
            }
            if (!(e & 3)) continue;
            if ((ax >> 6) != last_ew) { last_ew = ax >> 6; ++nE; }
        }
        int last_tw = -1;
        for (uint64_t t = F_.tau_off[i]; t < F_.tau_off[i + 1]; ++t) {
            const int a = F_.tau_ax[t];
            if (!rotated[(size_t)a]) continue;
            if ((a >> 6) != last_tw) { last_tw = a >> 6; ++nT; }
        }
        if (nE || nT) xa_words += 1 + 3 * nE + 2 * nT;
    }
    if (xa_words > (size_t)UINT32_MAX)
        throw XdemFileError("xdem: the extended lines' exponent and tau entries exceed the sampler's limit of "
                            "2^32 - 1 words");
    xo_of_.assign(L, 0);
    xa_.reserve(xa_words);
    xa_.push_back(0);   // offset 0 names no record
    // Each record is written in place at the end of xa_: its header word goes in before its first group (a line with
    // no group writes nothing). xa_words is exact (the loop above applies the same grouping rules), so xa_ never
    // grows past its reserve and every offset is < 2^32 (checked above, before any record); the size check after the
    // loop pins the two loops together.
    for (size_t i = 0; i < L; ++i) {
        // total exponent per axis, (E^< + E^>) mod 4: two ascending lists merged; a 0 total is dropped, a 2 kept; the
        // nonzero totals as word groups (word, bits with E odd, bits with E & 2), words ascending
        uint64_t a0 = F_.rot_off[i], a1 = F_.rot_off[i + 1], b0 = F_.late_off[i], b1 = F_.late_off[i + 1];
        n_rot_ += (a1 > a0) || (b1 > b0);
        size_t at = 0;   // the record's header offset (0: none written yet)
        auto open_rec = [&]() { if (!at) { at = xa_.size(); xa_.push_back(0); } };
        uint64_t nE = 0, nT = 0;
        while (a0 < a1 || b0 < b1) {
            int ax;
            unsigned e = 0;
            if (b0 >= b1 || (a0 < a1 && F_.rot[a0].axis <= F_.late[b0].axis)) {
                ax = F_.rot[a0].axis;
                e += F_.rot[a0++].e;
                if (b0 < b1 && F_.late[b0].axis == ax) e += F_.late[b0++].e;
            } else {
                ax = F_.late[b0].axis;
                e += F_.late[b0++].e;
            }
            if (!(e & 3)) continue;
            if (!nE || xa_[xa_.size() - 3] != (uint64_t)(ax >> 6)) {
                open_rec();
                xa_.push_back((uint64_t)(ax >> 6));
                xa_.push_back(0);
                xa_.push_back(0);
                ++nE;
            }
            xa_[xa_.size() - 2] |= (uint64_t)(e & 1) << (ax & 63);
            xa_[xa_.size() - 1] |= (uint64_t)((e >> 1) & 1) << (ax & 63);
        }
        for (uint64_t t = F_.tau_off[i]; t < F_.tau_off[i + 1]; ++t) {   // ascending axes: same word -> last entry
            const int a = F_.tau_ax[t];
            if (!rotated[(size_t)a]) continue;
            if (!nT || xa_[xa_.size() - 2] != (uint64_t)(a >> 6)) {
                open_rec();
                xa_.push_back((uint64_t)(a >> 6));
                xa_.push_back(0);
                ++nT;
            }
            xa_.back() |= 1ull << (a & 63);
        }
        if (!at) continue;   // not extended (no group)
        xa_[at] = nE | nT << 32;
        xo_of_[i] = (uint32_t)at;
    }
    if (xa_.size() != xa_words)
        throw std::logic_error("XdemSampler: the xa_ pre-count disagrees with the records written (engine bug)");
    build_dense_xa();
    // F_.rot is now baked into xa_ (and early_off_ preserves non-emptiness); release F_.rot before lent_/kl_.
    early_off_ = std::move(F_.rot_off);
    std::vector<uint64_t>().swap(F_.rot_off);
    std::vector<Rot>().swap(F_.rot);
    // the per-line flip arena: the File's sorted distinct columns mapped to the internal layout (monotone, so still
    // ascending and distinct)
    loff_.reserve(L + 1);
    loff_.push_back(0);
    const uint32_t padO = (uint32_t)(64LL * WD_ - D_);   // observable column D + o -> bit 64 WD_ + o
    std::map<uint64_t, int> chain_of;   // p's bit pattern -> chain (first appearance order kept by index)
    for (size_t i = 0; i < L; ++i) {
        const size_t first = lent_.size();
        for (uint64_t t = F_.flip_off[i]; t < F_.flip_off[i + 1]; ++t) {
            const uint32_t j = (uint32_t)F_.flip_cols[t];
            const uint32_t k = j < (uint32_t)D_ ? j : j + padO;   // bits arrive ascending: same word -> last entry
            if (lent_.size() > first && lent_.back().word == (k >> 6)) lent_.back().mask ^= 1ull << (k & 63);
            else lent_.push_back({1ull << (k & 63), (uint64_t)(k >> 6)});
        }
        loff_.push_back(lent_.size());
        const double p = F_.p[i];
        if (!(p >= 0.0 && p <= 1.0))
            throw XdemFileError("xdem: line " + std::to_string(F_.src_line.empty() ? 0 : F_.src_line[i]) +
                                ": error probability outside [0, 1]");
        if (p == 0.0) continue;
        mean_fired_ += p;
        if (xo_of_[i]) mean_ext_ += p;
        uint64_t pb;
        std::memcpy(&pb, &p, sizeof pb);
        auto it = chain_of.find(pb);
        int c;
        if (it == chain_of.end()) {
            c = (int)chains_.size();
            chain_of.emplace(pb, c);
            Chain ch;
            ch.p = p;
            ch.always = p == 1.0;
            ch.lp = ch.always ? 0.0 : std::log1p(-p);
            ch.inv_lp = ch.always ? 0.0 : 1.0 / ch.lp;
            chains_.push_back(std::move(ch));
        } else {
            c = it->second;
        }
        chains_[(size_t)c].mem.push_back(Member{0, 0, xa_dense_vn_ ? ext_ord_of_[i] : xo_of_[i]});
        chains_[(size_t)c].lines.push_back((int)i);
    }
    if (lent_.size() > (size_t)UINT32_MAX)
        throw XdemFileError("xdem: the flip entries exceed the sampler's limit of 2^32 - 1 entries");
    lent_.resize(lent_.size() + kEntPad, LineEnt{0, 0});   // zero tail: an empty last line reads kEntPad of it
    for (Chain& ch : chains_)
        for (size_t m = 0; m < ch.mem.size(); ++m) {
            const size_t i = (size_t)ch.lines[m];
            ch.mem[m].beg = (uint32_t)loff_[i];
            ch.mem[m].cnt = (uint32_t)(loff_[i + 1] - loff_[i]);
        }
    lent_.shrink_to_fit();
    std::vector<double>().swap(F_.p);
    std::vector<uint64_t>().swap(F_.flip_off);
    std::vector<int32_t>().swap(F_.flip_cols);
    std::vector<int32_t>().swap(F_.src_line);
    // Exact pre-count of kl_ words avoids doubling slack.
    size_t kl_words = 1;
    for (size_t i = 0; i < L; ++i) {
        const uint64_t b0 = F_.late_off[i], b1 = F_.late_off[i + 1];
        if (b0 == b1) continue;
        size_t nw = 0;
        int last_w = -1;
        for (uint64_t k = b0; k < b1; ++k) {
            const int w = F_.late[k].axis >> 6;
            if (w != last_w) { last_w = w; ++nw; }
        }
        kl_words += 1 + 3 * nw;
    }
    kl_of_.assign(L, 0);
    kl_.reserve(kl_words);
    kl_.assign(1, 0);   // offset 0 names no record
    for (size_t i = 0; i < L; ++i) {   // E^> as word groups (w, bits with e odd, bits with e & 2); axes ascending
        const uint64_t b0 = F_.late_off[i], b1 = F_.late_off[i + 1];
        if (b0 == b1) continue;
        const size_t at = kl_.size();
        kl_.push_back(0);
        for (uint64_t k = b0; k < b1; ++k) {
            const int a = F_.late[k].axis, e = F_.late[k].e;
            if (kl_[at] == 0 || kl_[kl_.size() - 3] != (uint64_t)(a >> 6)) {
                kl_.insert(kl_.end(), {(uint64_t)(a >> 6), 0, 0});
                ++kl_[at];
            }
            kl_[kl_.size() - 2] |= (uint64_t)(e & 1) << (a & 63);
            kl_[kl_.size() - 1] |= (uint64_t)((e >> 1) & 1) << (a & 63);
        }
        if (at > (size_t)UINT32_MAX) throw XdemFileError("xdem: the late exponents exceed the scorer's limit of 2^32 - 1 words");
        kl_of_[i] = (uint32_t)at;
    }
    if (kl_.size() != kl_words)
        throw std::logic_error("XdemSampler: the kl_ pre-count disagrees with the records written (engine bug)");
    late_off_ = std::move(F_.late_off);
    tau_full_off_ = std::move(F_.tau_off);
    tau_full_ = std::move(F_.tau_ax);
    // the lines now live in the arenas only: release the remaining File vectors (law_into reads the header alone)
    std::vector<uint64_t>().swap(F_.tau_off);
    std::vector<int32_t>().swap(F_.tau_ax);
    std::vector<uint64_t>().swap(F_.late_off);
    std::vector<Rot>().swap(F_.late);
    for (int a = 0; a < A_; ++a) {
        const Bits& b = F_.axes[(size_t)a].img;
        uint64_t* out = &img_[(size_t)a * WF_];
        for (size_t wi = 0; wi < b.w.size(); ++wi)
            for (uint64_t x = b.w[wi]; x; x &= x - 1) {
                const long long j = 64LL * (long long)wi + __builtin_ctzll(x);
                const long long k = j < D_ ? j : 64LL * WD_ + (j - D_);
                out[k >> 6] ^= 1ull << (k & 63);
            }
    }
    build_beta(force_general);
    if (!fast_) build_law_axes();   // the general path's law code (force_general only)
    if (fast_) build_ycoords();
    cchunks_.clear();
    cchunks_.emplace_back();   // chunk 0: holds entry 0 ({0}) and any copied entries
    centries_.push_back(CEntry{0, 0, 0});
    cdim_.push_back(0);
    chash_.push_back(hash_c(nullptr, 0));
    cslot_.assign(1024, kCSlotEmpty);
    cslot_mask_ = cslot_.size() - 1;
    cslot_[chash_[0] & cslot_mask_] = pack_cslot(chash_[0], 0);
}

void XdemSampler::build_dense_xa() {
    xa_dense_vn_ = 0;
    xa_e_.clear();
    xa_t_.clear();
    ext_pk_.clear();
    ext_ord_of_.clear();
    if (WA_ <= 0 || WA_ > 16 || xa_.size() <= 1) return;
    const int vn = (WA_ + 1) / 2;
    const size_t e_u64 = (size_t)(4 * vn);
    const size_t t_u64 = (size_t)(2 * vn);
    size_t n_ext = 0;
    for (uint32_t xo : xo_of_) n_ext += xo != 0;
    if (!n_ext) return;

    struct DenseIntern {
        XdemLineWords data;
        size_t stride;
        std::vector<int32_t> slots;
        std::vector<uint64_t> hashes;
        size_t count = 1;
        DenseIntern(size_t s, size_t init_cap) : stride(s) {
            size_t cap = 64;
            while (cap < init_cap * 2) cap <<= 1;
            data.reserve((init_cap + 1) * s);
            data.resize(s, 0ull);   // record 0 = all zeros sentinel
            slots.assign(cap, -1);
            hashes.reserve(init_cap + 1);
            hashes.push_back(0ull);
        }
        int intern(const uint64_t* key) {
            const uint64_t h = hash_c(key, stride);
            if (2 * (count + 1) > slots.size()) {
                std::vector<int32_t> ns(slots.size() * 2, -1);
                const size_t m = ns.size() - 1;
                for (int32_t x : slots)
                    if (x >= 0) {
                        size_t j = (size_t)hashes[(size_t)x] & m;
                        while (ns[j] >= 0) j = (j + 1) & m;
                        ns[j] = x;
                    }
                slots.swap(ns);
            }
            const size_t mask = slots.size() - 1;
            size_t i = (size_t)h & mask;
            const uint64_t* dp = data.data();
            for (;;) {
                const int32_t x = slots[i];
                if (x < 0) {
                    if (count >= 65536) return -1;
                    const size_t id = count++;
                    data.insert(data.end(), key, key + stride);
                    hashes.push_back(h);
                    slots[i] = (int32_t)id;
                    return (int)id;
                }
                const size_t xu = (size_t)x;
                if (hashes[xu] == h && std::memcmp(dp + xu * stride, key, stride * sizeof(uint64_t)) == 0)
                    return x;
                i = (i + 1) & mask;
            }
        }
    };

    DenseIntern e_int(e_u64, std::min<size_t>(std::max<size_t>(n_ext / 16, 64), 4096));
    DenseIntern t_int(t_u64, std::min<size_t>(std::max<size_t>(n_ext / 8, 64), 8192));
    ext_pk_.reserve(n_ext + 1);
    ext_pk_.push_back(0u);
    ext_ord_of_.assign(L_, 0u);
    uint64_t e_buf[32], t_buf[16];
    const uint64_t* xa = xa_.data();
    for (size_t i = 0; i < L_; ++i) {
        const uint32_t xo = xo_of_[i];
        if (!xo) continue;
        const uint64_t* r = xa + xo;
        const uint64_t nE = r[0] & 0xffffffffu;
        const uint64_t nT = r[0] >> 32;
        int e_id = 0;
        if (nE) {
            std::memset(e_buf, 0, e_u64 * sizeof(uint64_t));
            const uint64_t* g = r + 1;
            for (uint64_t k = 0; k < nE; ++k, g += 3) {
                const size_t w = (size_t)g[0];
                e_buf[w] = g[1];
                e_buf[(size_t)(2 * vn) + w] = g[2];
            }
            e_id = e_int.intern(e_buf);
            if (e_id < 0) {
                ext_pk_.clear();
                ext_ord_of_.clear();
                return;
            }
        }
        int t_id = 0;
        if (nT) {
            std::memset(t_buf, 0, t_u64 * sizeof(uint64_t));
            const uint64_t* t = r + 1 + 3 * nE;
            for (uint64_t k = 0; k < nT; ++k, t += 2) t_buf[(size_t)t[0]] = t[1];
            t_id = t_int.intern(t_buf);
            if (t_id < 0) {
                ext_pk_.clear();
                ext_ord_of_.clear();
                return;
            }
        }
        const uint32_t ord = (uint32_t)ext_pk_.size();
        ext_pk_.push_back(((uint32_t)t_id << 16) | (uint32_t)e_id);
        ext_ord_of_[i] = ord;
    }
    xa_e_ = std::move(e_int.data);
    xa_t_ = std::move(t_int.data);
    xa_e_.shrink_to_fit();
    xa_t_.shrink_to_fit();
    xa_dense_vn_ = vn;
}

void XdemSampler::build_ycoords() {
    // E: the fully reduced echelon of the beta_L observable parts bLo_ (pivot = highest bit; the beta_L are independent
    // with zero detector part, so their observable parts are independent), rows by ascending pivot P_k; yA_[j] bit k =
    // bit P_k of bLo_[j] (bLo_[j] = sum_k yA_[j]_k E_k: E_k alone holds bit P_k)
    const int rL = rhoL_, WO = WO_;
    yW_ = (rL + 63) / 64;
    yA_.assign((size_t)rL * (size_t)yW_, 0);
    yE_.assign((size_t)rL * (size_t)WO, 0);
    y_is_id_ = false;
    yntab_ = 0;
    ytab_.clear();
    y_piv_.clear();
    ax_dual_built_ = false;
    ax_dw_ = 0;
    ax_gd_.clear();
    ax_gy_.clear();
    if (!rL) return;
    std::vector<uint64_t> E(bLo_.begin(), bLo_.begin() + (long)rL * WO);
    std::vector<uint64_t> pm((size_t)WO, 0);
    std::vector<int> pidx((size_t)WO * 64, 0), ord((size_t)rL, 0);
    if (rref_high<0>(E.data(), rL, WO, pm.data(), pidx.data()) != rL)
        throw std::logic_error("xdem: dependent beta_L observable parts (internal)");
    rows_desc(pm.data(), WO, pidx.data(), ord.data());
    std::vector<int> P((size_t)rL);
    for (int k = 0; k < rL; ++k) {   // ascending pivot: k-th from the bottom of rows_desc's order
        const int i = ord[(size_t)(rL - 1 - k)];
        P[(size_t)k] = highest(&E[(size_t)i * WO], WO);
        std::copy(&E[(size_t)i * WO], &E[(size_t)(i + 1) * WO], &yE_[(size_t)k * WO]);
    }
    y_piv_ = P;
    for (int j = 0; j < rL; ++j)
        for (int k = 0; k < rL; ++k)
            if ((bLo_[(size_t)j * WO + (size_t)(P[(size_t)k] >> 6)] >> (P[(size_t)k] & 63)) & 1ull)
                yA_[(size_t)j * yW_ + (size_t)(k >> 6)] |= 1ull << (k & 63);
    // Check whether yE_ is the identity matrix (common whenever rhoL_ == O_, e.g. bt27/bt81/merlin).
    bool y_id = (yW_ == WO);
    for (int k = 0; y_id && k < rL; ++k) {
        const int w0 = k >> 6;
        const uint64_t b0 = 1ull << (k & 63);
        for (int w = 0; w < WO; ++w) {
            if (yE_[(size_t)k * WO + (size_t)w] != (w == w0 ? b0 : 0ull)) {
                y_id = false;
                break;
            }
        }
    }
    y_is_id_ = y_id;
    // 8-bit byte lookup table for yE_ * ckey (skipped when y_is_id_; capped at 2 MiB).
    const int ynt = (rL + 7) / 8;
    if (!y_id && (size_t)ynt * 256 * (size_t)WO <= 262144) {
        yntab_ = ynt;
        ytab_.assign((size_t)ynt * 256 * (size_t)WO, 0ull);
        for (int t = 0; t < ynt; ++t)
            for (int val = 1; val < 256; ++val) {
                const int j = t * 8 + __builtin_ctz((unsigned)val);
                const size_t prev = ((size_t)t * 256 + (size_t)(val & (val - 1))) * (size_t)WO;
                const size_t dst = ((size_t)t * 256 + (size_t)val) * (size_t)WO;
                for (int w = 0; w < WO; ++w)
                    ytab_[dst + (size_t)w] = ytab_[prev + (size_t)w] ^ (j < rL ? yE_[(size_t)j * WO + (size_t)w] : 0ull);
            }
    }
    // Precompute dual gamma -> (beta_D, y_E) coordinates for CW_ >= 2 when rD < rhoL_ && rD <= 64.
    gd_64_.clear();
    gy_w_.clear();
#if defined(__SIZEOF_INT128__)
    gy_128_.clear();
#endif
    const int rD = rho_ - rL;
    if (CW_ >= 2 && rD < rL && rD <= 64) {
        gd_64_.assign((size_t)rho_, 0ull);
#if defined(__SIZEOF_INT128__)
        if (CW_ == 2) gy_128_.assign((size_t)rho_, (u128)0);
        else
#endif
            gy_w_.assign((size_t)rho_ * (size_t)yW_, 0ull);
        std::vector<uint64_t> gamma_l((size_t)WF_, 0ull), v((size_t)WF_, 0ull), chk((size_t)WF_, 0ull);
        std::vector<uint64_t> e_l((size_t)CW_, 0ull);
        for (int l = 0; l < rho_; ++l) {
            std::fill(gamma_l.begin(), gamma_l.end(), 0ull);
            std::fill(e_l.begin(), e_l.end(), 0ull);
            e_l[(size_t)l >> 6] = 1ull << (l & 63);
            xor_gamma(gamma_l.data(), e_l.data());
            v = gamma_l;
            uint64_t gd = 0;
            for (int i = 0; i < rD; ++i) {
                const int p = pD_[(size_t)i];
                if ((v[(size_t)p >> 6] >> (p & 63)) & 1ull) {
                    for (int w = 0; w < WD_; ++w) v[(size_t)w] ^= bDd_[(size_t)i * WD_ + w];
                    for (int w = 0; w < WO; ++w) v[(size_t)(WD_ + w)] ^= betaO_[(size_t)i * WO + w];
                    gd |= 1ull << i;
                }
            }
            for (int w = 0; w < WD_; ++w)
                if (v[(size_t)w]) throw std::logic_error("xdem: dual gamma detector reduction failed (internal)");
            std::fill(chk.begin(), chk.end(), 0ull);
            for (int i = 0; i < rD; ++i)
                if ((gd >> i) & 1ull) {
                    for (int w = 0; w < WD_; ++w) chk[(size_t)w] ^= bDd_[(size_t)i * WD_ + w];
                    for (int w = 0; w < WO; ++w) chk[(size_t)(WD_ + w)] ^= betaO_[(size_t)i * WO + w];
                }
#if defined(__SIZEOF_INT128__)
            if (CW_ == 2) {
                u128 gy = 0;
                for (int k = 0; k < rL; ++k) {
                    const int pk = P[(size_t)k];
                    if ((v[(size_t)(WD_ + (pk >> 6))] >> (pk & 63)) & 1ull) {
                        gy |= (u128)1 << k;
                        for (int w = 0; w < WO; ++w) chk[(size_t)(WD_ + w)] ^= yE_[(size_t)k * WO + w];
                    }
                }
                gy_128_[(size_t)l] = gy;
            } else
#endif
            {
                uint64_t* gy = &gy_w_[(size_t)l * (size_t)yW_];
                for (int k = 0; k < rL; ++k) {
                    const int pk = P[(size_t)k];
                    if ((v[(size_t)(WD_ + (pk >> 6))] >> (pk & 63)) & 1ull) {
                        gy[(size_t)k >> 6] |= 1ull << (k & 63);
                        for (int w = 0; w < WO; ++w) chk[(size_t)(WD_ + w)] ^= yE_[(size_t)k * WO + w];
                    }
                }
            }
            if (chk != gamma_l) throw std::logic_error("xdem: dual gamma coordinate reconstruction mismatch (internal)");
            gd_64_[(size_t)l] = gd;
        }
    }
}

void XdemSampler::build_ax_dual_m() {
    ax_dual_built_ = true;
    ax_dw_ = 0;
    ax_gd_.clear();
    ax_gy_.clear();
    if (CW_ < 2 || !rhoL_) return;
    const int rL = rhoL_, rD = rho_ - rL, WO = WO_;
    const int ax_dw = (rD + 63) / 64;
    ax_dw_ = ax_dw;
    ax_gd_.assign((size_t)A_ * (size_t)ax_dw, 0ull);
    ax_gy_.assign((size_t)A_ * (size_t)yW_, 0ull);
    std::vector<uint64_t> v((size_t)WF_, 0ull);
    for (int a = 0; a < A_; ++a) {
        std::copy(&img_[(size_t)a * WF_], &img_[(size_t)(a + 1) * WF_], v.begin());
        uint64_t* gd = ax_dw ? &ax_gd_[(size_t)a * (size_t)ax_dw] : nullptr;
        for (int i = 0; i < rD; ++i) {
            const int p = pD_[(size_t)i];
            if ((v[(size_t)p >> 6] >> (p & 63)) & 1ull) {
                for (int w = 0; w < WD_; ++w) v[(size_t)w] ^= bDd_[(size_t)i * WD_ + (size_t)w];
                for (int w = 0; w < WO; ++w) v[(size_t)(WD_ + w)] ^= betaO_[(size_t)i * WO + (size_t)w];
                gd[i >> 6] |= 1ull << (i & 63);
            }
        }
        for (int w = 0; w < WD_; ++w)
            if (v[(size_t)w]) throw std::logic_error("xdem: axis detector reduction failed (internal)");
        uint64_t* gy = &ax_gy_[(size_t)a * (size_t)yW_];
        for (int k = 0; k < rL; ++k) {
            const int pk = y_piv_[(size_t)k];
            if ((v[(size_t)(WD_ + (pk >> 6))] >> (pk & 63)) & 1ull) gy[k >> 6] |= 1ull << (k & 63);
        }
    }
}

void XdemSampler::build_beta(bool force_general) {
    // basis beta of span(img_a): first the vectors with independent detector parts (beta_D, pivot = lowest detector
    // bit), then a basis of the remaining zero-detector residuals (beta_L, pivot = highest bit); T_a = coordinates.
    fast_ = fast1_ = false;
    r_ = F_.r;
    if (force_general) return;
    if (A_ == 0) {   // no axes (a conventional DEM): no law to compute; post_fast is never reached
        fast_ = fast1_ = true;
        return;
    }
    if (r_ > 64) return build_multi();
    std::vector<std::vector<uint64_t>> bD, bL;
    std::vector<int> pD, pL;
    std::vector<uint64_t> cD((size_t)A_, 0), cL((size_t)A_, 0);
    std::vector<int> crD, crL;   // the axis that created each beta_D / beta_L vector (image_kappa)
    for (int a = 0; a < A_; ++a) {
        std::vector<uint64_t> v(img_.begin() + (long)a * WF_, img_.begin() + (long)(a + 1) * WF_);
        for (size_t i = 0; i < bD.size(); ++i)
            if ((v[(size_t)pD[i] >> 6] >> (pD[i] & 63)) & 1ull) {
                for (int w = 0; w < WF_; ++w) v[(size_t)w] ^= bD[i][(size_t)w];
                cD[(size_t)a] ^= 1ull << i;
            }
        int pd = -1;
        for (int w = 0; w < WD_ && pd < 0; ++w)
            if (v[(size_t)w]) pd = w * 64 + __builtin_ctzll(v[(size_t)w]);
        if (pd >= 0) {
            if (bD.size() + bL.size() >= 64) return build_multi();   // rho > 64: multi-word coordinates
            cD[(size_t)a] ^= 1ull << bD.size();
            crD.push_back(a);
            pD.push_back(pd);
            bD.push_back(std::move(v));
            continue;
        }
        for (size_t i = 0; i < bL.size(); ++i)
            if ((v[(size_t)pL[i] >> 6] >> (pL[i] & 63)) & 1ull) {
                for (int w = 0; w < WF_; ++w) v[(size_t)w] ^= bL[i][(size_t)w];
                cL[(size_t)a] ^= 1ull << i;
            }
        const int ph = highest(v.data(), WF_);
        if (ph >= 0) {
            if (bD.size() + bL.size() >= 64) return build_multi();
            cL[(size_t)a] ^= 1ull << bL.size();
            crL.push_back(a);
            pL.push_back(ph);
            bL.push_back(std::move(v));
        }
    }
    const int rD = (int)bD.size(), rL = (int)bL.size();
    rho_ = rD + rL;
    rhoL_ = rL;
    rmask_ = r_ >= 64 ? ~0ull : (r_ ? (1ull << r_) - 1 : 0ull);
    Tc_.assign((size_t)A_, 0);
    Kc_.assign((size_t)A_, 0);
    bb_.assign((size_t)A_, 0);
    for (int a = 0; a < A_; ++a) {
        Tc_[(size_t)a] = cD[(size_t)a] | (rL ? cL[(size_t)a] << rD : 0ull);   // rL > 0 implies rD < 64
        const Axis& ax = F_.axes[(size_t)a];
        Kc_[(size_t)a] = ax.k.empty() ? 0ull : ax.k[0];
        bb_[(size_t)a] = (uint8_t)ax.b;
    }
    Kg_.assign((size_t)A_, 0);
    crD.insert(crD.end(), crL.begin(), crL.end());
    creator_ = crD;
    image_kappa(Tc_.data(), 1, creator_, Tc_.data(), 1, Kg_.data(), 1);
    std::vector<std::vector<uint64_t>> beta = bD;
    for (auto& v : bL) beta.push_back(v);
    ntab_ = (rho_ + 7) / 8;
    btab_.assign((size_t)ntab_ * 256 * WF_, 0);
    for (int t = 0; t < ntab_; ++t)
        for (int v = 1; v < 256; ++v) {
            const int j = t * 8 + __builtin_ctz((unsigned)v);
            uint64_t* dst = &btab_[((size_t)t * 256 + (size_t)v) * WF_];
            const uint64_t* prev = &btab_[((size_t)t * 256 + (size_t)(v & (v - 1))) * WF_];
            for (int w = 0; w < WF_; ++w) dst[w] = prev[w] ^ (j < rho_ ? beta[(size_t)j][(size_t)w] : 0ull);
        }
    betaO_.assign((size_t)rho_ * WO_, 0);
    for (int j = 0; j < rho_; ++j)
        for (int w = 0; w < WO_; ++w) betaO_[(size_t)j * WO_ + w] = beta[(size_t)j][(size_t)(WD_ + w)];
    // score_lines' coordinates (law_given / law_has / law_in_c): beta_D's detector parts and pivots, beta_L's
    // observable parts and pivots (a beta_L vector has no detector bit, so its highest bit is an observable bit)
    bDd_.clear();
    bLo_.clear();
    for (int i = 0; i < rD; ++i) bDd_.insert(bDd_.end(), bD[(size_t)i].begin(), bD[(size_t)i].begin() + WD_);
    for (int i = 0; i < rL; ++i) bLo_.insert(bLo_.end(), bL[(size_t)i].begin() + WD_, bL[(size_t)i].end());
    pD_ = pD;
    pL_.clear();
    for (int p : pL) pL_.push_back(p - 64 * WD_);
    // Acceleration tables for post_fast: tc_eq_kg_, bit-packed bb_bits_, CSR S_j gather (A <= 2048),
    // padded 64-byte-aligned Tc/Kg, and 16 KB raw-gauge-to-beta lookup table tau_mtab_.
    tc_eq_kg_ = (Tc_.size() == Kg_.size()) && std::equal(Tc_.begin(), Tc_.end(), Kg_.begin());
    bb_bits_.assign((size_t)WA_, 0ull);
    for (int a = 0; a < A_; ++a)
        if (bb_[(size_t)a]) bb_bits_[(size_t)a >> 6] |= 1ull << (a & 63);
    sj_off_.clear();
    sj_axes_.clear();
    tc_pad_.clear();
    kg_pad_.clear();
    tc_nib_tab_.clear();
    ch4_off_.clear();
    ch4_bits_.clear();
    ch4_m12_.clear();
    ch4_m34_.clear();
    ch4_m56_.clear();
    ch4_m78_.clear();
    ch4_m9p_.clear();
    ch4_fix_.clear();
    if (A_ <= 2048 && rho_ > 0) {
        std::vector<uint32_t> cnt((size_t)rho_, 0u);
        size_t tot = 0;
        constexpr uint32_t kDummy4_64 = 64u | (65u << 8) | (66u << 16) | (67u << 24);
        constexpr uint64_t kDummy8_64 = (uint64_t)kDummy4_64 | ((uint64_t)kDummy4_64 << 32);
        ch4_off_.assign((size_t)A_ + 1, 0u);
        ch4_m12_.assign((size_t)WA_, 0ull);
        ch4_m34_.assign((size_t)WA_, 0ull);
        ch4_m56_.assign((size_t)WA_, 0ull);
        ch4_m78_.assign((size_t)WA_, 0ull);
        ch4_m9p_.assign((size_t)WA_, 0ull);
        ch4_fix_.assign((size_t)A_, kDummy8_64);
        for (int a = 0; a < A_; ++a) {
            uint8_t bits[64];
            size_t nb = 0;
            for (uint64_t g = Tc_[(size_t)a]; g; g &= g - 1) {
                const int j = __builtin_ctzll(g);
                ++cnt[(size_t)j];
                bits[nb++] = (uint8_t)j;
            }
            tot += nb;
            auto pack4 = [&](size_t off) -> uint32_t {
                return (uint32_t)bits[off] | ((uint32_t)bits[off + 1] << 8) | ((uint32_t)bits[off + 2] << 16) |
                       ((uint32_t)bits[off + 3] << 24);
            };
            if (nb) {
                if (nb <= 2) {
                    for (size_t k = nb; k < 4; ++k) bits[k] = (uint8_t)(64 + (k & 3));
                    ch4_m12_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)kDummy4_64 << 32);
                } else if (nb <= 4) {
                    for (size_t k = nb; k < 4; ++k) bits[k] = (uint8_t)(64 + (k & 3));
                    ch4_m34_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)kDummy4_64 << 32);
                } else if (nb <= 6) {
                    for (size_t k = nb; k < 8; ++k) bits[k] = (uint8_t)(64 + (k & 3));
                    ch4_m56_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)pack4(4) << 32);
                } else if (nb <= 8) {
                    for (size_t k = nb; k < 8; ++k) bits[k] = (uint8_t)(64 + (k & 3));
                    ch4_m78_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)pack4(4) << 32);
                } else {
                    const size_t nch = (nb + 3) / 4;
                    for (size_t k = nb; k < nch * 4; ++k) bits[k] = (uint8_t)(64 + (k & 3));
                    ch4_m9p_[(size_t)a >> 6] |= 1ull << (a & 63);
                    for (size_t c = 0; c < nch; ++c) ch4_bits_.push_back(pack4(4 * c));
                }
            }
            ch4_off_[(size_t)a + 1] = (uint32_t)ch4_bits_.size();
        }
        sj_off_.assign((size_t)rho_ + 1, 0u);
        for (int j = 0; j < rho_; ++j) sj_off_[(size_t)j + 1] = sj_off_[(size_t)j] + cnt[(size_t)j];
        std::vector<uint32_t> cur(sj_off_.begin(), sj_off_.begin() + rho_);
        sj_axes_.assign(tot, 0u);
        for (int a = 0; a < A_; ++a)
            for (uint64_t g = Tc_[(size_t)a]; g; g &= g - 1) {
                const int j = __builtin_ctzll(g);
                sj_axes_[cur[(size_t)j]++] = (uint16_t)a;
            }
        tc_pad_.assign((size_t)WA_ * 64, 0ull);
        std::copy(Tc_.begin(), Tc_.end(), tc_pad_.begin());
        if (!tc_eq_kg_) {
            kg_pad_.assign((size_t)WA_ * 64, 0ull);
            std::copy(Kg_.begin(), Kg_.end(), kg_pad_.begin());
        }
        if (WA_ <= 32) {
            tc_nib_tab_.assign((size_t)WA_ * 256, 0ull);
            for (int w = 0; w < WA_; ++w) {
                for (int nib = 0; nib < 16; ++nib) {
                    const size_t b = (size_t)w * 64 + (size_t)nib * 4;
                    const uint64_t g0 = tc_pad_[b], g1 = tc_pad_[b + 1], g2 = tc_pad_[b + 2], g3 = tc_pad_[b + 3];
                    uint64_t* dst = tc_nib_tab_.data() + (size_t)w * 256 + (size_t)nib * 16;
                    dst[0] = 0;
                    dst[1] = g0;
                    dst[2] = g1;
                    dst[3] = g0 ^ g1;
                    dst[4] = g2;
                    dst[5] = g2 ^ g0;
                    dst[6] = g2 ^ g1;
                    dst[7] = g2 ^ dst[3];
                    dst[8] = g3;
                    dst[9] = g3 ^ g0;
                    dst[10] = g3 ^ g1;
                    dst[11] = g3 ^ dst[3];
                    dst[12] = g3 ^ g2;
                    dst[13] = g3 ^ dst[5];
                    dst[14] = g3 ^ dst[6];
                    dst[15] = g3 ^ dst[7];
                }
            }
        }
    }
    fast_tau_via_col_ = false;
    tau_mtab_.clear();
    if (tc_eq_kg_ && rho_ > 0 && rho_ <= 64 && r_ > 0 && r_ <= 64) {
        uint64_t mat[64], rhs[64];
        for (int i = 0; i < rho_; ++i) {
            const int a = creator_[(size_t)i];
            mat[i] = Tc_[(size_t)a];
            rhs[i] = Kc_[(size_t)a];
        }
        bool ok = true;
        for (int col = 0; col < rho_; ++col) {
            const uint64_t bit = 1ull << col;
            int pr = -1;
            for (int row = col; row < rho_; ++row)
                if (mat[row] & bit) {
                    pr = row;
                    break;
                }
            if (pr < 0) {
                ok = false;
                break;
            }
            std::swap(mat[col], mat[pr]);
            std::swap(rhs[col], rhs[pr]);
            const uint64_t mp = mat[col], rp = rhs[col];
            for (int row = 0; row < rho_; ++row)
                if (row != col && (mat[row] & bit)) {
                    mat[row] ^= mp;
                    rhs[row] ^= rp;
                }
        }
        for (int a = 0; ok && a < A_; ++a) {
            uint64_t got = 0;
            for (uint64_t g = Tc_[(size_t)a]; g; g &= g - 1) got ^= rhs[__builtin_ctzll(g)];
            if (got != Kc_[(size_t)a]) ok = false;
        }
        if (ok) {
            uint64_t m_col[64] = {};
            for (int j = 0; j < rho_; ++j)
                for (uint64_t u = rhs[j]; u; u &= u - 1) m_col[__builtin_ctzll(u)] |= 1ull << j;
            const int nt = (r_ + 7) / 8;
            tau_mtab_.assign((size_t)nt * 256, 0ull);
            for (int t = 0; t < nt; ++t)
                for (int val = 1; val < 256; ++val) {
                    const int b = t * 8 + __builtin_ctz((unsigned)val);
                    const uint64_t prev = tau_mtab_[(size_t)t * 256 + (size_t)(val & (val - 1))];
                    tau_mtab_[(size_t)t * 256 + (size_t)val] = prev ^ (b < r_ ? m_col[b] : 0ull);
                }
            fast_tau_via_col_ = true;
        }
    }
    fast_ = fast1_ = true;
    build_bitsliced_tables();
}

void XdemSampler::build_bitsliced_tables() {
#if defined(__SIZEOF_INT128__)
    has_bitsliced_ = false;
    bs_min_m_sum_ = 0;
    bs_sj_off_.clear();
    bs_sj_ax_.clear();
    bs_bb_off_.clear();
    bs_bb_ax_.clear();
    bs_p1_.clear();
    bs_p2_.clear();
    bs_p3_.clear();
    bs_p4_ij_.clear();
    bs_p4_off_.clear();
    bs_p4_ax_.clear();
    bs_row_blk_mask_.clear();

    const bool eligible =
        (CW_ == 0) ? (fast_tau_via_col_ && tc_eq_kg_ && A_ > 0 && A_ <= 2048 && rho_ > 0 && rho_ <= 64)
                   : (CW_ == 2 && gc_eq_kg_ && A_ > 0 && A_ <= 2048 && rho_ > 0 && rho_ <= 128);
    if (!eligible) return;

    const size_t r_dim = (size_t)rho_;
    size_t sum_pop = 0, t_upper = 0;
    std::vector<uint32_t> sj_cnt(r_dim, 0u), bb_cnt(r_dim, 0u);
    for (int a = 0; a < A_; ++a) {
        const u128 g = (CW_ == 0) ? (u128)Tc_[(size_t)a] : gc_128_[(size_t)a];
        const size_t nb = (size_t)popcnt128(g);
        if (!nb) continue;
        sum_pop += nb;
        t_upper += nb * (nb - 1) / 2;
        const bool is_bb = bb_[(size_t)a] != 0;
        for (uint64_t lo = u128_lo(g); lo; lo &= lo - 1) {
            const size_t j = (size_t)__builtin_ctzll(lo);
            ++sj_cnt[j];
            if (is_bb) ++bb_cnt[j];
        }
        for (uint64_t hi = u128_hi(g); hi; hi &= hi - 1) {
            const size_t j = 64 + (size_t)__builtin_ctzll(hi);
            ++sj_cnt[j];
            if (is_bb) ++bb_cnt[j];
        }
    }
    if (!sum_pop || t_upper > 131072) return;

    bs_sj_off_.assign(r_dim + 1, 0u);
    bs_bb_off_.assign(r_dim + 1, 0u);
    for (size_t j = 0; j < r_dim; ++j) {
        bs_sj_off_[j + 1] = bs_sj_off_[j] + sj_cnt[j];
        bs_bb_off_[j + 1] = bs_bb_off_[j] + bb_cnt[j];
    }
    std::vector<uint32_t> sj_cur(bs_sj_off_.begin(), bs_sj_off_.begin() + (long)r_dim);
    std::vector<uint32_t> bb_cur(bs_bb_off_.begin(), bs_bb_off_.begin() + (long)r_dim);
    bs_sj_ax_.assign(bs_sj_off_[r_dim], 0u);
    bs_bb_ax_.assign(bs_bb_off_[r_dim], 0u);
    std::vector<uint16_t> pair_cnt(r_dim * r_dim, 0u);
    size_t bits[128];

    for (int a = 0; a < A_; ++a) {
        const u128 g = (CW_ == 0) ? (u128)Tc_[(size_t)a] : gc_128_[(size_t)a];
        if (!g) continue;
        size_t nb = 0;
        for (uint64_t lo = u128_lo(g); lo; lo &= lo - 1) bits[nb++] = (size_t)__builtin_ctzll(lo);
        for (uint64_t hi = u128_hi(g); hi; hi &= hi - 1) bits[nb++] = 64 + (size_t)__builtin_ctzll(hi);
        const bool is_bb = bb_[(size_t)a] != 0;
        for (size_t u = 0; u < nb; ++u) {
            const size_t i = bits[u];
            bs_sj_ax_[sj_cur[i]++] = (uint16_t)a;
            if (is_bb) bs_bb_ax_[bb_cur[i]++] = (uint16_t)a;
            const size_t row_off = i * r_dim;
            for (size_t v = u + 1; v < nb; ++v) ++pair_cnt[row_off + bits[v]];
        }
    }

    bs_row_blk_mask_.assign(r_dim, 0u);
    for (size_t i = 0; i < r_dim; ++i)
        if (bs_sj_off_[i] < bs_sj_off_[i + 1]) bs_row_blk_mask_[i] |= (uint16_t)(1u << (i >> 3));

    std::vector<uint32_t> pair_slot(r_dim * r_dim, UINT32_MAX);
    size_t tot4 = 0;
    for (size_t i = 0; i < r_dim; ++i) {
        const size_t row_off = i * r_dim;
        for (size_t j = i + 1; j < r_dim; ++j) {
            const size_t c = pair_cnt[row_off + j];
            if (!c) continue;
            bs_row_blk_mask_[i] |= (uint16_t)(1u << (j >> 3));
            bs_row_blk_mask_[j] |= (uint16_t)(1u << (i >> 3));
            const uint16_t ij0 = (uint16_t)(row_off + j);
            const uint16_t ij1 = (uint16_t)(j * r_dim + i);
            if (c == 1) {
                pair_slot[row_off + j] = (uint32_t)bs_p1_.size();
                bs_p1_.push_back(BsPair1{ij0, ij1, 0});
            } else if (c == 2) {
                pair_slot[row_off + j] = (uint32_t)bs_p2_.size();
                bs_p2_.push_back(BsPair2{ij0, ij1, 0, 0});
            } else if (c == 3) {
                pair_slot[row_off + j] = (uint32_t)bs_p3_.size();
                bs_p3_.push_back(BsPair3{ij0, ij1, 0, 0, 0});
            } else {
                pair_slot[row_off + j] = (uint32_t)bs_p4_ij_.size();
                bs_p4_ij_.push_back(BsPairIJ{ij0, ij1});
                bs_p4_off_.push_back((uint32_t)tot4);
                tot4 += c;
            }
        }
    }
    bs_p4_off_.push_back((uint32_t)tot4);
    bs_p4_ax_.assign(tot4, 0u);
    std::vector<uint32_t> p4_cur(bs_p4_off_.begin(), bs_p4_off_.begin() + (long)bs_p4_ij_.size());
    std::vector<uint16_t> pair_seen(r_dim * r_dim, 0u);

    for (int a = 0; a < A_; ++a) {
        const u128 g = (CW_ == 0) ? (u128)Tc_[(size_t)a] : gc_128_[(size_t)a];
        if (!g) continue;
        size_t nb = 0;
        for (uint64_t lo = u128_lo(g); lo; lo &= lo - 1) bits[nb++] = (size_t)__builtin_ctzll(lo);
        for (uint64_t hi = u128_hi(g); hi; hi &= hi - 1) bits[nb++] = 64 + (size_t)__builtin_ctzll(hi);
        for (size_t u = 0; u < nb; ++u) {
            const size_t row_off = bits[u] * r_dim;
            for (size_t v = u + 1; v < nb; ++v) {
                const size_t idx = row_off + bits[v];
                const uint16_t c = pair_cnt[idx];
                const size_t sl = pair_slot[idx];
                const uint16_t seen = pair_seen[idx]++;
                if (c == 1) {
                    bs_p1_[sl].a0 = (uint16_t)a;
                } else if (c == 2) {
                    if (seen == 0) bs_p2_[sl].a0 = (uint16_t)a;
                    else bs_p2_[sl].a1 = (uint16_t)a;
                } else if (c == 3) {
                    if (seen == 0) bs_p3_[sl].a0 = (uint16_t)a;
                    else if (seen == 1) bs_p3_[sl].a1 = (uint16_t)a;
                    else bs_p3_[sl].a2 = (uint16_t)a;
                } else {
                    bs_p4_ax_[p4_cur[sl]++] = (uint16_t)a;
                }
            }
        }
    }

    size_t tot_blks = 0;
    for (uint16_t m : bs_row_blk_mask_) tot_blks += (size_t)__builtin_popcount((unsigned)m);
    const size_t bs_work = 60 * (size_t)WA_ + 4 * sum_pop + 2 * t_upper + 70 * tot_blks + 16 * r_dim;
    const size_t avg_pop_x4 = std::max<size_t>((4 * sum_pop) / (size_t)std::max(A_, 1), 4);
    bs_min_m_sum_ = (bs_work * 4) / (avg_pop_x4 * 3);
    has_bitsliced_ = true;
#endif
}

// GSL: the gauge basis in image coordinates, once at load. By the header condition §3.5(b) (checked by the reader) an
// axis' image coordinates t_a (rho_ bits: Tc_ over beta, or GcW_ over gamma) are L kappa_a for one linear L, so
// kappa'_a = (t_a | kappa_a restricted to S) is linear in kappa_a for any set S of gauge coordinates, and injective on
// V = span{kappa_a} for S = gauge_completion's (from the axes' beta coordinates tb and the beta creators). Then the law
// matrix N_O = sum_{a in O} kappa'_a t_a^T has the kernel, the dependent columns and the dependencies of the file's
// (its columns lie in V and are mapped injectively), and its first rho rows are G = sum_{a in O} t_a t_a^T: symmetric,
// the adjacency (loops on the diagonal) of the graph state of O's gauge graph. dim N = rank kappa - rho <= r - rho
// (r = rho: S empty, no work). out (ow words per axis): bits [0, rho) = t_a, bit rho + i = kappa_a's bit S[i].
void XdemSampler::image_kappa(const uint64_t* tb, size_t bw, const std::vector<int>& creator, const uint64_t* t,
                              size_t tw, uint64_t* out, size_t ow) const {
    const size_t rw = words_for(r_);
    const std::vector<int> S = gauge_completion(A_, tb, bw, rw, creator, r_ - rho_, [&](int a, uint64_t* x) {
        const std::vector<uint64_t>& k = F_.axes[(size_t)a].k;
        for (size_t u = 0; u < rw && u < k.size(); ++u) x[u] ^= k[u];
    });
    const GaugeSelect sel(S, rw, rho_);
    for (int a = 0; a < A_; ++a) {
        const std::vector<uint64_t>& k = F_.axes[(size_t)a].k;
        sel(t + (size_t)a * tw, tw, k.data(), std::min(k.size(), rw), out + (size_t)a * ow, ow);
    }
}

// General path (Task 12 fix round 1). The law of an odd set is unchanged by any change of the gauge-qubit basis
// (GL(r)): its coin span, its offset reduced modulo the coins and its W phases depend on the kappa vectors only through
// the gauge-qubit space they coordinatize (SPEC §3.5; the reader accepts any GL(r) kappa, Review Focus 3). law_into's
// cost grows with the kappa weights, and the writer's canonical gauge basis (SPEC §2) is dense (bt81: mean kappa
// weight 10.9 per axis, against 5.25 in the dc v1 file of the same circuit). So lookup() runs law_into over these
// axes: the file's, with kappa in a lower-weight basis. With K = the A x r matrix whose rows are the kappa vectors,
// the basis vectors are K's columns; column i is replaced by column i + column j while that lowers its weight, until
// no pair does (each step keeps the basis invertible; the total weight falls, so the loop ends). bt81: 10.9 -> 5.9.
// Only the re-based kappa words are kept (law_k_, A x ceil(r/64) words); lookup() reads img etc. from F_.axes.
// Bound: a pass (every ordered pair i != j once) costs O(r^2 A / 64); the passes are capped at r. Any stopping point
// is correct, since every accepted step is an invertible column operation and the law is basis-free (the outputs are
// byte-identical at any stop, Task 12 fr1 re-review); the cap bounds construction at O(r^3 A / 64). Measured (passes
// including the last, unchanged one): bt81 (r = 87) and bt27 (r = 33) 4, the in-repo fixtures <= 5 (boundary_r65).
void XdemSampler::build_law_axes() {
    const int r = F_.r;
    const size_t aw = ((size_t)A_ + 63) / 64;
    std::vector<uint64_t> col((size_t)r * aw, 0);
    for (int a = 0; a < A_; ++a) {
        const std::vector<uint64_t>& k = F_.axes[(size_t)a].k;
        for (size_t kw = 0; kw < k.size(); ++kw)
            for (uint64_t y = k[kw]; y; y &= y - 1)
                col[(kw * 64 + (size_t)__builtin_ctzll(y)) * aw + (size_t)a / 64] |= 1ull << (a & 63);
    }
    auto weight = [&](const uint64_t* x) {
        int n = 0;
        for (size_t w = 0; w < aw; ++w) n += __builtin_popcountll(x[w]);
        return n;
    };
    std::vector<int> wt((size_t)r);
    // (col.data() + offset, not &col[offset]: col is empty when the file has no axis)
    for (int i = 0; i < r; ++i) wt[(size_t)i] = weight(col.data() + (size_t)i * aw);
    int passes = 0;
    for (bool changed = true; changed && passes < r; ++passes) {
        changed = false;
        for (int i = 0; i < r; ++i) {
            uint64_t* ci = col.data() + (size_t)i * aw;
            for (int j = 0; j < r; ++j) {
                if (j == i) continue;
                const uint64_t* cj = col.data() + (size_t)j * aw;
                int n = 0;
                for (size_t w = 0; w < aw; ++w) n += __builtin_popcountll(ci[w] ^ cj[w]);
                if (n >= wt[(size_t)i]) continue;
                for (size_t w = 0; w < aw; ++w) ci[w] ^= cj[w];
                wt[(size_t)i] = n;
                changed = true;
            }
        }
    }
    law_k_.assign((size_t)A_, {});
    for (int a = 0; a < A_; ++a) {
        std::vector<uint64_t>& k = law_k_[(size_t)a];
        k.assign(F_.axes[(size_t)a].k.size(), 0ull);
        for (int j = 0; j < r; ++j)
            if ((col[(size_t)j * aw + (size_t)a / 64] >> (a & 63)) & 1ull) k[(size_t)j >> 6] |= 1ull << (j & 63);
    }
}

void XdemSampler::xor_beta(uint64_t* row, uint64_t z) const {
    for (int t = 0; z; ++t, z >>= 8) {
        const unsigned v = (unsigned)(z & 255u);
        if (!v) continue;
        const uint64_t* src = &btab_[((size_t)t * 256 + v) * WF_];
        for (int w = 0; w < WF_; ++w) row[w] ^= src[w];
    }
}

// The multi-word fast path's coordinates (r > 64 or rho > 64; build_beta's caller), CW_ = ceil(max(r, rho) / 64)
// words. gamma: the canonical basis of span(img_a), the fully reduced echelon with pivot = the highest bit, in
// ascending pivot order P_0 < P_1 < ...: a vector v of the span is sum_l v[P_l] gamma_l, so its gamma coordinates are
// its bits at the pivots, and the highest set coordinate of v is the one of its highest bit. law_into's coin RREF
// (fully reduced, pivot = highest bit, File order = internal order) and its offset reduced modulo the coins are
// therefore the same objects in gamma coordinates (post_multi). beta (build_beta's: beta_D, the independent detector
// parts, then beta_L, zero detector part) is kept for the status C: GbW_[j] = beta_j's gamma coordinates, betaO_ its
// observable part.
void XdemSampler::build_multi() {
    std::vector<std::vector<uint64_t>> bD, bL;
    std::vector<int> pD, pL;
    // each axis' coordinates over beta_D (dw words) and beta_L (lw words), and the axis that created each beta vector
    // (image_kappa): rank beta_D <= min(A, D), rank beta_L <= min(A, O)
    const size_t dw = words_for(std::min(A_, D_)), lw = words_for(std::min(A_, O_));
    std::vector<uint64_t> cD((size_t)A_ * dw, 0), cL((size_t)A_ * lw, 0);
    std::vector<int> crD, crL;
    for (int a = 0; a < A_; ++a) {
        std::vector<uint64_t> v(img_.begin() + (long)a * WF_, img_.begin() + (long)(a + 1) * WF_);
        uint64_t* ca = cD.data() + (size_t)a * dw;
        for (size_t i = 0; i < bD.size(); ++i)
            if ((v[(size_t)pD[i] >> 6] >> (pD[i] & 63)) & 1ull) {
                for (int w = 0; w < WF_; ++w) v[(size_t)w] ^= bD[i][(size_t)w];
                ca[i >> 6] ^= 1ull << (i & 63);
            }
        int pd = -1;
        for (int w = 0; w < WD_ && pd < 0; ++w)
            if (v[(size_t)w]) pd = w * 64 + __builtin_ctzll(v[(size_t)w]);
        if (pd >= 0) {
            ca[bD.size() >> 6] ^= 1ull << (bD.size() & 63);
            crD.push_back(a);
            pD.push_back(pd);
            bD.push_back(std::move(v));
            continue;
        }
        uint64_t* la = cL.data() + (size_t)a * lw;
        for (size_t i = 0; i < bL.size(); ++i)
            if ((v[(size_t)pL[i] >> 6] >> (pL[i] & 63)) & 1ull) {
                for (int w = 0; w < WF_; ++w) v[(size_t)w] ^= bL[i][(size_t)w];
                la[i >> 6] ^= 1ull << (i & 63);
            }
        const int ph = highest(v.data(), WF_);
        if (ph >= 0) {
            la[bL.size() >> 6] ^= 1ull << (bL.size() & 63);
            crL.push_back(a);
            pL.push_back(ph);
            bL.push_back(std::move(v));
        }
    }
    const int rD = (int)bD.size(), rL = (int)bL.size();
    rho_ = rD + rL;
    rhoL_ = rL;
    CW_ = (std::max(r_, rho_) + 63) / 64;
    if (CW_ < 2) throw std::logic_error("xdem: multi-word coordinates for a one-word file (internal)");
    if (CW_ == 5 || CW_ == 7) ++CW_;   // post_mw's instances: 2, 3, 4, 6, 8 words (zero padding), else run time
    const size_t CW = (size_t)CW_;
    GcW_.assign((size_t)A_ * CW, 0);
    bb_.assign((size_t)A_, 0);
    for (int a = 0; a < A_; ++a) bb_[(size_t)a] = (uint8_t)F_.axes[(size_t)a].b;
    std::vector<std::vector<uint64_t>> beta = bD;
    for (auto& v : bL) beta.push_back(v);
    // gamma: fully reduced echelon of beta (pivot = highest bit), then ascending pivot
    std::vector<std::vector<uint64_t>> g;
    std::vector<int> gp;
    for (const auto& b : beta) {
        std::vector<uint64_t> v = b;
        for (size_t i = 0; i < g.size(); ++i)
            if ((v[(size_t)gp[i] >> 6] >> (gp[i] & 63)) & 1ull)
                for (int w = 0; w < WF_; ++w) v[(size_t)w] ^= g[i][(size_t)w];
        const int p = highest(v.data(), WF_);
        if (p < 0) throw std::logic_error("xdem: dependent beta (internal)");
        for (size_t i = 0; i < g.size(); ++i)
            if ((g[i][(size_t)p >> 6] >> (p & 63)) & 1ull)
                for (int w = 0; w < WF_; ++w) g[i][(size_t)w] ^= v[(size_t)w];
        g.push_back(std::move(v));
        gp.push_back(p);
    }
    std::vector<int> go((size_t)rho_);
    for (int j = 0; j < rho_; ++j) go[(size_t)j] = j;
    std::sort(go.begin(), go.end(), [&](int x, int y) { return gp[(size_t)x] < gp[(size_t)y]; });
    auto gcoords = [&](const uint64_t* v, uint64_t* out) {   // gamma coordinates of v in span(img): its pivot bits
        for (int j = 0; j < rho_; ++j) {
            const int p = gp[(size_t)go[(size_t)j]];
            if ((v[(size_t)p >> 6] >> (p & 63)) & 1ull) out[(size_t)j >> 6] |= 1ull << (j & 63);
        }
    };
    const int want_gntab = (rho_ + 7) / 8;
    const size_t gtab_words = (size_t)want_gntab * 256 * (size_t)WF_;
    const bool use_gtab = want_gntab > 0 && WF_ > 0 && gtab_words <= kGtabMaxBytes / sizeof(uint64_t) &&
                          !g_test_gtab_off.load(std::memory_order_relaxed);
    if (use_gtab) {
        gntab_ = want_gntab;
        gbasis_.clear();
        gtab_.assign(gtab_words, 0);
        for (int t = 0; t < gntab_; ++t)
            for (int v = 1; v < 256; ++v) {
                const int j = t * 8 + __builtin_ctz((unsigned)v);
                uint64_t* dst = &gtab_[((size_t)t * 256 + (size_t)v) * WF_];
                const uint64_t* prev = &gtab_[((size_t)t * 256 + (size_t)(v & (v - 1))) * WF_];
                for (int w = 0; w < WF_; ++w) dst[w] = prev[w] ^ (j < rho_ ? g[(size_t)go[(size_t)j]][(size_t)w] : 0ull);
            }
    } else {
        gntab_ = 0;
        gtab_.clear();
        gbasis_.assign((size_t)rho_ * (size_t)WF_, 0);
        for (int j = 0; j < rho_; ++j)
            std::copy(g[(size_t)go[(size_t)j]].begin(), g[(size_t)go[(size_t)j]].end(),
                      gbasis_.data() + (size_t)j * (size_t)WF_);
    }
    std::vector<uint64_t> chk((size_t)WF_);
    for (int a = 0; a < A_; ++a) {   // img_a = gamma . (its gamma coordinates): the span property, checked once
        uint64_t* c = &GcW_[(size_t)a * CW];
        gcoords(&img_[(size_t)a * WF_], c);
        std::fill(chk.begin(), chk.end(), 0ull);
        xor_gamma(chk.data(), c);
        if (!std::equal(chk.begin(), chk.end(), img_.begin() + (long)a * WF_))
            throw std::logic_error("xdem: gamma coordinates (internal)");
    }
    {   // kappa in image coordinates (over gamma), S from the beta coordinates (beta_D then beta_L)
        const size_t bw = words_for(rho_);
        std::vector<uint64_t> tb((size_t)A_ * bw, 0);
        for (int a = 0; a < A_; ++a) {
            uint64_t* o = tb.data() + (size_t)a * bw;
            for (size_t u = 0; u < dw; ++u)
                for (uint64_t x = cD[(size_t)a * dw + u]; x; x &= x - 1) {
                    const size_t j = u * 64 + (size_t)__builtin_ctzll(x);
                    o[j >> 6] |= 1ull << (j & 63);
                }
            for (size_t u = 0; u < lw; ++u)
                for (uint64_t x = cL[(size_t)a * lw + u]; x; x &= x - 1) {
                    const size_t j = (size_t)rD + u * 64 + (size_t)__builtin_ctzll(x);
                    o[j >> 6] |= 1ull << (j & 63);
                }
        }
        crD.insert(crD.end(), crL.begin(), crL.end());
        creator_ = crD;
        KgW_.assign((size_t)A_ * CW, 0);
        image_kappa(tb.data(), bw, creator_, GcW_.data(), CW, KgW_.data(), CW);
    }
    GbW_.assign((size_t)rho_ * CW, 0);
    for (int j = 0; j < rho_; ++j) gcoords(beta[(size_t)j].data(), &GbW_[(size_t)j * CW]);
    betaO_.assign((size_t)rho_ * WO_, 0);
    for (int j = 0; j < rho_; ++j)
        for (int w = 0; w < WO_; ++w) betaO_[(size_t)j * WO_ + w] = beta[(size_t)j][(size_t)(WD_ + w)];
    // the law readers' beta data (build_beta's): beta_D's detector parts and pivots, beta_L's observable parts and
    // pivots (highest observable bit)
    bDd_.clear();
    bLo_.clear();
    for (int i = 0; i < rD; ++i) bDd_.insert(bDd_.end(), bD[(size_t)i].begin(), bD[(size_t)i].begin() + WD_);
    for (int i = 0; i < rL; ++i) bLo_.insert(bLo_.end(), bL[(size_t)i].begin() + WD_, bL[(size_t)i].end());
    pD_ = pD;
    pL_.clear();
    for (int p : pL) pL_.push_back(p - 64 * WD_);
    // Acceleration tables for CW_ == 2 (post_multi128).
    gc_eq_kg_ = (GcW_.size() == KgW_.size()) && std::equal(GcW_.begin(), GcW_.end(), KgW_.begin());
    ch4_off_.clear();
    ch4_bits_.clear();
    ch4_m12_.clear();
    ch4_m34_.clear();
    ch4_m56_.clear();
    ch4_m78_.clear();
    ch4_m9p_.clear();
    ch4_fix_.clear();
    bb_bits_.clear();
    sj_off_.clear();
    sj_axes_.clear();
#if defined(__SIZEOF_INT128__)
    gc_128_.clear();
    kg_128_.clear();
    gb_128_.clear();
    gc_nib_tab_.clear();
    if (CW_ == 2) {
        const size_t pad_a = (size_t)WA_ * 64;
        gc_128_.assign(pad_a, (u128)0);
        kg_128_.assign(pad_a, (u128)0);
        for (int a = 0; a < A_; ++a) {
            gc_128_[(size_t)a] = make_u128(GcW_[(size_t)(2 * a)], GcW_[(size_t)(2 * a + 1)]);
            kg_128_[(size_t)a] = make_u128(KgW_[(size_t)(2 * a)], KgW_[(size_t)(2 * a + 1)]);
        }
        gb_128_.resize((size_t)rho_);
        for (int j = 0; j < rho_; ++j)
            gb_128_[(size_t)j] = make_u128(GbW_[(size_t)(2 * j)], GbW_[(size_t)(2 * j + 1)]);
        bb_bits_.assign((size_t)WA_, 0ull);
        for (int a = 0; a < A_; ++a)
            if (bb_[(size_t)a]) bb_bits_[(size_t)a >> 6] |= 1ull << (a & 63);
        // 5-bucket popcnt-bucketed chunked-2/4 scatter tables (distinct dummy slots 128..131).
        constexpr uint32_t kDummy4 = 128u | (129u << 8) | (130u << 16) | (131u << 24);
        constexpr uint64_t kDummy8 = (uint64_t)kDummy4 | ((uint64_t)kDummy4 << 32);
        ch4_off_.assign((size_t)A_ + 1, 0u);
        ch4_m12_.assign((size_t)WA_, 0ull);
        ch4_m34_.assign((size_t)WA_, 0ull);
        ch4_m56_.assign((size_t)WA_, 0ull);
        ch4_m78_.assign((size_t)WA_, 0ull);
        ch4_m9p_.assign((size_t)WA_, 0ull);
        ch4_fix_.assign((size_t)A_, kDummy8);
        size_t tot = 0;
        for (int a = 0; a < A_; ++a) {
            const u128 g = gc_128_[(size_t)a];
            uint8_t bits[128];
            size_t nb = 0;
            for (uint64_t lo = u128_lo(g); lo; lo &= lo - 1) bits[nb++] = (uint8_t)__builtin_ctzll(lo);
            for (uint64_t hi = u128_hi(g); hi; hi &= hi - 1) bits[nb++] = (uint8_t)(64 + __builtin_ctzll(hi));
            tot += nb;
            auto pack4 = [&](size_t off) -> uint32_t {
                return (uint32_t)bits[off] | ((uint32_t)bits[off + 1] << 8) | ((uint32_t)bits[off + 2] << 16) |
                       ((uint32_t)bits[off + 3] << 24);
            };
            if (nb) {
                if (nb <= 2) {
                    for (size_t k = nb; k < 4; ++k) bits[k] = (uint8_t)(128 + (k & 3));
                    ch4_m12_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)kDummy4 << 32);
                } else if (nb <= 4) {
                    for (size_t k = nb; k < 4; ++k) bits[k] = (uint8_t)(128 + (k & 3));
                    ch4_m34_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)kDummy4 << 32);
                } else if (nb <= 6) {
                    for (size_t k = nb; k < 8; ++k) bits[k] = (uint8_t)(128 + (k & 3));
                    ch4_m56_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)pack4(4) << 32);
                } else if (nb <= 8) {
                    for (size_t k = nb; k < 8; ++k) bits[k] = (uint8_t)(128 + (k & 3));
                    ch4_m78_[(size_t)a >> 6] |= 1ull << (a & 63);
                    ch4_fix_[(size_t)a] = (uint64_t)pack4(0) | ((uint64_t)pack4(4) << 32);
                } else {
                    const size_t nch = (nb + 3) / 4;
                    for (size_t k = nb; k < nch * 4; ++k) bits[k] = (uint8_t)(128 + (k & 3));
                    ch4_m9p_[(size_t)a >> 6] |= 1ull << (a & 63);
                    for (size_t c = 0; c < nch; ++c) ch4_bits_.push_back(pack4(4 * c));
                }
            }
            ch4_off_[(size_t)a + 1] = (uint32_t)ch4_bits_.size();
        }
        // Only build CSR S_j gather table when compact (tot <= 2048, e.g. merlin_bh100); larger S_j (e.g. bt81)
        // stays on popcnt-bucketed chunked-2/4 scatter.
        if (A_ <= 2048 && tot <= 2048) {
            std::vector<uint32_t> cnt((size_t)rho_, 0u);
            for (int a = 0; a < A_; ++a) {
                const u128 g = gc_128_[(size_t)a];
                for (uint64_t lo = u128_lo(g); lo; lo &= lo - 1) ++cnt[(size_t)__builtin_ctzll(lo)];
                for (uint64_t hi = u128_hi(g); hi; hi &= hi - 1) ++cnt[(size_t)(64 + __builtin_ctzll(hi))];
            }
            sj_off_.assign((size_t)rho_ + 1, 0u);
            for (int j = 0; j < rho_; ++j) sj_off_[(size_t)j + 1] = sj_off_[(size_t)j] + cnt[(size_t)j];
            std::vector<uint32_t> cur(sj_off_.begin(), sj_off_.begin() + rho_);
            sj_axes_.assign(tot, 0u);
            for (int a = 0; a < A_; ++a) {
                const u128 g = gc_128_[(size_t)a];
                for (uint64_t lo = u128_lo(g); lo; lo &= lo - 1) sj_axes_[cur[(size_t)__builtin_ctzll(lo)]++] = (uint16_t)a;
                for (uint64_t hi = u128_hi(g); hi; hi &= hi - 1)
                    sj_axes_[cur[(size_t)(64 + __builtin_ctzll(hi))]++] = (uint16_t)a;
            }
        }
        if (WA_ <= 32) {
            gc_nib_tab_.assign((size_t)WA_ * 256, (u128)0);
            for (int w = 0; w < WA_; ++w) {
                for (int nib = 0; nib < 16; ++nib) {
                    const size_t b = (size_t)w * 64 + (size_t)nib * 4;
                    const u128 g0 = gc_128_[b], g1 = gc_128_[b + 1], g2 = gc_128_[b + 2], g3 = gc_128_[b + 3];
                    u128* dst = gc_nib_tab_.data() + (size_t)w * 256 + (size_t)nib * 16;
                    dst[0] = 0;
                    dst[1] = g0;
                    dst[2] = g1;
                    dst[3] = g0 ^ g1;
                    dst[4] = g2;
                    dst[5] = g2 ^ g0;
                    dst[6] = g2 ^ g1;
                    dst[7] = g2 ^ dst[3];
                    dst[8] = g3;
                    dst[9] = g3 ^ g0;
                    dst[10] = g3 ^ g1;
                    dst[11] = g3 ^ dst[3];
                    dst[12] = g3 ^ g2;
                    dst[13] = g3 ^ dst[5];
                    dst[14] = g3 ^ dst[6];
                    dst[15] = g3 ^ dst[7];
                }
            }
        }
    }
#endif
    fast_ = true;
    build_bitsliced_tables();
}

void XdemSampler::xor_gamma(uint64_t* row, const uint64_t* z) const {
    const int WF = WF_;
    if (gntab_ > 0) {
        for (int t = 0; t < gntab_; ++t) {
            const unsigned v = (unsigned)(z[t >> 3] >> (8 * (t & 7))) & 255u;
            if (!v) continue;
            const uint64_t* src = &gtab_[((size_t)t * 256 + v) * WF];
            for (int w = 0; w < WF; ++w) row[w] ^= src[w];
        }
    } else {
        for (int u = 0; u < CW_; ++u) {
            for (uint64_t m = z[u]; m; m &= m - 1) {
                const int j = u * 64 + __builtin_ctzll(m);
                const uint64_t* src = gbasis_.data() + (size_t)j * (size_t)WF;
                for (int w = 0; w < WF; ++w) row[w] ^= src[w];
            }
        }
    }
}

size_t XdemSampler::mw_words() const {
    // post_multi's layout: 7 vectors, 4 * rho (the law matrix, the elimination's pivots and combinations, the kernel
    // basis), then law_kernelw_sparse's carry plane (1 vector; review M5: no per-shot allocation)
    const size_t CW = (size_t)CW_, R = (size_t)std::max(rho_, 1);
    return 7 * CW + 4 * R * CW + CW;
}

XdemSampler::~XdemSampler() = default;

int XdemSampler::cspace_dim(int id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (id < 0 || (size_t)id >= cdim_.size()) throw std::out_of_range("XdemSampler: cspace id out of range");
    return cdim_[(size_t)id];
}

std::vector<std::vector<uint64_t>> XdemSampler::cspaces() const {
    return cspaces_snapshot(0, SIZE_MAX);   // a copy under the lock (review M3: no cached second table, no race)
}

std::pair<const uint64_t*, size_t> XdemSampler::cspace_span(int id) const {
    if (id < 0 || (size_t)id >= centries_.size()) throw std::out_of_range("XdemSampler: cspace id out of range");
    const CEntry e = centries_[(size_t)id];
    return {cchunks_[e.chunk].data() + e.off, (size_t)e.len};
}

std::vector<std::vector<uint64_t>> XdemSampler::cspaces_snapshot(size_t first, size_t n) const {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t a = std::min(first, centries_.size());
    const size_t b = a + std::min(n, centries_.size() - a);
    std::vector<std::vector<uint64_t>> out;
    out.reserve(b - a);
    for (size_t i = a; i < b; ++i) {
        const CEntry e = centries_[i];
        const uint64_t* p = cchunks_[e.chunk].data() + e.off;
        out.emplace_back(p, p + e.len);
    }
    return out;
}

size_t XdemSampler::num_cspaces() const {
    std::lock_guard<std::mutex> lk(mu_);
    return centries_.size();
}

XdemSampler::ThreadState& XdemSampler::slot(int t) {
    if (broken_)
        throw XdemCapacityError("xdem: this XdemSampler ran out of memory restoring its C table after a failed call "
                                "and cannot sample any more: build a new one");
    while ((int)ts_.size() <= t) {
        auto T = std::make_unique<ThreadState>();
        if (CW_) {   // post_multi's scratch
            T->mws.assign(mw_words(), 0);
            T->mwi.assign((size_t)3 * (size_t)std::max(rho_, 1) + (size_t)65 * (size_t)CW_, 0);
            T->lktW.assign((size_t)std::max(rho_, 1) * (size_t)CW_, 0);
            T->lrw.assign(((size_t)2 * (size_t)std::max(rho_, 1) + 6) * (size_t)CW_ + (size_t)WF_ + 1, 0);
            T->lrp.assign((size_t)64 * (size_t)CW_, 0);   // law_given's pivot index (bit -> vector)
        }
        if (!fast_) {   // exact-law cache (table, keys, data, entries): used only by lookup(), never on the fast path
            size_t tc = 16;
            while (tc < 2 * cap_) tc <<= 1;
            T->table.assign(tc, -1);
            T->mask = tc - 1;
        }
        T->reset_local_cspace();
        const size_t plane_words = std::max<size_t>((size_t)WA_ + 1, (size_t)(2 * xa_dense_vn_));
        T->plo.assign(plane_words, 0);
        T->phi.assign(plane_words, 0);
        T->pdirty.assign((size_t)(WA_ + 63) / 64 + 1, 0);
        T->sgn.assign((size_t)WA_ + 1, 0);
        T->odd.assign((size_t)A_, 0);
        if (fast1_ && !sj_axes_.empty()) T->active_kv64.assign((size_t)WA_ * 64, 0ull);
#if defined(__SIZEOF_INT128__)
        if (CW_ == 2 && !sj_axes_.empty()) T->active_kv.assign((size_t)WA_ * 64, (u128)0);
#endif
        ts_.push_back(std::move(T));
    }
    return *ts_[(size_t)t];
}

#if defined(__SIZEOF_INT128__)
void XdemSampler::alloc_bitsliced(ThreadState& T) const {
    // the 128-shot bit-sliced batch's scratch (run_one_block), on the slot's first batch: shot slices of the eta planes
    // (128 x the plane stride), the bit-sliced odd-axis planes p / h (WA x 64), G (rho x rho lanes, only its
    // structurally nonzero entries ever written; zero elsewhere), and the per-shot columns (128 x (rho | 1))
    const size_t wa_stride = std::max<size_t>((size_t)WA_, (size_t)(2 * xa_dense_vn_));
    const size_t col_stride = (size_t)rho_ | 1u;
    T.bs_plo.assign(128 * wa_stride, 0ull);
    T.bs_phi.assign(128 * wa_stride, 0ull);
    T.bs_p.assign((size_t)WA_ * 64, (u128)0);
    T.bs_h.assign((size_t)WA_ * 64, (u128)0);
    T.bs_g.assign((size_t)rho_ * (size_t)rho_, (u128)0);
    if (CW_ == 0) T.bs_col64.assign(128 * col_stride, 0ull);
    else T.bs_col128.assign(128 * col_stride, (u128)0);
}
#endif

XdemSampler::PathCounts XdemSampler::path_counts() const {
    std::lock_guard<std::mutex> lk(mu_);
    PathCounts pc;
    for (const auto& T : ts_) {
        pc.bs_batches += T->pc_bs_batches;
        pc.bs_fallbacks += T->pc_bs_fallbacks;
        pc.cw3_dual += T->pc_cw3_dual;
        pc.cw3_primal += T->pc_cw3_primal;
    }
    return pc;
}

std::vector<std::vector<std::pair<uintptr_t, size_t>>> XdemSampler::slot_scratch_spans() const {
    std::vector<std::vector<std::pair<uintptr_t, size_t>>> out;
    for (const auto& T : ts_) {
        std::vector<std::pair<uintptr_t, size_t>> v;
        v.emplace_back((uintptr_t)T.get(), sizeof(ThreadState));
        auto add = [&](const auto& vec) {
            if (vec.capacity())   // the block XdemLineAlloc hands out: padded to whole 64-byte lines
                v.emplace_back((uintptr_t)vec.data(), (vec.capacity() * sizeof(vec[0]) + 63) / 64 * 64);
        };
        add(T->plo);
        add(T->phi);
        add(T->pdirty);
        add(T->sgn);
        add(T->keybuf);
        add(T->odd);
        add(T->ckey);
        add(T->mws);
        add(T->mwi);
        add(T->active_kv64);
#if defined(__SIZEOF_INT128__)
        add(T->active_kv);
        add(T->bs_plo);
        add(T->bs_phi);
        add(T->bs_p);
        add(T->bs_h);
        add(T->bs_g);
        add(T->bs_col64);
        add(T->bs_col128);
        add(T->bs_shots);
#endif
        out.push_back(std::move(v));
    }
    return out;
}

std::pair<long long, long long> XdemSampler::law_kappa_weights() const {
    long long f = 0, l = 0;
    for (size_t a = 0; a < law_k_.size(); ++a) {
        for (uint64_t w : F_.axes[a].k) f += __builtin_popcountll(w);
        for (uint64_t w : law_k_[a]) l += __builtin_popcountll(w);
    }
    return {f, l};
}

void XdemSampler::reserve_global_cspace(size_t extra_entries) {
    const size_t need = centries_.size() + extra_entries;
    if (2 * need > cslot_.size()) {
        size_t ns_len = cslot_.size();
        while (2 * need > ns_len) ns_len *= 2;
        std::vector<uint64_t> ns(ns_len, kCSlotEmpty);
        const size_t m = ns_len - 1;
        for (uint64_t ent : cslot_)
            if (ent != kCSlotEmpty) {
                const int32_t x = cslot_id(ent);
                size_t j = (size_t)chash_[(size_t)x] & m;
                while (ns[j] != kCSlotEmpty) j = (j + 1) & m;
                ns[j] = ent;
            }
        cslot_.swap(ns);
        cslot_mask_ = m;
    }
    centries_.reserve(need);
    cdim_.reserve(need);
    chash_.reserve(need);
}

int XdemSampler::global_cspace_ref(uint32_t chunk, size_t off, size_t len, uint64_t h, bool& inserted) {
    const uint64_t* key = cchunks_[chunk].data() + off;
    const uint64_t tag = h & kCSlotTagMask;
    size_t i = (size_t)h & cslot_mask_;
    for (uint64_t ent; (ent = cslot_[i]) != kCSlotEmpty; i = (i + 1) & cslot_mask_) {
        if ((ent & kCSlotTagMask) != tag) continue;
        const int32_t x = cslot_id(ent);
        if (chash_[(size_t)x] == h) {
            const CEntry e = centries_[(size_t)x];
            if ((size_t)e.len == len &&
                std::memcmp(cchunks_[e.chunk].data() + e.off, key, len * sizeof(uint64_t)) == 0) {
                inserted = false;
                return x;
            }
        }
    }
    const int id = (int)centries_.size();
    const int dim = WO_ ? (int)(len / (size_t)WO_) : 0;
    auto room = [](auto& v) {
        if (v.size() == v.capacity()) v.reserve(2 * v.size() + 16);
    };
    room(centries_);
    room(cdim_);
    room(chash_);
    if (2 * ((size_t)id + 1) > cslot_.size()) {
        std::vector<uint64_t> ns(cslot_.size() * 2, kCSlotEmpty);
        const size_t m = ns.size() - 1;
        for (uint64_t ent : cslot_)
            if (ent != kCSlotEmpty) {
                const int32_t x = cslot_id(ent);
                size_t j = (size_t)chash_[(size_t)x] & m;
                while (ns[j] != kCSlotEmpty) j = (j + 1) & m;
                ns[j] = ent;
            }
        cslot_.swap(ns);
        cslot_mask_ = m;
        i = (size_t)h & m;
        while (cslot_[i] != kCSlotEmpty) i = (i + 1) & m;
    }
    centries_.push_back(CEntry{off, (uint32_t)len, chunk});
    cdim_.push_back(dim);
    chash_.push_back(h);
    cslot_[i] = pack_cslot(h, id);
    inserted = true;
    return id;
}

int XdemSampler::global_cspace_copy(const uint64_t* data, size_t len, uint64_t h) {
    const uint64_t tag = h & kCSlotTagMask;
    size_t i = (size_t)h & cslot_mask_;
    for (uint64_t ent; (ent = cslot_[i]) != kCSlotEmpty; i = (i + 1) & cslot_mask_) {
        if ((ent & kCSlotTagMask) != tag) continue;
        const int32_t x = cslot_id(ent);
        if (chash_[(size_t)x] == h) {
            const CEntry e = centries_[(size_t)x];
            if ((size_t)e.len == len &&
                std::memcmp(cchunks_[e.chunk].data() + e.off, data, len * sizeof(uint64_t)) == 0)
                return x;
        }
    }
    const int id = (int)centries_.size();
    const int dim = WO_ ? (int)(len / (size_t)WO_) : 0;
    auto room = [](auto& v) {
        if (v.size() == v.capacity()) v.reserve(2 * v.size() + 16);
    };
    room(centries_);
    room(cdim_);
    room(chash_);
    if (2 * ((size_t)id + 1) > cslot_.size()) {
        std::vector<uint64_t> ns(cslot_.size() * 2, kCSlotEmpty);
        const size_t m = ns.size() - 1;
        for (uint64_t ent : cslot_)
            if (ent != kCSlotEmpty) {
                const int32_t x = cslot_id(ent);
                size_t j = (size_t)chash_[(size_t)x] & m;
                while (ns[j] != kCSlotEmpty) j = (j + 1) & m;
                ns[j] = ent;
            }
        cslot_.swap(ns);
        cslot_mask_ = m;
        i = (size_t)h & m;
        while (cslot_[i] != kCSlotEmpty) i = (i + 1) & m;
    }
    const auto at = arena_append(data, len);
    centries_.push_back(CEntry{at.second, (uint32_t)len, at.first});
    cdim_.push_back(dim);
    chash_.push_back(h);
    cslot_[i] = pack_cslot(h, id);
    return id;
}

std::pair<uint32_t, size_t> XdemSampler::arena_append(const uint64_t* data, size_t len) {
    // Appends within the append chunk's capacity only: a chunk an entry points into is never reallocated. A full
    // append chunk is closed and a new one opened with twice its capacity (at most 2^22 words = 32 MiB per chunk, at
    // least the entry), so the chunk count grows logarithmically with the table.
    std::vector<uint64_t>* tail = &cchunks_[ctail_];
    if (tail->size() + len > tail->capacity()) {
        if (tail->empty()) {   // nothing to move (a zero-length entry reads no word)
            tail->reserve(std::max<size_t>(len, 512));
        } else {
            const size_t cap = std::max(len, std::min<size_t>(2 * tail->capacity(), size_t(1) << 22));
            cchunks_.emplace_back();
            cchunks_.back().reserve(cap);
            ctail_ = (uint32_t)(cchunks_.size() - 1);
            tail = &cchunks_.back();
        }
    }
    const size_t off = tail->size();
    if (len) tail->insert(tail->end(), data, data + len);
    return {ctail_, off};
}

void XdemSampler::merge_fast_cspaces(int nt, size_t nb, const std::vector<int>& bt,
                                     const std::vector<std::vector<int>>& first) {
    // Every local id >= 1 is new this call (the local tables are reset after each call), and appears in first[b] of
    // the first block of its slot that drew it. Stage each slot's value arena as a chunk, so the global hash lookup
    // reads the key in place; insert the new C's in block order (the deterministic numbering); then keep each staged
    // arena only if it is (nearly) all new entries, else copy its new entries out and release the arena.
    size_t est = 0;
    for (int t = 0; t < nt; ++t) {
        const size_t ln = ts_[(size_t)t]->local_len();
        if (ln > 1) est += ln - 1;
    }
    if (!est) return;
    reserve_global_cspace(est);
    const size_t n0 = centries_.size();
    const uint32_t base = (uint32_t)cchunks_.size();
    std::vector<uint32_t> chunk_of((size_t)nt, UINT32_MAX);
    for (int t = 0; t < nt; ++t) {
        ThreadState& T = *ts_[(size_t)t];
        if (T.local_len() > 1) {
            chunk_of[(size_t)t] = (uint32_t)cchunks_.size();
            cchunks_.push_back(y_is_id_ ? std::move(T.ckeys) : std::move(T.cvals));
        }
    }
    const size_t n_staged = cchunks_.size() - base;
    std::vector<size_t> new_words(n_staged, 0);
    for (size_t b = 0; b < nb; ++b) {
        const int t = bt[b];
        ThreadState& T = *ts_[(size_t)t];
        const auto& offs = y_is_id_ ? T.ckoff : T.cvoff;
        for (int tu : first[b])
            if (T.remap[(size_t)tu] < 0) {
                const size_t a = offs[(size_t)tu];
                const size_t len = offs[(size_t)tu + 1] - a;
                bool ins = false;
                T.remap[(size_t)tu] = global_cspace_ref(chunk_of[(size_t)t], a, len, T.chash[(size_t)tu], ins);
                if (ins) new_words[chunk_of[(size_t)t] - base] += len;
            }
    }
    std::vector<std::vector<uint64_t>> staged(n_staged);
    for (size_t s = 0; s < staged.size(); ++s) staged[s] = std::move(cchunks_[base + s]);
    cchunks_.resize(base);
    std::vector<uint8_t> adopt(staged.size(), 0);
    for (size_t s = 0; s < staged.size(); ++s) adopt[s] = 8 * new_words[s] >= 7 * staged[s].size();
    // the new entries of each kept arena (by offset), for the in-place compaction; the others are copied out now
    std::vector<std::vector<std::pair<size_t, size_t>>> kept(staged.size());   // (off, id)
    for (size_t id = n0; id < centries_.size(); ++id) {
        CEntry& e = centries_[id];
        const size_t s = e.chunk - base;
        if (adopt[s]) {
            kept[s].emplace_back(e.off, id);
        } else {
            merge_alloc_point();
            const auto at = arena_append(staged[s].data() + e.off, e.len);
            e.chunk = at.first;
            e.off = at.second;
        }
    }
    for (size_t s = 0; s < staged.size(); ++s) {
        if (adopt[s]) {
            std::vector<uint64_t>& v = staged[s];
            std::sort(kept[s].begin(), kept[s].end());
            const uint32_t ch = (uint32_t)cchunks_.size();
            size_t w = 0;
            for (const auto& [off, id] : kept[s]) {
                CEntry& e = centries_[id];
                if (w != off) std::memmove(v.data() + w, v.data() + off, (size_t)e.len * sizeof(uint64_t));
                e.off = w;
                e.chunk = ch;
                w += e.len;
            }
            v.resize(w);
            merge_alloc_point();
            cchunks_.push_back(std::move(v));
        } else {   // released (not kept for the next call: on files with many distinct C per call, e.g. bh100, a
                   // retained arena holds about the C table's size for the sampler's lifetime)
            std::vector<uint64_t>().swap(staged[s]);
        }
    }
}

void XdemSampler::ctable_rollback(const CTableMark& m) noexcept {
    // Shrinks only (no allocation): the entries, the chunks and the append chunk's words back to the mark, the hash
    // index rebuilt in place from the kept entries' hashes. The thread-local tables: the fast path's are reset (the
    // call's local ids are gone); the general path's keep their cached entries, with every remap to a dropped id
    // undone. A reset can allocate (a moved-from vector): if it fails, the sampler is marked unusable.
    centries_.resize(m.entries);
    cdim_.resize(m.entries);
    chash_.resize(m.entries);
    if (cchunks_.size() > m.chunks) cchunks_.resize(m.chunks);
    ctail_ = m.tail;
    if (cchunks_[m.tail].size() > m.tail_size) cchunks_[m.tail].resize(m.tail_size);
    std::fill(cslot_.begin(), cslot_.end(), kCSlotEmpty);
    for (size_t x = 0; x < m.entries; ++x) {
        size_t j = (size_t)chash_[x] & cslot_mask_;
        while (cslot_[j] != kCSlotEmpty) j = (j + 1) & cslot_mask_;
        cslot_[j] = pack_cslot(chash_[x], (int32_t)x);
    }
    try {
        for (auto& T : ts_) {
            if (fast_) {
                T->reset_local_cspace();
            } else {
                for (int& r : T->remap)
                    if (r >= (int)m.entries) r = -1;
            }
        }
    } catch (...) {
        broken_ = true;
    }
}

XdemSampler::Storage XdemSampler::cspace_storage() const {
    std::lock_guard<std::mutex> lk(mu_);
    Storage st;
    st.entries = centries_.size();
    st.chunks = cchunks_.size();
    for (const auto& c : cchunks_) {
        st.stored_words += c.size();
        st.capacity_words += c.capacity();
    }
    for (const CEntry& e : centries_) st.entry_words += e.len;
    for (const auto& T : ts_)
        st.local_words += T->ckeys.capacity() + T->cvals.capacity() + T->chash.capacity() + T->ckoff.capacity() +
                          T->cvoff.capacity() + T->cslot.capacity() + (T->remap.capacity() + T->stamp.capacity()) / 2;
    return st;
}

void XdemSampler::compose_ext_into(const uint32_t* xo, uint32_t n, uint64_t* lo, uint64_t* hi, uint64_t* dm,
                                   uint64_t* sg) const {
    if (!n) return;
    if (xa_dense_vn_) {
        const uint64_t* xe = xa_e_.data();
        const uint64_t* xt = xa_t_.data();
        const uint32_t* pk = ext_pk_.data();
        switch (xa_dense_vn_) {
            case 1: compose_ext_dense<1>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            case 2: compose_ext_dense<2>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            case 3: compose_ext_dense<3>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            case 4: compose_ext_dense<4>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            case 5: compose_ext_dense<5>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            case 6: compose_ext_dense<6>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            case 7: compose_ext_dense<7>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            case 8: compose_ext_dense<8>(xo, n, WA_, xe, xt, pk, lo, hi, dm); return;
            default: break;
        }
    }
    // SPEC §1.2: eta_a = sum_j (-1)^{tau_{<j}(a)} E_{i_j, a} (mod 4), lines in file order, bit-sliced one axis word at a
    // time: a line's group (w, e0 = its odd bits, e1 = its 2-bits) is negated where the sign register is set (-1 = 3,
    // -3 = 1 mod 4 flip the 2-bit of an odd exponent; -2 = 2), e1 ^= e0 & sgn[w], then added to the planes with a
    // carry. The register holds tau_{<j}: line j - 1's tau is applied just before line j (the last line's is read by
    // no later line).
    const uint64_t* xa = xa_.data();
    const uint32_t* ex_map = ext_xo_.empty() ? nullptr : ext_xo_.data();
    const uint64_t* prev = nullptr;
    for (uint32_t j = 0; j < n; ++j) {
        const uint64_t* r = xa + (ex_map ? ex_map[xo[j]] : xo[j]);
        if (prev) {
            const uint64_t* t = prev + 1 + 3 * (prev[0] & 0xffffffffu);
            for (uint64_t k = 0; k < (prev[0] >> 32); ++k, t += 2) sg[t[0]] ^= t[1];
        }
        const uint64_t* g = r + 1;
        for (uint64_t k = 0; k < (r[0] & 0xffffffffu); ++k, g += 3) {
            const uint64_t w = g[0], e0 = g[1], e1 = g[2] ^ (g[1] & sg[w]);
            const uint64_t c = lo[w] & e0;
            lo[w] ^= e0;
            hi[w] ^= e1 ^ c;
            dm[w >> 6] |= 1ull << (w & 63);
        }
        prev = r;
    }
    // clear the register: every set bit lies in a word some applied tau entry names
    for (uint32_t j = 0; j + 1 < n; ++j) {
        const uint64_t* q = xa + (ex_map ? ex_map[xo[j]] : xo[j]);
        const uint64_t* t = q + 1 + 3 * (q[0] & 0xffffffffu);
        for (uint64_t k = 0; k < (q[0] >> 32); ++k, t += 2) sg[t[0]] = 0;
    }
}

void XdemSampler::compose_ext(ThreadState& T, const uint32_t* xo, uint32_t n) const {
    compose_ext_into(xo, n, T.plo.data(), T.phi.data(), T.pdirty.data(), T.sgn.data());
}

void XdemSampler::sort_ext(ThreadState& T, size_t np, size_t n) const {
    // counting sort by shot (inclusive prefix, then a reverse scatter: fp[s] = shot s's first entry, fp[n] = the total;
    // stable, so each shot's list keeps the walk order). A shot's list is put into file order where it is composed
    // (sort_ids before compose_ext), so a shot that is never composed (postselection's early rejections) is not sorted.
    T.epos.assign(n + 1, 0);
    if (!np) return;
    if (T.exo.size() < np) T.exo.resize(np);
    uint32_t* fp = T.epos.data();
    const uint64_t* pr = T.epair.data();
    for (size_t i = 0; i < np; ++i) ++fp[pr[i] >> 32];
    uint32_t acc = 0;
    for (size_t s = 0; s < n; ++s) fp[s] = acc += fp[s];
    fp[n] = acc;
    uint32_t* kid = T.exo.data();
    for (size_t i = np; i-- > 0;) kid[--fp[pr[i] >> 32]] = (uint32_t)pr[i];
}

void XdemSampler::canonical_ids(const std::vector<int>& line_ids, const char* who, uint64_t* row,
                                std::vector<uint32_t>& ext) const {
    std::vector<int> ids(line_ids);
    for (int id : ids)
        if (id < 0 || (size_t)id >= L_)
            throw std::out_of_range(std::string(who) + ": line id " + std::to_string(id) + " out of range");
    std::sort(ids.begin(), ids.end());
    std::vector<int> order;
    for (int id : ids) {   // file order; a line listed twice cancels (M_i^2 = I, SPEC §1.2)
        if (!order.empty() && order.back() == id) order.pop_back();
        else order.push_back(id);
    }
    ext.clear();
    for (int id : order) {
        if (row)
            for (uint64_t t = loff_[(size_t)id]; t < loff_[(size_t)id + 1]; ++t) row[lent_[t].word] ^= lent_[t].mask;
        const uint32_t ex = !ext_ord_of_.empty() ? ext_ord_of_[(size_t)id] : xo_of_[(size_t)id];
        if (ex) ext.push_back(ex);
    }
}

int XdemSampler::resolve(ThreadState& T, uint64_t* row) {
    // general path: eta_a in {2, 3} adds img_a (eta = 3 is eta = 1 plus img_a modulo the coins); the odd-axis set (the
    // low plane) keys the law cache. The planes are drained (zeroed) here.
    T.keybuf.assign((size_t)WA_, 0ull);
    bool odd = false;
    uint64_t* dm = T.pdirty.data();
    for (int di = 0; di * 64 < WA_; ++di) {
        for (uint64_t x = dm[di]; x; x &= x - 1) {
            const int w = di * 64 + __builtin_ctzll(x);
            const uint64_t lw = T.plo[(size_t)w], hw = T.phi[(size_t)w];
            T.plo[(size_t)w] = T.phi[(size_t)w] = 0;
            for (uint64_t y = hw; y; y &= y - 1) {
                const uint64_t* im = &img_[(size_t)(w * 64 + __builtin_ctzll(y)) * WF_];
                for (int v = 0; v < WF_; ++v) row[v] ^= im[v];
            }
            T.keybuf[(size_t)w] = lw;
            odd |= lw != 0;
        }
        dm[di] = 0;
    }
    if (!odd) return -1;
    return lookup(T, T.keybuf.data());
}

int XdemSampler::local_cspace(ThreadState& T, const uint64_t* key, size_t n, uint64_t h) const {
    const uint64_t tag = h & kCSlotTagMask;
    for (size_t i = h & T.cmask;; i = (i + 1) & T.cmask) {
        const uint64_t ent = T.cslot[i];
        if (ent == kCSlotEmpty) return -1;
        if ((ent & kCSlotTagMask) != tag) continue;
        const int32_t x = cslot_id(ent);
        if (T.chash[(size_t)x] == h) {
            const size_t a = T.ckoff[(size_t)x], b = T.ckoff[(size_t)x + 1];
            if (b - a == n && std::equal(key, key + n, T.ckeys.data() + a)) return x;
        }
    }
}

int XdemSampler::local_insert_id(ThreadState& T, const uint64_t* key, size_t n, uint64_t h) {
    const int id = (int)T.chash.size();
    size_t i = (size_t)h & T.cmask;
    while (T.cslot[i] != kCSlotEmpty) i = (i + 1) & T.cmask;
    auto room = [](auto& v, size_t k) {
        if (v.size() + k > v.capacity()) v.reserve(std::max(2 * v.capacity(), v.size() + k) + 16);
    };
    room(T.remap, 1);
    room(T.stamp, 1);
    room(T.chash, 1);
    room(T.ckoff, 1);
    room(T.ckeys, n);
    if (2 * ((size_t)id + 1) > T.cslot.size()) {
        std::vector<uint64_t> ns(T.cslot.size() * 2, kCSlotEmpty);
        const size_t m = ns.size() - 1;
        for (uint64_t ent : T.cslot)
            if (ent != kCSlotEmpty) {
                const int32_t x = cslot_id(ent);
                size_t j = (size_t)T.chash[(size_t)x] & m;
                while (ns[j] != kCSlotEmpty) j = (j + 1) & m;
                ns[j] = ent;
            }
        T.cslot.swap(ns);
        T.cmask = m;
        i = (size_t)h & m;
        while (T.cslot[i] != kCSlotEmpty) i = (i + 1) & m;
    }
    T.ckeys.insert(T.ckeys.end(), key, key + n);
    T.ckoff.push_back(T.ckeys.size());
    T.remap.push_back(-1);
    T.stamp.push_back(0);
    T.chash.push_back(h);
    T.cslot[i] = pack_cslot(h, id);
    return id;
}

int XdemSampler::local_insert_val(ThreadState& T, const uint64_t* key, size_t n, uint64_t h) {
    const int id = (int)T.chash.size();
    size_t i = (size_t)h & T.cmask;
    while (T.cslot[i] != kCSlotEmpty) i = (i + 1) & T.cmask;
    auto room = [](auto& v, size_t k) {
        if (v.size() + k > v.capacity()) v.reserve(std::max(2 * v.capacity(), v.size() + k) + 16);
    };
    room(T.remap, 1);
    room(T.stamp, 1);
    room(T.chash, 1);
    room(T.ckoff, 1);
    room(T.cvoff, 1);
    room(T.ckeys, n);
    if (2 * ((size_t)id + 1) > T.cslot.size()) {
        std::vector<uint64_t> ns(T.cslot.size() * 2, kCSlotEmpty);
        const size_t m = ns.size() - 1;
        for (uint64_t ent : T.cslot)
            if (ent != kCSlotEmpty) {
                const int32_t x = cslot_id(ent);
                size_t j = (size_t)T.chash[(size_t)x] & m;
                while (ns[j] != kCSlotEmpty) j = (j + 1) & m;
                ns[j] = ent;
            }
        T.cslot.swap(ns);
        T.cmask = m;
        i = (size_t)h & m;
        while (T.cslot[i] != kCSlotEmpty) i = (i + 1) & m;
    }
    T.ckeys.insert(T.ckeys.end(), key, key + n);
    T.ckoff.push_back(T.ckeys.size());
    T.cvoff.push_back(T.cvals.size());
    T.remap.push_back(-1);
    T.stamp.push_back(0);
    T.chash.push_back(h);
    T.cslot[i] = pack_cslot(h, id);
    return id;
}

template <bool PS, bool LAW>
int XdemSampler::post_fast(ThreadState& T, uint64_t* row, uint64_t* cpos, std::vector<uint64_t>* coins_out,
                           const XdemSpanTest* zt) {
    if constexpr (LAW) {
        uint64_t zhi = 0;
        int m = 0;
        {
            uint64_t* dm = T.pdirty.data();
            uint64_t* lo = T.plo.data();
            uint64_t* hi = T.phi.data();
            for (int di = 0; di * 64 < WA_; ++di) {
                for (uint64_t x = dm[di]; x; x &= x - 1) {
                    const int w = di * 64 + __builtin_ctzll(x);
                    for (uint64_t y = hi[w]; y; y &= y - 1) zhi ^= Tc_[(size_t)(w * 64 + __builtin_ctzll(y))];
                    for (uint64_t y = lo[w]; y; y &= y - 1) T.odd[(size_t)m++] = w * 64 + __builtin_ctzll(y);
                    lo[w] = hi[w] = 0;
                }
                dm[di] = 0;
            }
        }
        if (m == 0) {
            xor_beta(row, zhi);
            return 0;
        }
        uint64_t col[64], d0 = 0, d1 = 0, lin = 0;
        for (int j = 0; j < rho_; ++j) col[j] = 0;
        for (int i = 0; i < m; ++i) {
            const int a = T.odd[(size_t)i];
            const uint64_t t = Tc_[(size_t)a], k = Kg_[(size_t)a];
            for (uint64_t tt = t; tt; tt &= tt - 1) col[__builtin_ctzll(tt)] ^= k;
            d1 ^= d0 & t;
            d0 ^= t;
            lin ^= (0 - (uint64_t)bb_[(size_t)a]) & t;
        }
        Law1 Lw;
        law_kernel1(col, rho_, rho_ - rhoL_, d1, lin, Lw);
        xor_beta(row, zhi ^ Lw.omega);
        std::copy(Lw.Kt, Lw.Kt + rho_, T.lkt);
        T.lnpv = Lw.npv;
        T.lnpvD = Lw.npvD;
        return Lw.npv ? 1 : 0;
    }

    // Hot sampling path (LAW == false).
    const int r_dim = rho_;
    uint64_t col[68];
    uint64_t zhi = 0, d0 = 0, d1 = 0, lin = 0;
    int m = 0;
    if (fast_tau_via_col_ && !ch4_fix_.empty() && !coins_out) {
        size_t m_est = 0;
        const uint64_t* lo_r = T.plo.data();
        for (int w = 0; w < WA_; ++w) m_est += (size_t)__builtin_popcountll(lo_r[w]);
        if (m_est == 0) {
            uint64_t* dm = T.pdirty.data();
            uint64_t* lo = T.plo.data();
            uint64_t* hi = T.phi.data();
            for (int di = 0; di * 64 < WA_; ++di) {
                for (uint64_t x = dm[di]; x; x &= x - 1) {
                    const int w = di * 64 + __builtin_ctzll(x);
                    for (uint64_t y = hi[w]; y; y &= y - 1) zhi ^= Tc_[(size_t)(w * 64 + __builtin_ctzll(y))];
                    lo[w] = hi[w] = 0;
                }
                dm[di] = 0;
            }
            xor_beta(row, zhi);
            if (PS && !zt->zero(row)) return -1;
            return 0;
        }
        const bool use_gather = !sj_axes_.empty() && m_est * 4 >= sj_axes_.size();
        if (use_gather) {
            build_g64_gather(WA_, r_dim, tc_eq_kg_, T.plo.data(), T.phi.data(), T.pdirty.data(), T.active_kv64.data(),
                             tc_pad_.data(), tc_eq_kg_ ? tc_pad_.data() : kg_pad_.data(), bb_bits_.data(),
                             sj_off_.data(), sj_axes_.data(), col, d1, lin, zhi);
        } else {
            const uint64_t* nib_p = tc_nib_tab_.empty() ? nullptr : tc_nib_tab_.data();
            build_g64_chunks4(WA_, r_dim, tc_eq_kg_, T.plo.data(), T.phi.data(), T.pdirty.data(), tc_pad_.data(),
                              tc_eq_kg_ ? tc_pad_.data() : kg_pad_.data(), nib_p, bb_bits_.data(), ch4_m12_.data(),
                              ch4_m34_.data(), ch4_m56_.data(), ch4_m78_.data(), ch4_m9p_.data(), ch4_fix_.data(),
                              ch4_off_.data(), ch4_bits_.data(), col, d1, lin, zhi);
        }
    } else {
        uint64_t* dm = T.pdirty.data();
        uint64_t* lo = T.plo.data();
        uint64_t* hi = T.phi.data();
        for (int di = 0; di * 64 < WA_; ++di) {
            for (uint64_t x = dm[di]; x; x &= x - 1) {
                const int w = di * 64 + __builtin_ctzll(x);
                for (uint64_t y = hi[w]; y; y &= y - 1) zhi ^= Tc_[(size_t)(w * 64 + __builtin_ctzll(y))];
                for (uint64_t y = lo[w]; y; y &= y - 1) T.odd[(size_t)m++] = w * 64 + __builtin_ctzll(y);
                lo[w] = hi[w] = 0;
            }
            dm[di] = 0;
        }
        if (m == 0) {
            xor_beta(row, zhi);
            if (PS && !zt->zero(row)) return -1;
            return 0;
        }
        for (int j = 0; j < r_dim; ++j) col[j] = 0;
        const int* odd_p = T.odd.data();
        const uint64_t* tc_p = Tc_.data();
        const uint64_t* kg_p = Kg_.data();
        const uint8_t* bb_p = bb_.data();
        for (int i = 0; i < m; ++i) {
            const int a = odd_p[i];
            const uint64_t t = tc_p[a], k = kg_p[a];
            for (uint64_t tt = t; tt; tt &= tt - 1) col[__builtin_ctzll(tt)] ^= k;
            d1 ^= d0 & t;
            d0 ^= t;
            lin ^= (0 - (uint64_t)bb_p[a]) & t;
        }
    }
    if (fast_tau_via_col_)
        return post_fast_from_g<PS, true>(T, row, col, d1, lin, zhi, m, cpos, coins_out, zt);
    return post_fast_from_g<PS, false>(T, row, col, d1, lin, zhi, m, cpos, coins_out, zt);
}

template <bool PS, bool FAST_TAU>
int XdemSampler::post_fast_from_g(ThreadState& T, uint64_t* row, const uint64_t* col, uint64_t d1, uint64_t lin,
                                  uint64_t zhi, int m, uint64_t* cpos, std::vector<uint64_t>* coins_out,
                                  const XdemSpanTest* zt) {
    const int r_dim = rho_, rD = rho_ - rhoL_;
    uint64_t ker_tc[64], omega = 0;
    int depj_nz[64], pcol[64];
    int npv = 0, npvD = 0, nker_nz = 0;
    law_kernel1_rl(col, r_dim, rD, d1, lin, ker_tc, depj_nz, pcol, npv, npvD, nker_nz, omega);

    uint64_t tau = 0;
    if (npv) {
        uint64_t t = 0;
        if (cpos) {
            *cpos += krng::kGamma;
            t = krng::mix(*cpos) & rmask_;
            ++T.coin_shots;
        }
        if (t) {
            if constexpr (FAST_TAU) {
                uint64_t tv_beta = 0;
                const uint64_t* tab = tau_mtab_.data();
                uint64_t w = t;
                for (size_t byte = 0; w; w >>= 8, ++byte) {
                    const size_t v = (size_t)(w & 255u);
                    if (v) tv_beta ^= tab[byte * 256 + v];
                }
                for (; tv_beta; tv_beta &= tv_beta - 1) tau ^= col[__builtin_ctzll(tv_beta)];
            } else {
                for (int i = 0; i < m; ++i) {
                    const int a = T.odd[(size_t)i];
                    tau ^= Tc_[(size_t)a] & (0 - (uint64_t)__builtin_parityll(t & Kc_[(size_t)a]));
                }
            }
        }
    }
    xor_beta(row, zhi ^ omega ^ tau);
    if (coins_out) {
        coins_out->clear();
        for (int j = 0; j < r_; ++j) {
            uint64_t cj = 0;
            for (int i = 0; i < m; ++i)
                if ((Kc_[(size_t)T.odd[(size_t)i]] >> j) & 1ull) cj ^= Tc_[(size_t)T.odd[(size_t)i]];
            coins_out->push_back(cj);
        }
    }
    if (PS && !zt->zero(row)) return -1;
    if (!T.do_cspace || !rhoL_ || npv == npvD) return 0;

    // Zero-elimination status C: because law_kernel1_rl processes j = 0..rD before rD..rho, the observable-half
    // coin dual basis vectors {v_i : i in [npvD, npv)} already have zero detector projection and span the exact
    // status-C subspace (dim = npv - npvD).
    const int nk = npv - npvD;
    uint64_t kern[64];
    uint8_t p2i[64];
    const uint64_t* ya_p = yA_.data();
    for (int i = 0; i < nk; ++i) {
        const int off = pcol[npvD + i] - rD;
        p2i[off] = (uint8_t)i;
        kern[i] = ya_p[off];
    }
    for (int k = 0; k < nker_nz; ++k) {
        const int j = depj_nz[k];
        if (j < rD) continue;
        const uint64_t yj = ya_p[j - rD];
        for (uint64_t ob = (ker_tc[k] ^ (1ull << j)) >> rD; ob; ob &= ob - 1)
            kern[p2i[__builtin_ctzll(ob)]] ^= yj;
    }
    uint64_t pm = 0;
    int pidx[64], ord[64];
    const int nr = rref_high64(kern, nk, pm, pidx);
    if (nr != nk) throw std::logic_error("xdem: status C dimension mismatch on the fast path (internal)");
    rows_desc(&pm, 1, pidx, ord);
    T.ckey.resize((size_t)nr);
    for (int i = 0; i < nr; ++i) T.ckey[(size_t)i] = kern[ord[i]];
    return fast_cspace(T, nr);
}

int XdemSampler::cspace_of_beta_key(const uint64_t* key, int nk) {
    if (nk == 0) return 0;
    if (!fast_ || A_ == 0)
        throw std::invalid_argument("XdemSampler.cspace_of_beta_key: the sampler is not on the fast path with axes");
    const int cw = coord_words();   // words per key vector: 1, or CW_ on a multi-word file
    if (nk < 0 || nk > rhoL_)
        throw std::invalid_argument("XdemSampler.cspace_of_beta_key: a key has at most rhoL = " +
                                    std::to_string(rhoL_) + " vectors");
    // beta_L coordinates are bits [rho - rhoL, rho); a fully reduced basis with distinct descending pivots (highest bit)
    const int rD = rho_ - rhoL_;
    std::vector<int> piv((size_t)nk);
    for (int i = 0; i < nk; ++i) {
        const uint64_t* v = key + (size_t)i * cw;
        int p = -1;
        for (int u = cw; u-- > 0 && p < 0;)
            if (v[u]) p = u * 64 + 63 - __builtin_clzll(v[u]);
        bool outside = false;
        for (int u = 0; u < cw; ++u) {
            const int lo = std::max(0, std::min(64, rD - 64 * u)), hi = std::max(0, std::min(64, rho_ - 64 * u));
            const uint64_t m = (hi >= 64 ? ~0ull : (1ull << hi) - 1) & ~(lo >= 64 ? ~0ull : (1ull << lo) - 1);
            outside = outside || (v[u] & ~m);
        }
        if (p < 0 || outside || (i && p >= piv[(size_t)i - 1]))
            throw std::invalid_argument("XdemSampler.cspace_of_beta_key: the key is not a fully reduced basis in "
                                        "beta_L coordinates (nonzero vectors, descending pivots)");
        piv[(size_t)i] = p;
    }
    for (int i = 0; i < nk; ++i)
        for (int k = 0; k < nk; ++k)
            if (k != i && ((key[(size_t)k * cw + (size_t)(piv[(size_t)i] >> 6)] >> (piv[(size_t)i] & 63)) & 1ull))
                throw std::invalid_argument("XdemSampler.cspace_of_beta_key: the key is not fully reduced");
    // upstream's canonical form (fast_cspace): the key's y coordinates (y(x) = sum_j x_j yA_[j - rho_D], linear and
    // injective on beta_L), their fully reduced RREF (pivot = highest bit, descending), hashed; the content row by row
    // from yE_. The same C content and the same hash as a thread slot's, so the id is the one sample() gives.
    const int yW = yW_, WO = WO_;
    std::vector<uint64_t> y((size_t)nk * (size_t)yW, 0ull);
    for (int i = 0; i < nk; ++i) {
        uint64_t* o = y.data() + (size_t)i * yW;
        for (int u = 0; u < cw; ++u)
            for (uint64_t x = key[(size_t)i * cw + u]; x; x &= x - 1) {
                const uint64_t* ya = yA_.data() + (size_t)(u * 64 + __builtin_ctzll(x) - rD) * yW;
                for (int q = 0; q < yW; ++q) o[q] ^= ya[q];
            }
    }
    std::vector<uint64_t> pm((size_t)yW, 0ull);
    std::vector<int> pidx((size_t)yW * 64, 0), ord((size_t)nk, 0);
    const int nr = rref_high<0>(y.data(), nk, yW, pm.data(), pidx.data());
    if (nr != nk) throw std::logic_error("xdem: cspace_of_beta_key: dependent y rows (internal)");
    rows_desc(pm.data(), yW, pidx.data(), ord.data());
    std::vector<uint64_t> yr((size_t)nr * (size_t)yW);
    for (int i = 0; i < nr; ++i)
        std::copy(y.begin() + (long)ord[(size_t)i] * yW, y.begin() + (long)(ord[(size_t)i] + 1) * yW,
                  yr.begin() + (long)i * yW);
    std::vector<uint64_t> c((size_t)nr * (size_t)WO, 0ull);
    for (int i = 0; i < nr; ++i) {
        uint64_t* o = c.data() + (size_t)i * WO;
        const uint64_t* yi = yr.data() + (size_t)i * yW;
        for (int u = 0; u < yW; ++u)
            for (uint64_t x = yi[u]; x; x &= x - 1) {
                const uint64_t* ek = yE_.data() + (size_t)(u * 64 + __builtin_ctzll(x)) * WO;
                for (int w = 0; w < WO; ++w) o[w] ^= ek[w];
            }
    }
    const uint64_t h = hash_c(yr.data(), yr.size());
    std::lock_guard<std::mutex> lk(mu_);
    return global_cspace_copy(c.data(), c.size(), h);
}

XdemDeviceTables XdemSampler::device_tables() const {
    require_full_mode("XdemSampler.device_tables");
    XdemDeviceTables t;
    t.D = D_;
    t.O = O_;
    t.W = W_;
    t.WD = WD_;
    t.WO = WO_;
    t.WF = WF_;
    t.A = A_;
    t.WA = WA_;
    // the one-word tables only when the one-word coordinates are in use (fast1_: btab_, Tc_, ... built); a multi-word
    // file (CW_ >= 2) builds none of them: btab_ is empty there, so reading rho_ beta vectors from it is out of range
    const bool one = fast1_, multi = fast_ && CW_ >= 2;
    t.rho = one || multi ? rho_ : 0;
    t.rhoL = one || multi ? rhoL_ : 0;
    t.r = r_;
    t.coord_words = coord_words();
    t.fast = one;
    t.rmask = one ? rmask_ : 0;
    t.mean_fired = mean_fired_;
    t.mean_ext = mean_ext_;
    t.chain_off.push_back(0);
    for (const Chain& ch : chains_) {
        t.chain_p.push_back(ch.p);
        for (size_t m = 0; m < ch.mem.size(); ++m) {
            t.mem_beg.push_back(ch.mem[m].beg);
            t.mem_cnt.push_back(ch.mem[m].cnt);
            t.mem_xo.push_back(xo_of_[(size_t)ch.lines[m]]);
            t.mem_line.push_back((int32_t)ch.lines[m]);
        }
        t.chain_off.push_back(t.mem_beg.size());
    }
    t.ent_mask.reserve(lent_.size());
    t.ent_word.reserve(lent_.size());
    for (const LineEnt& e : lent_) {
        t.ent_mask.push_back(e.mask);
        t.ent_word.push_back(e.word);
    }
    t.xa = xa_;
    if (multi && A_ > 0) {   // build_multi's tables; gamma_l is the single-bit entry 1 << (l % 8) of byte table l / 8
        // kappa_a in CW words (the file's kappa, r bits; the sampler keeps only its image-coordinate form KgW_)
        t.KcW.assign((size_t)A_ * (size_t)CW_, 0);
        for (int a = 0; a < A_; ++a) {
            const Axis& ax = F_.axes[(size_t)a];
            std::copy(ax.k.begin(), ax.k.begin() + (long)std::min(ax.k.size(), (size_t)CW_), &t.KcW[(size_t)a * CW_]);
        }
        t.GcW = GcW_;
        t.bb = bb_;
        t.GbW = GbW_;
        t.gamma.reserve((size_t)rho_ * WF_);
        if (gntab_ > 0) {
            for (int l = 0; l < rho_; ++l) {
                const uint64_t* src = &gtab_[((size_t)(l / 8) * 256 + (size_t)(1u << (l % 8))) * WF_];
                t.gamma.insert(t.gamma.end(), src, src + WF_);
            }
        } else {
            t.gamma.insert(t.gamma.end(), gbasis_.begin(), gbasis_.end());
        }
        t.betaO = betaO_;
        t.bLo = bLo_;
        t.pL.assign(pL_.begin(), pL_.end());
        return t;
    }
    if (!one || A_ == 0) return t;
    t.Tc = Tc_;
    t.Kc = Kc_;
    t.bb = bb_;
    // beta vector j is the single-bit entry 1 << (j % 8) of byte table j / 8
    t.beta.reserve((size_t)rho_ * WF_);
    for (int j = 0; j < rho_; ++j) {
        const uint64_t* src = &btab_[((size_t)(j / 8) * 256 + (size_t)(1u << (j % 8))) * WF_];
        t.beta.insert(t.beta.end(), src, src + WF_);
    }
    t.betaO = betaO_;
    t.bLo = bLo_;
    t.pL.assign(pL_.begin(), pL_.end());
    return t;
}

XdemSpanTables XdemSampler::span_tables(const std::vector<uint8_t>& flags) const {
    if (flags.size() != (size_t)D_)
        throw std::invalid_argument("XdemSampler.span_tables: the mask needs " + std::to_string(D_) +
                                    " entries (got " + std::to_string(flags.size()) + ")");
    std::vector<uint8_t> f(flags.size());   // sample_ps's 0/1 mask
    for (size_t d = 0; d < flags.size(); ++d) f[d] = flags[d] != 0;
    const XdemSpanTest zt(D_, f.data(), img_.data(), (size_t)A_, (size_t)WF_);
    XdemSpanTables t;
    t.widx.assign(zt.word_index(), zt.word_index() + zt.words());
    t.wmask.assign(zt.word_mask(), zt.word_mask() + zt.words());
    t.basis = zt.basis();
    t.piv_word = zt.pivot_word();
    t.piv_bit = zt.pivot_bit();
    t.rank = zt.rank();
    return t;
}

int XdemSampler::fast_cspace(ThreadState& T, int nr) {
    const int yW = yW_;
    const size_t n = (size_t)nr * (size_t)yW;
    const uint64_t* key = T.ckey.data();
    const uint64_t h = hash_c(key, n);
    const int id = local_cspace(T, key, n, h);
    if (id >= 0) return id;
    if (y_is_id_) return local_insert_id(T, key, n, h);
    const int WO = WO_;
    const size_t base = T.cvals.size();
    const size_t out_len = (size_t)nr * (size_t)WO;
    T.cvals.resize(base + out_len, 0ull);
    uint64_t* dst = T.cvals.data() + base;
    if (!ytab_.empty()) {
        const uint64_t* yt = ytab_.data();
        if (WO == 1) {
            for (int i = 0; i < nr; ++i) {
                uint64_t acc = 0;
                const uint64_t* y = key + (size_t)i * yW;
                for (int u = 0; u < yW; ++u) {
                    uint64_t w = y[u];
                    for (size_t byte = (size_t)u * 8; w; w >>= 8, ++byte) {
                        const size_t v = (size_t)(w & 255u);
                        if (v) acc ^= yt[byte * 256 + v];
                    }
                }
                dst[i] = acc;
            }
        } else if (WO == 2) {
            for (int i = 0; i < nr; ++i) {
                uint64_t acc0 = 0, acc1 = 0;
                const uint64_t* y = key + (size_t)i * yW;
                for (int u = 0; u < yW; ++u) {
                    uint64_t w = y[u];
                    for (size_t byte = (size_t)u * 8; w; w >>= 8, ++byte) {
                        const size_t v = (size_t)(w & 255u);
                        if (v) {
                            const uint64_t* p = yt + (byte * 256 + v) * 2;
                            acc0 ^= p[0];
                            acc1 ^= p[1];
                        }
                    }
                }
                dst[2 * i] = acc0;
                dst[2 * i + 1] = acc1;
            }
        } else {
            for (int i = 0; i < nr; ++i) {
                uint64_t* o = dst + (size_t)i * WO;
                const uint64_t* y = key + (size_t)i * yW;
                for (int u = 0; u < yW; ++u) {
                    uint64_t w = y[u];
                    for (size_t byte = (size_t)u * 8; w; w >>= 8, ++byte) {
                        const size_t v = (size_t)(w & 255u);
                        if (v) {
                            const uint64_t* p = yt + (byte * 256 + v) * (size_t)WO;
                            for (int q = 0; q < WO; ++q) o[q] ^= p[q];
                        }
                    }
                }
            }
        }
    } else {
        for (int i = 0; i < nr; ++i) {
            uint64_t* o = dst + (size_t)i * WO;
            const uint64_t* y = key + (size_t)i * yW;
            for (int u = 0; u < yW; ++u)
                for (uint64_t x = y[u]; x; x &= x - 1) {
                    const uint64_t* e = yE_.data() + (size_t)(u * 64 + __builtin_ctzll(x)) * WO;
                    for (int w = 0; w < WO; ++w) o[w] ^= e[w];
                }
        }
    }
    return local_insert_val(T, key, n, h);
}

template <int NW, bool PS, bool LAW>
int XdemSampler::post_multi(ThreadState& T, uint64_t* row, uint64_t* cpos, std::vector<uint64_t>* coins_out,
                            const XdemSpanTest* zt) {
    // post_fast's construction in CW words per vector (kappa' and col_l: rank kappa <= r bits; coordinates and
    // combinations: rho bits; kernel words: nker <= rho bits), in gamma coordinates (build_multi; kappa' = KgW_ in
    // image coordinates over gamma, so col_l's rho low bits are row l of G, and the W phase is the quadratic form) and
    // with the columns eliminated in DESCENDING order (pivot-indexed, as post_fast). Then each kernel vector sigma_q is
    // e_{depj[q]} plus pivot columns above depj[q]: the kernel basis is W's fully reduced echelon with pivot = lowest
    // bit, so its annihilator, the coin span, has the fully reduced echelon (pivot = highest bit)
    // coin_p = e_p + sum_{q : sigma_q[p] = 1} e_{depj[q]}, one per pivot column p (Kt[p] bit q = sigma_q[p]); and omega
    // (the W phases f(sigma_q) on the depj[q] coordinates, zero on the pivot columns) is the offset reduced modulo it.
    // Those are law_into's coins and offset coordinate by coordinate; the coins are drawn in descending pivot order
    // with ceil(k / 64) words of *cpos: the general path's bytes (xdem_sampler.hpp, Stream).
    const int CW = NW ? NW : CW_;
    const int R = rho_, rD = rho_ - rhoL_;
    uint64_t* zg = T.mws.data();   // gamma coordinates of the correction
    uint64_t* tv = zg + CW;        // a vector being reduced, and its combination
    uint64_t* tc = tv + CW;
    uint64_t* d0 = tc + CW;        // d = |{a in O : t_a bit l}| mod 4 (two planes), lin = sum_a b_a t_a
    uint64_t* d1 = d0 + CW;
    uint64_t* lin = d1 + CW;
    uint64_t* pmk = lin + CW;      // a pivot mask (the elimination's lowest bits; rref_high)
    uint64_t* col = pmk + CW;                 // R x CW: col_l (G's row l in the rho low bits)
    uint64_t* pvv = col + (size_t)R * CW;     // R x CW: the elimination's pivot vectors
    uint64_t* pvc = pvv + (size_t)R * CW;     // R x CW: their combinations (rho bits)
    uint64_t* Kt = pvc + (size_t)R * CW;      // R x CW: Kt[l] bit q = sigma_q[l]
    int* depj = T.mwi.data();
    int* pcol = depj + R;                     // pivot columns, descending
    int* ord = pcol + R;
    int* pidx = ord + R;                      // CW * 64, then law_kernelw's sw (CW)
    for (int q = 0; q < CW; ++q) zg[q] = 0;
    int m = 0;
    {
        uint64_t* dm = T.pdirty.data();
        uint64_t* plo = T.plo.data();
        uint64_t* phi = T.phi.data();
        for (int di = 0; di * 64 < WA_; ++di) {   // drain the planes' dirty words
            for (uint64_t x = dm[di]; x; x &= x - 1) {
                const int w = di * 64 + __builtin_ctzll(x);
                for (uint64_t y = phi[w]; y; y &= y - 1) {
                    const uint64_t* g = &GcW_[(size_t)(w * 64 + __builtin_ctzll(y)) * CW];
                    for (int q = 0; q < CW; ++q) zg[q] ^= g[q];
                }
                for (uint64_t y = plo[w]; y; y &= y - 1) T.odd[(size_t)m++] = w * 64 + __builtin_ctzll(y);
                plo[w] = phi[w] = 0;
            }
            dm[di] = 0;
        }
    }
    if (m == 0) {
        xor_gamma(row, zg);
        if (PS && !zt->zero(row)) return -1;
        return 0;
    }
    if constexpr (!LAW) {
        if (T.do_fast_dual_m && !coins_out && m <= 64 && m * 2 < R) return post_dual_m<NW, PS>(T, row, m, cpos, zt);
        if (!coins_out) {
            // Hot sampling path for cw >= 3: lazy zero-memset buildG (touches only active u_mask columns),
            // sparse zero-Kt law_kernelw_sparse, zero-Kt coin draw, and zero-Kt dual / depj-embedded primal status C.
            for (int q = 0; q < CW; ++q) d0[q] = d1[q] = lin[q] = tc[q] = 0;   // tc holds u_mask during buildG
            const int* odd_p = T.odd.data();
            const uint64_t* kg_p = KgW_.data();
            const uint64_t* gc_p = GcW_.data();
            const uint8_t* bb_p = bb_.data();
            const bool gc_eq = gc_eq_kg_;
            for (int i = 0; i < m; ++i) {
                const int a = odd_p[i];
                const uint64_t* tv_a = gc_p + (size_t)a * (size_t)CW;
                const uint64_t* kv = gc_eq ? tv_a : (kg_p + (size_t)a * (size_t)CW);
                for (int u = 0; u < CW; ++u) {
                    for (uint64_t tt = tv_a[u]; tt; tt &= tt - 1) {
                        const int tz = __builtin_ctzll(tt);
                        const uint64_t bmask = 1ull << tz;
                        uint64_t* c = col + (size_t)(u * 64 + tz) * (size_t)CW;
                        if (!(tc[u] & bmask)) {
                            tc[u] |= bmask;
                            for (int q = 0; q < CW; ++q) c[q] = kv[q];
                        } else {
                            for (int q = 0; q < CW; ++q) c[q] ^= kv[q];
                        }
                    }
                }
                const uint64_t bm = bb_p[a] ? ~0ull : 0ull;
                for (int q = 0; q < CW; ++q) {
                    const uint64_t tq = tv_a[q];
                    d1[q] ^= d0[q] & tq;
                    d0[q] ^= tq;
                    lin[q] ^= bm & tq;
                }
            }
            // Move u_mask -> d0 (d0 is dead after buildG; now d0 holds u_nz).
            for (int q = 0; q < CW; ++q) d0[q] = tc[q];
            uint64_t* u_nz = d0;
            uint64_t* s1 = zg + 7 * (size_t)CW + 4 * (size_t)std::max(R, 1) * CW;   // the carry plane (mw_words)
            int npv = 0, nker_nz = 0;
            law_kernelw_sparse<NW>(CW, u_nz, col, d1, lin, tv, tc, s1, pmk, pvv, pvc, pidx, Kt, depj, pcol, npv,
                                   nker_nz, zg);
            if (npv && cpos) {
                ++T.coin_shots;
                for (int q = 0; q < CW; ++q) tc[q] = 0;   // coin_p[0..CW)
                for (int c0 = 0; c0 < npv; c0 += 64) {
                    *cpos += krng::kGamma;
                    uint64_t bits = krng::mix(*cpos);
                    const int rem = npv - c0;
                    if (rem < 64) bits &= (1ull << rem) - 1;
                    for (; bits; bits &= bits - 1) {
                        const int p = pcol[c0 + __builtin_ctzll(bits)];
                        tc[p >> 6] |= 1ull << (p & 63);
                    }
                }
                for (int q = 0; q < CW; ++q) zg[q] ^= tc[q];
                for (int k = 0; k < nker_nz; ++k) {
                    const uint64_t* kr = Kt + (size_t)k * (size_t)CW;
                    unsigned par = 0;
                    for (int q = 0; q < CW; ++q) par ^= (unsigned)__builtin_popcountll(tc[q] & kr[q]);
                    if (par & 1u) {
                        const int j = depj[k];
                        zg[j >> 6] ^= 1ull << (j & 63);
                    }
                }
            }
            xor_gamma(row, zg);
            if (PS && !zt->zero(row)) return -1;
            if (!T.do_cspace || !rhoL_ || !npv) return 0;

            const int yW = yW_;
            if (rD < rhoL_ && rD <= 64 && !gy_w_.empty() && (size_t)R * (size_t)CW >= 64 * (size_t)yW) {
                // Zero-Kt dual rD-elimination directly from ker_tc[0..nker_nz).
                ++T.pc_cw3_dual;
                uint64_t* coin_d = pvv;
                uint64_t* coin_y = pvc;
                for (int i = 0; i < npv; ++i) {
                    const int p = pcol[i];
                    pidx[p] = i;
                    coin_d[i] = gd_64_[(size_t)p];
                    std::copy(&gy_w_[(size_t)p * (size_t)yW], &gy_w_[(size_t)(p + 1) * (size_t)yW],
                              coin_y + (size_t)i * (size_t)yW);
                }
                for (int k = 0; k < nker_nz; ++k) {
                    const int j = depj[k];
                    const uint64_t dk = gd_64_[(size_t)j];
                    const uint64_t* gyk = &gy_w_[(size_t)j * (size_t)yW];
                    const uint64_t* kr = Kt + (size_t)k * (size_t)CW;
                    for (int u = 0; u < CW; ++u) {
                        uint64_t x = kr[u];
                        if (u == (j >> 6)) x ^= 1ull << (j & 63);
                        for (; x; x &= x - 1) {
                            const int idx = pidx[u * 64 + __builtin_ctzll(x)];
                            coin_d[idx] ^= dk;
                            uint64_t* dst_y = coin_y + (size_t)idx * (size_t)yW;
                            for (int w = 0; w < yW; ++w) dst_y[w] ^= gyk[w];
                        }
                    }
                }
                uint64_t dv[64], d_pmask = 0;
                int d_pidx[64], nd = 0, nk = 0;
                uint64_t* dy = col;
                for (int i = 0; i < npv; ++i) {
                    uint64_t d = coin_d[i];
                    std::copy(coin_y + (size_t)i * (size_t)yW, coin_y + (size_t)(i + 1) * (size_t)yW, tc);
                    for (uint64_t h; (h = d & d_pmask) != 0;) {
                        const int q = d_pidx[__builtin_ctzll(h)];
                        d ^= dv[q];
                        const uint64_t* dq = dy + (size_t)q * (size_t)yW;
                        for (int w = 0; w < yW; ++w) tc[w] ^= dq[w];
                    }
                    if (d) {
                        dv[nd] = d;
                        std::copy(tc, tc + yW, dy + (size_t)nd * (size_t)yW);
                        d_pidx[__builtin_ctzll(d)] = nd++;
                        d_pmask |= d & (0ull - d);
                    } else {
                        uint64_t nz = 0;
                        for (int w = 0; w < yW; ++w) nz |= tc[w];
                        if (nz) {
                            std::copy(tc, tc + yW, coin_y + (size_t)nk * (size_t)yW);
                            ++nk;
                        }
                    }
                }
                if (!nk) return 0;
                const int nr = rref_high<0>(coin_y, nk, yW, pmk, pidx);
                rows_desc(pmk, yW, pidx, ord);
                T.ckey.resize((size_t)nr * (size_t)yW);
                for (int i = 0; i < nr; ++i)
                    std::copy(coin_y + (size_t)ord[i] * (size_t)yW, coin_y + (size_t)(ord[i] + 1) * (size_t)yW,
                              T.ckey.begin() + (long)i * yW);
                return fast_cspace(T, nr);
            }

            // Zero-Kt primal status C: embed ker_tc[k] parity at depj[k] in u_nz and trivial coordinates in gb & ~u_nz.
            ++T.pc_cw3_primal;
            uint64_t* lv = col;
            uint64_t* lc = pvv;
            uint64_t* kern = pvc;
            int nl = 0, nk = 0;
            for (int q = 0; q < CW; ++q) pmk[q] = 0;
            for (int j = rD; j < R; ++j) {
                const uint64_t* gb = &GbW_[(size_t)j * (size_t)CW];
                for (int q = 0; q < CW; ++q) tv[q] = gb[q] & ~u_nz[q];
                for (int k = 0; k < nker_nz; ++k) {
                    const uint64_t* kr = Kt + (size_t)k * (size_t)CW;
                    unsigned par = 0;
                    for (int q = 0; q < CW; ++q) par ^= (unsigned)__builtin_popcountll(gb[q] & kr[q]);
                    if (par & 1u) {
                        const int dj = depj[k];
                        tv[dj >> 6] |= 1ull << (dj & 63);
                    }
                }
                const uint64_t* ya = &yA_[(size_t)(j - rD) * (size_t)yW];
                for (int q = 0; q < CW; ++q) tc[q] = q < yW ? ya[q] : 0ull;
                reduce_low<NW>(tv, tc, CW, pmk, pidx, lv, lc);
                int lw = -1;
                for (int q = 0; q < CW && lw < 0; ++q)
                    if (tv[q]) lw = q;
                if (lw >= 0) {
                    std::copy(tv, tv + CW, lv + (size_t)nl * (size_t)CW);
                    std::copy(tc, tc + CW, lc + (size_t)nl * (size_t)CW);
                    pidx[lw * 64 + __builtin_ctzll(tv[lw])] = nl++;
                    pmk[lw] |= tv[lw] & (0ull - tv[lw]);
                } else {
                    std::copy(tc, tc + CW, kern + (size_t)nk * (size_t)CW);
                    ++nk;
                }
            }
            if (!nk) return 0;
            const int nr = rref_high<NW>(kern, nk, CW, pmk, pidx);
            rows_desc(pmk, CW, pidx, ord);
            T.ckey.resize((size_t)nr * (size_t)yW);
            for (int i = 0; i < nr; ++i)
                std::copy(kern + (size_t)ord[i] * (size_t)CW, kern + (size_t)ord[i] * (size_t)CW + yW,
                          T.ckey.begin() + (long)i * yW);
            return fast_cspace(T, nr);
        }
    }
    // the law matrix and, alongside, d mod 4 and lin (post_fast's)
    std::fill(col, col + (size_t)R * CW, 0ull);
    for (int q = 0; q < CW; ++q) d0[q] = d1[q] = lin[q] = 0;
    for (int i = 0; i < m; ++i) {
        const int a = T.odd[(size_t)i];
        const uint64_t* k = &KgW_[(size_t)a * CW];
        const uint64_t* t = &GcW_[(size_t)a * CW];
        for (int u = 0; u < CW; ++u)
            for (uint64_t tt = t[u]; tt; tt &= tt - 1) {
                uint64_t* c = col + (size_t)(u * 64 + __builtin_ctzll(tt)) * CW;
                for (int q = 0; q < CW; ++q) c[q] ^= k[q];
            }
        const uint64_t bm = bb_[(size_t)a] ? ~0ull : 0ull;
        for (int q = 0; q < CW; ++q) {
            d1[q] ^= d0[q] & t[q];
            d0[q] ^= t[q];
            lin[q] ^= bm & t[q];
        }
    }
    // the kernel of N_O, columns l = R - 1 .. 0, and the W phase on its basis (law_kernelw; col keeps G) -> omega on
    // the depj coordinates of zg, already reduced modulo the coins
    int npv = 0, nker = 0;
    law_kernelw<NW>(CW, R, true, col, d1, lin, tv, tc, pmk, pvv, pvc, pidx, pidx + 64 * CW, Kt, depj, pcol, npv, nker,
                    zg);
    if (npv) {
        // the coins coin_i = e_{pcol[i]} + scatter(Kt[pcol[i]]) (descending pivot = law_into's order): a selection
        // sets its pivot bits and XORs its Kt words into t, whose bits q then set depj[q]
        if (cpos) {
            ++T.coin_shots;
            for (int q = 0; q < CW; ++q) tc[q] = 0;
            for (int c0 = 0; c0 < npv; c0 += 64) {
                *cpos += krng::kGamma;
                uint64_t bits = krng::mix(*cpos);
                const int rem = npv - c0;
                if (rem < 64) bits &= (1ull << rem) - 1;
                for (; bits; bits &= bits - 1) {
                    const int p = pcol[c0 + __builtin_ctzll(bits)];
                    zg[p >> 6] ^= 1ull << (p & 63);
                    const uint64_t* kr = Kt + (size_t)p * CW;
                    for (int q = 0; q < CW; ++q) tc[q] ^= kr[q];
                }
            }
            for (int u = 0; u < CW; ++u)
                for (uint64_t x = tc[u]; x; x &= x - 1) {
                    const int j = depj[u * 64 + __builtin_ctzll(x)];
                    zg[j >> 6] ^= 1ull << (j & 63);
                }
        }
        if (coins_out) {
            coins_out->assign((size_t)npv * CW, 0ull);
            for (int i = 0; i < npv; ++i) {
                uint64_t* c = coins_out->data() + (size_t)i * CW;
                const int p = pcol[i];
                c[p >> 6] ^= 1ull << (p & 63);
                const uint64_t* kr = Kt + (size_t)p * CW;
                for (int u = 0; u < CW; ++u)
                    for (uint64_t x = kr[u]; x; x &= x - 1) {
                        const int j = depj[u * 64 + __builtin_ctzll(x)];
                        c[j >> 6] ^= 1ull << (j & 63);
                    }
            }
        }
    }
    xor_gamma(row, zg);
    if constexpr (LAW) {
        // the law for the scorer (law_row, kind 3): row = the offset (no coin draw); the kernel basis in beta
        // coordinates, lktW[j] = XOR_{l : beta_j has gamma coordinate l} Kt[l] (a vector x of beta coordinates is in
        // the coin span iff XOR_{j : x_j} lktW[j] = 0, as post_fast's Kt), and dim C = rho_L - rank{lktW[j] : j >=
        // rho_D} (post_fast's status rule) in lnpv
        uint64_t* KB = T.lktW.data();
        std::fill(KB, KB + (size_t)R * CW, 0ull);
        for (int j = 0; j < R; ++j) {
            uint64_t* kb = KB + (size_t)j * CW;
            const uint64_t* gb = &GbW_[(size_t)j * CW];
            for (int u = 0; u < CW; ++u)
                for (uint64_t x = gb[u]; x; x &= x - 1) {
                    const uint64_t* kr = Kt + (size_t)(u * 64 + __builtin_ctzll(x)) * CW;
                    for (int q = 0; q < CW; ++q) kb[q] ^= kr[q];
                }
        }
        int dimc = 0;
        if (rhoL_ && npv) {   // pivot-indexed (pivot = lowest bit; reduce_low), the echelon in col
            int nl = 0;
            for (int q = 0; q < CW; ++q) pmk[q] = 0;
            for (int j = rD; j < R; ++j) {
                std::copy(KB + (size_t)j * CW, KB + (size_t)(j + 1) * CW, tv);
                reduce_low<NW>(tv, nullptr, CW, pmk, pidx, col, nullptr);
                int lw = -1;
                for (int q = 0; q < CW && lw < 0; ++q)
                    if (tv[q]) lw = q;
                if (lw < 0) {
                    ++dimc;
                    continue;
                }
                std::copy(tv, tv + CW, col + (size_t)nl * CW);
                pidx[lw * 64 + __builtin_ctzll(tv[lw])] = nl;
                pmk[lw] |= tv[lw] & (0 - tv[lw]);
                ++nl;
            }
        }
        T.lnpv = dimc;
        T.lnpvD = 0;
        T.lnk = nker;
        return npv ? 3 : 0;
    }
    // postselected: a shot whose final detector row fails the mask is rejected here, before its status C
    if (PS && !zt->zero(row)) return -1;
    // status C (post_fast's rule in beta coordinates): C_beta = {x supported on beta_L : x in W^perp} = the
    // dependencies among the words KtL[j] = XOR_{l : beta_j has gamma coordinate l} Kt[l] (sigma_q's beta
    // coordinates), j >= rho_D (pivot-indexed elimination, the combinations in y coordinates: column j's is yA_'s row
    // j - rho_D, yW_ <= CW words); then the y-RREF (fast_cspace)
    if (!T.do_cspace || !rhoL_ || !npv) return 0;
    uint64_t* lv = col;    // (col, pvv, pvc are free now)
    uint64_t* lc = pvv;
    uint64_t* kern = pvc;
    int nl = 0, nk = 0;
    const int yW = yW_;
    for (int q = 0; q < CW; ++q) pmk[q] = 0;
    for (int j = rD; j < R; ++j) {
        for (int q = 0; q < CW; ++q) tv[q] = 0;
        const uint64_t* gb = &GbW_[(size_t)j * CW];
        for (int u = 0; u < CW; ++u)
            for (uint64_t x = gb[u]; x; x &= x - 1) {
                const uint64_t* kr = Kt + (size_t)(u * 64 + __builtin_ctzll(x)) * CW;
                for (int q = 0; q < CW; ++q) tv[q] ^= kr[q];
            }
        const uint64_t* ya = &yA_[(size_t)(j - rD) * yW];
        for (int q = 0; q < CW; ++q) tc[q] = q < yW ? ya[q] : 0ull;
        reduce_low<NW>(tv, tc, CW, pmk, pidx, lv, lc);
        int lw = -1;
        for (int q = 0; q < CW && lw < 0; ++q)
            if (tv[q]) lw = q;
        if (lw >= 0) {
            std::copy(tv, tv + CW, lv + (size_t)nl * CW);
            std::copy(tc, tc + CW, lc + (size_t)nl * CW);
            pidx[lw * 64 + __builtin_ctzll(tv[lw])] = nl;
            pmk[lw] |= tv[lw] & (0 - tv[lw]);
            ++nl;
        } else {
            std::copy(tc, tc + CW, kern + (size_t)nk * CW);
            ++nk;
        }
    }
    if (!nk) return 0;
    // the fully reduced RREF in y coordinates (pivot = highest bit), descending pivot, yW_ words per row
    const int nr = rref_high<NW>(kern, nk, CW, pmk, pidx);
    rows_desc(pmk, CW, pidx, ord);
    T.ckey.resize((size_t)nr * yW);
    for (int i = 0; i < nr; ++i)
        std::copy(kern + (size_t)ord[i] * CW, kern + (size_t)ord[i] * CW + yW, T.ckey.begin() + (long)i * yW);
    return fast_cspace(T, nr);
}

#if defined(__SIZEOF_INT128__)
template <bool PS>
int XdemSampler::post_multi128(ThreadState& T, uint64_t* row, uint64_t* cpos, const XdemSpanTest* zt) {
    const int r_dim = rho_, rD = rho_ - rhoL_;
    alignas(16) u128 col[132];
    size_t m_est = 0;
    {
        const uint64_t* lo = T.plo.data();
        for (int w = 0; w < WA_; ++w) m_est += (size_t)__builtin_popcountll(lo[w]);
    }
    if (m_est == 0) {
        u128 zg = 0;
        uint64_t* dm = T.pdirty.data();
        uint64_t* lo = T.plo.data();
        uint64_t* hi = T.phi.data();
        const u128* gc_p = gc_128_.data();
        for (int di = 0; di * 64 < WA_; ++di) {
            for (uint64_t x = dm[di]; x; x &= x - 1) {
                const int w = di * 64 + __builtin_ctzll(x);
                for (uint64_t y = hi[w]; y; y &= y - 1) zg ^= gc_p[(size_t)(w * 64 + __builtin_ctzll(y))];
                lo[w] = hi[w] = 0;
            }
            dm[di] = 0;
        }
        xor_gamma128(row, zg, gntab_ > 0 ? gtab_.data() : nullptr, gbasis_.data(), WF_);
        if (PS && !zt->zero(row)) return -1;
        return 0;
    }
    if (T.do_fast_dual_m && m_est <= 32 && (int)(m_est * 3) < r_dim && (rD < rhoL_ || m_est <= 20)) {
        u128 zg_d = 0;
        int m = 0;
        uint64_t* dm = T.pdirty.data();
        uint64_t* lo = T.plo.data();
        uint64_t* hi = T.phi.data();
        const u128* gc_p = gc_128_.data();
        for (int di = 0; di * 64 < WA_; ++di) {
            for (uint64_t x = dm[di]; x; x &= x - 1) {
                const int w = di * 64 + __builtin_ctzll(x);
                for (uint64_t y = hi[w]; y; y &= y - 1) zg_d ^= gc_p[(size_t)(w * 64 + __builtin_ctzll(y))];
                for (uint64_t y = lo[w]; y; y &= y - 1) T.odd[(size_t)m++] = w * 64 + __builtin_ctzll(y);
                lo[w] = hi[w] = 0;
            }
            dm[di] = 0;
        }
        T.mws[0] = u128_lo(zg_d);
        T.mws[1] = u128_hi(zg_d);
        return post_dual_m<2, PS>(T, row, m, cpos, zt);
    }

    u128 d1 = 0, lin = 0, u_mask = 0, zg = 0;
    const bool use_gather = !sj_axes_.empty() && m_est * 32 >= sj_axes_.size();
    if (use_gather) {
        build_g128_gather(WA_, r_dim, gc_eq_kg_, T.plo.data(), T.phi.data(), T.pdirty.data(), T.active_kv.data(),
                          gc_128_.data(), kg_128_.data(), bb_bits_.data(), sj_off_.data(), sj_axes_.data(), col, d1,
                          lin, u_mask, zg);
    } else {
        const u128* nib_p = gc_nib_tab_.empty() ? nullptr : gc_nib_tab_.data();
        build_g128_chunks4(WA_, r_dim, gc_eq_kg_, T.plo.data(), T.phi.data(), T.pdirty.data(), gc_128_.data(),
                           kg_128_.data(), nib_p, bb_bits_.data(), ch4_m12_.data(), ch4_m34_.data(), ch4_m56_.data(),
                           ch4_m78_.data(), ch4_m9p_.data(), ch4_fix_.data(), ch4_off_.data(), ch4_bits_.data(), col,
                           d1, lin, u_mask, zg);
    }
    return post_multi128_from_g<PS>(T, row, col, d1, lin, u_mask, zg, cpos, zt);
}

template <bool PS>
int XdemSampler::post_multi128_from_g(ThreadState& T, uint64_t* row, const XdemU128* col, XdemU128 d1, XdemU128 lin,
                                      XdemU128 u_mask, XdemU128 zg, uint64_t* cpos, const XdemSpanTest* zt) {
    const int r_dim = rho_, rD = rho_ - rhoL_;
    alignas(16) u128 ker_tc[128];
    int depj_nz[128], pcol[128];
    int npv = 0, nker = 0;
    u128 u_nz = 0;
    law_kernel128_rl(u_mask, col, d1, lin, ker_tc, depj_nz, pcol, zg, npv, nker, u_nz);

    if (npv && cpos) {
        ++T.coin_shots;
        u128 coin_p = 0;
        for (int c0 = 0; c0 < npv; c0 += 64) {
            *cpos += krng::kGamma;
            uint64_t bits = krng::mix(*cpos);
            const int rem = npv - c0;
            if (rem < 64) bits &= (1ull << rem) - 1;
            for (; bits; bits &= bits - 1) coin_p |= (u128)1 << pcol[c0 + __builtin_ctzll(bits)];
        }
        zg ^= coin_p;
        for (int k = 0; k < nker; ++k)
            if (popcnt128(coin_p & ker_tc[k]) & 1u) zg ^= (u128)1 << depj_nz[k];
    }
    xor_gamma128(row, zg, gntab_ > 0 ? gtab_.data() : nullptr, gbasis_.data(), WF_);
    if (PS && !zt->zero(row)) return -1;
    if (!T.do_cspace || !rhoL_ || !npv) return 0;

    if (rD < rhoL_) {
        // Dual rD-elimination directly from ker_tc[0..nker).
        uint64_t coin_d[128], dv[64];
        alignas(16) u128 coin_y[128], dy[64], kern[128];
        uint8_t p2i[128];
        int d_pidx[64];
        const uint64_t* gd_p = gd_64_.data();
        const u128* gy_p = gy_128_.data();
        for (int i = 0; i < npv; ++i) {
            const int p = pcol[i];
            p2i[p] = (uint8_t)i;
            coin_d[i] = gd_p[p];
            coin_y[i] = gy_p[p];
        }
        for (int k = 0; k < nker; ++k) {
            const int j = depj_nz[k];
            const uint64_t dk = gd_p[j];
            const u128 yk = gy_p[j];
            const u128 tc = ker_tc[k] ^ ((u128)1 << j);
            for (uint64_t lo = u128_lo(tc); lo; lo &= lo - 1) {
                const int idx = p2i[__builtin_ctzll(lo)];
                coin_d[idx] ^= dk;
                coin_y[idx] ^= yk;
            }
            for (uint64_t hi = u128_hi(tc); hi; hi &= hi - 1) {
                const int idx = p2i[64 + __builtin_ctzll(hi)];
                coin_d[idx] ^= dk;
                coin_y[idx] ^= yk;
            }
        }
        uint64_t d_pmask = 0;
        int nd = 0, nk = 0;
        for (int i = 0; i < npv; ++i) {
            uint64_t d = coin_d[i];
            u128 y = coin_y[i];
            for (uint64_t h; (h = d & d_pmask) != 0;) {
                const int q = d_pidx[__builtin_ctzll(h)];
                d ^= dv[q];
                y ^= dy[q];
            }
            if (d) {
                dv[nd] = d;
                dy[nd] = y;
                d_pidx[__builtin_ctzll(d)] = nd;
                d_pmask |= d & (0 - d);
                ++nd;
            } else if (y) {
                kern[nk++] = y;
            }
        }
        if (!nk) return 0;
        u128 pm = 0;
        int pidx[128], ord[128];
        const int nr = rref_high128(kern, nk, pm, pidx);
        rows_desc128(pm, pidx, ord);
        if (yW_ == 1) {
            T.ckey.resize((size_t)nr);
            for (int i = 0; i < nr; ++i) T.ckey[(size_t)i] = u128_lo(kern[ord[i]]);
        } else {
            T.ckey.resize((size_t)nr * 2);
            for (int i = 0; i < nr; ++i) {
                const u128 row_y = kern[ord[i]];
                T.ckey[(size_t)(2 * i)] = u128_lo(row_y);
                T.ckey[(size_t)(2 * i + 1)] = u128_hi(row_y);
            }
        }
        return fast_cspace(T, nr);
    }

    // Primal u128 elimination when rhoL_ <= rD (guarantees rhoL_ <= 64, yW_ == 1).
    const u128 full_mask = r_dim == 128 ? ~(u128)0 : (((u128)1 << r_dim) - 1);
    const u128 not_u_nz = full_mask & ~u_nz;
    alignas(16) u128 lv[64];
    uint64_t lc[64], kern[64];
    int pidx[128];
    u128 pmk = 0;
    int nl = 0, nk = 0;
    const u128* gb_p = gb_128_.data();
    const uint64_t* ya_p = yA_.data();
    if (!not_u_nz) {
        for (int j = rD; j < r_dim; ++j) {
            const u128 gb = gb_p[j];
            u128 tv = 0;
            for (int k = 0; k < nker; ++k) tv |= (u128)(popcnt128(gb & ker_tc[k]) & 1u) << k;
            uint64_t tc = ya_p[j - rD];
            for (u128 h; (h = tv & pmk) != 0;) {
                const int q = pidx[ctz128(h)];
                tv ^= lv[q];
                tc ^= lc[q];
            }
            if (tv) {
                const int bit = ctz128(tv);
                lv[nl] = tv;
                lc[nl] = tc;
                pidx[bit] = nl++;
                pmk |= (u128)1 << bit;
            } else {
                kern[nk++] = tc;
            }
        }
    } else {
        alignas(16) u128 lv_out[64], lv_in_o[64];
        uint64_t lc_o[64];
        int pidx_o[128];
        u128 pmk_o = 0;
        int nl_o = 0;
        for (int j = rD; j < r_dim; ++j) {
            const u128 gb = gb_p[j];
            u128 tv_out = gb & not_u_nz;
            u128 tv = 0;
            for (int k = 0; k < nker; ++k) tv |= (u128)(popcnt128(gb & ker_tc[k]) & 1u) << k;
            uint64_t tc = ya_p[j - rD];
            for (u128 h; (h = tv_out & pmk_o) != 0;) {
                const int q = pidx_o[ctz128(h)];
                tv_out ^= lv_out[q];
                tv ^= lv_in_o[q];
                tc ^= lc_o[q];
            }
            if (tv_out) {
                const int bit = ctz128(tv_out);
                lv_out[nl_o] = tv_out;
                lv_in_o[nl_o] = tv;
                lc_o[nl_o] = tc;
                pidx_o[bit] = nl_o++;
                pmk_o |= (u128)1 << bit;
                continue;
            }
            for (u128 h; (h = tv & pmk) != 0;) {
                const int q = pidx[ctz128(h)];
                tv ^= lv[q];
                tc ^= lc[q];
            }
            if (tv) {
                const int bit = ctz128(tv);
                lv[nl] = tv;
                lc[nl] = tc;
                pidx[bit] = nl++;
                pmk |= (u128)1 << bit;
            } else {
                kern[nk++] = tc;
            }
        }
    }
    if (!nk) return 0;
    uint64_t pm = 0;
    int pidx64[64], ord[64];
    const int nr = rref_high64(kern, nk, pm, pidx64);
    rows_desc(&pm, 1, pidx64, ord);
    T.ckey.resize((size_t)nr);
    for (int i = 0; i < nr; ++i) T.ckey[(size_t)i] = kern[ord[i]];
    return fast_cspace(T, nr);
}
#endif   // __SIZEOF_INT128__

template <int NW, bool PS>
int XdemSampler::post_dual_m(ThreadState& T, uint64_t* row, int m, uint64_t* cpos, const XdemSpanTest* zt) {
    // Tier 1/2 opt-in dual m-space solver (fast_dual_m_): O(m^2 * CW) instead of O(R^2 * CW) when m << rho.
    // Samples from the exact same Born distribution (dets, obs, cspace) and computes the exact same canonical C.
    const int CW = NW ? NW : CW_;
    const int R = rho_;
    uint64_t* zg = T.mws.data();
    uint64_t* tv = zg + CW;
    uint64_t* tc_w = tv + CW;
    uint64_t* pmk = tc_w + 4 * CW;
    uint64_t* pv_v = pmk + CW;
    uint64_t* pvv2 = pv_v + (size_t)R * CW;
    uint64_t* kern = pvv2 + (size_t)R * CW;
    int* ord = T.mwi.data() + 2 * R;
    int* pidx = ord + R;

    // Step 1: Row-reduce K (m x r) to obtain ker(K^T) and a basis u_0..u_{npv_k-1} of im(K).
    for (int q = 0; q < CW; ++q) pmk[q] = 0;
    uint64_t pv_c[64], ker_k[64], kt_m[64] = {};
    uint8_t pcol_k[64], dep_k[64];
    int npv_k = 0, nker_k = 0;
    uint64_t b_mask = 0;
    const int* odd = T.odd.data();
    for (int i = 0; i < m; ++i) {
        const int a = odd[i];
        if (bb_[(size_t)a]) b_mask |= 1ull << i;
        std::copy(&KgW_[(size_t)a * CW], &KgW_[(size_t)(a + 1) * CW], tv);
        uint64_t tc = 1ull << i;
        for (int u = 0; u < CW;) {
            const uint64_t h = tv[u] & pmk[u];
            if (!h) { ++u; continue; }
            const int q = pidx[u * 64 + __builtin_ctzll(h)];
            const uint64_t* pv = pv_v + (size_t)q * CW;
            for (int w = u; w < CW; ++w) tv[w] ^= pv[w];
            tc ^= pv_c[q];
        }
        int lw = -1;
        for (int q = 0; q < CW && lw < 0; ++q)
            if (tv[q]) lw = q;
        if (lw >= 0) {
            std::copy(tv, tv + CW, pv_v + (size_t)npv_k * CW);
            pv_c[npv_k] = tc;
            pidx[lw * 64 + __builtin_ctzll(tv[lw])] = npv_k;
            pmk[lw] |= tv[lw] & (0 - tv[lw]);
            pcol_k[npv_k++] = (uint8_t)i;
        } else {
            ker_k[nker_k] = tc;
            dep_k[nker_k] = (uint8_t)i;
            const uint64_t kbit = 1ull << nker_k;
            for (uint64_t y = tc; y; y &= y - 1) kt_m[__builtin_ctzll(y)] |= kbit;
            ++nker_k;
        }
    }

    // Step 2: Solve W-phase offset y_m in F_2^m on V = ker(K^T) \cap im(T).
    uint64_t y_m = 0;
    if (nker_k) {
        uint64_t ker_t[64];
        int nker_t = 0;
        if (gc_eq_kg_) {
            std::copy(ker_k, ker_k + nker_k, ker_t);
            nker_t = nker_k;
        } else {
            for (int q = 0; q < CW; ++q) pmk[q] = 0;
            int npv_t = 0;
            for (int i = 0; i < m; ++i) {
                const int a = odd[i];
                std::copy(&GcW_[(size_t)a * CW], &GcW_[(size_t)(a + 1) * CW], tv);
                uint64_t tc = 1ull << i;
                for (int u = 0; u < CW;) {
                    const uint64_t h = tv[u] & pmk[u];
                    if (!h) { ++u; continue; }
                    const int q = pidx[u * 64 + __builtin_ctzll(h)];
                    const uint64_t* pv = pv_v + (size_t)q * CW;
                    for (int w = u; w < CW; ++w) tv[w] ^= pv[w];
                    tc ^= pv_c[q];
                }
                int lw = -1;
                for (int q = 0; q < CW && lw < 0; ++q)
                    if (tv[q]) lw = q;
                if (lw >= 0) {
                    std::copy(tv, tv + CW, pv_v + (size_t)npv_t * CW);
                    pv_c[npv_t] = tc;
                    pidx[lw * 64 + __builtin_ctzll(tv[lw])] = npv_t;
                    pmk[lw] |= tv[lw] & (0 - tv[lw]);
                    ++npv_t;
                } else {
                    ker_t[nker_t++] = tc;
                }
            }
        }
        uint64_t hv[64], hc[64], ev[64];
        int h_pidx[64], e_pidx[64];
        uint8_t ev_piv[64], ev_rhs[64];
        uint64_t h_pmask = 0, e_pmask = 0;
        int nh = 0, dv = 0;
        for (int p = 0; p < nker_k; ++p) {
            uint64_t c = ker_k[p], h = 0;
            for (int q = 0; q < nker_t; ++q) h |= (uint64_t)__builtin_parityll(c & ker_t[q]) << q;
            for (uint64_t mh; (mh = h & h_pmask) != 0;) {
                const int q = h_pidx[__builtin_ctzll(mh)];
                h ^= hv[q];
                c ^= hc[q];
            }
            if (h) {
                hv[nh] = h;
                hc[nh] = c;
                h_pidx[__builtin_ctzll(h)] = nh++;
                h_pmask |= h & (0 - h);
            } else if (c) {
                uint8_t rhs = (uint8_t)((((unsigned)__builtin_popcountll(c) >> 1) ^
                                         (unsigned)__builtin_popcountll(c & b_mask)) & 1u);
                uint64_t v = c;
                for (uint64_t me; (me = v & e_pmask) != 0;) {
                    const int q = e_pidx[__builtin_ctzll(me)];
                    v ^= ev[q];
                    rhs ^= ev_rhs[q];
                }
                if (v) {
                    const int piv = __builtin_ctzll(v);
                    ev[dv] = v;
                    ev_piv[dv] = (uint8_t)piv;
                    ev_rhs[dv] = rhs;
                    e_pidx[piv] = dv++;
                    e_pmask |= 1ull << piv;
                }
            }
        }
        for (int l = dv; l-- > 0;)
            if ((uint8_t)__builtin_parityll(y_m & ev[l]) != ev_rhs[l]) y_m |= 1ull << ev_piv[l];
    }

    // Step 3: Build basis u_0..u_{npv_k-1} of im(K), sample random coin, apply T^T (y_m ^ u_rand).
    uint64_t u_basis[64];
    for (int q = 0; q < npv_k; ++q) {
        const int p = pcol_k[q];
        uint64_t u = 1ull << p;
        for (uint64_t k = kt_m[p]; k; k &= k - 1) u |= 1ull << dep_k[__builtin_ctzll(k)];
        u_basis[q] = u;
    }
    uint64_t u_rand = 0;
    if (npv_k && cpos) {
        ++T.coin_shots;
        *cpos += krng::kGamma;
        uint64_t bits = krng::mix(*cpos);
        if (npv_k < 64) bits &= (1ull << npv_k) - 1;
        for (; bits; bits &= bits - 1) u_rand ^= u_basis[__builtin_ctzll(bits)];
    }
    for (uint64_t z_m = y_m ^ u_rand; z_m; z_m &= z_m - 1) {
        const int a = odd[__builtin_ctzll(z_m)];
        const uint64_t* g = &GcW_[(size_t)a * CW];
        for (int w = 0; w < CW; ++w) zg[w] ^= g[w];
    }
    xor_gamma(row, zg);
    if (PS && !zt->zero(row)) return -1;
    if (!T.do_cspace || !rhoL_ || !npv_k) return 0;

    // Step 4: Exact canonical Status C from spanning set {gamma(T^T u_q) : q in 0..npv_k}.
    const int yW = yW_, ax_dw = ax_dw_;
    int nk = 0;
    if (ax_dw == 0) {
        for (int q = 0; q < npv_k; ++q) {
            for (int w = 0; w < yW; ++w) tc_w[w] = 0;
            for (uint64_t u = u_basis[q]; u; u &= u - 1) {
                const int a = odd[__builtin_ctzll(u)];
                const uint64_t* gy = &ax_gy_[(size_t)a * (size_t)yW];
                for (int w = 0; w < yW; ++w) tc_w[w] ^= gy[w];
            }
            uint64_t nz = 0;
            for (int w = 0; w < yW; ++w) nz |= tc_w[w];
            if (nz) {
                std::copy(tc_w, tc_w + yW, kern + (size_t)nk * (size_t)yW);
                ++nk;
            }
        }
    } else if (ax_dw == 1) {
        uint64_t dv[64], d_pmask = 0;
        int d_pidx[64], nd = 0;
        for (int q = 0; q < npv_k; ++q) {
            uint64_t d = 0;
            for (int w = 0; w < yW; ++w) tc_w[w] = 0;
            for (uint64_t u = u_basis[q]; u; u &= u - 1) {
                const int a = odd[__builtin_ctzll(u)];
                d ^= ax_gd_[(size_t)a];
                const uint64_t* gy = &ax_gy_[(size_t)a * (size_t)yW];
                for (int w = 0; w < yW; ++w) tc_w[w] ^= gy[w];
            }
            for (uint64_t h; (h = d & d_pmask) != 0;) {
                const int idx = d_pidx[__builtin_ctzll(h)];
                d ^= dv[idx];
                const uint64_t* dy = pvv2 + (size_t)idx * (size_t)yW;
                for (int w = 0; w < yW; ++w) tc_w[w] ^= dy[w];
            }
            if (d) {
                dv[nd] = d;
                std::copy(tc_w, tc_w + yW, pvv2 + (size_t)nd * (size_t)yW);
                d_pidx[__builtin_ctzll(d)] = nd++;
                d_pmask |= d & (0 - d);
            } else {
                uint64_t nz = 0;
                for (int w = 0; w < yW; ++w) nz |= tc_w[w];
                if (nz) {
                    std::copy(tc_w, tc_w + yW, kern + (size_t)nk * (size_t)yW);
                    ++nk;
                }
            }
        }
    } else {
        for (int w = 0; w < ax_dw; ++w) pmk[w] = 0;
        int nd = 0;
        for (int q = 0; q < npv_k; ++q) {
            for (int w = 0; w < ax_dw; ++w) tv[w] = 0;
            for (int w = 0; w < yW; ++w) tc_w[w] = 0;
            for (uint64_t u = u_basis[q]; u; u &= u - 1) {
                const int a = odd[__builtin_ctzll(u)];
                const uint64_t* gd = &ax_gd_[(size_t)a * (size_t)ax_dw];
                for (int w = 0; w < ax_dw; ++w) tv[w] ^= gd[w];
                const uint64_t* gy = &ax_gy_[(size_t)a * (size_t)yW];
                for (int w = 0; w < yW; ++w) tc_w[w] ^= gy[w];
            }
            for (int wi = 0; wi < ax_dw;) {
                const uint64_t h = tv[wi] & pmk[wi];
                if (!h) { ++wi; continue; }
                const int idx = pidx[wi * 64 + __builtin_ctzll(h)];
                const uint64_t* dv_r = pv_v + (size_t)idx * (size_t)ax_dw;
                for (int w = wi; w < ax_dw; ++w) tv[w] ^= dv_r[w];
                const uint64_t* dy_r = pvv2 + (size_t)idx * (size_t)yW;
                for (int w = 0; w < yW; ++w) tc_w[w] ^= dy_r[w];
            }
            int lw = -1;
            for (int w = 0; w < ax_dw && lw < 0; ++w)
                if (tv[w]) lw = w;
            if (lw >= 0) {
                std::copy(tv, tv + ax_dw, pv_v + (size_t)nd * (size_t)ax_dw);
                std::copy(tc_w, tc_w + yW, pvv2 + (size_t)nd * (size_t)yW);
                pidx[lw * 64 + __builtin_ctzll(tv[lw])] = nd++;
                pmk[lw] |= tv[lw] & (0 - tv[lw]);
            } else {
                uint64_t nz = 0;
                for (int w = 0; w < yW; ++w) nz |= tc_w[w];
                if (nz) {
                    std::copy(tc_w, tc_w + yW, kern + (size_t)nk * (size_t)yW);
                    ++nk;
                }
            }
        }
    }
    if (!nk) return 0;
    const int nr = rref_high<0>(kern, nk, yW, pmk, pidx);
    rows_desc(pmk, yW, pidx, ord);
    T.ckey.resize((size_t)nr * (size_t)yW);
    for (int i = 0; i < nr; ++i)
        std::copy(kern + (size_t)ord[i] * (size_t)yW, kern + (size_t)(ord[i] + 1) * (size_t)yW,
                  T.ckey.begin() + (long)i * yW);
    return fast_cspace(T, nr);
}

template <bool PS, bool LAW>
int XdemSampler::post_mw(ThreadState& T, uint64_t* row, uint64_t* cpos, std::vector<uint64_t>* coins_out,
                         const XdemSpanTest* zt) {
#if defined(__SIZEOF_INT128__)
    if constexpr (!LAW) {
        if (CW_ == 2 && !coins_out) return post_multi128<PS>(T, row, cpos, zt);
    }
#endif
    switch (CW_) {
        case 2: return post_multi<2, PS, LAW>(T, row, cpos, coins_out, zt);
        case 3: return post_multi<3, PS, LAW>(T, row, cpos, coins_out, zt);
        case 4: return post_multi<4, PS, LAW>(T, row, cpos, coins_out, zt);
        case 6: return post_multi<6, PS, LAW>(T, row, cpos, coins_out, zt);
        case 8: return post_multi<8, PS, LAW>(T, row, cpos, coins_out, zt);
        default: return post_multi<0, PS, LAW>(T, row, cpos, coins_out, zt);
    }
}

int XdemSampler::lookup(ThreadState& T, const uint64_t* key) {
    if (fast_) throw std::logic_error("xdem: lookup on the fast path");   // slot() allocates no table on the fast path
    uint64_t h = hash_words(key, WA_) & T.mask;
    for (int32_t idx; (idx = T.table[h]) >= 0; h = (h + 1) & T.mask) {
        if (std::memcmp(&T.keys[(size_t)idx * WA_], key, sizeof(uint64_t) * (size_t)WA_) == 0) {
            ++T.hits;
            return idx;
        }
    }
    ++T.misses;
    if (T.entries.size() >= cap_) {   // bounded: clear the slot's cache (never changes an output byte)
        std::fill(T.table.begin(), T.table.end(), -1);
        T.entries.clear();
        T.keys.clear();
        T.data.clear();
        ++T.clears;
        h = hash_words(key, WA_) & T.mask;
    }
    // the exact law (qeccore::xdem::law_into) at flip = 0 with eta_a = 1 on the odd set (ascending)
    Composed& cmp = T.lcmp;
    cmp.flip.w.assign(words_for((long long)D_ + O_), 0);
    cmp.eta.clear();
    for (int w = 0; w < WA_; ++w)
        for (uint64_t x = key[w]; x; x &= x - 1) cmp.eta.emplace_back(w * 64 + __builtin_ctzll(x), 1);
    AxisView lav;   // the file's axes with kappa in the lower-weight gauge basis (build_law_axes): the same law
    lav.base = F_.axes.data();
    lav.nbase = F_.axes.size();
    lav.kbase = law_k_.data();
    law_into(F_.D, F_.O, F_.r, lav, cmp, T.lsc);
    const LawScratch& L = T.lsc;
    const size_t lnw = words_for((long long)D_ + O_);
    auto to_int = [&](const uint64_t* b, uint64_t* out) {
        std::fill(out, out + WF_, 0ull);
        for (size_t wi = 0; wi < lnw; ++wi)
            for (uint64_t x = b[wi]; x; x &= x - 1) {
                const long long j = 64LL * (long long)wi + __builtin_ctzll(x);
                const long long k = j < D_ ? j : 64LL * WD_ + (j - D_);
                out[k >> 6] ^= 1ull << (k & 63);
            }
    };
    ThreadState::Entry E;
    E.data_off = T.data.size();
    E.rank = L.rank;
    T.data.resize(E.data_off + (size_t)WF_ * (1 + (size_t)L.rank));
    to_int(L.off.data(), &T.data[E.data_off]);
    for (size_t i = 0; i < (size_t)L.rank; ++i)
        to_int(&L.coins[i * lnw], &T.data[E.data_off + (size_t)WF_ * (1 + i)]);
    // status C = {e_L : e in span(coins), e_D = 0}: eliminate the detector part, keep the kernel's observable parts,
    // canonical RREF over the O bits. Detector-pivot rows: one flat arena (lR, WF words each).
    std::vector<std::vector<uint64_t>> kern;
    if (WO_) {
        std::vector<uint64_t>& R = T.lR;
        std::vector<int>& P = T.lP;
        R.clear();
        P.clear();
        T.lv.resize((size_t)WF_);
        uint64_t* v = T.lv.data();
        for (size_t i = 0; i < (size_t)L.rank; ++i) {
            const uint64_t* src = &T.data[E.data_off + (size_t)WF_ * (1 + i)];
            std::copy(src, src + WF_, v);
            for (size_t r = 0; r < P.size(); ++r)
                if ((v[(size_t)P[r] >> 6] >> (P[r] & 63)) & 1ull)
                    for (int w = 0; w < WF_; ++w) v[(size_t)w] ^= R[r * (size_t)WF_ + (size_t)w];
            int pd = -1;
            for (int w = 0; w < WD_ && pd < 0; ++w)
                if (v[(size_t)w]) pd = w * 64 + __builtin_ctzll(v[(size_t)w]);
            if (pd >= 0) {
                R.insert(R.end(), v, v + WF_);
                P.push_back(pd);
            } else {
                kern.emplace_back(v + WD_, v + WF_);
            }
        }
    }
    std::vector<int> kp;
    rref_desc(kern, WO_, kp);
    std::vector<uint64_t> flat;
    for (const auto& r : kern) flat.insert(flat.end(), r.begin(), r.end());
    {   // the general path's canonical form is the content itself (stored directly in T.ckeys)
        const uint64_t h = hash_c(flat.data(), flat.size());
        const int id = local_cspace(T, flat.data(), flat.size(), h);
        E.tuid = id >= 0 ? id : local_insert_id(T, flat.data(), flat.size(), h);
    }
    const int idx = (int)T.entries.size();
    T.entries.push_back(E);
    T.keys.insert(T.keys.end(), key, key + WA_);
    T.table[h] = idx;
    return idx;
}

int XdemSampler::apply_entry(ThreadState& T, uint64_t* row, int idx, uint64_t& cpos) const {
    // the general path's correction of a composed row: the cached law's offset and its coin combination (ceil(rank /
    // 64) words of the coin stream at cpos); returns the entry's local C id
    const ThreadState::Entry& E = T.entries[(size_t)idx];
    const uint64_t* d = &T.data[E.data_off];
    const int WF = WF_;
    for (int w = 0; w < WF; ++w) row[w] ^= d[w];
    if (E.rank) {
        ++T.coin_shots;
        for (int c0 = 0; c0 < E.rank; c0 += 64) {
            cpos += krng::kGamma;
            uint64_t bits = krng::mix(cpos);
            const int rem = E.rank - c0;
            if (rem < 64) bits &= (1ull << rem) - 1;
            for (; bits; bits &= bits - 1) {
                const uint64_t* cr = d + (size_t)WF * (size_t)(1 + c0 + __builtin_ctzll(bits));
                for (int w = 0; w < WF; ++w) row[w] ^= cr[w];
            }
        }
    }
    return E.tuid;
}

template <class Fire>
void XdemSampler::walk_chains(uint64_t seed, uint64_t block, Fire&& fire) const {
    uint64_t pos = krng::mix(krng::stream_key(seed, kTagNoise) ^ krng::mix(block));
    auto u = [&]() {   // (0, 1]
        pos += krng::kGamma;
        return (double)((krng::mix(pos) >> 11) + 1) * 0x1.0p-53;
    };
    for (const Chain& ch : chains_) {
        const uint64_t S = (uint64_t)ch.mem.size() * (uint64_t)kBlockShots;
        if (ch.always) {
            for (uint64_t t = 0; t < S; ++t) fire(ch, (size_t)(t >> 10), (unsigned)(t & 1023));
            continue;
        }
        double g = fast_geom_skip(u(), ch.inv_lp, ch.lp, (double)S);
        if (!(g < (double)S)) continue;
        uint64_t t = (uint64_t)g;
        for (;;) {
            fire(ch, (size_t)(t >> 10), (unsigned)(t & 1023));
            const double rem = (double)(S - t - 1);
            g = fast_geom_skip(u(), ch.inv_lp, ch.lp, rem);
            if (!(g < rem)) break;
            t += 1 + (uint64_t)g;
        }
    }
}

namespace {
// output row copy without a libc call, as fixed-size copies (each one load/store): for nb >= 2 a first piece at byte
// 0 and a last one ending at byte nb (2, 4 or 8 bytes, overlapping when nb is not a multiple), plus whole 8-byte
// words in between when nb > 16. Every store lies inside [d, d + nb).
inline void put_row(uint8_t* d, const uint8_t* src, size_t nb) {
    if (nb < 4) {
        if (nb >= 2) {
            std::memcpy(d, src, 2);
            std::memcpy(d + nb - 2, src + nb - 2, 2);
        } else if (nb) {
            d[0] = src[0];
        }
    } else if (nb < 8) {
        std::memcpy(d, src, 4);
        std::memcpy(d + nb - 4, src + nb - 4, 4);
    } else if (nb <= 16) {
        std::memcpy(d, src, 8);
        std::memcpy(d + nb - 8, src + nb - 8, 8);
    } else {
        for (size_t i = 0; i + 8 < nb; i += 8) std::memcpy(d + i, src + i, 8);
        std::memcpy(d + nb - 8, src + nb - 8, 8);
    }
}
}  // namespace

template <bool PS, bool KEEP>
void XdemSampler::run_one_block(ThreadState& T, uint64_t seed, uint64_t block, size_t n, uint8_t* dets,
                                uint8_t* obs, int32_t* cspace, std::vector<int>& first,
                                const std::vector<int>* fixed, const XdemSpanTest* ps, size_t& kept) {
    const size_t W = (size_t)W_;
    // n shot rows (sized on demand), plus one spare word: with W = 0 (no readout bit) a line's no-op entries (mask 0,
    // word 0) still write inside the buffer
    if (T.buf.size() < n * W + 1) T.buf.resize(n * W + 1);
    uint64_t* buf = T.buf.data();
    std::memset(buf, 0, sizeof(uint64_t) * n * W);
    const uint64_t* lo = loff_.data();
    const LineEnt* le = lent_.data();
    // XOR a line (its entries p[0, c)) into row d: the first kEntPad entries branch-free (an entry k >= c is applied
    // with mask 0; the arena's zero tail keeps these reads in bounds), the rest (long lines only) in a loop.
    auto fire_line = [](uint64_t* d, const LineEnt* p, uint64_t c) {
        for (int k = 0; k < kEntPad; ++k) d[p[k].word] ^= p[k].mask & (0ull - (uint64_t)((uint64_t)k < c));
        for (uint64_t k = kEntPad; k < c; ++k) d[p[k].word] ^= p[k].mask;
    };
    // the extended lines' (shot << 32 | record offset) pairs: written always, the cursor advanced by offset != 0
    // (branch-free), grown when full; a file with no extended line (a conventional DEM) skips the gather, its sort
    // and the KEEP filter
    const bool has_ext = xa_dense_vn_ ? (ext_pk_.size() > 1) : (xa_.size() > 1);
    if (T.epair.size() < (size_t)kBlockShots) T.epair.resize((size_t)kBlockShots);
    uint64_t* ew = T.epair.data();
    uint64_t* ee = ew + T.epair.size();
    auto grow_ext = [&]() {
        const size_t k = T.epair.size();
        T.epair.resize(2 * k);
        ew = T.epair.data() + k;
        ee = T.epair.data() + 2 * k;
    };
    // KEEP: every fired line's (shot << 32 | line) pair, written through a local cursor (grown on demand)
    using Cursor = std::conditional_t<KEEP, uint64_t*, char>;   // no cursor state in the KEEP = false loop
    [[maybe_unused]] Cursor fw{}, fe{};
    if constexpr (KEEP) {
        if (T.fpair.size() < 2 * kBlockShots) T.fpair.resize(2 * kBlockShots);
        fw = T.fpair.data();
        fe = fw + T.fpair.size();
    }
    if (fixed) {
        std::vector<uint32_t> fx;
        canonical_ids(*fixed, "XdemSampler", nullptr, fx);
        for (size_t s = 0; s < n; ++s) {
            for (int id : *fixed) fire_line(buf + s * W, le + lo[id], lo[id + 1] - lo[id]);
            for (uint32_t xo : fx) {
                if (ew == ee) grow_ext();
                *ew++ = ((uint64_t)s << 32) | xo;
            }
        }
    } else if constexpr (KEEP) {
        walk_chains(seed, block, [&](const Chain& ch, size_t m, unsigned s) {
            if (s >= n) return;
            const Member& mb = ch.mem[m];
            fire_line(buf + (size_t)s * W, le + mb.beg, mb.cnt);
            if constexpr (PS) {   // !PS: the extended lists are filtered from the sorted fired lists below
                if (!has_ext) return;
                if (ew == ee) grow_ext();
                *ew = ((uint64_t)s << 32) | mb.xo;
                ew += mb.xo != 0;
            }
            if (fw == fe) {
                const size_t k = T.fpair.size();
                T.fpair.resize(2 * k);
                fw = T.fpair.data() + k;
                fe = T.fpair.data() + 2 * k;
            }
            *fw++ = ((uint64_t)s << 32) | (uint32_t)ch.lines[m];
        });
    } else if (has_ext) {
        walk_chains(seed, block, [&](const Chain& ch, size_t m, unsigned s) {
            if (s >= n) return;
            const Member& mb = ch.mem[m];
            fire_line(buf + (size_t)s * W, le + mb.beg, mb.cnt);
            if (ew == ee) grow_ext();
            *ew = ((uint64_t)s << 32) | mb.xo;
            ew += mb.xo != 0;
        });
    } else {   // no extended line in the file (a conventional DEM): the flips alone
        walk_chains(seed, block, [&](const Chain& ch, size_t m, unsigned s) {
            if (s >= n) return;
            const Member& mb = ch.mem[m];
            fire_line(buf + (size_t)s * W, le + mb.beg, mb.cnt);
        });
    }
    // KEEP: the block's fired lines as a per-shot CSR: a counting sort by shot (inclusive prefix, then a reverse
    // scatter leaves fp[s] = shot s's first id, fp[n] = the block's total); a shot with >= 2 lines is then sorted.
    // !PS: the ids go to T.fids directly, and each shot's end, as an index into T.fids, to its row of the call's
    // offsets (T.foff; run_blocks shifts it to the call's ids); PS: to T.fsort, the survivors' lists are copied out.
    [[maybe_unused]] int32_t* kid = nullptr;
    if constexpr (KEEP) {
        T.fpos.assign(n + 1, 0);
        if (T.fmulti.size() < n + 1) T.fmulti.resize(n + 1);   // + 1: the branch-free append writes one past
        uint32_t* fp = T.fpos.data();
        uint32_t* fm = T.fmulti.data();
        const uint64_t* pr = T.fpair.data();
        const size_t np = (size_t)(fw - pr);
        size_t nm = 0;   // the shots with >= 2 lines (appended branch-free when a shot's count reaches 2)
        for (size_t i = 0; i < np; ++i) {
            const uint32_t sh = (uint32_t)(pr[i] >> 32);
            fm[nm] = sh;
            nm += ++fp[sh] == 2;
        }
        size_t base = 0;
        if constexpr (PS) {
            T.fsort.resize(np);
            kid = T.fsort.data();
        } else {
            base = T.fids.size();
            T.fids.resize(base + np);
            kid = T.fids.data() + base;
        }
        uint32_t acc = 0;
        if constexpr (PS) {
            for (size_t s = 0; s < n; ++s) fp[s] = acc += fp[s];
        } else {
            int64_t* o = T.foff;
            for (size_t s = 0; s < n; ++s) {
                fp[s] = acc += fp[s];
                o[s] = (int64_t)(base + acc);
            }
        }
        fp[n] = acc;
        for (size_t i = np; i-- > 0;) kid[--fp[pr[i] >> 32]] = (int32_t)(uint32_t)pr[i];
        if constexpr (!PS) {
            for (size_t k = 0; k < nm; ++k) sort_ids(kid + fp[fm[k]], fp[fm[k] + 1] - fp[fm[k]]);
            // the extended lists, in file order, filtered from the sorted fired lists: one record-offset lookup per
            // fired line (branch-free: the slot is written always and kept when the line is extended), its running
            // count cum[k] = extended lines before fired entry k; shot s's list is [cum[fp[s]], cum[fp[s + 1]])
            if (has_ext) {   // (a file with no extended line has none to filter)
                if (T.exo.size() < np + 1) T.exo.resize(np + 1);
                if (T.ecum.size() < np + 1) T.ecum.resize(np + 1);
                uint32_t* ex = T.exo.data();
                uint32_t* cum = T.ecum.data();
                const uint32_t* xof = !ext_ord_of_.empty() ? ext_ord_of_.data() : xo_of_.data();
                uint32_t c = 0;
                for (size_t k = 0; k < np; ++k) {
                    const uint32_t x = xof[kid[k]];
                    cum[k] = c;
                    ex[c] = x;
                    c += x != 0;
                }
                cum[np] = c;
            }
        }
    }
    if constexpr (!KEEP || PS)   // (KEEP never runs a fixed set; a file with no extended line has nothing to sort)
        if (has_ext || fixed) sort_ext(T, (size_t)(ew - T.epair.data()), n);
    // shot s's extended list: [ext_begin(s), ext_begin(s + 1)) of eid
    const uint32_t* ep = T.epos.data();
    uint32_t* eid = T.exo.data();
    [[maybe_unused]] const uint32_t* kfp = T.fpos.data();
    [[maybe_unused]] const uint32_t* kcum = T.ecum.data();
    [[maybe_unused]] auto ext_begin = [&](size_t s) -> uint32_t {
        if (!has_ext && !fixed) return 0u;   // no extended line: nothing gathered, every shot's list is empty
        if constexpr (KEEP && !PS) return kcum[kfp[s]];
        else return ep[s];
    };
    uint64_t cpos = krng::mix(krng::stream_key(seed, kTagCoin) ^ krng::mix(block));
    // copied out of the members: the byte stores below may alias *this, so members would be reloaded every shot
    const size_t nbD = nbD_, nbO = nbO_, offO = (size_t)WD_ * 8;
    const bool fast = fast_, multi = CW_ != 0;
    if (++T.stamp_ctr == 0) {
        std::fill(T.stamp.begin(), T.stamp.end(), 0u);
        T.stamp_ctr = 1;
    }
    // local id 0 is pre-mapped at slot creation (remap[0] = 0), so it never needs to be listed in `first`
    auto note = [&](int tuid) {
        if (tuid && T.stamp[(size_t)tuid] != T.stamp_ctr) {
            T.stamp[(size_t)tuid] = T.stamp_ctr;
            first.push_back(tuid);
        }
    };
    if constexpr (!PS) {   // sample()
        (void)ps;
        (void)kept;
#if defined(__SIZEOF_INT128__)
        if (fast && (has_ext || fixed) && has_bitsliced_ && !T.do_fast_dual_m) {
            if (T.bs_shots.capacity() < n) T.bs_shots.reserve(std::max<size_t>(n, (size_t)kBlockShots));
            T.bs_shots.clear();
            for (size_t s = 0; s < n; ++s) {
                const uint32_t e0 = ext_begin(s), e1 = ext_begin(s + 1);
                if (e1 > e0) {
                    T.bs_shots.push_back((uint32_t)s);
                } else {
                    const uint8_t* rb = reinterpret_cast<const uint8_t*>(buf + s * W);
                    put_row(dets + s * nbD, rb, nbD);
                    put_row(obs + s * nbO, rb + offO, nbO);
                    if (cspace) cspace[s] = 0;
                }
            }
            const size_t n_ext = T.bs_shots.size();
            T.ext_shots += n_ext;
            const size_t wa = (size_t)WA_;
            const size_t wa_stride = std::max<size_t>(wa, (size_t)(2 * xa_dense_vn_));
            const size_t r_dim = (size_t)rho_;
            const size_t col_stride = r_dim | 1u;
            const uint32_t* shots_p = T.bs_shots.data();
            if (n_ext >= 64 && T.bs_plo.empty()) alloc_bitsliced(T);   // the slot's first batch (review M4)
            uint64_t* bs_plo = T.bs_plo.data();
            uint64_t* bs_phi = T.bs_phi.data();
            uint64_t pdirty_dummy[2] = {0, 0};
            size_t idx = 0;

            while (idx + 64 <= n_ext) {
                const size_t batch_len = std::min<size_t>(n_ext - idx, 128);
                const uint32_t* chunk = shots_p + idx;
                idx += batch_len;
                if (xa_dense_vn_ == 0) {
                    std::memset(bs_plo, 0, 128 * wa_stride * sizeof(uint64_t));
                    std::memset(bs_phi, 0, 128 * wa_stride * sizeof(uint64_t));
                } else if (batch_len < 128) {
                    std::memset(bs_plo + batch_len * wa_stride, 0, (128 - batch_len) * wa_stride * sizeof(uint64_t));
                    std::memset(bs_phi + batch_len * wa_stride, 0, (128 - batch_len) * wa_stride * sizeof(uint64_t));
                }
                size_t batch_m_sum = 0;
                for (size_t b = 0; b < batch_len; ++b) {
                    const size_t s = chunk[b];
                    const uint32_t e0 = ext_begin(s), ne = ext_begin(s + 1) - e0;
                    if constexpr (!KEEP) {
                        if (ne > 1) sort_ids(eid + e0, ne);
                    }
                    uint64_t* lo_sl = bs_plo + b * wa_stride;
                    uint64_t* hi_sl = bs_phi + b * wa_stride;
                    compose_ext_into(eid + e0, ne, lo_sl, hi_sl, pdirty_dummy, T.sgn.data());
                    for (size_t ww = 0; ww < wa; ++ww) batch_m_sum += (size_t)__builtin_popcountll(lo_sl[ww]);
                }

                if (batch_m_sum >= bs_min_m_sum_) {
                    ++T.pc_bs_batches;
                    if (!multi) {
                        alignas(16) uint64_t d1_out[128], lin_out[128], u_out[128], zhi_out[128];
                        build_g64_bitsliced128(wa, wa_stride, r_dim, bs_plo, bs_phi, bs_sj_off_.data(),
                                               bs_sj_ax_.data(), bs_bb_off_.data(), bs_bb_ax_.data(), bs_p1_.data(),
                                               bs_p1_.size(), bs_p2_.data(), bs_p2_.size(), bs_p3_.data(),
                                               bs_p3_.size(), bs_p4_ij_.data(), bs_p4_ij_.size(), bs_p4_off_.data(),
                                               bs_p4_ax_.data(), bs_row_blk_mask_.data(), T.bs_p.data(), T.bs_h.data(),
                                               T.bs_g.data(), T.bs_col64.data(), col_stride, d1_out, lin_out, u_out,
                                               zhi_out);
                        const uint64_t* col_base = T.bs_col64.data();
                        for (size_t b = 0; b < batch_len; ++b) {
                            const size_t s = chunk[b];
                            uint64_t* row = buf + s * W;
                            int tuid = 0;
                            if (!u_out[b]) {
                                xor_beta(row, zhi_out[b]);
                            } else {
                                tuid = post_fast_from_g<false, true>(T, row, col_base + b * col_stride, d1_out[b],
                                                                     lin_out[b], zhi_out[b], 0, &cpos, nullptr,
                                                                     nullptr);
                            }
                            const uint8_t* rb = reinterpret_cast<const uint8_t*>(row);
                            put_row(dets + s * nbD, rb, nbD);
                            put_row(obs + s * nbO, rb + offO, nbO);
                            if (cspace) cspace[s] = T.do_cspace ? tuid : 0;
                            if (T.do_cspace) note(tuid);
                        }
                    } else {
                        alignas(16) u128 d1_out[128], lin_out[128], u_out[128], zg_out[128];
                        build_g128_bitsliced128(wa, wa_stride, r_dim, bs_plo, bs_phi, bs_sj_off_.data(),
                                                bs_sj_ax_.data(), bs_bb_off_.data(), bs_bb_ax_.data(), bs_p1_.data(),
                                                bs_p1_.size(), bs_p2_.data(), bs_p2_.size(), bs_p3_.data(),
                                                bs_p3_.size(), bs_p4_ij_.data(), bs_p4_ij_.size(), bs_p4_off_.data(),
                                                bs_p4_ax_.data(), bs_row_blk_mask_.data(), T.bs_p.data(), T.bs_h.data(),
                                                T.bs_g.data(), T.bs_col128.data(), col_stride, d1_out, lin_out, u_out,
                                                zg_out);
                        const u128* col_base = T.bs_col128.data();
                        for (size_t b = 0; b < batch_len; ++b) {
                            const size_t s = chunk[b];
                            uint64_t* row = buf + s * W;
                            int tuid = 0;
                            if (!u_out[b]) {
                                xor_gamma128(row, zg_out[b], gntab_ > 0 ? gtab_.data() : nullptr, gbasis_.data(), WF_);
                            } else {
                                tuid = post_multi128_from_g<false>(T, row, col_base + b * col_stride, d1_out[b],
                                                                   lin_out[b], u_out[b], zg_out[b], &cpos, nullptr);
                            }
                            const uint8_t* rb = reinterpret_cast<const uint8_t*>(row);
                            put_row(dets + s * nbD, rb, nbD);
                            put_row(obs + s * nbO, rb + offO, nbO);
                            if (cspace) cspace[s] = T.do_cspace ? tuid : 0;
                            if (T.do_cspace) note(tuid);
                        }
                    }
                } else {
                    ++T.pc_bs_fallbacks;
                    const uint64_t pdirty_mask = (1ull << wa) - 1;
                    for (size_t b = 0; b < batch_len; ++b) {
                        const size_t s = chunk[b];
                        const size_t off = b * wa_stride;
                        std::memcpy(T.plo.data(), bs_plo + off, wa * sizeof(uint64_t));
                        std::memcpy(T.phi.data(), bs_phi + off, wa * sizeof(uint64_t));
                        T.pdirty[0] = pdirty_mask;
                        uint64_t* row = buf + s * W;
                        const int tuid = multi ? post_multi128<false>(T, row, &cpos, nullptr)
                                               : post_fast(T, row, &cpos, nullptr);
                        const uint8_t* rb = reinterpret_cast<const uint8_t*>(row);
                        put_row(dets + s * nbD, rb, nbD);
                        put_row(obs + s * nbO, rb + offO, nbO);
                        if (cspace) cspace[s] = T.do_cspace ? tuid : 0;
                        if (T.do_cspace) note(tuid);
                    }
                }
            }

            while (idx < n_ext) {
                const size_t s = shots_p[idx++];
                uint64_t* row = buf + s * W;
                const uint32_t e0 = ext_begin(s), ne = ext_begin(s + 1) - e0;
                if constexpr (!KEEP) {
                    if (ne > 1) sort_ids(eid + e0, ne);
                }
                compose_ext(T, eid + e0, ne);
                const int tuid =
                    multi ? post_multi128<false>(T, row, &cpos, nullptr) : post_fast(T, row, &cpos, nullptr);
                const uint8_t* rb = reinterpret_cast<const uint8_t*>(row);
                put_row(dets + s * nbD, rb, nbD);
                put_row(obs + s * nbO, rb + offO, nbO);
                if (cspace) cspace[s] = T.do_cspace ? tuid : 0;
                if (T.do_cspace) note(tuid);
            }
            T.shots += n;
            return;
        }
#endif
        for (size_t s = 0; s < n; ++s) {
            uint64_t* row = buf + s * W;
            int tuid = 0;
            const uint32_t e0 = ext_begin(s), ne = ext_begin(s + 1) - e0;
            if (ne) {
                ++T.ext_shots;
                if constexpr (!KEEP) {
                    if (ne > 1) sort_ids(eid + e0, ne);   // file order (the walk is chain-major)
                }
                compose_ext(T, eid + e0, ne);
                if (fast) {
                    tuid = multi ? post_mw(T, row, &cpos, nullptr) : post_fast(T, row, &cpos, nullptr);
                } else {
                    const int idx = resolve(T, row);
                    if (idx >= 0) tuid = apply_entry(T, row, idx, cpos);
                }
            }
            const uint8_t* rb = reinterpret_cast<const uint8_t*>(row);
            put_row(dets + s * nbD, rb, nbD);
            put_row(obs + s * nbO, rb + offO, nbO);
            if (cspace) cspace[s] = T.do_cspace ? tuid : 0;
            if (T.do_cspace) note(tuid);
        }
        T.shots += n;
        return;
    }
    // the shot's correction (an extended line fired), then the mask on its final row: the local C id of a survivor,
    // -1 for a rejected shot (its status C is never computed; the fast path stops before the C block)
    auto correct = [&](uint64_t* row) -> int {
        if (fast)
            return multi ? post_mw<true>(T, row, &cpos, nullptr, ps) : post_fast<true>(T, row, &cpos, nullptr, ps);
        const int idx = resolve(T, row);
        const int tuid = idx >= 0 ? apply_entry(T, row, idx, cpos) : 0;
        return ps->zero(row) ? tuid : -1;
    };
    {
        // postselected: survivors only, to consecutive rows. A shot with no extended line is final after the line XOR.
        // A shot with one whose detector row fails the span test is rejected with no further work (no coin word read,
        // no composition); otherwise it is composed and corrected (reading its coin words) and its final row decides;
        // only a survivor gets its status C.
        uint8_t* ad = dets;
        uint8_t* ao = obs;
        int32_t* ac = cspace;
        if (T.ps_scratch.size() < ps->words()) T.ps_scratch.resize(ps->words());
        uint64_t* scr = T.ps_scratch.data();
        // the mask's words as locals (the byte stores below may alias the span test's members)
        const uint32_t* zw = ps->word_index();
        const uint64_t* zm = ps->word_mask();
        const size_t znw = ps->words();
        const uint32_t zw0 = znw ? zw[0] : 0;
        const uint64_t zm0 = znw ? zm[0] : 0;
        auto zero = [&](const uint64_t* row) {
            if (znw <= 1) return (row[zw0] & zm0) == 0;   // M within one word (or empty: row[0] & 0)
            uint64_t acc = 0;
            for (size_t k = 0; k < znw; ++k) acc |= row[zw[k]] & zm[k];
            return acc == 0;
        };
        size_t k = 0;
        [[maybe_unused]] const size_t fid0 = KEEP ? T.fids.size() : 0;
        for (size_t s = 0; s < n; ++s) {
            uint64_t* row = buf + s * W;
            int tuid = 0;
            const uint32_t e0 = ext_begin(s), ne = ext_begin(s + 1) - e0;
            if (!ne) {
                if (!zero(row)) continue;   // final after the line XOR; no coins
            } else {
                ++T.ext_shots;
                if (!ps->in_span(row, scr)) {   // rejected for any correction: no coin word, no law, no status
                    ++T.ps_early;
                    continue;
                }
                if (ne > 1) sort_ids(eid + e0, ne);   // file order (the walk is chain-major)
                compose_ext(T, eid + e0, ne);
                tuid = correct(row);   // reads its coin words: the decision needs them
                if (tuid < 0) continue;
            }
            const uint8_t* rb = reinterpret_cast<const uint8_t*>(row);
            put_row(ad + k * nbD, rb, nbD);
            put_row(ao + k * nbO, rb + offO, nbO);
            if (ac) ac[k] = T.do_cspace ? tuid : 0;
            ++k;
            if constexpr (KEEP) {   // block-relative ends over the survivors
                const uint32_t* fp = T.fpos.data();
                if (fp[s + 1] - fp[s] > 1) sort_ids(kid + fp[s], fp[s + 1] - fp[s]);
                T.fids.insert(T.fids.end(), kid + fp[s], kid + fp[s + 1]);
                T.fcnt.push_back((uint32_t)(T.fids.size() - fid0));
            }
            if (T.do_cspace) note(tuid);   // survivors only: the C table numbers the survivors' C in first appearance
        }
        kept = k;
        T.shots += n;
        return;
    }
}

void XdemSampler::run_blocks(size_t shots, uint64_t seed, int threads, uint64_t first_block, uint8_t* dets,
                             uint8_t* obs, int32_t* cspace, const std::vector<int>* fixed, const XdemSpanTest* ps,
                             XdemPsCounts* pc, XdemFired* fired) {
    if (threads < 1) throw std::invalid_argument("XdemSampler.sample: threads must be >= 1");
    if (fired && fixed) throw std::logic_error("XdemSampler: fired lines are kept for the production walk only");
    if (fired) {
        fired->off.assign(1, 0);
        fired->ids.clear();
    }
    if (fixed)
        for (int id : *fixed)
            if (id < 0 || (size_t)id >= L_)
                throw std::out_of_range("XdemSampler: line id " + std::to_string(id) + " out of range");
    const size_t nb = (shots + kBlockShots - 1) / kBlockShots;
    if (nb == 0) return;
    if (first_block > UINT64_MAX - nb) throw std::invalid_argument("XdemSampler.sample: first_block out of range");
    const int nt = (int)std::min<size_t>((size_t)threads, nb);
    const bool do_cspace = cspace != nullptr;   // per call: no buffer, no status C (no sampler-wide mode)
    const bool do_fast_dual_m = fast_dual_m_;
    for (int t = 0; t < nt; ++t) {
        ThreadState& T = slot(t);
        T.ps_early = 0;
        T.do_cspace = do_cspace;
        T.do_fast_dual_m = do_fast_dual_m;
        // the expected number of fired extended lines per block (sum of their p) with headroom: no regrowth on a
        // typical block
        const size_t want = (size_t)((double)kBlockShots * mean_ext_ * 1.25) + kBlockShots;
        if (T.epair.size() < want) T.epair.resize(want);
        if (fired) {
            T.fcnt.clear();
            T.fids.clear();
            // the expected number of fired lines (sum of p) with 5 % headroom: no regrowth on a typical call
            T.fids.reserve((size_t)((double)std::min(shots, (nb + (size_t)nt - 1) / (size_t)nt * kBlockShots) *
                                    mean_fired_ * 1.05) + kBlockShots);
        }
    }
    if (fired && !ps) {   // rows are fixed: every block writes its shots' ends in place (index into its slot's ids)
        fired->off.resize(shots + 1);
        fired->off[0] = 0;
    }
    // fired: block b's counts / ids start at these positions of its slot's fcnt / fids (and its ids end at fid1[b])
    std::vector<size_t> fc0(fired ? nb : 0), fid0(fired ? nb : 0), fid1(fired ? nb : 0);
    // postselected: block b writes its survivors from row dst[b], the running total when one thread takes the blocks
    // in order, else its own first row (compacted below)
    std::vector<size_t> kept(ps ? nb : 0, 0), dst(ps ? nb : 0, 0);
    size_t cursor = 0;
    std::vector<std::vector<int>> first(nb);
    std::vector<int> bt(nb, 0);
    std::atomic<size_t> next{0};
    // fired: the merge runs inside the workers, after a barrier every worker reaches (also after an error): the last
    // to arrive takes the per-block row / id prefixes (rb, ib) and sizes the output; then each worker moves only the
    // blocks it produced (bt[b] == t). One slot without postselection moves nothing (its ids are the output).
    std::vector<size_t> rb(fired ? nb + 1 : 0, 0), ib(fired ? nb + 1 : 0, 0);
    std::mutex bar_mu;
    std::condition_variable bar_cv;
    int bar_in = 0;
    bool bar_open = false, merge = false;
    std::exception_ptr merge_err;
    auto merge_prefix = [&] {   // the last worker to arrive, before the barrier opens
        for (size_t b = 0; b < nb; ++b) {
            rb[b + 1] = rb[b] + (ps ? kept[b] : std::min<size_t>(kBlockShots, shots - b * kBlockShots));
            ib[b + 1] = ib[b] + (fid1[b] - fid0[b]);
        }
        if (!ps && nt == 1) {
            fired->ids.swap(ts_[0]->fids);
            return false;
        }
        if (ps) {
            fired->off.resize(rb[nb] + 1);
            fired->off[0] = 0;
        }
        fired->ids.resize(ib[nb]);
        return true;
    };
    auto merge_own = [&](int t) {   // the blocks worker t produced
        const ThreadState& T = *ts_[(size_t)t];
        int64_t* off = fired->off.data();
        int32_t* ids = fired->ids.data();
        for (size_t b = 0; b < nb; ++b) {
            if (bt[b] != t) continue;
            int64_t* o = off + rb[b] + 1;
            const size_t m = rb[b + 1] - rb[b];
            if (ps) {
                const uint32_t* c = T.fcnt.data() + fc0[b];
                const int64_t base = (int64_t)ib[b];
                for (size_t i = 0; i < m; ++i) o[i] = base + (int64_t)c[i];
            } else {
                const int64_t delta = (int64_t)ib[b] - (int64_t)fid0[b];
                if (delta)
                    for (size_t i = 0; i < m; ++i) o[i] += delta;
            }
            if (ib[b + 1] > ib[b])
                std::memcpy(ids + ib[b], T.fids.data() + fid0[b], (ib[b + 1] - ib[b]) * sizeof(int32_t));
        }
    };
    // An error is raised for the LOWEST failing block, as at threads = 1: a failing worker records its block and
    // stops further claims; claimed blocks run to completion.
    std::vector<std::exception_ptr> errs((size_t)nt);
    std::vector<size_t> err_block((size_t)nt, SIZE_MAX);
    auto worker = [&](int t) {
        size_t b = SIZE_MAX;
        try {
            ThreadState& T = *ts_[(size_t)t];
            for (;;) {
                b = next.fetch_add(1, std::memory_order_relaxed);
                if (b >= nb) break;
                const size_t s0 = b * kBlockShots;
                const size_t n = std::min<size_t>(kBlockShots, shots - s0);
                bt[b] = t;
                if (fired) {
                    fc0[b] = T.fcnt.size();
                    fid0[b] = T.fids.size();
                }
                if (ps) {
                    const size_t r0 = nt == 1 ? cursor : s0;
                    dst[b] = r0;
                    int32_t* cp = cspace ? cspace + r0 : nullptr;
                    if (fired)
                        run_one_block<true, true>(T, seed, first_block + b, n, dets + r0 * nbD_, obs + r0 * nbO_, cp,
                                                  first[b], fixed, ps, kept[b]);
                    else
                        run_one_block<true>(T, seed, first_block + b, n, dets + r0 * nbD_, obs + r0 * nbO_, cp,
                                            first[b], fixed, ps, kept[b]);
                    if (nt == 1) cursor += kept[b];   // read only at one thread (no shared write between workers)
                } else {
                    size_t unused = 0;
                    int32_t* cp = cspace ? cspace + s0 : nullptr;
                    if (fired) T.foff = fired->off.data() + s0 + 1;
                    if (fired)
                        run_one_block<false, true>(T, seed, first_block + b, n, dets + s0 * nbD_, obs + s0 * nbO_, cp,
                                                   first[b], fixed, nullptr, unused);
                    else
                        run_one_block<false>(T, seed, first_block + b, n, dets + s0 * nbD_, obs + s0 * nbO_, cp,
                                             first[b], fixed, nullptr, unused);
                }
                if (fired) fid1[b] = T.fids.size();
            }
        } catch (...) {
            errs[(size_t)t] = std::current_exception();
            err_block[(size_t)t] = b;
            next.store(nb);
        }
        if (!fired) return;
        // the barrier (reached on every path above: the loop's errors are caught, the merge never throws past here)
        bool last;
        {
            std::unique_lock<std::mutex> lk(bar_mu);
            last = ++bar_in == nt;
            if (!last) bar_cv.wait(lk, [&] { return bar_open; });
        }
        if (last) {
            bool ok = true;
            for (int u = 0; u < nt; ++u) ok = ok && !errs[(size_t)u];
            bool m = false;
            if (ok) {
                try {
                    m = merge_prefix();
                } catch (...) {
                    merge_err = std::current_exception();
                }
            }
            {
                std::lock_guard<std::mutex> lk(bar_mu);
                merge = m;
                bar_open = true;
            }
            bar_cv.notify_all();
        }
        if (merge) merge_own(t);   // read after the barrier opened (under its mutex): no race
    };
    const bool fresh_1t = fast_ && nt == 1 && centries_.size() == 1 && ts_[0]->local_len() == 1;
    if (nt == 1) {
        worker(0);
    } else {
        if (!pool_) pool_ = std::make_unique<WorkerPool>();
        pool_->execute(nt, worker);
    }
    int fail = -1;
    for (int t = 0; t < nt; ++t)
        if (errs[(size_t)t] && (fail < 0 || err_block[(size_t)t] < err_block[(size_t)fail])) fail = t;
    if (fired)
        for (int t = 0; t < nt; ++t) ts_[(size_t)t]->foff = nullptr;
    if (fail >= 0) std::rethrow_exception(errs[(size_t)fail]);
    if (!do_cspace) {
        if (ps) {
            size_t at = 0;
            for (size_t b = 0; b < nb; ++b) {
                const size_t krows = kept[b];
                if (krows && dst[b] != at) {
                    if (nbD_) std::memmove(dets + at * nbD_, dets + dst[b] * nbD_, krows * nbD_);
                    if (nbO_) std::memmove(obs + at * nbO_, obs + dst[b] * nbO_, krows * nbO_);
                    if (cspace) std::memmove(cspace + at, cspace + dst[b], krows * sizeof(int32_t));
                }
                at += krows;
            }
            pc->passed = at;
            for (int t = 0; t < nt; ++t) pc->early += ts_[(size_t)t]->ps_early;
        }
        if (merge_err) std::rethrow_exception(merge_err);
        shots_total_ += shots;
        return;
    }
    // deterministic C table: merge in block order (zero-copy chunk adoption on fast path!). Out of memory there
    // (fix round 1, review M1): the table is restored to its state before the call and the call is refused by name
    // (XdemCapacityError); if even the restore fails, the sampler refuses every later call by name.
    const CTableMark mark{centries_.size(), cchunks_.size(), ctail_, cchunks_[ctail_].size()};
    try {
        if (fresh_1t) {
            ThreadState& T0 = *ts_[0];
            const size_t k = T0.local_len();
            if (k > 1) {
                cchunks_.reserve(cchunks_.size() + 1);   // every allocation first: the moves below do not throw
                centries_.reserve(k);
                cdim_.reserve(k);
                merge_alloc_point();
                std::vector<uint64_t> data = y_is_id_ ? std::move(T0.ckeys) : std::move(T0.cvals);
                std::vector<size_t> offs = y_is_id_ ? std::move(T0.ckoff) : std::move(T0.cvoff);
                const uint32_t chunk = (uint32_t)cchunks_.size();
                cchunks_.push_back(std::move(data));
                centries_.resize(k);
                cdim_.resize(k);
                const size_t wo = (size_t)WO_;
                for (size_t i = 0; i < k; ++i) {
                    const size_t len = offs[i + 1] - offs[i];
                    centries_[i] = CEntry{offs[i], (uint32_t)len, chunk};
                    cdim_[i] = wo ? (int)(len / wo) : 0;
                }
                chash_ = std::move(T0.chash);
                cslot_ = std::move(T0.cslot);
                cslot_mask_ = T0.cmask;
                T0.reset_local_cspace();
            }
        } else if (fast_) {
            merge_fast_cspaces(nt, nb, bt, first);   // the local tables are reset below, after the ids are remapped
        } else {
            // General path: T.entries caches local tuid across calls, so keep T.ckeys intact and copy new entries.
            for (size_t b = 0; b < nb; ++b) {
                ThreadState& T = *ts_[(size_t)bt[b]];
                for (int tu : first[b])
                    if (T.remap[(size_t)tu] < 0) {
                        const size_t a = T.ckoff[(size_t)tu];
                        const size_t len = T.ckoff[(size_t)tu + 1] - a;
                        merge_alloc_point();
                        T.remap[(size_t)tu] = global_cspace_copy(T.ckeys.data() + a, len, T.chash[(size_t)tu]);
                    }
            }
        }
    } catch (const std::bad_alloc&) {
        ctable_rollback(mark);
        throw XdemCapacityError("xdem: out of memory merging the call's status C into the C table (" +
                                std::to_string(mark.entries) + " entries; the table is as before the call)");
    }
    if (fresh_1t) {
        if (ps) {
            size_t at = 0;
            for (size_t b = 0; b < nb; ++b) {
                const size_t krows = kept[b];
                if (krows && dst[b] != at) {
                    if (nbD_) std::memmove(dets + at * nbD_, dets + dst[b] * nbD_, krows * nbD_);
                    if (nbO_) std::memmove(obs + at * nbO_, obs + dst[b] * nbO_, krows * nbO_);
                    std::memmove(cspace + at, cspace + dst[b], krows * sizeof(int32_t));
                }
                at += krows;
            }
            pc->passed = at;
            pc->early += ts_[0]->ps_early;
        }
        if (merge_err) std::rethrow_exception(merge_err);
        shots_total_ += shots;
        return;
    }
    if (ps) {   // survivors: compact in block order (dst[b] >= the running total, so memmove forward is safe), remap
        size_t at = 0;
        for (size_t b = 0; b < nb; ++b) {
            const size_t k = kept[b];
            if (k && dst[b] != at) {
                if (nbD_) std::memmove(dets + at * nbD_, dets + dst[b] * nbD_, k * nbD_);
                if (nbO_) std::memmove(obs + at * nbO_, obs + dst[b] * nbO_, k * nbO_);
                std::memmove(cspace + at, cspace + dst[b], k * sizeof(int32_t));
            }
            const ThreadState& T = *ts_[(size_t)bt[b]];
            for (size_t s = at; s < at + k; ++s) cspace[s] = T.remap[(size_t)cspace[s]];
            at += k;
        }
        pc->passed = at;
        for (int t = 0; t < nt; ++t) pc->early += ts_[(size_t)t]->ps_early;
    } else {
        for (size_t b = 0; b < nb; ++b) {
            const ThreadState& T = *ts_[(size_t)bt[b]];
            const size_t s0 = b * kBlockShots, s1 = std::min<size_t>(shots, s0 + kBlockShots);
            for (size_t s = s0; s < s1; ++s) cspace[s] = T.remap[(size_t)cspace[s]];
        }
    }
    if (fast_) {
        for (int t = 0; t < nt; ++t)
            if (ts_[(size_t)t]->local_len() > 1) ts_[(size_t)t]->reset_local_cspace();
    }
    if (merge_err) std::rethrow_exception(merge_err);
    shots_total_ += shots;
}

void XdemSampler::sample(size_t shots, uint64_t seed, int threads, uint8_t* dets, uint8_t* obs, int32_t* cspace,
                         uint64_t first_block, XdemFired* fired) {
    std::lock_guard<std::mutex> lk(mu_);
    run_blocks(shots, seed, threads, first_block, dets, obs, cspace, nullptr, nullptr, nullptr, fired);
}

void XdemSampler::sample_ps(size_t shots, uint64_t seed, int threads, const std::vector<uint8_t>& flags,
                            uint8_t* dets, uint8_t* obs, int32_t* cspace, XdemPsCounts& counts, uint64_t first_block,
                            XdemFired* fired) {
    if (flags.size() != (size_t)D_)
        throw std::invalid_argument("XdemSampler.sample_ps: the mask needs " + std::to_string(D_) +
                                    " entries (got " + std::to_string(flags.size()) + ")");
    std::lock_guard<std::mutex> lk(mu_);
    bool same = ps_built_;
    for (size_t d = 0; same && d < flags.size(); ++d) same = (flags[d] != 0) == (ps_flags_[d] != 0);
    if (!same) {   // once per mask: the echelon basis of span(img_a) restricted to the mask (detector words of img_)
        ps_built_ = false;
        ps_flags_.assign(flags.size(), 0);
        for (size_t d = 0; d < flags.size(); ++d) ps_flags_[d] = flags[d] != 0;
        ps_ = XdemSpanTest(D_, ps_flags_.data(), img_.data(), (size_t)A_, (size_t)WF_);
        ps_built_ = true;
    }
    counts = XdemPsCounts();
    counts.attempts = shots;
    run_blocks(shots, seed, threads, first_block, dets, obs, cspace, nullptr, &ps_, &counts, fired);
}

void XdemSampler::sample_fixed(const std::vector<int>& line_ids, size_t shots, uint64_t seed, uint8_t* dets,
                               uint8_t* obs, int32_t* cspace) {
    std::lock_guard<std::mutex> lk(mu_);
    run_blocks(shots, seed, 1, 0, dets, obs, cspace, &line_ids);
}

void XdemSampler::fire_counts(size_t shots, uint64_t seed, uint64_t first_block, std::vector<uint64_t>& counts,
                              const std::vector<std::pair<int, int>>& pairs, std::vector<uint64_t>& pair_counts) {
    std::lock_guard<std::mutex> lk(mu_);
    const size_t L = L_;
    counts.assign(L, 0);
    pair_counts.assign(pairs.size(), 0);
    std::vector<int> pidx(L, -1);
    std::vector<int> plines;
    for (const auto& [i, j] : pairs)
        for (int x : {i, j}) {
            if (x < 0 || (size_t)x >= L) throw std::out_of_range("fire_counts: line id out of range");
            if (pidx[(size_t)x] < 0) {
                pidx[(size_t)x] = (int)plines.size();
                plines.push_back(x);
            }
        }
    std::vector<uint8_t> mark(plines.size() * (size_t)kBlockShots);
    const size_t nb = (shots + kBlockShots - 1) / kBlockShots;
    for (size_t b = 0; b < nb; ++b) {
        const size_t n = std::min<size_t>(kBlockShots, shots - b * kBlockShots);
        std::fill(mark.begin(), mark.end(), 0);
        walk_chains(seed, first_block + b, [&](const Chain& ch, size_t m, unsigned s) {
            if (s >= n) return;
            const int line = ch.lines[m];
            ++counts[(size_t)line];
            const int k = pidx[(size_t)line];
            if (k >= 0) mark[(size_t)k * kBlockShots + s] = 1;
        });
        for (size_t q = 0; q < pairs.size(); ++q) {
            const uint8_t* a = &mark[(size_t)pidx[(size_t)pairs[q].first] * kBlockShots];
            const uint8_t* c = &mark[(size_t)pidx[(size_t)pairs[q].second] * kBlockShots];
            for (size_t s = 0; s < n; ++s) pair_counts[q] += a[s] & c[s];
        }
    }
}

namespace {
// internal row layout (detector d = bit d, observable o = bit 64 WD + o) -> File layout (observable o = bit D + o)
Bits to_file_bits(const uint64_t* in, int D, int O, int WD, int WF) {
    Bits b;
    b.w.assign(words_for((long long)D + O), 0);
    for (int wi = 0; wi < WF; ++wi)
        for (uint64_t x = in[wi]; x; x &= x - 1) {
            const long long k = 64LL * wi + __builtin_ctzll(x);
            const long long j = k < 64LL * WD ? k : D + (k - 64LL * WD);
            b.w[(size_t)(j >> 6)] ^= 1ull << (j & 63);
        }
    return b;
}
}  // namespace

int XdemSampler::status_of(const std::vector<int>& line_ids, Bits& offset, std::vector<Bits>& coins) {
    std::lock_guard<std::mutex> lk(mu_);
    ThreadState& T = slot(0);
    T.do_cspace = true;
    T.do_fast_dual_m = false;
    std::vector<uint64_t> row((size_t)W_ + 1, 0);
    std::vector<uint32_t> ext;
    canonical_ids(line_ids, "status_of", row.data(), ext);
    auto to_file = [&](const uint64_t* in) { return to_file_bits(in, D_, O_, WD_, WF_); };
    coins.clear();
    if (ext.empty()) {
        offset = to_file(row.data());
        return 0;
    }
    compose_ext(T, ext.data(), (uint32_t)ext.size());
    if (fast_ && CW_) {   // multi-word: the canonical offset and coins (gamma coordinates, CW_ words each)
        std::vector<uint64_t> cc;
        const int tu = post_mw(T, row.data(), nullptr, &cc);
        offset = to_file(row.data());
        std::vector<uint64_t> z((size_t)WF_ + 1, 0);
        for (size_t i = 0; i < cc.size(); i += (size_t)CW_) {
            std::fill(z.begin(), z.end(), 0ull);
            xor_gamma(z.data(), &cc[i]);
            coins.push_back(to_file(z.data()));
        }
        if (T.remap[(size_t)tu] < 0) {
            const auto& vals = y_is_id_ ? T.ckeys : T.cvals;
            const auto& offs = y_is_id_ ? T.ckoff : T.cvoff;
            const size_t a = offs[(size_t)tu], len = offs[(size_t)tu + 1] - a;
            T.remap[(size_t)tu] = global_cspace_copy(vals.data() + a, len, T.chash[(size_t)tu]);
        }
        return T.remap[(size_t)tu];
    }
    if (fast_) {
        std::vector<uint64_t> cc;
        const int tu = post_fast(T, row.data(), nullptr, &cc);
        offset = to_file(row.data());
        std::vector<uint64_t> z((size_t)WF_ + 1, 0);
        for (uint64_t c : cc) {
            if (!c) continue;
            std::fill(z.begin(), z.end(), 0ull);
            xor_beta(z.data(), c);
            coins.push_back(to_file(z.data()));
        }
        if (T.remap[(size_t)tu] < 0) {
            const auto& vals = y_is_id_ ? T.ckeys : T.cvals;
            const auto& offs = y_is_id_ ? T.ckoff : T.cvoff;
            const size_t a = offs[(size_t)tu], len = offs[(size_t)tu + 1] - a;
            T.remap[(size_t)tu] = global_cspace_copy(vals.data() + a, len, T.chash[(size_t)tu]);
        }
        return T.remap[(size_t)tu];
    }
    const int idx = resolve(T, row.data());
    if (idx < 0) {
        offset = to_file(row.data());
        return 0;
    }
    const ThreadState::Entry& E = T.entries[(size_t)idx];
    const uint64_t* d = &T.data[E.data_off];
    for (int w = 0; w < WF_; ++w) row[(size_t)w] ^= d[w];
    offset = to_file(row.data());
    for (int i = 0; i < E.rank; ++i) coins.push_back(to_file(d + (size_t)WF_ * (size_t)(1 + i)));
    if (T.remap[(size_t)E.tuid] < 0) {
        const size_t a = T.ckoff[(size_t)E.tuid], len = T.ckoff[(size_t)E.tuid + 1] - a;
        T.remap[(size_t)E.tuid] = global_cspace_copy(T.ckeys.data() + a, len, T.chash[(size_t)E.tuid]);
    }
    return T.remap[(size_t)E.tuid];
}

int XdemSampler::law_row(ThreadState& T, uint64_t* row, int* entry_out) {
    // the sampler's own law code with no coin draw: post_fast's LAW instantiation (offset + kernel basis), or resolve +
    // the cached entry's offset (its coin rows stay in the entry); multi-word coordinates: post_multi's LAW instance
    T.l_memo_id = -1;
    T.l_ech_ok = false;
    T.l_ech_w_valid = false;
    if (fast_) {
        const int kind =
            CW_ ? post_mw<false, true>(T, row, nullptr, nullptr) : post_fast<false, true>(T, row, nullptr, nullptr);
        if (kind == 0) T.lnpv = T.lnpvD = 0;   // m = 0 returns before the law scratch (no coins: a point law)
        return kind;
    }
    const int idx = resolve(T, row);
    if (idx < 0) return 0;   // no odd axis: the even images are in the row, a point law
    const uint64_t* d = &T.data[T.entries[(size_t)idx].data_off];
    for (int w = 0; w < WF_; ++w) row[w] ^= d[w];
    *entry_out = idx;
    return 2;
}

int XdemSampler::law_dim(ThreadState& T, int kind, int entry) {
    // dim C, C = {e_O : e in span(coins), e_D = 0}
    if (kind == 0) return 0;
    if (kind == 1) return rhoL_ ? T.lnpv - T.lnpvD : 0;   // post_fast's status rule (no beta_L: C = {0})
    if (kind == 3) return T.lnpv;                         // post_multi<LAW>'s
    // general path: the entry's rank coin rows (WF_ words): detector-pivot echelon, then the zero-detector rest's
    // observable parts (C, pivot = highest bit); each row reduced by the earlier ones
    const ThreadState::Entry& E = T.entries[(size_t)entry];
    const uint64_t* base = &T.data[E.data_off + (size_t)WF_];
    T.ldr.clear();
    T.ldp.clear();
    T.lcr.clear();
    T.lcp.clear();
    T.lq.resize((size_t)WF_ + 1);
    uint64_t* v = T.lq.data();
    for (int i = 0; i < E.rank; ++i) {
        std::copy(base + (size_t)i * WF_, base + (size_t)(i + 1) * WF_, v);
        for (size_t r = 0; r < T.ldp.size(); ++r)
            if ((v[(size_t)T.ldp[r] >> 6] >> (T.ldp[r] & 63)) & 1ull)
                for (int w = 0; w < WF_; ++w) v[w] ^= T.ldr[r * (size_t)WF_ + (size_t)w];
        int pd = -1;
        for (int w = 0; w < WD_ && pd < 0; ++w)
            if (v[w]) pd = w * 64 + __builtin_ctzll(v[w]);
        if (pd >= 0) {
            T.ldr.insert(T.ldr.end(), v, v + WF_);
            T.ldp.push_back(pd);
            continue;
        }
        uint64_t* vo = v + WD_;
        for (size_t r = 0; r < T.lcp.size(); ++r)
            if ((vo[(size_t)T.lcp[r] >> 6] >> (T.lcp[r] & 63)) & 1ull)
                for (int w = 0; w < WO_; ++w) vo[w] ^= T.lcr[r * (size_t)WO_ + (size_t)w];
        const int ph = highest(vo, WO_);
        if (ph < 0) continue;
        T.lcr.insert(T.lcr.end(), vo, vo + WO_);
        T.lcp.push_back(ph);
    }
    return (int)T.lcp.size();
}

int XdemSampler::law_coins(ThreadState& T, uint64_t* row, std::vector<uint64_t>& rows, int* entry_out) {
    // the law of the composite in T's eta planes (no coin draw, the sampler's own law code): row <- its offset (the
    // flips on entry), rows <- a basis of its coin span (WF_ words each, internal layout); returns the law kind
    // (law_row's; 3: multi-word), *entry_out its general-path entry (kind 2)
    rows.clear();
    std::vector<uint64_t> z((size_t)WF_ + 1, 0);
    if (fast_ && CW_) {   // multi-word: the canonical coins (gamma coordinates)
        std::vector<uint64_t> cc;
        const int kind = post_mw<false, true>(T, row, nullptr, &cc);
        if (kind == 0) T.lnpv = T.lnpvD = 0;
        for (size_t i = 0; i < cc.size(); i += (size_t)CW_) {
            std::fill(z.begin(), z.end(), 0ull);
            xor_gamma(z.data(), &cc[i]);
            rows.insert(rows.end(), z.begin(), z.begin() + WF_);
        }
        return kind;
    }
    const int kind = law_row(T, row, entry_out);
    if (kind == 1) {
        // the coin span in beta coordinates = {x : XOR_{j : x_j = 1} Kt[j] = 0}: a basis from the dependencies among
        // the Kt words (elimination with combinations), mapped through beta
        uint64_t pv[64], pc[64], pl[64];
        int np = 0;
        for (int j = 0; j < rho_; ++j) {
            uint64_t v = T.lkt[j], c = 1ull << j;
            for (int q = 0; q < np; ++q)
                if (v & pl[q]) {
                    v ^= pv[q];
                    c ^= pc[q];
                }
            if (v) {
                pv[np] = v;
                pc[np] = c;
                pl[np] = v & (0 - v);
                ++np;
                continue;
            }
            std::fill(z.begin(), z.end(), 0ull);
            xor_beta(z.data(), c);
            rows.insert(rows.end(), z.begin(), z.begin() + WF_);
        }
    } else if (kind == 2) {
        const ThreadState::Entry& E = T.entries[(size_t)*entry_out];
        const uint64_t* c0 = T.data.data() + E.data_off + (size_t)WF_;
        rows.insert(rows.end(), c0, c0 + (size_t)WF_ * (size_t)E.rank);
    }
    return kind;
}

int XdemSampler::law_of(const std::vector<int>& line_ids, Bits& offset, std::vector<Bits>& coins) {
    std::lock_guard<std::mutex> lk(mu_);
    ThreadState& T = slot(0);
    std::vector<uint64_t> row((size_t)W_ + 1, 0);
    std::vector<uint32_t> ext;
    canonical_ids(line_ids, "law_of", row.data(), ext);
    int entry = -1, kind = 0;
    std::vector<uint64_t> rows;
    if (!ext.empty()) {
        compose_ext(T, ext.data(), (uint32_t)ext.size());
        kind = law_coins(T, row.data(), rows, &entry);
    }
    offset = to_file_bits(row.data(), D_, O_, WD_, WF_);
    coins.clear();
    for (size_t i = 0; i < rows.size(); i += (size_t)WF_) coins.push_back(to_file_bits(&rows[i], D_, O_, WD_, WF_));
    return law_dim(T, kind, entry);
}

uint64_t XdemSampler::span_check(size_t shots, uint64_t seed, uint64_t* ext_shots) {
    std::lock_guard<std::mutex> lk(mu_);
    ThreadState& T = slot(0);
    T.do_cspace = false;
    T.do_fast_dual_m = false;
    const size_t W = (size_t)W_;
    std::vector<uint8_t> all((size_t)D_, 1);
    const XdemSpanTest span(D_, all.data(), img_.data(), (size_t)A_, (size_t)WF_);
    std::vector<uint64_t> buf((size_t)kBlockShots * W + 1), r1(W + 1), dd((size_t)WD_ + 1), scr(span.words() + 1);
    uint64_t bad = 0, xs = 0;
    const size_t nb = (shots + kBlockShots - 1) / kBlockShots;
    for (size_t b = 0; b < nb; ++b) {
        const size_t n = std::min<size_t>(kBlockShots, shots - b * kBlockShots);
        std::fill(buf.begin(), buf.end(), 0ull);
        size_t np = 0;
        walk_chains(seed, b, [&](const Chain& ch, size_t m, unsigned s) {
            if (s >= n) return;
            const Member& mb = ch.mem[m];
            for (uint64_t t = mb.beg; t < mb.beg + mb.cnt; ++t) buf[s * W + lent_[t].word] ^= lent_[t].mask;
            if (mb.xo) {
                if (np == T.epair.size()) T.epair.resize(std::max<size_t>(2 * np, kBlockShots));
                T.epair[np++] = ((uint64_t)s << 32) | mb.xo;
            }
        });
        sort_ext(T, np, n);
        uint64_t c1 = krng::mix(krng::stream_key(seed, kTagCoin) ^ krng::mix(b));
        for (size_t s = 0; s < n; ++s) {
            const uint64_t* row = &buf[s * W];
            const uint32_t e0 = T.epos[s], ne = T.epos[s + 1] - e0;
            if (!ne) continue;
            ++xs;
            std::copy(row, row + W, r1.begin());
            if (ne > 1) sort_ids(T.exo.data() + e0, ne);
            compose_ext(T, T.exo.data() + e0, ne);
            if (fast_) {
                if (CW_) post_mw(T, r1.data(), &c1, nullptr);
                else post_fast(T, r1.data(), &c1, nullptr);
            } else {
                const int idx = resolve(T, r1.data());
                if (idx >= 0) apply_entry(T, r1.data(), idx, c1);   // the production correction (run_one_block's)
            }
            for (int w = 0; w < WD_; ++w) dd[(size_t)w] = r1[(size_t)w] ^ row[w];
            bad += !span.in_span(dd.data(), scr.data());
        }
    }
    if (ext_shots) *ext_shots = xs;
    return bad;
}

void XdemSampler::score(size_t shots, const uint8_t* obs, const int32_t* cspace, const uint8_t* flips,
                        double* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    auto pow2_neg = [](int dim) noexcept -> double {
        if (dim <= 1022) {
            const uint64_t bits = (uint64_t)(1023 - dim) << 52;
            double v;
            std::memcpy(&v, &bits, sizeof v);
            return v;
        }
        return std::ldexp(1.0, -dim);
    };
    const uint64_t last = (O_ & 63) ? (1ull << (O_ & 63)) - 1 : ~0ull;
    const size_t ncs = centries_.size();
    if (WO_ <= 1) {   // O <= 64: one word per shot; same checks in the same per-shot order as the general path
        const size_t nbO = nbO_;
        const int O = O_;
        for (size_t s = 0; s < shots; ++s) {
            const int id = cspace[s];
            if (id < 0 || (size_t)id >= ncs) refuse_score_id(id, s);
            uint64_t x = 0;
            const uint8_t* ob = obs + s * nbO;
            for (size_t b = 0; b < nbO; ++b) x |= (uint64_t)ob[b] << (8 * b);
            x &= last;
            const uint8_t* f = flips + s * (size_t)O;
            unsigned bad = 0;
            for (int o = 0; o < O; ++o) {
                bad |= f[o];
                x ^= (uint64_t)(f[o] & 1u) << o;
            }
            if (bad > 1) refuse_score_flip();
            const int dim = cdim_[(size_t)id];
            if (!dim) {
                out[s] = x ? 0.0 : 1.0;
                continue;
            }
            const CEntry e = centries_[(size_t)id];
            const uint64_t* C = cchunks_[e.chunk].data() + e.off;
            for (int i = 0; i < dim; ++i) {
                const uint64_t row = C[i];
                const int piv = 63 - __builtin_clzll(row);
                x ^= row & (0ull - ((x >> piv) & 1ull));
            }
            out[s] = x ? 0.0 : pow2_neg(dim);
        }
        return;
    }
#if defined(__SIZEOF_INT128__)
    if (WO_ == 2) {   // 65 <= O <= 128: native u128 zero-allocation branchless fast path
        const size_t nbO = nbO_;
        const int O = O_;
        for (size_t s = 0; s < shots; ++s) {
            const int id = cspace[s];
            if (id < 0 || (size_t)id >= ncs) refuse_score_id(id, s);
            const uint8_t* ob = obs + s * nbO;
            uint64_t o_lo = 0, o_hi = 0;
            for (size_t b = 0; b < 8; ++b) o_lo |= (uint64_t)ob[b] << (8 * b);
            for (size_t b = 8; b < nbO; ++b) o_hi |= (uint64_t)ob[b] << (8 * (b - 8));
            o_hi &= last;
            const uint8_t* f = flips + s * (size_t)O;
            unsigned bad = 0;
            uint64_t f_lo = 0, f_hi = 0;
            for (int o = 0; o < 64; ++o) {
                bad |= f[o];
                f_lo |= (uint64_t)(f[o] & 1u) << o;
            }
            for (int o = 64; o < O; ++o) {
                bad |= f[o];
                f_hi |= (uint64_t)(f[o] & 1u) << (o - 64);
            }
            if (bad > 1) refuse_score_flip();
            u128 x = make_u128(o_lo ^ f_lo, o_hi ^ f_hi);
            const int dim = cdim_[(size_t)id];
            if (!dim) {
                out[s] = x ? 0.0 : 1.0;
                continue;
            }
            const CEntry e = centries_[(size_t)id];
            const uint64_t* C = cchunks_[e.chunk].data() + e.off;
            for (int i = 0; i < dim; ++i) {
                const u128 row = make_u128(C[2 * i], C[2 * i + 1]);
                const int piv = 127 - clz128(row);
                x ^= row & ((u128)0 - (u128)((x >> piv) & 1u));
            }
            out[s] = x ? 0.0 : pow2_neg(dim);
        }
        return;
    }
#endif
    uint64_t w_stack[8];
    uint64_t* w = w_stack;
    if (WO_ > 8) {   // the sampler's scratch (under mu_): allocated on the first such call only
        if (score_w_.size() < (size_t)WO_) score_w_.resize((size_t)WO_, 0ull);
        w = score_w_.data();
    }
    const size_t nbO = nbO_;
    const int O = O_, WO = WO_;
    for (size_t s = 0; s < shots; ++s) {
        const int id = cspace[s];
        if (id < 0 || (size_t)id >= ncs) refuse_score_id(id, s);
        std::memset(w, 0, (size_t)WO * sizeof(uint64_t));
        if (nbO) std::memcpy(w, obs + s * nbO, nbO);
        w[WO - 1] &= last;
        const uint8_t* f = flips + s * (size_t)O;
        unsigned bad = 0;
        for (int o = 0; o < O; ++o) {
            bad |= f[o];
            w[(size_t)o >> 6] ^= (uint64_t)(f[o] & 1u) << (o & 63);
        }
        if (bad > 1) refuse_score_flip();
        const int dim = cdim_[(size_t)id];
        const CEntry e = centries_[(size_t)id];
        const uint64_t* C = cchunks_[e.chunk].data() + e.off;
        for (int i = 0; i < dim; ++i) {
            const uint64_t* row = C + (size_t)i * WO;
            const int piv = highest(row, WO);
            const uint64_t mask = 0ull - ((w[(size_t)piv >> 6] >> (piv & 63)) & 1ull);
            for (int k = 0; k < WO; ++k) w[k] ^= row[k] & mask;
        }
        uint64_t nz = 0;
        for (int k = 0; k < WO; ++k) nz |= w[k];
        out[s] = nz ? 0.0 : pow2_neg(dim);
    }
}

// ---- score_lines (Task 7; SPEC §4.1, §4.4, §4.5). The law readers are the v1 sampler's, on the same law scratch.

uint64_t XdemSampler::beta_d_coords(ThreadState& T, const uint64_t* off, const uint64_t* d, bool& ok) const {
    // the beta_D coordinates of d ^ off_D (beta_D's detector parts are independent; beta_L has none, so every vector of
    // span(beta) has its beta_D coordinates fixed by its detector part); ok = d ^ off_D in span(beta_D)_D
    if (T.ld.size() < (size_t)WD_ + 1) T.ld.resize((size_t)WD_ + 1);
    uint64_t* dd = T.ld.data();
    for (int w = 0; w < WD_; ++w) dd[w] = off[w] ^ d[w];
    uint64_t sD = 0;
    const int rD = rho_ - rhoL_;
    for (int j = 0; j < rD; ++j) {
        const int p = pD_[(size_t)j];
        if ((dd[p >> 6] >> (p & 63)) & 1ull) {
            const uint64_t* b = bDd_.data() + (size_t)j * WD_;
            for (int w = 0; w < WD_; ++w) dd[w] ^= b[w];
            sD |= 1ull << j;
        }
    }
    uint64_t rest = 0;
    for (int w = 0; w < WD_; ++w) rest |= dd[w];
    ok = rest == 0;
    return sD;
}

bool XdemSampler::beta_d_coords_w(ThreadState& T, const uint64_t* off, const uint64_t* d, uint64_t* sD) const {
    // beta_d_coords in CW_ words (kind 3): sD <- the beta_D coordinates of d ^ off_D; true iff it lies in span(beta_D)_D
    const int CW = CW_, rD = rho_ - rhoL_;
    uint64_t* dd = T.lrw.data() + ((size_t)2 * (size_t)std::max(rho_, 1) + 6) * (size_t)CW;
    for (int w = 0; w < WD_; ++w) dd[w] = off[w] ^ d[w];
    std::fill(sD, sD + CW, 0ull);
    for (int j = 0; j < rD; ++j) {
        const int p = pD_[(size_t)j];
        if ((dd[p >> 6] >> (p & 63)) & 1ull) {
            const uint64_t* b = bDd_.data() + (size_t)j * WD_;
            for (int w = 0; w < WD_; ++w) dd[w] ^= b[w];
            sD[j >> 6] |= 1ull << (j & 63);
        }
    }
    uint64_t rest = 0;
    for (int w = 0; w < WD_; ++w) rest |= dd[w];
    return rest == 0;
}

bool XdemSampler::law_given(ThreadState& T, int kind, const uint64_t* off, const uint64_t* d, uint64_t* o) {
    // o <- an observable value of {o : (d, o) in off + span(coins)}; false when d is outside the detector support
    if (kind == 3) {
        // kind 1's rule in CW_ words: x_D = sD from d; solve XOR_{j in L, x_j} lktW[j] = r0 = XOR_{j in sD} lktW[j]
        // over the beta_L columns (cached L-echelon on T.lech_*); o = off_O + (beta x)_O
        const int CW = CW_, R = rho_, rD = rho_ - rhoL_;
        uint64_t* sD = T.lrw.data();
        uint64_t* r0 = sD + CW;
        uint64_t* sL = r0 + CW;
        uint64_t* tv = sL + CW;
        uint64_t* tc = tv + CW;
        if (!beta_d_coords_w(T, off, d, sD)) return false;
        const uint64_t* KB = T.lktW.data();
        std::fill(r0, r0 + CW, 0ull);
        std::fill(sL, sL + CW, 0ull);
        uint64_t any = 0;
        for (int u = 0; u < CW; ++u)
            for (uint64_t x = sD[u]; x; x &= x - 1) {
                const uint64_t* k = KB + (size_t)(u * 64 + __builtin_ctzll(x)) * CW;
                for (int q = 0; q < CW; ++q) r0[q] ^= k[q];
            }
        for (int q = 0; q < CW; ++q) any |= r0[q];
        if (any) {
            if (!T.l_ech_w_valid) {
                const size_t RC = (size_t)std::max(R, 1) * (size_t)CW;
                if (T.lech_pm.size() < (size_t)CW) T.lech_pm.resize((size_t)CW);
                if (T.lech_lv.size() < RC) T.lech_lv.resize(RC);
                if (T.lech_lc.size() < RC) T.lech_lc.resize(RC);
                if (T.lech_pidx.size() < (size_t)64 * (size_t)CW) T.lech_pidx.resize((size_t)64 * (size_t)CW);
                uint64_t* pm = T.lech_pm.data();
                uint64_t* lv = T.lech_lv.data();
                uint64_t* lc = T.lech_lc.data();
                int* pidx = T.lech_pidx.data();
                int np = 0;
                std::fill(pm, pm + CW, 0ull);
                for (int j = rD; j < R; ++j) {
                    std::copy(KB + (size_t)j * CW, KB + (size_t)(j + 1) * CW, tv);
                    std::fill(tc, tc + CW, 0ull);
                    tc[j >> 6] = 1ull << (j & 63);
                    reduce_low<0>(tv, tc, CW, pm, pidx, lv, lc);
                    int p = -1;
                    for (int u = 0; u < CW && p < 0; ++u)
                        if (tv[u]) p = u * 64 + __builtin_ctzll(tv[u]);
                    if (p < 0) continue;
                    std::copy(tv, tv + CW, lv + (size_t)np * CW);
                    std::copy(tc, tc + CW, lc + (size_t)np * CW);
                    pidx[p] = np++;
                    pm[p >> 6] |= 1ull << (p & 63);
                }
                T.l_ech_w_valid = true;
            }
            reduce_low<0>(r0, sL, CW, T.lech_pm.data(), T.lech_pidx.data(), T.lech_lv.data(), T.lech_lc.data());
            any = 0;
            for (int q = 0; q < CW; ++q) any |= r0[q];
            if (any) return false;
        }
        std::copy(off + WD_, off + WF_, o);
        for (int u = 0; u < CW; ++u)
            for (uint64_t x = sD[u] | sL[u]; x; x &= x - 1) {
                const uint64_t* b = betaO_.data() + (size_t)(u * 64 + __builtin_ctzll(x)) * WO_;
                for (int w = 0; w < WO_; ++w) o[w] ^= b[w];
            }
        return true;
    }
    if (kind == 0) {
        bool ok = true;
        for (int w = 0; w < WD_; ++w) ok = ok && off[w] == d[w];
        std::copy(off + WD_, off + WF_, o);
        return ok;
    }
    if (kind == 1) {
        // coordinates x over beta: x is in the coin span (in beta coordinates, W^perp, W = ker N_O) iff
        // XOR_{j : x_j = 1} Kt[j] = 0. x_D = sD is fixed by d; solve XOR_{j in L, x_j} Kt[j] = r0 over the beta_L
        // columns using the cached L-echelon (built lazily once per distinct law / memo entry); o = off_O + (beta x)_O
        bool ok;
        const uint64_t sD = beta_d_coords(T, off, d, ok);
        if (!ok) return false;
        uint64_t r0 = 0;
        for (uint64_t x = sD; x; x &= x - 1) r0 ^= T.lkt[__builtin_ctzll(x)];
        uint64_t sL = 0;
        if (r0) {
            if (!T.l_ech_ok) {
                uint64_t pmask = 0;
                int np = 0;
                for (int j = rho_ - rhoL_; j < rho_; ++j) {
                    uint64_t v = T.lkt[j], c = 1ull << j;
                    reduce_low1(v, c, pmask, T.l_ech_pidx, T.l_ech_pv, T.l_ech_pc);
                    if (!v) continue;
                    T.l_ech_pv[np] = v;
                    T.l_ech_pc[np] = c;
                    T.l_ech_pidx[__builtin_ctzll(v)] = np;
                    pmask |= v & (0 - v);
                    ++np;
                }
                T.l_ech_pmask = pmask;
                T.l_ech_ok = true;
                if (T.l_memo_id >= 0) {
                    const size_t eu = (size_t)T.l_memo_id;
                    if (eu < T.m_lech_ok.size() && T.m_lech_ok[eu] == 0) {
                        T.m_lech_off[eu] = T.m_lech_pv.size();
                        T.m_lech_np[eu] = (uint8_t)np;
                        T.m_lech_pmask[eu] = pmask;
                        T.m_lech_pv.insert(T.m_lech_pv.end(), T.l_ech_pv, T.l_ech_pv + np);
                        T.m_lech_pc.insert(T.m_lech_pc.end(), T.l_ech_pc, T.l_ech_pc + np);
                        T.m_lech_ok[eu] = 1;
                    }
                }
            }
            reduce_low1(r0, sL, T.l_ech_pmask, T.l_ech_pidx, T.l_ech_pv, T.l_ech_pc);
            if (r0) return false;
        }
        std::copy(off + WD_, off + WF_, o);
        for (uint64_t x = sD | sL; x; x &= x - 1) {
            const uint64_t* b = betaO_.data() + (size_t)__builtin_ctzll(x) * WO_;
            for (int w = 0; w < WO_; ++w) o[w] ^= b[w];
        }
        return true;
    }
    // general path (after law_dim): reduce off ^ (d, 0) by the detector-pivot rows
    T.lq.resize((size_t)WF_ + 1);
    uint64_t* v = T.lq.data();
    std::copy(off, off + WF_, v);
    for (int w = 0; w < WD_; ++w) v[w] ^= d[w];
    for (size_t r = 0; r < T.ldp.size(); ++r)
        if ((v[(size_t)T.ldp[r] >> 6] >> (T.ldp[r] & 63)) & 1ull)
            for (int w = 0; w < WF_; ++w) v[w] ^= T.ldr[r * (size_t)WF_ + (size_t)w];
    uint64_t rest = 0;
    for (int w = 0; w < WD_; ++w) rest |= v[w];
    std::copy(v + WD_, v + WF_, o);
    return rest == 0;
}

bool XdemSampler::law_in_c(ThreadState& T, int kind, uint64_t* x) const {
    // x (WO_ words; destroyed) in C?
    uint64_t nz = 0;
    if (kind == 3) {   // kind 1's rule in CW_ words
        const int CW = CW_, rD = rho_ - rhoL_;
        uint64_t* s = T.lrw.data() + 3 * (size_t)CW;
        std::fill(s, s + CW, 0ull);
        for (int j = 0; j < rhoL_; ++j) {
            const int p = pL_[(size_t)j];
            if ((x[p >> 6] >> (p & 63)) & 1ull) {
                const uint64_t* b = bLo_.data() + (size_t)j * WO_;
                for (int w = 0; w < WO_; ++w) x[w] ^= b[w];
                s[(rD + j) >> 6] |= 1ull << ((rD + j) & 63);
            }
        }
        for (int w = 0; w < WO_; ++w) nz |= x[w];
        if (nz) return false;
        uint64_t* r = T.lrw.data() + 4 * (size_t)CW;
        std::fill(r, r + CW, 0ull);
        for (int u = 0; u < CW; ++u)
            for (uint64_t y = s[u]; y; y &= y - 1) {
                const uint64_t* k = &T.lktW[(size_t)(u * 64 + __builtin_ctzll(y)) * CW];
                for (int q = 0; q < CW; ++q) r[q] ^= k[q];
            }
        for (int q = 0; q < CW; ++q) nz |= r[q];
        return nz == 0;
    }
    if (kind == 1) {   // x = (beta s)_O with s supported on beta_L (unique: beta_L's observable parts are independent),
        const int rD = rho_ - rhoL_;   // and s in the coin span
        uint64_t s = 0;
        for (int j = 0; j < rhoL_; ++j) {
            const int p = pL_[(size_t)j];
            if ((x[p >> 6] >> (p & 63)) & 1ull) {
                const uint64_t* b = bLo_.data() + (size_t)j * WO_;
                for (int w = 0; w < WO_; ++w) x[w] ^= b[w];
                s |= 1ull << (rD + j);
            }
        }
        for (int w = 0; w < WO_; ++w) nz |= x[w];
        if (nz) return false;
        uint64_t r = 0;
        for (; s; s &= s - 1) r ^= T.lkt[__builtin_ctzll(s)];
        return r == 0;
    }
    if (kind == 2)
        for (size_t r = 0; r < T.lcp.size(); ++r)
            if ((x[(size_t)T.lcp[r] >> 6] >> (T.lcp[r] & 63)) & 1ull)
                for (int w = 0; w < WO_; ++w) x[w] ^= T.lcr[r * (size_t)WO_ + (size_t)w];
    for (int w = 0; w < WO_; ++w) nz |= x[w];
    return nz == 0;
}

bool XdemSampler::law_has(ThreadState& T, int kind, const uint64_t* off, const uint64_t* d, const uint64_t* c) {
    // (d, c) in off + span(coins)? (after law_dim)
    if (T.lx.size() < (size_t)WO_ + 1) T.lx.resize((size_t)WO_ + 1);
    uint64_t* x = T.lx.data();
    if (kind == 3) {   // kind 1's rule in CW_ words
        const int CW = CW_, rD = rho_ - rhoL_;
        uint64_t* sD = T.lrw.data();
        uint64_t* r = sD + CW;
        if (!beta_d_coords_w(T, off, d, sD)) return false;
        for (int w = 0; w < WO_; ++w) x[w] = c[w] ^ off[WD_ + w];
        std::fill(r, r + CW, 0ull);
        const uint64_t* KB = T.lktW.data();
        for (int u = 0; u < CW; ++u)
            for (uint64_t z = sD[u]; z; z &= z - 1) {
                const int j = u * 64 + __builtin_ctzll(z);
                const uint64_t* b = betaO_.data() + (size_t)j * WO_;
                for (int w = 0; w < WO_; ++w) x[w] ^= b[w];
                const uint64_t* k = KB + (size_t)j * CW;
                for (int q = 0; q < CW; ++q) r[q] ^= k[q];
            }
        for (int j = 0; j < rhoL_; ++j) {
            const int p = pL_[(size_t)j];
            if ((x[p >> 6] >> (p & 63)) & 1ull) {
                const uint64_t* b = bLo_.data() + (size_t)j * WO_;
                for (int w = 0; w < WO_; ++w) x[w] ^= b[w];
                const uint64_t* k = KB + (size_t)(rD + j) * CW;
                for (int q = 0; q < CW; ++q) r[q] ^= k[q];
            }
        }
        uint64_t nz = 0;
        for (int w = 0; w < WO_; ++w) nz |= x[w];
        for (int q = 0; q < CW; ++q) nz |= r[q];
        return nz == 0;
    }
    if (kind == 1) {   // the beta coordinates of (d, c) ^ off (sD from d, sL from the rest), then in the coin span
        bool ok;
        const uint64_t sD = beta_d_coords(T, off, d, ok);
        if (!ok) return false;
        for (int w = 0; w < WO_; ++w) x[w] = c[w] ^ off[WD_ + w];
        for (uint64_t z = sD; z; z &= z - 1) {
            const uint64_t* b = betaO_.data() + (size_t)__builtin_ctzll(z) * WO_;
            for (int w = 0; w < WO_; ++w) x[w] ^= b[w];
        }
        uint64_t r = 0;
        for (uint64_t z = sD; z; z &= z - 1) r ^= T.lkt[__builtin_ctzll(z)];
        const int rD = rho_ - rhoL_;
        for (int j = 0; j < rhoL_; ++j) {
            const int p = pL_[(size_t)j];
            if ((x[p >> 6] >> (p & 63)) & 1ull) {
                const uint64_t* b = bLo_.data() + (size_t)j * WO_;
                for (int w = 0; w < WO_; ++w) x[w] ^= b[w];
                r ^= T.lkt[rD + j];
            }
        }
        uint64_t nz = 0;
        for (int w = 0; w < WO_; ++w) nz |= x[w];
        return nz == 0 && r == 0;
    }
    if (!law_given(T, kind, off, d, x)) return false;
    for (int w = 0; w < WO_; ++w) x[w] ^= c[w];
    return law_in_c(T, kind, x);
}

// eta^> and tau_K of E^_< by the cocycle restricted to the late parts (SPEC §4.4 step 1). Under §4.4's availability
// condition no line >= tc rotates, so tau_K is read by no later line: it is computed for the export only.
// compose_ext's bit-sliced form: each line's late exponents as word groups (kl_), added to two planes (k_lo_, k_hi_)
// negated where the sign register (the earlier lines' tau on the rotated axes, from their xa_ records) is set; one step
// per axis word. The late axes are rotated, so the register holds every sign a late exponent reads.
void XdemSampler::r2b_k(const int32_t* h, size_t nh, std::vector<std::pair<int, int>>& eta_late,
                        std::vector<uint64_t>* tau_k, int mut) const {
    r2b_k_scratch(h, nh, eta_late, tau_k, mut, k_lo_, k_hi_, k_sg_, k_dm_);
}

void XdemSampler::r2b_k_scratch(const int32_t* h, size_t nh, std::vector<std::pair<int, int>>& eta_late,
                                std::vector<uint64_t>* tau_k, int mut, std::vector<uint64_t>& klo,
                                std::vector<uint64_t>& khi, std::vector<uint64_t>& ksg,
                                std::vector<uint64_t>& kdm) const {
    eta_late.clear();
    if (klo.size() != (size_t)WA_) {
        klo.assign((size_t)WA_, 0);
        khi.assign((size_t)WA_, 0);
        ksg.assign((size_t)WA_, 0);
        kdm.assign((size_t)(WA_ + 63) / 64, 0);
    }
    uint64_t* lo = klo.data();
    uint64_t* hi = khi.data();
    uint64_t* sg = ksg.data();
    uint64_t* dm = kdm.data();
    const uint64_t* xa = xa_.data();
    auto add = [&](uint64_t w, uint64_t e0, uint64_t e1) {
        const uint64_t sgn = mut == kXdemMutNoCocycle ? 0ull : sg[w];   // MUTANT 4: no cocycle sign
        e1 ^= e0 & sgn;
        const uint64_t c = lo[w] & e0;
        lo[w] ^= e0;
        hi[w] ^= e1 ^ c;
        dm[w >> 6] |= 1ull << (w & 63);
    };
    const uint64_t* prev = nullptr;   // the last line's record, its tau not yet in the register
    for (size_t j = 0; j < nh; ++j) {
        const size_t id = (size_t)h[j];
        if (prev) {
            const uint64_t* q = prev + 1 + 3 * (prev[0] & 0xffffffffu);
            for (uint64_t k = 0; k < (prev[0] >> 32); ++k, q += 2) sg[q[0]] ^= q[1];
            prev = nullptr;
        }
        if (mut == kXdemMutEarlyLate) {   // MUTANT 1 (E^< too): the total (E^< + E^>) mod 4 from xa_ (see r2b_k's doc)
            if (const uint32_t xo = xo_of_[id]) {
                const uint64_t* g = xa + xo;
                const uint64_t ng = *g++ & 0xffffffffu;
                for (uint64_t k = 0; k < ng; ++k, g += 3) add(g[0], g[1], g[2]);
            }
        } else if (const uint32_t ko = kl_of_[id]) {
            const uint64_t* g = &kl_[ko];
            const uint64_t ng = *g++;
            for (uint64_t k = 0; k < ng; ++k, g += 3) add(g[0], g[1], g[2]);
        }
        if (xo_of_[id]) prev = xa + xo_of_[id];
    }
    for (size_t j = 0; j + 1 < nh; ++j) {   // clear the register (the last line's tau was never applied)
        const uint32_t xo = xo_of_[(size_t)h[j]];
        if (!xo) continue;
        const uint64_t* q = xa + xo;
        const uint64_t* tt = q + 1 + 3 * (q[0] & 0xffffffffu);
        for (uint64_t k = 0; k < (q[0] >> 32); ++k, tt += 2) sg[tt[0]] = 0;
    }
    for (int di = 0; di * 64 < WA_; ++di) {   // drain the planes, axes ascending
        for (uint64_t z = dm[di]; z; z &= z - 1) {
            const int w = di * 64 + __builtin_ctzll(z);
            for (uint64_t y = lo[w] | hi[w]; y; y &= y - 1) {
                const int b = __builtin_ctzll(y);
                eta_late.emplace_back(w * 64 + b, (int)(((hi[w] >> b) & 1ull) << 1 | ((lo[w] >> b) & 1ull)));
            }
            lo[w] = hi[w] = 0;
        }
        dm[di] = 0;
    }
    if (tau_k) {   // the export: tau_K on the late axes, from the full tau
        std::vector<uint64_t> tau((size_t)WA_, 0);
        for (size_t j = 0; j < nh; ++j)
            for (uint64_t k = tau_full_off_[(size_t)h[j]]; k < tau_full_off_[(size_t)h[j] + 1]; ++k)
                tau[(size_t)tau_full_[k] >> 6] ^= 1ull << (tau_full_[k] & 63);
        tau_k->assign((size_t)WA_, 0);
        for (int a : late_axes_)
            if ((tau[(size_t)a >> 6] >> (a & 63)) & 1ull) (*tau_k)[(size_t)a >> 6] |= 1ull << (a & 63);
    }
}

namespace {
// law_list's fast-path memo: hash slots (a power of two), entries before it is cleared, and the bypass rule (after
// kLawMemoProbe lookups of a call, fewer than kLawMemoMinHits hits turn the memo off for the rest of the call)
constexpr size_t kLawMemoSlots = 8192;
constexpr size_t kLawMemoCap = 4096;
constexpr uint64_t kLawMemoProbe = 4096;
constexpr uint64_t kLawMemoMinHits = 1024;
static_assert(kLawMemoCap < kLawMemoSlots, "the open-addressing table needs a free slot");
}  // namespace

int XdemSampler::law_list(ThreadState& T, const int32_t* ids, size_t n, size_t at, const std::vector<uint64_t>& kE,
                          uint64_t* row, int* entry_out) {
    // compose_ext's cocycle (SPEC §1.2) over the extended lines of ids, with K (no tau) between ids[at - 1] and
    // ids[at]: K's rotation is negated where the register (tau of the lines before it) is set, as any later line's
    uint64_t* lo = T.plo.data();
    uint64_t* hi = T.phi.data();
    uint64_t* dm = T.pdirty.data();
    uint64_t* sg = T.sgn.data();
    const uint64_t* xa = xa_.data();
    const uint64_t* prev = nullptr;   // the last composed line, its tau not yet in the register
    bool any = false;
    auto add = [&](const uint64_t* g, uint64_t ng) {
        for (uint64_t k = 0; k < ng; ++k, g += 3) {
            const uint64_t w = g[0], e0 = g[1], e1 = g[2] ^ (g[1] & sg[w]);
            const uint64_t c = lo[w] & e0;
            lo[w] ^= e0;
            hi[w] ^= e1 ^ c;
            dm[w >> 6] |= 1ull << (w & 63);
        }
        any = true;
    };
    auto flush = [&]() {
        if (!prev) return;
        const uint64_t* t = prev + 1 + 3 * (prev[0] & 0xffffffffu);
        for (uint64_t k = 0; k < (prev[0] >> 32); ++k, t += 2) sg[t[0]] ^= t[1];
        prev = nullptr;
    };
    const uint64_t nK = kE.size() / 3;
    for (size_t j = 0; j <= n; ++j) {
        if (j == at && nK) {
            flush();
            add(kE.data(), nK);
        }
        if (j == n) break;
        const uint32_t xo = xo_of_[(size_t)ids[j]];
        if (!xo) continue;
        const uint64_t* r = xa + xo;
        flush();
        add(r + 1, r[0] & 0xffffffffu);
        prev = r;
    }
    // clear the register: every set bit lies in a word some extended line's tau entry names
    for (size_t j = 0; j < n; ++j) {
        const uint32_t xo = xo_of_[(size_t)ids[j]];
        if (!xo) continue;
        const uint64_t* q = xa + xo;
        const uint64_t* t = q + 1 + 3 * (q[0] & 0xffffffffu);
        for (uint64_t k = 0; k < (q[0] >> 32); ++k, t += 2) sg[t[0]] = 0;
    }
    if (!any) return 0;   // no rotation and no K: a point law (the row is the flips)
    if (!fast_ || T.mbypass) return law_row(T, row, entry_out);
    // fast path: the memo (offset = flips ^ g(eta), Kt(eta)); R words of Kt per entry: rho (one word each) or rho CW_
    // (the multi-word law's beta-coordinate kernel words)
    const int WA = WA_, WF = WF_, R = CW_ ? rho_ * CW_ : rho_, WK = 2 * WA_;
    uint64_t* lkt = CW_ ? T.lktW.data() : T.lkt;
    if (T.mhits + T.mmiss == kLawMemoProbe && T.mhits < kLawMemoMinHits) {
        T.mbypass = true;
        return law_row(T, row, entry_out);
    }
    if (T.mtab.empty()) {
        T.mtab.assign(kLawMemoSlots, -1);
        T.mmask = kLawMemoSlots - 1;
    }
    T.mtmp.resize((size_t)(WK + WF));
    uint64_t* key = T.mtmp.data();
    std::copy(lo, lo + WA, key);
    std::copy(hi, hi + WA, key + WA);
    uint64_t h = hash_words(key, WK) & T.mmask;
    for (int32_t e; (e = T.mtab[h]) >= 0; h = (h + 1) & T.mmask)
        if (std::memcmp(&T.mkey[(size_t)e * WK], key, sizeof(uint64_t) * (size_t)WK) == 0) {
            ++T.mhits;
            for (int di = 0; di * 64 < WA; ++di) {   // drain the planes (post_fast's contract)
                for (uint64_t z = dm[di]; z; z &= z - 1) {
                    const int w = di * 64 + __builtin_ctzll(z);
                    lo[w] = hi[w] = 0;
                }
                dm[di] = 0;
            }
            const uint64_t* g = T.mg.data() + (size_t)e * WF;
            for (int w = 0; w < WF; ++w) row[w] ^= g[w];
            if (T.l_memo_id != e) {
                if (!CW_) {
                    std::copy(T.mkt.data() + (size_t)e * R, T.mkt.data() + (size_t)e * R + R, lkt);
                    if ((size_t)e < T.m_lech_ok.size() && T.m_lech_ok[(size_t)e] != 0) {
                        const size_t off = T.m_lech_off[(size_t)e];
                        const int np = (int)T.m_lech_np[(size_t)e];
                        T.l_ech_pmask = T.m_lech_pmask[(size_t)e];
                        std::copy(T.m_lech_pv.data() + off, T.m_lech_pv.data() + off + np, T.l_ech_pv);
                        std::copy(T.m_lech_pc.data() + off, T.m_lech_pc.data() + off + np, T.l_ech_pc);
                        for (int k = 0; k < np; ++k) T.l_ech_pidx[__builtin_ctzll(T.l_ech_pv[k])] = k;
                        T.l_ech_ok = true;
                    } else {
                        T.l_ech_ok = false;
                    }
                } else {
                    if (T.mkind[(size_t)e] == 3) {   // rows of kw words (the kernel's nker bits), the rest 0
                        const size_t kw = (size_t)T.mkw[(size_t)e], CW = (size_t)CW_;
                        const uint64_t* src = T.mkt.data() + T.mko[(size_t)e];
                        for (int j = 0; j < rho_; ++j) {
                            uint64_t* dst = lkt + (size_t)j * CW;
                            std::copy(src + (size_t)j * kw, src + (size_t)(j + 1) * kw, dst);
                            std::fill(dst + kw, dst + CW, 0ull);
                        }
                    }
                    T.l_ech_w_valid = false;
                }
                T.l_memo_id = e;
            }
            T.lnpv = T.mnpv[(size_t)e];
            T.lnpvD = T.mnpvD[(size_t)e];
            return T.mkind[(size_t)e];
        }
    ++T.mmiss;
    if (T.mkind.size() >= kLawMemoCap) {   // full: clear (bounded memory)
        std::fill(T.mtab.begin(), T.mtab.end(), -1);
        T.mkey.clear();
        T.mg.clear();
        T.mkt.clear();
        T.mko.clear();
        T.mkw.clear();
        T.mnpv.clear();
        T.mnpvD.clear();
        T.mkind.clear();
        T.m_lech_ok.clear();
        T.m_lech_np.clear();
        T.m_lech_pmask.clear();
        T.m_lech_off.clear();
        T.m_lech_pv.clear();
        T.m_lech_pc.clear();
        T.l_memo_id = -1;
        T.l_ech_ok = false;
        T.l_ech_w_valid = false;
        h = hash_words(key, WK) & T.mmask;
    }
    // post_fast can throw (an internal check): every memo array is appended only after it returns
    std::copy(row, row + WF, key + WK);   // the flips
    const int kind = law_row(T, row, entry_out);
    const int e = (int)T.mkind.size();
    T.mkey.insert(T.mkey.end(), key, key + WK);
    for (int w = 0; w < WF; ++w) T.mg.push_back(key[WK + w] ^ row[w]);   // g = offset ^ flips
    if (!CW_) {
        T.mkt.insert(T.mkt.end(), lkt, lkt + R);
        T.m_lech_ok.push_back(0);
        T.m_lech_np.push_back(0);
        T.m_lech_pmask.push_back(0);
        T.m_lech_off.push_back(0);
    } else {   // multi-word: only the kernel's ceil(nker / 64) words per row (kind 3; kind 0 needs none)
        const size_t kw = kind == 3 ? ((size_t)T.lnk + 63) / 64 : 0, CW = (size_t)CW_;
        T.mko.push_back(T.mkt.size());
        T.mkw.push_back((int32_t)kw);
        for (int j = 0; j < rho_ && kw; ++j)
            T.mkt.insert(T.mkt.end(), lkt + (size_t)j * CW, lkt + (size_t)j * CW + kw);
    }
    T.mnpv.push_back(T.lnpv);
    T.mnpvD.push_back(T.lnpvD);
    T.mkind.push_back((int8_t)kind);
    T.mtab[h] = e;
    T.l_memo_id = e;
    return kind;
}

namespace {
// a CSR (off[shots + 1], ids[n]) of line ids, checked: off[0] = 0, non-decreasing, off[shots] = n, ids in [0, L)
void check_lines_csr(const char* who, const char* what, size_t shots, const int64_t* off, const int32_t* ids, size_t n,
                     size_t L) {
    const std::string w = std::string(who) + ": " + what;
    if (!off) throw std::invalid_argument(w + " offsets missing");
    if (off[0] != 0) throw std::invalid_argument(w + " offsets must start at 0");
    bool dec = false;
    for (size_t s = 0; s < shots; ++s) dec |= off[s + 1] < off[s];
    if (dec)
        for (size_t s = 0; s < shots; ++s)
            if (off[s + 1] < off[s]) throw std::invalid_argument(w + " offsets decrease at shot " + std::to_string(s));
    if ((uint64_t)off[shots] != (uint64_t)n)
        throw std::invalid_argument(w + " offsets end at " + std::to_string(off[shots]) + " but there are " +
                                    std::to_string(n) + " ids");
    bool bad = false;
    for (size_t i = 0; i < n; ++i) bad |= (uint32_t)ids[i] >= (uint64_t)L;   // a negative id wraps above L
    if (!bad) return;
    for (size_t s = 0; s < shots; ++s)
        for (int64_t i = off[s]; i < off[s + 1]; ++i)
            if (ids[i] < 0 || (size_t)ids[i] >= L)
                throw std::out_of_range(w + " line id " + std::to_string(ids[i]) + " at shot " + std::to_string(s) +
                                        " is outside [0, num_lines = " + std::to_string(L) + ")");
}

// ids[0, n) in file order with pairs cancelled (SPEC §1.2): an ascending list (a fired list) is read in place, any
// other is sorted and cancelled into buf. Returns the list, its length in len.
const int32_t* canon_view(const int32_t* ids, int64_t n, std::vector<int32_t>& buf, size_t& len) {
    bool asc = true;
    for (int64_t i = 1; i < n; ++i) asc &= ids[i - 1] < ids[i];
    if (asc) {
        len = (size_t)n;
        return ids;
    }
    buf.assign(ids, ids + n);
    std::sort(buf.begin(), buf.end());
    size_t k = 0;
    for (int32_t id : buf) {
        if (k && buf[k - 1] == id) --k;
        else buf[k++] = id;
    }
    buf.resize(k);
    len = k;
    return buf.data();
}

// the extended lines of a and b (in order) are the same: their composites are equal
bool same_ext(const int32_t* a, size_t na, const int32_t* b, size_t nb, const std::vector<uint32_t>& xo_of) {
    size_t i = 0, j = 0;
    for (;;) {
        while (i < na && !xo_of[(size_t)a[i]]) ++i;
        while (j < nb && !xo_of[(size_t)b[j]]) ++j;
        if (i == na || j == nb) return i == na && j == nb;
        if (a[i] != b[j]) return false;
        ++i;
        ++j;
    }
}
}  // namespace

void XdemSampler::score_lines(size_t shots, const uint8_t* dets, const int64_t* foff, const int32_t* fids,
                              size_t nfids, const int64_t* hoff, const int32_t* hids, size_t nhids, double* out,
                              const XdemLinesOptions& opt, int8_t* action, uint8_t* cbits, int threads) {
    require_full_mode("XdemSampler.score_lines");
    if (threads < 1) throw std::invalid_argument("XdemSampler.score_lines: threads must be >= 1");
    std::lock_guard<std::mutex> lk(mu_);
    score_lines_locked(shots, dets, foff, fids, nfids, hoff, hids, nhids, out, opt, action, cbits, true, threads);
}

void XdemSampler::score_lines_locked(size_t shots, const uint8_t* dets, const int64_t* foff, const int32_t* fids,
                                     size_t nfids, const int64_t* hoff, const int32_t* hids, size_t nhids, double* out,
                                     const XdemLinesOptions& opt, int8_t* action, uint8_t* cbits, bool count,
                                     int threads) {
    const bool r2b = opt.corr == Correction::R2b;
    if (r2b && !r2b_.first)
        throw XdemFileError("score(lines=, correction=\"r2b\"): the file is not in canonical single-stage form at t_c: " +
                            r2b_.second + "; pass correction=\"optimal\" or \"none\"");
    check_lines_csr("XdemSampler.score_lines", "fired", shots, foff, fids, nfids, L_);
    check_lines_csr("XdemSampler.score_lines", "hypothesis", shots, hoff, hids, nhids, L_);
    if (opt.corr == Correction::Optimal) {
        score_optimal(shots, dets, foff, fids, hoff, hids, out, nullptr, threads);
        return;
    }
    const int nt = (threads > 1 && shots >= 512)
                       ? (int)std::min<size_t>((size_t)threads, std::max<size_t>(1, shots / 256))
                       : 1;
    uint64_t n_app = 0, n_wh = 0, n_coin = 0, n_out = 0;
    if (nt <= 1) {
        score_lines_range(slot(0), 0, shots, dets, foff, fids, hoff, hids, out, opt, action, cbits, n_app, n_wh,
                          n_coin, n_out);
    } else {
        for (int t = 0; t < nt; ++t) (void)slot(t);
        std::vector<uint64_t> v_app((size_t)nt, 0), v_wh((size_t)nt, 0), v_coin((size_t)nt, 0), v_out((size_t)nt, 0);
        std::vector<std::exception_ptr> errs((size_t)nt);
        if (!pool_) pool_ = std::make_unique<WorkerPool>();
        pool_->execute(nt, [&](int tid) {
            const size_t s0 = (shots * (size_t)tid) / (size_t)nt;
            const size_t s1 = (shots * (size_t)(tid + 1)) / (size_t)nt;
            try {
                score_lines_range(*ts_[(size_t)tid], s0, s1, dets, foff, fids, hoff, hids, out, opt, action, cbits,
                                  v_app[(size_t)tid], v_wh[(size_t)tid], v_coin[(size_t)tid], v_out[(size_t)tid]);
            } catch (...) {
                errs[(size_t)tid] = std::current_exception();
            }
        });
        for (int t = 0; t < nt; ++t)
            if (errs[(size_t)t]) std::rethrow_exception(errs[(size_t)t]);
        for (int t = 0; t < nt; ++t) {
            n_app += v_app[(size_t)t];
            n_wh += v_wh[(size_t)t];
            n_coin += v_coin[(size_t)t];
            n_out += v_out[(size_t)t];
        }
    }
    if (!count) return;
    lines_shots_ += shots;
    lines_applied_ += n_app;
    lines_withheld_ += n_wh;
    lines_coin_after_ += n_coin;
    lines_outside_ += n_out;
}

void XdemSampler::score_lines_range(ThreadState& T, size_t s0, size_t s1, const uint8_t* dets, const int64_t* foff,
                                    const int32_t* fids, const int64_t* hoff, const int32_t* hids, double* out,
                                    const XdemLinesOptions& opt, int8_t* action, uint8_t* cbits, uint64_t& n_app,
                                    uint64_t& n_wh, uint64_t& n_coin, uint64_t& n_out) {
    const bool r2b = opt.corr == Correction::R2b;
    T.mhits = T.mmiss = 0;
    T.mbypass = false;
    T.l_memo_id = -1;
    T.l_ech_ok = false;
    T.l_ech_w_valid = false;
    const int64_t tc = opt.mut == kXdemMutTcMinus1 ? std::max<int64_t>(F_.tc - 1, 0) : F_.tc;   // MUTANT 5
    const size_t W = (size_t)W_, nbD = nbD_;
    const int WD = WD_, WO = WO_;
    // rh: h's flips; r0 / r1: L0's / L1's rows (offset after the law); ra: the corrected shot's row; dw: d; c: the
    // prediction; x: law_given's output
    std::vector<uint64_t> rh(W + 1), r0(W + 1), r1(W + 1), ra(W + 1), dw((size_t)WD + 1, 0), c((size_t)WO + 1),
        x((size_t)WO + 1);
    std::vector<int32_t> hbuf, tbuf;
    std::vector<std::pair<int, int>> eta;
    std::vector<uint64_t> kE, none, sktW;   // sktW: L1's multi-word law scratch while L0 is computed
    const uint64_t dlast = (D_ & 63) ? (1ull << (D_ & 63)) - 1 : ~0ull;
    const uint8_t blast = (D_ & 7) ? (uint8_t)((1u << (D_ & 7)) - 1) : (uint8_t)0xff;
    auto flips = [&](const int32_t* ids, size_t n, uint64_t* row) {
        std::fill(row, row + W, 0ull);
        for (size_t j = 0; j < n; ++j)
            for (uint64_t t = loff_[(size_t)ids[j]]; t < loff_[(size_t)ids[j] + 1]; ++t) row[lent_[t].word] ^= lent_[t].mask;
    };
    auto below = [&](const int32_t* ids, size_t n) {   // the number of ids < tc (ids ascending)
        return (size_t)(std::lower_bound(ids, ids + n, (int64_t)tc, [](int32_t a, int64_t b) { return (int64_t)a < b; }) -
                        ids);
    };
    // T needs the law path when one of its lines is extended; h also when a line carries any rotation field (an
    // E^< + E^> = 0 line with no tau on a rotated axis is not extended, yet its late exponent enters eta^>)
    auto t_ext = [&](const int32_t* ids, size_t n) {
        for (size_t j = 0; j < n; ++j)
            if (xo_of_[(size_t)ids[j]]) return true;
        return false;
    };
    auto h_rot = [&](const int32_t* ids, size_t n) {
        for (size_t j = 0; j < n; ++j) {
            const size_t i = (size_t)ids[j];
            if (xo_of_[i] || late_off_[i + 1] > late_off_[i] || early_off_[i + 1] > early_off_[i]) return true;
        }
        return false;
    };
    auto put_c = [&](size_t s, const uint64_t* cv) {
        if (cbits)
            for (int o = 0; o < O_; ++o)
                cbits[s * (size_t)O_ + (size_t)o] = (uint8_t)((cv[(size_t)o >> 6] >> (o & 63)) & 1ull);
    };
    n_app = n_wh = n_coin = n_out = 0;
    for (size_t s = s0; s < s1; ++s) {
        if (hoff[s + 1] == hoff[s] && foff[s + 1] == foff[s]) {
            // nothing fired, nothing hypothesised: both laws are the point 0, c = 0, pass = [d = 0]
            const uint8_t* db = dets + s * nbD;
            uint8_t acc = 0;
            for (size_t b = 0; b + 1 < nbD; ++b) acc |= db[b];
            if (nbD) acc |= db[nbD - 1] & blast;
            out[s] = acc ? 0.0 : 1.0;
            n_out += acc != 0;
            if (action) action[s] = kLinesNone;
            if (cbits) std::fill(cbits + s * (size_t)O_, cbits + (s + 1) * (size_t)O_, (uint8_t)0);
            continue;
        }
        size_t nh, nt;
        const int32_t* hv = canon_view(hids + hoff[s], hoff[s + 1] - hoff[s], hbuf, nh);
        const int32_t* tv = canon_view(fids + foff[s], foff[s + 1] - foff[s], tbuf, nt);
        if (nbD) {
            std::memcpy(dw.data(), dets + s * nbD, nbD);
            dw[(size_t)WD - 1] &= dlast;
        }
        flips(hv, nh, rh.data());
        if (!h_rot(hv, nh) && !t_ext(tv, nt)) {
            // no rotation in h, no extended line in T: both laws are points (offsets f_h, f_T); no K. c = f_h|_O
            // (L0's definite value when d = f_h|_D, the fallback otherwise); pass = [(d, c) = f_T]
            flips(tv, nt, ra.data());
            bool inh = true, ok = true;
            for (int w = 0; w < WD; ++w) {
                inh = inh && rh[(size_t)w] == dw[(size_t)w];
                ok = ok && ra[(size_t)w] == dw[(size_t)w];
            }
            for (int w = 0; w < WO; ++w) ok = ok && ra[(size_t)(WD + w)] == rh[(size_t)(WD + w)];
            n_out += !inh;
            out[s] = ok ? 1.0 : 0.0;
            if (action) action[s] = kLinesNone;
            put_c(s, rh.data() + WD);
            continue;
        }
        // the laws: L0 = law(h), L1 = law(h with K); a law's prediction is its definite value at d (dim C = 0 and d in
        // its detector support), else f_h|_O
        auto fh = [&]() { std::copy(rh.begin() + WD, rh.begin() + WD + WO, c.begin()); };
        int kind0 = 0, e0 = -1, k0 = 0, kind1 = 0, e1 = -1, k1 = 0;
        bool in0 = false;
        auto law0 = [&]() {
            std::copy(rh.begin(), rh.end(), r0.begin());
            kind0 = law_list(T, hv, nh, nh, none, r0.data(), &e0);
            k0 = law_dim(T, kind0, e0);
            in0 = law_given(T, kind0, r0.data(), dw.data(), x.data());
        };
        size_t nlt = 0;
        eta.clear();
        if (r2b) {
            nlt = below(hv, nh);
            r2b_k_scratch(hv, nlt, eta, nullptr, opt.mut, T.k_lo, T.k_hi, T.k_sg, T.k_dm);
        }
        int8_t act = kLinesNone;
        int live = 0;   // the law whose scratch is live: 0 = L0, 1 = L1, -1 = neither
        if (eta.empty()) {   // "none", or no late exponent: L0 alone
            law0();
            n_out += !in0;
            if (k0 == 0 && in0 && opt.mut != kXdemMutXorFlips) std::copy(x.begin(), x.begin() + WO, c.begin());
            else fh();
        } else {
            kE.clear();
            for (const auto& [a, e] : eta) {   // K's exponent groups (w, odd bits, 2-bits), words ascending
                if (kE.empty() || kE[kE.size() - 3] != (uint64_t)(a >> 6)) kE.insert(kE.end(), {(uint64_t)(a >> 6), 0, 0});
                kE[kE.size() - 2] |= (uint64_t)(e & 1) << (a & 63);
                kE[kE.size() - 1] |= (uint64_t)((e >> 1) & 1) << (a & 63);
            }
            auto law1 = [&]() {
                std::copy(rh.begin(), rh.end(), r1.begin());
                kind1 = law_list(T, hv, nh, nlt, kE, r1.data(), &e1);
                k1 = law_dim(T, kind1, e1);
            };
            if (opt.mut == kXdemMutEarlyLate || opt.mut == kXdemMutTcMinus1) {
                // these levers put axes with detectors into K: SPEC §4.4's order, L0 then L1
                law0();
                n_out += !in0;
                if (k0 == 0 && in0 && opt.mut != kXdemMutXorFlips) std::copy(x.begin(), x.begin() + WO, c.begin());
                else fh();
                law1();
                live = 1;
                if (k1 <= k0) {
                    act = kLinesApplied;
                    const bool in1 = law_given(T, kind1, r1.data(), dw.data(), x.data());
                    if (k1 == 0 && in1) std::copy(x.begin(), x.begin() + WO, c.begin());
                    else fh();
                } else {
                    act = kLinesWithheld;
                }
            } else {
                // L1 first. K is a rotation about late axes, none of which has a detector in its img (§4.4's
                // availability), so K commutes with every detector parity's X: L0 and L1 have the same detector
                // marginal, and L1's detector support is L0's (lines_outside). k1 = 0 is applied whatever k0 is, so L0
                // is computed only when k1 > 0; then a prediction is definite only for a withheld K (k0 < k1 there).
                law1();
                const bool in1 = law_given(T, kind1, r1.data(), dw.data(), x.data());
                n_out += !in1;
                live = 1;
                if (k1 == 0) {
                    act = kLinesApplied;
                    if (in1 && opt.mut != kXdemMutXorFlips) std::copy(x.begin(), x.begin() + WO, c.begin());
                    else fh();
                } else {
                    uint64_t skt[64];
                    const int snpv = T.lnpv, snpvD = T.lnpvD;
                    if (kind1 == 1) std::copy(T.lkt, T.lkt + rho_, skt);
                    if (kind1 == 3) sktW.assign(T.lktW.begin(), T.lktW.end());
                    law0();
                    if (k1 <= k0 || opt.mut == kXdemMutNoGuard) {   // MUTANT 2: no guard
                        act = kLinesApplied;
                        fh();
                        // L1's scratch back (fast path); a general-path entry may be gone after L0's lookup
                        if (kind1 == 1 || kind1 == 3) {
                            if (kind1 == 1) std::copy(skt, skt + rho_, T.lkt);
                            else std::copy(sktW.begin(), sktW.end(), T.lktW.begin());
                            T.lnpv = snpv;
                            T.lnpvD = snpvD;
                            T.l_memo_id = -1;
                            T.l_ech_ok = false;
                            T.l_ech_w_valid = false;
                        }
                        live = kind1 == 2 ? -1 : 1;
                    } else {
                        act = kLinesWithheld;
                        if (k0 == 0 && in0 && opt.mut != kXdemMutXorFlips) std::copy(x.begin(), x.begin() + WO, c.begin());
                        else fh();
                        live = 0;
                    }
                }
            }
        }
        // the corrected shot: T's lines with K (if applied); the live law serves when it is the same composite
        // (offset = the law's offset + the flip difference)
        const bool withK = act == kLinesApplied;
        flips(tv, nt, ra.data());
        int kinda, ea = -1, kc;
        if (live == (withK ? 1 : 0) && same_ext(tv, nt, hv, nh, xo_of_)) {
            const uint64_t* lr = live == 1 ? r1.data() : r0.data();
            for (size_t w = 0; w < W; ++w) ra[w] ^= lr[w] ^ rh[w];
            kinda = live == 1 ? kind1 : kind0;
            ea = live == 1 ? e1 : e0;
            kc = live == 1 ? k1 : k0;
        } else {
            kinda = law_list(T, tv, nt, withK ? below(tv, nt) : nt, withK ? kE : none, ra.data(), &ea);
            kc = law_dim(T, kinda, ea);
        }
        const bool in = law_has(T, kinda, ra.data(), dw.data(), c.data());
        out[s] = in ? (kc ? std::ldexp(1.0, -kc) : 1.0) : 0.0;
        n_app += act == kLinesApplied;
        n_wh += act == kLinesWithheld;
        n_coin += kc > 0;
        if (action) action[s] = act;
        put_c(s, c.data());
    }
}

// ---- the optimal correction K (Task 8; SPEC §4.2, §4.3, §4.6, §4.7)

namespace {
// File layout (detector d = bit d, observable o = bit D + o; nin words) -> the internal layout (observable o = bit
// 64 WD + o; WF words)
void file_to_internal(const uint64_t* in, size_t nin, int D, int WD, uint64_t* out, int WF) {
    std::fill(out, out + WF, 0ull);
    for (size_t wi = 0; wi < nin; ++wi)
        for (uint64_t x = in[wi]; x; x &= x - 1) {
            const long long j = 64LL * (long long)wi + __builtin_ctzll(x);
            const long long k = j < D ? j : 64LL * WD + (j - D);
            out[k >> 6] |= 1ull << (k & 63);
        }
}
inline bool bit_at(const uint64_t* w, long long j) { return (w[j >> 6] >> (j & 63)) & 1ull; }
inline int parity_and(const uint64_t* a, const uint64_t* b, int n) {
    int p = 0;
    for (int i = 0; i < n; ++i) p ^= __builtin_parityll(a[i] & b[i]);
    return p;
}
inline bool any_word(const uint64_t* a, size_t n) {
    uint64_t acc = 0;
    for (size_t i = 0; i < n; ++i) acc |= a[i];
    return acc != 0;
}
// x (n words) into a fully reduced echelon (rows of n words, pivot = the row's lowest bit, unique to it): false when
// x is dependent. x is destroyed.
bool echelon_insert(std::vector<uint64_t>& rows, std::vector<int>& piv, uint64_t* x, int n) {
    for (size_t i = 0; i < piv.size(); ++i)
        if (bit_at(x, piv[i]))
            for (int w = 0; w < n; ++w) x[w] ^= rows[i * (size_t)n + (size_t)w];
    int p = -1;
    for (int w = 0; w < n && p < 0; ++w)
        if (x[w]) p = w * 64 + __builtin_ctzll(x[w]);
    if (p < 0) return false;
    for (size_t i = 0; i < piv.size(); ++i)
        if (bit_at(&rows[i * (size_t)n], p))
            for (int w = 0; w < n; ++w) rows[i * (size_t)n + (size_t)w] ^= x[w];
    rows.insert(rows.end(), x, x + n);
    piv.push_back(p);
    return true;
}
}  // namespace

void XdemSampler::k_key(const int32_t* ids, size_t n, uint64_t* key) const {
    // compose_ext's cocycle (SPEC §1.2) over the extended lines of ids (file order) into key = [eta's odd plane | its
    // 2-plane | tau on the rotated axes], WA words each; the tau part is the sign register as it goes
    const size_t WA = (size_t)WA_;
    std::fill(key, key + 3 * WA, 0ull);
    uint64_t *lo = key, *hi = key + WA, *tau = key + 2 * WA;
    for (size_t j = 0; j < n; ++j) {
        const uint32_t xo = xo_of_[(size_t)ids[j]];
        if (!xo) continue;
        const uint64_t* r = &xa_[xo];
        const uint64_t* g = r + 1;
        for (uint64_t k = 0; k < (r[0] & 0xffffffffu); ++k, g += 3) {
            const uint64_t w = g[0], e0 = g[1], e1 = g[2] ^ (g[1] & tau[w]);
            const uint64_t c = lo[w] & e0;
            lo[w] ^= e0;
            hi[w] ^= e1 ^ c;
        }
        for (uint64_t k = 0; k < (r[0] >> 32); ++k, g += 2) tau[g[0]] ^= g[1];
    }
}

void XdemSampler::k_build(const uint64_t* key, KEntry& E, KScratch& X) const {
    const int D = D_, O = O_, WD = WD_, WF = WF_;
    const size_t A = (size_t)A_, nwK = words_for(F_.r), nwH = words_for(F_.m), WA = (size_t)WA_;
    // scratch: eta and colpos stay all 0 / -1 between calls (reset where set)
    if (X.eta.size() != A) X.eta.assign(A, 0);
    if (X.colpos.size() != (size_t)D) X.colpos.assign((size_t)D, -1);
    if (X.axB.size() != A) {   // the file axes' kappa / sigma / bhat, flat
        X.axK.assign(A * nwK, 0);
        X.axH.assign(A * nwH, 0);
        X.axB.assign(A, 0);
        for (size_t a = 0; a < A; ++a) {
            const Axis& x = F_.axes[a];
            std::copy(x.k.begin(), x.k.begin() + (long)std::min(x.k.size(), nwK), X.axK.begin() + (long)(a * nwK));
            for (int32_t h : x.hidden) X.axH[a * nwH + ((size_t)h >> 6)] ^= 1ull << (h & 63);
            X.axB[a] = (uint8_t)x.b;
        }
    }
    X.v.assign((size_t)WD + 1, 0);
    X.cmb.assign((size_t)WD + 1, 0);
    X.Pm.assign((size_t)WD + 1, 0);
    uint8_t* eta = X.eta.data();
    // 1. h's composite from its key (k_key): eta mod 4 per axis, tau on the rotated axes
    const uint64_t* tau = key + 2 * WA;
    E.eta.clear();
    X.od.clear();
    X.two.clear();
    for (size_t w = 0; w < WA; ++w)
        for (uint64_t y = key[w] | key[WA + w]; y; y &= y - 1) {
            const int b = __builtin_ctzll(y);
            const int a = (int)(w * 64) + b;
            const int e = (int)((key[w] >> b) & 1ull) | (int)((key[WA + w] >> b) & 1ull) << 1;
            eta[a] = (uint8_t)e;
            E.eta.emplace_back(a, e);
            if (e & 1) X.od.push_back(a);
            else X.two.push_back(a);   // e = 2 (the key holds nonzero exponents only)
        }
    auto img = [&](int a) { return &img_[(size_t)a * (size_t)WF]; };
    // 2. Omega = sum_{a in Od} iota_a iota_a^T, iota_a = img_a on the detectors: column j = XOR of iota_a over the a
    // with j in iota_a. Greedy pivots: the columns in detector order into an echelon keyed by each row's highest bit,
    // tracking the combination over the pivot detectors.
    X.cols.clear();
    X.colv.clear();
    for (int a : X.od) {
        const uint64_t* io = img(a);
        for (int w = 0; w < WD; ++w)
            for (uint64_t y = io[w]; y; y &= y - 1) {
                const int j = w * 64 + __builtin_ctzll(y);
                if (X.colpos[(size_t)j] < 0) {
                    X.colpos[(size_t)j] = (int)X.cols.size();
                    X.cols.push_back(j);
                    X.colv.resize(X.colv.size() + (size_t)WD, 0);
                }
                uint64_t* c = &X.colv[(size_t)X.colpos[(size_t)j] * (size_t)WD];
                for (int u = 0; u < WD; ++u) c[u] ^= io[u];
            }
    }
    std::sort(X.cols.begin(), X.cols.end());
    X.ev.clear();
    X.ec.clear();
    X.elead.clear();
    uint64_t* v = X.v.data();
    uint64_t* cmb = X.cmb.data();
    auto reduce = [&]() -> bool {   // v (with its combination cmb) reduced; true when it reaches 0
        for (;;) {
            const int hb = highest(v, WD);
            if (hb < 0) return true;
            size_t i = 0;
            while (i < X.elead.size() && X.elead[i] != hb) ++i;
            if (i == X.elead.size()) return false;
            for (int w = 0; w < WD; ++w) {
                v[w] ^= X.ev[i * (size_t)WD + (size_t)w];
                cmb[w] ^= X.ec[i * (size_t)WD + (size_t)w];
            }
        }
    };
    for (int j : X.cols) {
        const uint64_t* c = &X.colv[(size_t)X.colpos[(size_t)j] * (size_t)WD];
        std::copy(c, c + WD, v);
        std::fill(cmb, cmb + WD, 0ull);
        cmb[(size_t)j >> 6] |= 1ull << (j & 63);
        X.colpos[(size_t)j] = -1;
        if (reduce()) continue;   // dependent: not a pivot
        X.ev.insert(X.ev.end(), v, v + WD);
        X.ec.insert(X.ec.end(), cmb, cmb + WD);
        X.elead.push_back(highest(v, WD));
    }
    // 3. per observable k: t_k = XOR of iota_a over a in Od with img_a[L_k]; t_k = Omega P_k for the pivot set P_k, or
    // the readout is lossy. G_k = {L_k} + P_k, S_k = {a in Od : img_a . G_k = 1}, Phi_{S_k}, y_k, and eps's exponent
    // without f.G (§4.2): e0 = n2 + bhat_S + tau(S) + q / 2, q = sum_S eta + y (mod 4, even).
    E.rows.assign((size_t)O, KEntry::Row());
    E.P.clear();
    E.S.clear();
    E.Sw.clear();
    E.lossy = false;
    E.lmask.clear();
    E.lf_built = false;
    X.phiI.assign((size_t)O * (size_t)WF, 0);
    X.phiK.assign((size_t)O * nwK, 0);
    X.phiH.assign((size_t)O * nwH, 0);
    uint64_t* Pm = X.Pm.data();
    // one pass over Od's observable bits: t_k (O * WD words) and, per k, the a in Od with img_a[L_k] = 1 (a CSR,
    // ascending a: S_k when P_k is empty)
    X.tk.assign((size_t)O * (size_t)WD + 1, 0);
    X.lkoff.assign((size_t)O + 1, 0);
    for (int a : X.od)
        for (int w = WD; w < WF; ++w)
            for (uint64_t y = img(a)[w]; y; y &= y - 1) ++X.lkoff[(size_t)((w - WD) * 64 + __builtin_ctzll(y)) + 1];
    for (int k = 0; k < O; ++k) X.lkoff[(size_t)k + 1] += X.lkoff[(size_t)k];
    X.lk.resize((size_t)X.lkoff[(size_t)O]);
    X.lkpos.assign(X.lkoff.begin(), X.lkoff.end() - 1);
    for (int a : X.od) {
        const uint64_t* ia = img(a);
        for (int w = WD; w < WF; ++w)
            for (uint64_t y = ia[w]; y; y &= y - 1) {
                const int k = (w - WD) * 64 + __builtin_ctzll(y);
                X.lk[(size_t)X.lkpos[(size_t)k]++] = a;
                uint64_t* t = &X.tk[(size_t)k * (size_t)WD];
                for (int u = 0; u < WD; ++u) t[u] ^= ia[u];
            }
    }
    E.S.reserve(X.lk.size() + X.od.size());
    for (int k = 0; k < O; ++k) {
        KEntry::Row& R = E.rows[(size_t)k];
        R.p0 = R.p1 = (uint32_t)E.P.size();
        R.s0 = R.s1 = (uint32_t)E.S.size();
        R.w0 = R.w1 = (uint32_t)E.Sw.size();
        const long long L = 64LL * WD + k;
        std::copy(&X.tk[(size_t)k * (size_t)WD], &X.tk[(size_t)k * (size_t)WD] + WD, v);
        std::fill(cmb, cmb + WD, 0ull);
        if (!reduce()) {
            R.lossy = 1;
            E.lossy = true;
            if (E.lmask.empty()) E.lmask.assign((size_t)WO_ + 1, 0);
            E.lmask[(size_t)k >> 6] |= 1ull << (k & 63);
            continue;
        }
        std::copy(cmb, cmb + WD, Pm);
        for (int w = 0; w < WD; ++w)
            for (uint64_t y = Pm[w]; y; y &= y - 1) E.P.push_back(w * 64 + __builtin_ctzll(y));
        R.p1 = (uint32_t)E.P.size();
        auto inG = [&](int a) { return (int)bit_at(img(a), L) ^ parity_and(img(a), Pm, WD); };
        uint64_t* PI = &X.phiI[(size_t)k * (size_t)WF];
        uint64_t* PK = X.phiK.data() + (size_t)k * nwK;   // (data() + offset: nwK or nwH may be 0)
        uint64_t* PH = X.phiH.data() + (size_t)k * nwH;
        int bS = 0, tS = 0, qs = 0;
        const bool noP = R.p1 == R.p0;   // P_k empty: S_k = the a in Od with img_a[L_k] = 1
        const int* sl = noP ? X.lk.data() + X.lkoff[(size_t)k] : X.od.data();
        const size_t sn = noP ? (size_t)(X.lkoff[(size_t)k + 1] - X.lkoff[(size_t)k]) : X.od.size();
        for (size_t si = 0; si < sn; ++si) {
            const int a = sl[si];
            if (!noP && !inG(a)) continue;
            E.S.push_back(a);
            if (E.Sw.size() == R.w0 || E.Sw[E.Sw.size() - 2] != (uint64_t)(a >> 6))
                E.Sw.insert(E.Sw.end(), {(uint64_t)(a >> 6), 0});
            E.Sw.back() |= 1ull << (a & 63);
            const uint64_t* ia = img(a);
            for (int w = 0; w < WF; ++w) PI[w] ^= ia[w];
            const uint64_t* ka = X.axK.data() + (size_t)a * nwK;
            for (size_t w = 0; w < nwK; ++w) PK[w] ^= ka[w];
            const uint64_t* ha = X.axH.data() + (size_t)a * nwH;
            for (size_t w = 0; w < nwH; ++w) PH[w] ^= ha[w];
            bS ^= X.axB[(size_t)a];
            tS ^= (int)bit_at(tau, a);
            qs += eta[a];
        }
        R.s1 = (uint32_t)E.S.size();
        R.w1 = (uint32_t)E.Sw.size();
        if (any_word(PI, (size_t)WD)) {
            for (const auto& [a, e] : E.eta) eta[a] = 0;
            throw std::logic_error(
                "xdem optimal: rotated readout with a Z on a detector in the non-lossy case (LOOP §4(ii))");
        }
        R.y = (uint8_t)bit_at(PI, L);
        int n2 = 0;
        for (int a : X.two) n2 ^= inG(a);
        const int q = (qs + R.y) & 3;
        if (q & 1) {
            for (const auto& [a, e] : E.eta) eta[a] = 0;
            throw std::logic_error("xdem optimal: internal: q = sum_S eta + y is odd (the rotated readout's sign is not "
                                   "real; docs/xdem.md §4)");
        }
        R.e0 = (uint8_t)((n2 ^ bS ^ tS ^ (q >> 1)) & 1);
        R.ts = (uint8_t)tS;
    }
    for (const auto& [a, e] : E.eta) eta[a] = 0;
    // 4. K_diag's strings (step 5/6), per non-lossy k in order: A_k = Phi_{S_k} minus L_k minus the observables L_k'
    // (k' < k, non-lossy) whose edge (k', k) is already placed; S_{L_k}^{y_k} prod_{q in A_k} CZ_{L_k q} as rotations
    // about Z_{L_k} (exponent 3 y + 3 [A_k != 0]), Z_{A_k} (3) and Z_{L_k} Z_{A_k} (1); b = 0.
    // Their gauge coordinates (Task 8 finding; SPEC §4.3 step 6 gives kappa only): a string's readout part is not the
    // image of its kappa under the file's header map (§3.5(b): img_a = Lm kappa_a for every file axis), so the §1.3
    // law over [T, K] is taken in the model whose gauge coordinates are kappa' = [kappa | delta], delta = img - Lm
    // kappa (observable columns only; a file axis has delta = 0), where §3.5(b) holds again. Lm kappa_S = img_S
    // (= Phi_{S_k}'s readout part), so delta = the observable bits of Phi_{S_k} that A_k leaves out (L_k, the edges
    // placed earlier) for Z_{A_k}, delta + e_{L_k} for Z_{L_k} Z_{A_k}, and e_{L_k} for Z_{L_k}. kappa only (the spec
    // text) is exact except where Phi_{S_k} holds a lossy observable (the CZ edge to it): measured against the stim
    // oracle, 0 / 13 739 wrong without a lossy observable, 51 wrong and 14 odd-sum refusals / 388 shots with one;
    // kappa' 0 / 14 127 (an internal acceptance script, 960 random models). This is
    // ERRATA E2. The strings carry bhat = 0 (ERRATA E3; SPEC §4.3 step 6's "bhat = the XOR of their members" would
    // make the rotation about the signed Z_S a CZ times Z_L, not step 5's physical CZ / S): both the generic axes
    // (ensure_xax) and the fast law's items set b = 0.
    E.ximg.clear();
    E.xkap.clear();
    E.xhid.clear();
    E.xdl.clear();
    E.xe.clear();
    E.xk.clear();
    E.xax_built = E.xfast_built = false;
    X.Aimg.assign((size_t)WF, 0);
    X.zl.assign((size_t)WF, 0);
    uint64_t* Aimg = X.Aimg.data();
    uint64_t* zl = X.zl.data();
    // lmk: Lm kappa of the string (internal layout; nullptr: 0); kap (nwK words), hid (nwH words): nullptr = none
    auto push = [&](const uint64_t* imgI, const uint64_t* lmk, const uint64_t* kap, const uint64_t* hid, int e, int k) {
        for (int w = 0; w < WD; ++w)
            if (imgI[w] ^ (lmk ? lmk[w] : 0ull))
                throw std::logic_error("xdem optimal: internal: a K string's readout part leaves its gauge image on a "
                                       "detector (LOOP §4(ii))");
        E.ximg.insert(E.ximg.end(), imgI, imgI + WF);
        for (int w = WD; w < WF; ++w) E.xdl.push_back(imgI[w] ^ (lmk ? lmk[w] : 0ull));
        if (kap) E.xkap.insert(E.xkap.end(), kap, kap + nwK);
        else E.xkap.resize(E.xkap.size() + nwK, 0);
        if (hid) E.xhid.insert(E.xhid.end(), hid, hid + nwH);
        else E.xhid.resize(E.xhid.size() + nwH, 0);
        E.xe.push_back((uint8_t)e);
        E.xk.push_back(k);
    };
    for (int k = 0; k < O; ++k) {
        const KEntry::Row& R = E.rows[(size_t)k];
        if (R.lossy) continue;
        const long long L = 64LL * WD + k;
        const uint64_t* PI = &X.phiI[(size_t)k * (size_t)WF];
        const uint64_t* PK = X.phiK.data() + (size_t)k * nwK;
        const uint64_t* PH = X.phiH.data() + (size_t)k * nwH;
        std::copy(PI, PI + WF, Aimg);
        Aimg[(size_t)(L >> 6)] &= ~(1ull << (L & 63));
        for (int w = WD; w < WF; ++w)   // the observables of Phi_{S_k}: the coupling graph is symmetric (LOOP §4(v))
            for (uint64_t y = PI[w]; y; y &= y - 1) {
                const int o = (w - WD) * 64 + __builtin_ctzll(y);
                if (o == k || E.rows[(size_t)o].lossy) continue;
                if (!bit_at(&X.phiI[(size_t)o * (size_t)WF], L))
                    throw std::logic_error("xdem optimal: internal: the observable coupling is not symmetric (L_" +
                                           std::to_string(o) + " in Phi_S of L_" + std::to_string(k) +
                                           " but not conversely) (LOOP §4(v))");
                if (o < k) Aimg[(size_t)w] &= ~(1ull << (o & 63));   // the edge (o, k) was placed at o
            }
        const bool nonempty = any_word(Aimg, (size_t)WF) || any_word(PK, nwK) || any_word(PH, nwH);
        const int eL = (3 * R.y + 3 * (int)nonempty) & 3;
        if (eL) {
            std::fill(zl, zl + WF, 0ull);
            zl[(size_t)(L >> 6)] = 1ull << (L & 63);
            push(zl, nullptr, nullptr, nullptr, eL, -1);
        }
        if (nonempty) {
            push(Aimg, PI, PK, PH, 3, k);
            Aimg[(size_t)(L >> 6)] ^= 1ull << (L & 63);
            push(Aimg, PI, PK, PH, 1, k);
        }
    }
}

void XdemSampler::k_support(ThreadState& T, KEntry& E) {
    // law(h)'s detector support at flip 0 (lines_outside: per shot, d ^ f_h|_D in g_D + span(eD)), from the sampler's
    // own law code (law_coins: the fast law, one-word or multi-word; the general path only under force_general): h's
    // eta into T's planes (zero between shots), the offset's detector part, the coins' detector parts in a fully
    // reduced echelon. The support is a coset, so any offset representative and coin basis give the same sets.
    const int WD = WD_;
    uint64_t* lo = T.plo.data();
    uint64_t* hi = T.phi.data();
    uint64_t* dm = T.pdirty.data();
    for (const auto& [a, e] : E.eta) {
        const int w = a >> 6;
        lo[w] |= (uint64_t)(e & 1) << (a & 63);
        hi[w] |= (uint64_t)((e >> 1) & 1) << (a & 63);
        dm[w >> 6] |= 1ull << (w & 63);
    }
    std::vector<uint64_t> row((size_t)W_ + 1, 0), rows;
    int entry = -1;
    law_coins(T, row.data(), rows, &entry);
    E.gD.assign((size_t)WD + 1, 0);
    std::copy(row.begin(), row.begin() + WD, E.gD.begin());
    E.eD.clear();
    E.eP.clear();
    std::vector<uint64_t> x((size_t)WD + 1, 0);
    for (size_t i = 0; i < rows.size(); i += (size_t)WF_) {
        std::copy(&rows[i], &rows[i] + WD, x.begin());
        echelon_insert(E.eD, E.eP, x.data(), WD);
    }
    E.sup_built = true;
}

void XdemSampler::k_frames(const KEntry& E, const uint64_t* fh, const uint64_t* d, uint64_t* fobs) const {
    // f_K,k = s . P_k xor [eps_k != (-1)^{y_k}], eps's exponent = f_h . G_k + e0_k (SPEC §4.2, §4.3 step 5)
    std::fill(fobs, fobs + WO_, 0ull);
    for (int k = 0; k < O_; ++k) {
        const KEntry::Row& R = E.rows[(size_t)k];
        if (R.lossy) continue;
        int f = R.e0 ^ R.y ^ (int)bit_at(fh, 64LL * WD_ + k);
        for (uint32_t t = R.p0; t < R.p1; ++t) f ^= (int)bit_at(d, E.P[t]) ^ (int)bit_at(fh, E.P[t]);
        if (f) fobs[(size_t)k >> 6] |= 1ull << (k & 63);
    }
}

void XdemSampler::k_hi_images(const uint64_t* key, uint64_t* row) const {
    // row ^= img_a for eta_a in {2, 3} of a key (eta = 3 is eta = 1 plus img_a: the law is built with every odd
    // exponent 1)
    const size_t WA = (size_t)WA_;
    for (size_t w = 0; w < WA; ++w)
        for (uint64_t y = key[WA + w]; y; y &= y - 1) {
            const uint64_t* im = &img_[(w * 64 + (size_t)__builtin_ctzll(y)) * (size_t)WF_];
            for (int u = 0; u < WF_; ++u) row[u] ^= im[u];
        }
}

void XdemSampler::k_strings(const KEntry& E, const uint8_t* sg, uint64_t* row) const {
    // K's strings with an exponent in {2, 3} after their sign (-1)^{tau_T(S_k)} (sg: per observable) add their image
    for (size_t x = 0; x < E.xe.size(); ++x) {
        const int e = E.xe[x], sgn = E.xk[x] >= 0 ? sg[(size_t)E.xk[x]] : 0;
        if (((sgn ? 4 - e : e) & 3) & 2) {
            const uint64_t* im = &E.ximg[x * (size_t)WF_];
            for (int u = 0; u < WF_; ++u) row[u] ^= im[u];
        }
    }
}

void XdemSampler::k_xax(KEntry& E) const {
    // K's strings as File-layout axes for the generic law_into (kappa' = [kappa | delta]: delta at gauge bit r + o)
    if (E.xax_built) return;
    const size_t nx = E.xe.size(), nwK = words_for(F_.r), nwH = words_for(F_.m);
    const size_t nwK2 = words_for((long long)F_.r + O_);
    E.xax.assign(nx, Axis());
    for (size_t x = 0; x < nx; ++x) {
        Axis& a = E.xax[x];
        a.img = to_file_bits(&E.ximg[x * (size_t)WF_], D_, O_, WD_, WF_);
        a.k.assign(nwK2, 0);
        std::copy(E.xkap.data() + x * nwK, E.xkap.data() + (x + 1) * nwK, a.k.begin());
        for (int w = 0; w < WO_; ++w)
            for (uint64_t y = E.xdl[x * (size_t)WO_ + (size_t)w]; y; y &= y - 1) {
                const long long t = (long long)F_.r + (long long)w * 64 + __builtin_ctzll(y);
                a.k[(size_t)(t >> 6)] |= 1ull << (t & 63);
            }
        for (size_t w = 0; w < nwH; ++w)
            for (uint64_t y = E.xhid[x * nwH + w]; y; y &= y - 1) a.hidden.push_back((int32_t)(w * 64 + __builtin_ctzll(y)));
        a.b = 0;
    }
    E.xax_built = true;
}

void XdemSampler::k_law_generic(KEntry& E, const uint64_t* odd, XLaw& X, LawScratch& LS) const {
    // the generic law of [T, K] for T's odd file-axis set odd: law_into over the file's axes and K's strings, every odd
    // exponent 1, at flip 0; to the internal layout; the coins' detector parts (echelon); dim C = rank - their rank
    k_xax(E);
    const size_t A = (size_t)A_, WA = (size_t)WA_, nwF = words_for((long long)D_ + O_);
    const int WD = WD_, WF = WF_;
    Composed c;
    c.flip.w.assign(nwF, 0);
    for (size_t w = 0; w < WA; ++w)
        for (uint64_t y = odd[w]; y; y &= y - 1) c.eta.emplace_back((int)(w * 64) + __builtin_ctzll(y), 1);
    for (size_t x = 0; x < E.xe.size(); ++x)
        if (E.xe[x] & 1) c.eta.emplace_back((int)(A + x), 1);
    AxisView av;
    av.base = F_.axes.data();
    av.nbase = A;
    av.extra = E.xax.data();
    av.nextra = E.xax.size();
    law_into(D_, O_, F_.r + O_, av, c, LS);   // kappa' = [kappa | delta] (k_build step 4)
    X.fast = false;
    X.q.assign((size_t)WF + 1, 0);
    file_to_internal(LS.off.data(), nwF, D_, WD, X.q.data(), WF);
    X.coins.assign((size_t)LS.rank * (size_t)WF, 0);
    X.piv.assign((size_t)LS.rank, 0);
    X.eD.clear();
    X.eP.clear();
    std::vector<uint64_t> dx((size_t)WD + 1, 0);
    for (int i = 0; i < LS.rank; ++i) {
        uint64_t* ci = &X.coins[(size_t)i * (size_t)WF];
        file_to_internal(&LS.coins[(size_t)i * nwF], nwF, D_, WD, ci, WF);
        X.piv[(size_t)i] = highest(ci, WF);
        std::copy(ci, ci + WD, dx.begin());
        echelon_insert(X.eD, X.eP, dx.data(), WD);
    }
    X.kdim = LS.rank - (int)X.eP.size();
}

void XdemSampler::k_lossy_setup(KEntry& E, const XLaw& X, const KFast& KF) const {
    // ERRATA E4: X = law([h, K]) (h's own composite with K's strings, q holding the eta in {2, 3} images). Its support
    // is {f_h + q + span(coins)}; the coins are explicit on the generic law and, on the fast law, beta'.z for z in the
    // kernel of z -> XOR_{j : z_j} Kt[j] (fast_in's membership test). They go into one fully reduced echelon with the
    // pivot = the lowest bit (internal layout: detectors below observables), so a row with an observable pivot has no
    // detector bit, and the support given d is o0 + span(those rows' observable parts) (k_lossy_frames).
    const int WD = WD_, WO = WO_, WF = WF_;
    E.lfq.assign(X.q.begin(), X.q.begin() + WF);
    E.lfq.push_back(0);
    std::vector<uint64_t> rows, v((size_t)WF + 1, 0);
    std::vector<int> piv;
    if (!X.fast) {
        for (size_t i = 0; i < X.piv.size(); ++i) {
            std::copy(&X.coins[i * (size_t)WF], &X.coins[i * (size_t)WF] + WF, v.begin());
            echelon_insert(rows, piv, v.data(), WF);
        }
    } else if (X.cw) {   // the same in cw words per vector
        const int R = KF.rhoX, C = X.cw;
        std::vector<uint64_t> pv, pc, a((size_t)C), c((size_t)C);
        std::vector<int> pl;
        for (int j = 0; j < R; ++j) {
            std::copy(&X.fw[(size_t)j * C], &X.fw[(size_t)(j + 1) * C], a.begin());
            std::fill(c.begin(), c.end(), 0ull);
            c[(size_t)j >> 6] = 1ull << (j & 63);
            for (size_t q = 0; q < pl.size(); ++q)
                if ((a[(size_t)pl[q] >> 6] >> (pl[q] & 63)) & 1ull)
                    for (int u = 0; u < C; ++u) {
                        a[(size_t)u] ^= pv[q * C + (size_t)u];
                        c[(size_t)u] ^= pc[q * C + (size_t)u];
                    }
            int p = -1;
            for (int u = 0; u < C && p < 0; ++u)
                if (a[(size_t)u]) p = u * 64 + __builtin_ctzll(a[(size_t)u]);
            if (p >= 0) {
                pv.insert(pv.end(), a.begin(), a.end());
                pc.insert(pc.end(), c.begin(), c.end());
                pl.push_back(p);
                continue;
            }
            std::fill(v.begin(), v.end(), 0ull);   // a kernel vector: its coin beta'.c
            k_xor_beta_x(KF, c.data(), v.data());
            echelon_insert(rows, piv, v.data(), WF);
        }
    } else {
        const int R = KF.rhoX;
        const uint64_t* Kt = X.Kt();
        uint64_t pv[64], pc[64], pl[64];
        int np = 0;
        for (int j = 0; j < R; ++j) {
            uint64_t a = Kt[j], c = 1ull << j;
            for (int q = 0; q < np; ++q)
                if (a & pl[q]) {
                    a ^= pv[q];
                    c ^= pc[q];
                }
            if (a) {
                pv[np] = a;
                pc[np] = c;
                pl[np] = a & (0 - a);
                ++np;
                continue;
            }
            std::fill(v.begin(), v.end(), 0ull);   // a kernel vector: its coin beta'.c
            xor_beta(v.data(), rho_ >= 64 ? c : c & ((1ull << rho_) - 1));
            for (int t = 0; t < KF.nn; ++t)
                if ((c >> (rho_ + t)) & 1ull)
                    for (int u = 0; u < WF; ++u) v[(size_t)u] ^= KF.nvI[(size_t)t * (size_t)WF + (size_t)u];
            echelon_insert(rows, piv, v.data(), WF);
        }
    }
    E.lfD.clear();
    E.lfDP.clear();
    E.lfL.clear();
    E.lfLP.clear();
    std::vector<uint64_t> o((size_t)WO + 1, 0);
    for (size_t i = 0; i < piv.size(); ++i) {
        const uint64_t* r = &rows[i * (size_t)WF];
        if (piv[i] < 64 * WD) {
            E.lfD.insert(E.lfD.end(), r, r + WF);
            E.lfDP.push_back(piv[i]);
            continue;
        }
        for (int w = 0; w < WO; ++w) o[(size_t)w] = r[WD + w] & E.lmask[(size_t)w];
        echelon_insert(E.lfL, E.lfLP, o.data(), WO);
    }
    E.lf_built = true;
}

void XdemSampler::k_lossy_frames(const KEntry& E, const uint64_t* fh, const uint64_t* d, uint64_t* fobs,
                                 uint64_t* u) const {
    // ERRATA E4 (SPEC §7 Q4 as amended): the frame on the lossy observables is a point c of the support of law([h, K])
    // restricted to them, given d. The rule (deterministic, basis-free): the support point whose difference from h's
    // flips f_h on the lossy observables is lexicographically least, observable 0 first -- so c = f_h there whenever
    // f_h is in the support (R2b step 4's c_xor, "none"'s prediction), and otherwise the nearest point in that order.
    // It is c = f_L + red(f_L + o0), red = reduction by the lowest-bit fully reduced echelon lfL (it clears the pivots,
    // the order's minimum), o0 = the observable part of (d, 0) + f_h + q reduced by the detector-pivot rows. When d is
    // outside law(h)'s detector support there is no point: c = 0 on the lossy observables (SPEC §7 Q1, owner ruling
    // 2026-11-17, E4 fix round 1). u: the caller's scratch, WF + WO words (no per-shot allocation).
    const int WD = WD_, WO = WO_, WF = WF_;
    uint64_t* y = u + WF;
    for (int w = 0; w < WF; ++w) u[w] = E.lfq[(size_t)w] ^ fh[w];
    for (int w = 0; w < WD; ++w) u[w] ^= d[w];
    for (size_t i = 0; i < E.lfDP.size(); ++i)
        if ((u[E.lfDP[i] >> 6] >> (E.lfDP[i] & 63)) & 1ull) {
            const uint64_t* r = &E.lfD[i * (size_t)WF];
            for (int w = 0; w < WF; ++w) u[w] ^= r[w];
        }
    if (any_word(u, (size_t)WD)) {   // outside: c = 0
        for (int w = 0; w < WO; ++w) fobs[w] &= ~E.lmask[(size_t)w];
        return;
    }
    for (int w = 0; w < WO; ++w) y[w] = (u[WD + w] ^ fh[WD + w]) & E.lmask[(size_t)w];
    for (size_t i = 0; i < E.lfLP.size(); ++i)
        if ((y[E.lfLP[i] >> 6] >> (E.lfLP[i] & 63)) & 1ull) {
            const uint64_t* r = &E.lfL[i * (size_t)WO];
            for (int w = 0; w < WO; ++w) y[w] ^= r[w];
        }
    for (int w = 0; w < WO; ++w) {
        const uint64_t m = E.lmask[(size_t)w];
        fobs[w] = (fobs[w] & ~m) | ((fh[WD + w] & m) ^ y[w]);
    }
}

void XdemSampler::k_fast_setup(KFast& F) const {
    F = KFast();
    F.built = true;
    if (!fast_ || A_ == 0) return;
    if (fast1_ && F_.r + O_ <= 64) {
        k_fast_setup1(F);   // one word per vector when rho' <= 64 too
        if (F.ok) return;
        F = KFast();
        F.built = true;
    }
    // CW words per vector: the new vectors as above (no bound); then each file axis' beta' coordinates (the detector
    // part over beta_D, the rest over beta_L; img_a lies in span(beta)) and kappa' = kappa (delta = 0 for a file axis)
    const int rD = rho_ - rhoL_, WO = WO_, WD = WD_, R = rho_;
    std::vector<uint64_t> v((size_t)WO + 1, 0);
    std::vector<std::vector<int>> eb((size_t)O_);   // e_{L_o}'s beta' coordinate bits
    for (int o = 0; o < O_; ++o) {
        std::fill(v.begin(), v.end(), 0ull);
        v[(size_t)o >> 6] = 1ull << (o & 63);
        for (int i = 0; i < rhoL_; ++i)
            if (bit_at(v.data(), pL_[(size_t)i])) {
                for (int w = 0; w < WO; ++w) v[(size_t)w] ^= bLo_[(size_t)i * WO + (size_t)w];
                eb[(size_t)o].push_back(rD + i);
            }
        for (int t = 0; t < F.nn; ++t)
            if (bit_at(v.data(), F.np[(size_t)t])) {
                for (int w = 0; w < WO; ++w) v[(size_t)w] ^= F.nv[(size_t)t * WO + (size_t)w];
                eb[(size_t)o].push_back(R + t);
            }
        if (any_word(v.data(), (size_t)WO)) {
            F.np.push_back(highest(v.data(), WO));
            F.nobs.push_back(o);
            F.nv.insert(F.nv.end(), v.begin(), v.begin() + WO);
            F.nvI.resize(F.nvI.size() + (size_t)WF_, 0);
            std::copy(v.begin(), v.begin() + WO, F.nvI.end() - WF_ + WD);
            eb[(size_t)o].push_back(R + F.nn);
            ++F.nn;
        }
    }
    F.rhoX = R + F.nn;
    const int cw = (std::max(F.rhoX, F_.r + O_) + 63) / 64;
    F.cw = std::max(cw, 1);
    const size_t C = (size_t)F.cw;
    F.ecW.assign((size_t)O_ * C, 0);
    for (int o = 0; o < O_; ++o)
        for (int j : eb[(size_t)o]) F.ecW[(size_t)o * C + ((size_t)j >> 6)] ^= 1ull << (j & 63);
    F.TcB.assign((size_t)A_ * C, 0);
    F.KcB.assign((size_t)A_ * C, 0);
    std::vector<uint64_t> dd((size_t)WD + 1, 0), ob((size_t)WO + 1, 0);
    for (int a = 0; a < A_; ++a) {
        const uint64_t* im = &img_[(size_t)a * WF_];
        uint64_t* t = &F.TcB[(size_t)a * C];
        std::copy(im, im + WD, dd.begin());
        std::copy(im + WD, im + WF_, ob.begin());
        for (int j = 0; j < rD; ++j)
            if (bit_at(dd.data(), pD_[(size_t)j])) {
                for (int w = 0; w < WD; ++w) dd[(size_t)w] ^= bDd_[(size_t)j * WD + (size_t)w];
                for (int w = 0; w < WO; ++w) ob[(size_t)w] ^= betaO_[(size_t)j * WO + (size_t)w];
                t[j >> 6] ^= 1ull << (j & 63);
            }
        for (int i = 0; i < rhoL_; ++i)
            if (bit_at(ob.data(), pL_[(size_t)i])) {
                for (int w = 0; w < WO; ++w) ob[(size_t)w] ^= bLo_[(size_t)i * WO + (size_t)w];
                t[(rD + i) >> 6] ^= 1ull << ((rD + i) & 63);
            }
        if (any_word(dd.data(), (size_t)WD) || any_word(ob.data(), (size_t)WO))
            throw std::logic_error("xdem optimal: internal: an axis image outside span(beta)");
    }
    k_fast_rebase(F, F.TcB.data(), F.ecW.data(), C);
    F.ok = true;
}

void XdemSampler::k_fast_setup1(KFast& F) const {
    // one word per vector (the Task 8 fix round 1 setup); F.ok = false when rho' > 64
    const int rD = rho_ - rhoL_, WO = WO_;
    F.ecoord.assign((size_t)O_, 0);
    std::vector<uint64_t> v((size_t)WO + 1, 0);
    for (int o = 0; o < O_; ++o) {
        std::fill(v.begin(), v.end(), 0ull);
        v[(size_t)o >> 6] = 1ull << (o & 63);
        uint64_t c = 0;
        for (int i = 0; i < rhoL_; ++i)   // span(beta) on zero detector parts = span(beta_L), in build order
            if (bit_at(v.data(), pL_[(size_t)i])) {
                for (int w = 0; w < WO; ++w) v[(size_t)w] ^= bLo_[(size_t)i * WO + (size_t)w];
                c |= 1ull << (rD + i);
            }
        for (int t = 0; t < F.nn; ++t)
            if (bit_at(v.data(), F.np[(size_t)t])) {
                for (int w = 0; w < WO; ++w) v[(size_t)w] ^= F.nv[(size_t)t * WO + (size_t)w];
                c |= 1ull << (rho_ + t);
            }
        if (any_word(v.data(), (size_t)WO)) {
            if (rho_ + F.nn >= 64) return;   // rho' > 64: k_fast_setup takes the cw-word setup
            F.np.push_back(highest(v.data(), WO));
            F.nobs.push_back(o);
            F.nv.insert(F.nv.end(), v.begin(), v.begin() + WO);
            F.nvI.resize(F.nvI.size() + (size_t)WF_, 0);
            std::copy(v.begin(), v.begin() + WO, F.nvI.end() - WF_ + WD_);
            c |= 1ull << (rho_ + F.nn);
            ++F.nn;
        }
        F.ecoord[(size_t)o] = c;
    }
    F.rhoX = rho_ + F.nn;
    k_fast_rebase(F, Tc_.data(), F.ecoord.data(), 1);
    F.ok = true;
}

// GSL: the law of [T, K] in graph-state form. Its items' beta' coordinates t' are L' kappa' for one linear L' on
// kappa' = [kappa | delta] (r + O bits): a file axis has t' = L kappa (§3.5(b), delta = 0); a K string's readout part
// is on the observables only (k_build refuses a detector Z there, LOOP §4(ii)) and is Lm kappa plus delta (k_build
// step 4), so t' = L kappa + E delta with E e_o = e_{L_o}'s coordinates. So the generators (the file axes: t' = their
// beta coordinates tb, kappa' = [kappa | 0]; the observable units: t' = e_{L_o}'s coordinates eo, kappa' = e_{r + o})
// span every item's kappa', and gauge_completion's S (the beta creators: creator_, then the observable that made each
// new vector) makes kappa'' = (t' | kappa' restricted to S) injective there: the law matrix keeps its kernel, and its
// rho' image rows are G' = sum t' t'^T. F.KcB / F.Kc1 <- the file axes' kappa''; a string's is the same GaugeSelect
// of (xT, xK) (ensure_xfast). w = the words per vector (F.cw or 1). Once per sampler, on its first "optimal" call.
void XdemSampler::k_fast_rebase(KFast& F, const uint64_t* tb, const uint64_t* eo, size_t w) const {
    const int R = F.rhoX, nk = F_.r + O_;
    const size_t kw = words_for(nk), rw = words_for(F_.r);
    std::vector<uint64_t> tg((size_t)(A_ + O_) * w);   // the generators' t'
    std::copy(tb, tb + (size_t)A_ * w, tg.begin());
    std::copy(eo, eo + (size_t)O_ * w, tg.begin() + (long)((size_t)A_ * w));
    std::vector<int> creator = creator_;
    for (int o : F.nobs) creator.push_back(A_ + o);
    F.S = gauge_completion(A_ + O_, tg.data(), w, kw, creator, nk - R, [&](int g, uint64_t* x) {
        if (g >= A_) {
            const size_t b = (size_t)(F_.r + (g - A_));
            x[b >> 6] ^= 1ull << (b & 63);
            return;
        }
        const std::vector<uint64_t>& k = F_.axes[(size_t)g].k;
        for (size_t u = 0; u < rw && u < k.size(); ++u) x[u] ^= k[u];
    });
    std::vector<uint64_t>& out = w > 1 || F.cw ? F.KcB : F.Kc1;
    out.assign((size_t)A_ * w, 0);
    const GaugeSelect sel(F.S, kw, R);
    for (int a = 0; a < A_; ++a) {
        const std::vector<uint64_t>& k = F_.axes[(size_t)a].k;
        sel(tb + (size_t)a * w, w, k.data(), std::min(k.size(), rw), out.data() + (size_t)a * w, w);
    }
}

void XdemSampler::k_xor_beta_x(const KFast& F, const uint64_t* z, uint64_t* row) const {
    // beta (coordinates j < rho): the one-word table, or via gamma (multi-word sampler: beta_j's gamma coordinates);
    // then the new vectors (coordinates rho + t)
    const int C = F.cw, R = rho_;
    if (CW_) {
        std::vector<uint64_t> g((size_t)CW_, 0);
        for (int j = 0; j < R; ++j)
            if ((z[j >> 6] >> (j & 63)) & 1ull)
                for (int q = 0; q < CW_; ++q) g[(size_t)q] ^= GbW_[(size_t)j * CW_ + q];
        xor_gamma(row, g.data());
    } else {
        xor_beta(row, R >= 64 ? z[0] : z[0] & ((1ull << R) - 1));
    }
    for (int t = 0; t < F.nn; ++t) {
        const int j = R + t;
        if (j < 64 * C && ((z[j >> 6] >> (j & 63)) & 1ull))
            for (int u = 0; u < WF_; ++u) row[u] ^= F.nvI[(size_t)t * (size_t)WF_ + (size_t)u];
    }
}

void XdemSampler::score_optimal(size_t shots, const uint8_t* dets, const int64_t* foff, const int32_t* fids,
                                const int64_t* hoff, const int32_t* hids, double* out, XdemCorrectionOut* cx,
                                int threads) {
    if (!km_) km_ = std::make_unique<KMemo>();
    KMemo& M0 = *km_;
    if (!M0.kf.built) k_fast_setup(M0.kf);
    const KFast& KF = M0.kf;
    const int nt = (!cx && threads > 1 && shots >= 512)
                       ? (int)std::min<size_t>((size_t)threads, std::max<size_t>(1, shots / 256))
                       : 1;
    uint64_t n_out = 0, n_lossy = 0, n_coin = 0;
    if (nt <= 1) {
        score_optimal_range(slot(0), M0, KF, 0, shots, dets, foff, fids, hoff, hids, out, cx, n_out, n_lossy, n_coin);
    } else {
        for (int t = 0; t < nt; ++t) (void)slot(t);
        while ((int)km_extra_.size() < nt - 1) km_extra_.push_back(std::make_unique<KMemo>());
        std::vector<uint64_t> v_out((size_t)nt, 0), v_lossy((size_t)nt, 0), v_coin((size_t)nt, 0);
        std::vector<std::exception_ptr> errs((size_t)nt);
        if (!pool_) pool_ = std::make_unique<WorkerPool>();
        pool_->execute(nt, [&](int tid) {
            const size_t s0 = (shots * (size_t)tid) / (size_t)nt;
            const size_t s1 = (shots * (size_t)(tid + 1)) / (size_t)nt;
            KMemo& Mt = tid == 0 ? M0 : *km_extra_[(size_t)(tid - 1)];
            try {
                score_optimal_range(*ts_[(size_t)tid], Mt, KF, s0, s1, dets, foff, fids, hoff, hids, out, nullptr,
                                    v_out[(size_t)tid], v_lossy[(size_t)tid], v_coin[(size_t)tid]);
            } catch (...) {
                errs[(size_t)tid] = std::current_exception();
            }
        });
        for (int t = 0; t < nt; ++t)
            if (errs[(size_t)t]) std::rethrow_exception(errs[(size_t)t]);
        for (int t = 0; t < nt; ++t) {
            n_out += v_out[(size_t)t];
            n_lossy += v_lossy[(size_t)t];
            n_coin += v_coin[(size_t)t];
        }
    }
    if (!out) return;
    lines_shots_ += shots;
    lines_outside_ += n_out;
    lines_lossy_ += n_lossy;
    lines_coin_after_ += n_coin;
}

void XdemSampler::score_optimal_range(ThreadState& T, KMemo& M, const KFast& KF, size_t s0, size_t s1,
                                      const uint8_t* dets, const int64_t* foff, const int32_t* fids,
                                      const int64_t* hoff, const int32_t* hids, double* out, XdemCorrectionOut* cx,
                                      uint64_t& n_out, uint64_t& n_lossy, uint64_t& n_coin) {
    const int WD = WD_, WO = WO_, WF = WF_, O = O_;
    const size_t WA = (size_t)WA_, nbD = nbD_;
    const uint64_t dlast = (D_ & 63) ? (1ull << (D_ & 63)) - 1 : ~0ull;
    const uint8_t blast = (D_ & 7) ? (uint8_t)((1u << (D_ & 7)) - 1) : (uint8_t)0xff;
    M.fh.assign((size_t)WF + 1, 0);
    M.row.assign((size_t)WF + 1, 0);
    M.acc.assign((size_t)WF + 1, 0);
    M.hkey.assign(3 * WA + 1, 0);
    M.tkey.assign(3 * WA + 1, 0);
    M.lkey.assign(WA + 1, 0);
    M.fobs.assign((size_t)WO + 1, 0);
    M.sg.assign((size_t)O + 1, 0);
    M.lfu.assign((size_t)WF + (size_t)WO + 1, 0);
    std::vector<uint64_t> dw((size_t)WD + 1, 0), vv((size_t)WD + 1, 0);
    LawScratch LS;
    auto flips = [&](const int32_t* ids, size_t n, uint64_t* row) {
        std::fill(row, row + WF, 0ull);
        for (size_t j = 0; j < n; ++j)
            for (uint64_t t = loff_[(size_t)ids[j]]; t < loff_[(size_t)ids[j] + 1]; ++t) row[lent_[t].word] ^= lent_[t].mask;
    };
    auto hi_images = [&](const uint64_t* key, uint64_t* row) { k_hi_images(key, row); };
    auto strings = [&](const KEntry& E, const uint8_t* sg, uint64_t* row) { k_strings(E, sg, row); };
    const int rD = rho_ - rhoL_;
    // K's strings in beta' coordinates (T') and their kappa'' words (kappa' = kappa | delta << r in image coordinates)
    std::vector<uint64_t> kraw((size_t)std::max(KF.cw, 1));
    const GaugeSelect ksel(KF.S, words_for(F_.r + O_), KF.rhoX);
    auto ensure_xfast = [&](KEntry& E) {
        if (E.xfast_built) return;
        const size_t nx = E.xe.size(), nwK = words_for(F_.r);
        if (KF.cw) {   // KF.cw words per string (x * cw)
            const size_t C = (size_t)KF.cw;
            E.xT.assign(nx * C, 0);
            E.xK.assign(nx * C, 0);
            for (size_t x = 0; x < nx; ++x) {
                uint64_t* t = &E.xT[x * C];
                uint64_t* k = &E.xK[x * C];
                std::copy(E.xkap.data() + x * nwK, E.xkap.data() + x * nwK + std::min(nwK, C), k);
                for (int w = 0; w < WO; ++w) {
                    for (uint64_t y = E.ximg[x * (size_t)WF + (size_t)(WD + w)]; y; y &= y - 1) {
                        const uint64_t* e = &KF.ecW[(size_t)(w * 64 + __builtin_ctzll(y)) * C];
                        for (size_t q = 0; q < C; ++q) t[q] ^= e[q];
                    }
                    for (uint64_t y = E.xdl[x * (size_t)WO + (size_t)w]; y; y &= y - 1) {
                        const size_t b = (size_t)F_.r + (size_t)w * 64 + (size_t)__builtin_ctzll(y);
                        k[b >> 6] |= 1ull << (b & 63);
                    }
                }
                std::copy(k, k + C, kraw.begin());   // kappa' -> kappa'' (k_fast_rebase)
                ksel(t, C, kraw.data(), C, k, C);
            }
            E.xfast_built = true;
            return;
        }
        E.xT.assign(nx, 0);
        E.xK.assign(nx, 0);
        for (size_t x = 0; x < nx; ++x) {
            uint64_t t = 0, k = nwK ? E.xkap[x * nwK] : 0ull;
            for (int w = 0; w < WO; ++w) {
                for (uint64_t y = E.ximg[x * (size_t)WF + (size_t)(WD + w)]; y; y &= y - 1)
                    t ^= KF.ecoord[(size_t)(w * 64 + __builtin_ctzll(y))];
                for (uint64_t y = E.xdl[x * (size_t)WO + (size_t)w]; y; y &= y - 1)
                    k |= 1ull << (F_.r + w * 64 + __builtin_ctzll(y));
            }
            E.xT[x] = t;
            ksel(&t, 1, &k, 1, &E.xK[x], 1);   // kappa' -> kappa'' (k_fast_rebase)
        }
        E.xfast_built = true;
    };
    auto build_generic = [&](KEntry& E, const uint64_t* odd, XLaw& X) { k_law_generic(E, odd, X, LS); };
    // the same law in beta' coordinates (post_fast's construction with beta extended by KF's vectors): odd items =
    // the odd file axes (T_a, kappa_a, bhat_a) and the odd K strings (T', kappa', 0); col_j = XOR of the items' kappa'
    // with T bit j; W = ker N' by private-pivot elimination; the W phase |{items : T.sigma = 1}| / 2 + sum bhat
    // (T.sigma) on the kernel basis gives omega; q = beta'.omega
    auto build_fast = [&](KEntry& E, const uint64_t* odd, XLaw& X) {
        ensure_xfast(E);
        ++M.fast_laws;
        M.item_T.clear();
        M.item_K.clear();
        M.item_b.clear();
        for (size_t w = 0; w < WA; ++w)
            for (uint64_t y = odd[w]; y; y &= y - 1) {
                const size_t a = w * 64 + (size_t)__builtin_ctzll(y);
                M.item_T.push_back(Tc_[a]);
                M.item_K.push_back(KF.Kc1[a]);
                M.item_b.push_back(bb_[a]);
            }
        for (size_t x = 0; x < E.xe.size(); ++x)
            if (E.xe[x] & 1) {
                M.item_T.push_back(E.xT[x]);
                M.item_K.push_back(E.xK[x]);
                M.item_b.push_back(0);
            }
        const int R = KF.rhoX;
        const size_t m = M.item_T.size();
        uint64_t col[64], lv[64], llow[64], d0 = 0, d1 = 0, lin = 0;
        for (int j = 0; j < R; ++j) col[j] = 0;
        for (size_t i = 0; i < m; ++i) {
            const uint64_t t = M.item_T[i];
            for (uint64_t tt = t; tt; tt &= tt - 1) col[__builtin_ctzll(tt)] ^= M.item_K[i];
            d1 ^= d0 & t;
            d0 ^= t;
            lin ^= (0 - (uint64_t)M.item_b[i]) & t;
        }
        Law1 Lw;
        law_kernel1(col, R, R, d1, lin, Lw);
        const uint64_t* Kt = Lw.Kt;
        const uint64_t omega = Lw.omega;
        X.fast = true;
        X.q.assign((size_t)WF + 1, 0);
        xor_beta(X.q.data(), rho_ >= 64 ? omega : omega & ((1ull << rho_) - 1));
        for (int t = 0; t < KF.nn; ++t)
            if ((omega >> (rho_ + t)) & 1ull)
                for (int u = 0; u < WF; ++u) X.q[(size_t)u] ^= KF.nvI[(size_t)t * (size_t)WF + (size_t)u];
        int nl = 0;
        uint64_t pmask = 0;
        int pidx[64];
        for (int j = rD; j < R; ++j) {   // pivot-indexed (reduce_low1; no combination tracked)
            uint64_t v = Kt[j];
            for (uint64_t h; (h = v & pmask) != 0;) v ^= lv[pidx[__builtin_ctzll(h)]];
            if (!v) continue;
            lv[nl] = v;
            llow[nl] = v & (0 - v);
            pidx[__builtin_ctzll(v)] = nl;
            pmask |= llow[nl];
            ++nl;
        }
        X.nl = nl;
        X.fw.assign(Kt, Kt + R);
        X.fw.insert(X.fw.end(), lv, lv + nl);
        X.fw.insert(X.fw.end(), llow, llow + nl);
        X.kdim = (R - rD) - nl;
    };
    // build_fast in KF.cw words per vector (XFM fix round 1): the same construction (items, col_j, private-pivot
    // elimination, W phase on the kernel basis, q = beta'.omega, lv over the non-beta_D coordinates)
    std::vector<const uint64_t*> itT, itK;
    std::vector<uint8_t> itB;
    std::vector<uint64_t> wcol, wpv, wpc, wKt, wv;
    std::vector<int> wdep, wpcol, wpidx;
    auto build_fast_w = [&](KEntry& E, const uint64_t* odd, XLaw& X) {
        ensure_xfast(E);
        ++M.fast_laws;
        const int C = KF.cw, R = KF.rhoX;
        const size_t RC = (size_t)R * (size_t)C;
        itT.clear();
        itK.clear();
        itB.clear();
        for (size_t w = 0; w < WA; ++w)
            for (uint64_t y = odd[w]; y; y &= y - 1) {
                const size_t a = w * 64 + (size_t)__builtin_ctzll(y);
                itT.push_back(&KF.TcB[a * (size_t)C]);
                itK.push_back(&KF.KcB[a * (size_t)C]);
                itB.push_back(bb_[a]);
            }
        for (size_t x = 0; x < E.xe.size(); ++x)
            if (E.xe[x] & 1) {
                itT.push_back(&E.xT[x * (size_t)C]);
                itK.push_back(&E.xK[x * (size_t)C]);
                itB.push_back(0);
            }
        const size_t m = itT.size();
        wcol.assign(RC, 0);
        wKt.resize(RC);
        wpv.resize(RC);
        wpc.resize(RC);
        wv.assign((size_t)7 * C, 0);
        wdep.resize((size_t)R + 1);
        wpcol.resize((size_t)R + 1);
        wpidx.resize((size_t)65 * C);
        uint64_t *col = wcol.data(), *Kt = wKt.data();
        uint64_t *tc = wv.data(), *d0 = tc + C, *d1 = d0 + C, *lin = d1 + C, *tv = lin + C, *pmk = tv + C;
        uint64_t* om = pmk + C;
        for (size_t i = 0; i < m; ++i) {
            const uint64_t* t = itT[i];
            for (int u = 0; u < C; ++u)
                for (uint64_t tt = t[u]; tt; tt &= tt - 1) {
                    uint64_t* c = col + (size_t)(u * 64 + __builtin_ctzll(tt)) * C;
                    for (int q = 0; q < C; ++q) c[q] ^= itK[i][q];
                }
            const uint64_t bm = itB[i] ? ~0ull : 0ull;
            for (int q = 0; q < C; ++q) {
                d1[q] ^= d0[q] & t[q];
                d0[q] ^= t[q];
                lin[q] ^= bm & t[q];
            }
        }
        int npv = 0, nker = 0;
        law_kernelw<0>(C, R, false, col, d1, lin, tv, tc, pmk, wpv.data(), wpc.data(), wpidx.data(),
                       wpidx.data() + 64 * C, Kt, wdep.data(), wpcol.data(), npv, nker, om);
        X.fast = true;
        X.cw = C;
        X.q.assign((size_t)WF + 1, 0);
        k_xor_beta_x(KF, om, X.q.data());
        X.fw.assign(Kt, Kt + RC);
        X.lp.clear();
        int nl = 0;
        std::fill(pmk, pmk + C, 0ull);   // (law_kernelw's pivot mask and index are free now)
        int* pidx = wpidx.data();
        for (int j = rD; j < R; ++j) {   // pivot-indexed (reduce_low; no combination tracked)
            std::copy(Kt + (size_t)j * C, Kt + (size_t)(j + 1) * C, tc);
            reduce_low<0>(tc, nullptr, C, pmk, pidx, X.fw.data() + RC, nullptr);
            int p = -1;
            for (int u = 0; u < C && p < 0; ++u)
                if (tc[u]) p = u * 64 + __builtin_ctzll(tc[u]);
            if (p < 0) continue;
            X.fw.insert(X.fw.end(), tc, tc + C);
            X.lp.push_back(p);
            pidx[p] = nl;
            pmk[p >> 6] |= 1ull << (p & 63);
            ++nl;
        }
        X.nl = nl;
        X.kdim = (R - rD) - nl;
    };
    auto build_law = [&](KEntry& E, const uint64_t* odd, XLaw& X) {
        if (KF.ok && KF.cw) build_fast_w(E, odd, X);
        else if (KF.ok) build_fast(E, odd, X);
        else build_generic(E, odd, X);
    };
    // fast laws: the beta' coordinates of the detector part of v (WD words; destroyed): beta_D's (false when v_D is
    // outside span(beta_D))
    auto coords_D = [&](uint64_t* v, uint64_t& sD) {
        sD = 0;
        for (int j = 0; j < rD; ++j)
            if (bit_at(v, pD_[(size_t)j])) {
                for (int w = 0; w < WD; ++w) v[w] ^= bDd_[(size_t)j * WD + (size_t)w];
                sD |= 1ull << j;
            }
        return !any_word(v, (size_t)WD);
    };
    // (fast) v (WF words, internal layout; destroyed) in the law q + beta'.W^perp, v already holding q
    std::vector<uint64_t> ow((size_t)WO + 1, 0);
    std::vector<uint64_t> zw((size_t)2 * std::max(KF.cw, 1));
    // the cw-word forms (X.cw > 0): z <- the beta_D coordinates of v_D (destroyed); false when outside span(beta_D)
    auto coords_D_w = [&](uint64_t* v, uint64_t* z) {
        std::fill(z, z + KF.cw, 0ull);
        for (int j = 0; j < rD; ++j)
            if (bit_at(v, pD_[(size_t)j])) {
                for (int w = 0; w < WD; ++w) v[w] ^= bDd_[(size_t)j * WD + (size_t)w];
                z[j >> 6] |= 1ull << (j & 63);
            }
        return !any_word(v, (size_t)WD);
    };
    auto kt_sum = [&](const XLaw& X, const uint64_t* z, uint64_t* r) {   // r <- XOR_{j : z_j} Kt[j]
        const int C = X.cw;
        std::fill(r, r + C, 0ull);
        for (int u = 0; u < C; ++u)
            for (uint64_t y = z[u]; y; y &= y - 1) {
                const uint64_t* k = &X.fw[(size_t)(u * 64 + __builtin_ctzll(y)) * C];
                for (int q = 0; q < C; ++q) r[q] ^= k[q];
            }
    };
    auto fast_in_w = [&](const XLaw& X, uint64_t* v) {
        uint64_t* z = zw.data();
        uint64_t* r = z + X.cw;
        if (!coords_D_w(v, z)) return false;
        uint64_t* o = ow.data();
        std::copy(v + WD, v + WF, o);
        for (int j = 0; j < rD; ++j)
            if ((z[j >> 6] >> (j & 63)) & 1ull) {
                const uint64_t* b = betaO_.data() + (size_t)j * WO;
                for (int w = 0; w < WO; ++w) o[w] ^= b[w];
            }
        for (int i = 0; i < rhoL_; ++i)
            if (bit_at(o, pL_[(size_t)i])) {
                for (int w = 0; w < WO; ++w) o[w] ^= bLo_[(size_t)i * WO + (size_t)w];
                z[(rD + i) >> 6] |= 1ull << ((rD + i) & 63);
            }
        for (int t = 0; t < KF.nn; ++t)
            if (bit_at(o, KF.np[(size_t)t])) {
                for (int w = 0; w < WO; ++w) o[w] ^= KF.nv[(size_t)t * WO + (size_t)w];
                z[(rho_ + t) >> 6] |= 1ull << ((rho_ + t) & 63);
            }
        if (any_word(o, (size_t)WO)) return false;
        kt_sum(X, z, r);
        return !any_word(r, (size_t)X.cw);
    };
    auto fast_det_in_w = [&](const XLaw& X, uint64_t* v) {
        uint64_t* z = zw.data();
        uint64_t* r = z + X.cw;
        if (!coords_D_w(v, z)) return false;
        kt_sum(X, z, r);
        const int C = X.cw;
        const size_t RC = (size_t)KF.rhoX * (size_t)C;
        for (int q = 0; q < X.nl; ++q)
            if ((r[X.lp[(size_t)q] >> 6] >> (X.lp[(size_t)q] & 63)) & 1ull)
                for (int u = 0; u < C; ++u) r[u] ^= X.fw[RC + (size_t)q * C + (size_t)u];
        return !any_word(r, (size_t)C);
    };
    auto fast_in = [&](const XLaw& X, uint64_t* v) {
        if (X.cw) return fast_in_w(X, v);
        uint64_t z;
        if (!coords_D(v, z)) return false;
        uint64_t* o = ow.data();
        std::copy(v + WD, v + WF, o);
        for (uint64_t y = z; y; y &= y - 1) {
            const uint64_t* b = betaO_.data() + (size_t)__builtin_ctzll(y) * WO;
            for (int w = 0; w < WO; ++w) o[w] ^= b[w];
        }
        for (int i = 0; i < rhoL_; ++i)
            if (bit_at(o, pL_[(size_t)i])) {
                for (int w = 0; w < WO; ++w) o[w] ^= bLo_[(size_t)i * WO + (size_t)w];
                z |= 1ull << (rD + i);
            }
        for (int t = 0; t < KF.nn; ++t)
            if (bit_at(o, KF.np[(size_t)t])) {
                for (int w = 0; w < WO; ++w) o[w] ^= KF.nv[(size_t)t * WO + (size_t)w];
                z |= 1ull << (rho_ + t);
            }
        if (any_word(o, (size_t)WO)) return false;
        uint64_t r = 0;
        const uint64_t* Kt = X.Kt();
        for (uint64_t y = z; y; y &= y - 1) r ^= Kt[__builtin_ctzll(y)];
        return r == 0;
    };
    // (fast) v_D (WD words; destroyed) in the law's detector support (v_D holding q_D)
    auto fast_det_in = [&](const XLaw& X, uint64_t* v) {
        if (X.cw) return fast_det_in_w(X, v);
        uint64_t sD;
        if (!coords_D(v, sD)) return false;
        uint64_t r = 0;
        const uint64_t *Kt = X.Kt(), *lv = X.lv(KF.rhoX), *llow = X.llow(KF.rhoX);
        for (uint64_t y = sD; y; y &= y - 1) r ^= Kt[__builtin_ctzll(y)];
        for (int q = 0; q < X.nl; ++q) r ^= lv[q] & (0 - (uint64_t)((r & llow[q]) != 0));
        return r == 0;
    };
    // v (WD words) in span(eD)? (fully reduced: one pass; v destroyed)
    auto in_det_span = [&](uint64_t* v, const std::vector<uint64_t>& eD, const std::vector<int>& eP) {
        for (size_t i = 0; i < eP.size(); ++i)
            if (bit_at(v, eP[i]))
                for (int w = 0; w < WD; ++w) v[w] ^= eD[i * (size_t)WD + (size_t)w];
        return !any_word(v, (size_t)WD);
    };
    auto clear_all = [&]() {
        M.index.clear();
        M.entries.clear();
        M.lawidx.clear();
        M.laws.clear();
        ++M.clears;
    };
    // the law of [h, K] (T = h): the entry's own law, built on first use (M.hkey = h's key)
    auto ensure_same = [&](KEntry& E) {
        if (E.same_built) return;
        std::fill(M.acc.begin(), M.acc.end(), 0ull);
        hi_images(M.hkey.data(), M.acc.data());
        for (int k = 0; k < O; ++k) M.sg[(size_t)k] = E.rows[(size_t)k].ts;
        strings(E, M.sg.data(), M.acc.data());
        build_law(E, M.hkey.data(), E.same);
        for (int u = 0; u < WF; ++u) E.same.q[(size_t)u] ^= M.acc[(size_t)u];
        E.same_built = true;
    };
    n_out = n_lossy = n_coin = 0;
    for (size_t s = s0; s < s1; ++s) {
        const uint8_t* db = dets + s * nbD;
        if (!cx && hoff[s + 1] == hoff[s] && foff[s + 1] == foff[s]) {
            // nothing fired, nothing hypothesised: K = 1, both laws are the point 0, pass = [d = 0]
            uint8_t acc = 0;
            for (size_t b = 0; b + 1 < nbD; ++b) acc |= db[b];
            if (nbD) acc |= db[nbD - 1] & blast;
            out[s] = acc ? 0.0 : 1.0;
            n_out += acc != 0;
            continue;
        }
        size_t nh;
        const int32_t* hv = canon_view(hids + hoff[s], hoff[s + 1] - hoff[s], M.hbuf, nh);
        if (nbD) {
            std::memcpy(dw.data(), db, nbD);
            dw[(size_t)WD - 1] &= dlast;
        }
        // the memo entry of h's composite (content key)
        k_key(hv, nh, M.hkey.data());
        M.hkey.resize(3 * WA);
        int id;
        auto it = M.index.find(M.hkey);
        if (it == M.index.end()) {
            if (M.entries.size() >= cap_) clear_all();
            KEntry E;
            k_build(M.hkey.data(), E, M.ks);   // may throw (internal checks): the memo is unchanged then
            id = (int)M.entries.size();
            M.entries.push_back(std::move(E));
            M.index.emplace(M.hkey, id);
        } else {
            id = it->second;
        }
        KEntry& E = M.entries[(size_t)id];
        flips(hv, nh, M.fh.data());
        n_lossy += E.lossy;
        k_frames(E, M.fh.data(), dw.data(), M.fobs.data());
        if (E.lossy) {   // ERRATA E4: the lossy observables' frame c from law([h, K]) at d
            if (!E.lf_built) {
                ensure_same(E);
                k_lossy_setup(E, E.same, KF);
            }
            k_lossy_frames(E, M.fh.data(), dw.data(), M.fobs.data(), M.lfu.data());
        }
        if (cx)
            for (int k = 0; k < O; ++k) {
                const KEntry::Row& R = E.rows[(size_t)k];
                cx->lossy.push_back(R.lossy);
                cx->y.push_back(R.y);
                cx->frame.push_back((uint8_t)bit_at(M.fobs.data(), k));
                cx->axes.insert(cx->axes.end(), E.S.begin() + R.s0, E.S.begin() + R.s1);
                cx->piv.insert(cx->piv.end(), E.P.begin() + R.p0, E.P.begin() + R.p1);
                cx->axes_off.push_back((int64_t)cx->axes.size());
                cx->piv_off.push_back((int64_t)cx->piv.size());
            }
        if (!out) continue;
        // the corrected shot: T's lines, then K = Z[f_K] K_diag; its law at (d, c = 0)
        size_t nt;
        const int32_t* tv = canon_view(fids + foff[s], foff[s + 1] - foff[s], M.tbuf, nt);
        uint64_t* row = M.row.data();
        const bool same_list = nt == nh && (tv == hv || std::equal(tv, tv + nt, hv));
        if (same_list) std::copy(M.fh.begin(), M.fh.begin() + WF, row);
        else flips(tv, nt, row);
        if (!same_list) k_key(tv, nt, M.tkey.data());
        const XLaw* X;
        if (same_list || std::equal(M.tkey.begin(), M.tkey.begin() + (long)(3 * WA), M.hkey.begin())) {
            // T's composite is h's: the entry's own law; law(h)'s detector support is its (K commutes with every
            // detector parity's X and has no detector Z)
            ensure_same(E);
            X = &E.same;
            for (int w = 0; w < WD; ++w) vv[(size_t)w] = dw[(size_t)w] ^ M.fh[(size_t)w] ^ X->q[(size_t)w];
            n_out += X->fast ? !fast_det_in(*X, vv.data()) : !in_det_span(vv.data(), X->eD, X->eP);
        } else {
            if (!E.sup_built) k_support(T, E);
            for (int w = 0; w < WD; ++w) vv[(size_t)w] = dw[(size_t)w] ^ M.fh[(size_t)w] ^ E.gD[(size_t)w];
            n_out += !in_det_span(vv.data(), E.eD, E.eP);
            const uint64_t* tk = M.tkey.data();
            hi_images(tk, row);
            for (int k = 0; k < O; ++k) {   // tau_T(S_k): the sign of K's strings (step 6)
                const KEntry::Row& R = E.rows[(size_t)k];
                int p = 0;
                for (uint32_t t = R.w0; t < R.w1; t += 2) p ^= __builtin_parityll(tk[2 * WA + E.Sw[t]] & E.Sw[t + 1]);
                M.sg[(size_t)k] = (uint8_t)p;
            }
            strings(E, M.sg.data(), row);
            M.lkey[0] = (uint64_t)id;
            std::copy(tk, tk + WA, M.lkey.begin() + 1);
            auto li = M.lawidx.find(M.lkey);
            int lid;
            if (li == M.lawidx.end()) {
                if (M.laws.size() >= cap_) {
                    M.lawidx.clear();
                    M.laws.clear();
                    ++M.law_clears;
                }
                XLaw L;
                build_law(E, tk, L);
                lid = (int)M.laws.size();
                M.laws.push_back(std::move(L));
                M.lawidx.emplace(M.lkey, lid);
            } else {
                lid = li->second;
            }
            X = &M.laws[(size_t)lid];
        }
        for (int u = 0; u < WF; ++u) row[u] ^= X->q[(size_t)u];
        for (int w = 0; w < WO; ++w) row[WD + w] ^= M.fobs[(size_t)w];
        for (int w = 0; w < WD; ++w) row[w] ^= dw[(size_t)w];
        bool in;
        if (X->fast) {
            in = fast_in(*X, row);
        } else {
            const size_t rk = X->piv.size();   // (d, 0) - offset in span(coins)? (fully reduced: one pass)
            for (size_t i = 0; i < rk; ++i)
                if (bit_at(row, X->piv[i]))
                    for (int u = 0; u < WF; ++u) row[u] ^= X->coins[i * (size_t)WF + (size_t)u];
            in = !any_word(row, (size_t)WF);
        }
        out[s] = in ? (X->kdim ? std::ldexp(1.0, -X->kdim) : 1.0) : 0.0;
        n_coin += X->kdim > 0;
    }
}

void XdemSampler::k_optimal(const int32_t* h, size_t nh, const uint64_t* s, std::vector<KObs>& out) const {
    require_full_mode("XdemSampler.k_optimal");
    for (size_t j = 0; j < nh; ++j)
        if (h[j] < 0 || (size_t)h[j] >= L_)
            throw std::out_of_range("XdemSampler.k_optimal: line id " + std::to_string(h[j]) +
                                    " is outside [0, num_lines = " + std::to_string(L_) + ")");
    std::vector<int32_t> buf;
    size_t n;
    const int32_t* hv = canon_view(h, (int64_t)nh, buf, n);
    std::vector<uint64_t> key(3 * (size_t)WA_ + 1, 0);
    k_key(hv, n, key.data());
    KEntry E;
    KScratch X;
    k_build(key.data(), E, X);
    std::vector<uint64_t> fh((size_t)WF_ + 1, 0), d((size_t)WD_ + 1, 0), fobs((size_t)WO_ + 1, 0);
    for (size_t j = 0; j < n; ++j)
        for (uint64_t t = loff_[(size_t)hv[j]]; t < loff_[(size_t)hv[j] + 1]; ++t) fh[lent_[t].word] ^= lent_[t].mask;
    std::copy(s, s + WD_, d.begin());
    if (WD_ && (D_ & 63)) d[(size_t)WD_ - 1] &= (1ull << (D_ & 63)) - 1;
    k_frames(E, fh.data(), d.data(), fobs.data());
    if (E.lossy) {   // ERRATA E4: law([h, K]) by the generic law (score_optimal's own path is the fast one when set up)
        XLaw Xh;
        LawScratch LS;
        std::vector<uint64_t> acc((size_t)WF_ + 1, 0);
        std::vector<uint8_t> sg((size_t)O_ + 1, 0);
        k_hi_images(key.data(), acc.data());
        for (int k = 0; k < O_; ++k) sg[(size_t)k] = E.rows[(size_t)k].ts;
        k_strings(E, sg.data(), acc.data());
        k_law_generic(E, key.data(), Xh, LS);
        for (int u = 0; u < WF_; ++u) Xh.q[(size_t)u] ^= acc[(size_t)u];
        k_lossy_setup(E, Xh, KFast());
        std::vector<uint64_t> u((size_t)WF_ + (size_t)WO_ + 1, 0);
        k_lossy_frames(E, fh.data(), d.data(), fobs.data(), u.data());
    }
    out.assign((size_t)O_, KObs());
    for (int k = 0; k < O_; ++k) {
        const KEntry::Row& R = E.rows[(size_t)k];
        KObs& o = out[(size_t)k];
        o.lossy = R.lossy != 0;
        o.P.assign(E.P.begin() + R.p0, E.P.begin() + R.p1);
        o.S.assign(E.S.begin() + R.s0, E.S.begin() + R.s1);
        o.y = R.y;
        o.frame = (uint8_t)bit_at(fobs.data(), k);
    }
}

void XdemSampler::correction(size_t shots, const uint8_t* dets, const int64_t* hoff, const int32_t* hids, size_t nhids,
                             Correction corr, XdemCorrectionOut& out) {
    require_full_mode("XdemSampler.correction");
    if (corr == Correction::None) throw std::invalid_argument("correction(): nothing to export for \"none\"");
    std::lock_guard<std::mutex> lk(mu_);
    if (corr == Correction::R2b && !r2b_.first)
        throw XdemFileError("correction(correction=\"r2b\"): the file is not in canonical single-stage form at t_c: " +
                            r2b_.second + "; pass correction=\"optimal\" or \"none\"");
    check_lines_csr("XdemSampler.correction", "hypothesis", shots, hoff, hids, nhids, L_);
    out = XdemCorrectionOut();
    if (corr == Correction::Optimal) {
        out.axes_off.assign(1, 0);
        out.piv_off.assign(1, 0);
        score_optimal(shots, dets, nullptr, nullptr, hoff, hids, nullptr, &out);
        return;
    }
    // "r2b": the guard's action and c from score_lines' own code (neither reads the fired lines: T = h here), then
    // eta^> and tau_K per shot (SPEC §4.4 step 1)
    std::vector<double> pass(shots);
    std::vector<int8_t> act(shots);
    out.c.assign(shots * (size_t)O_, 0);
    XdemLinesOptions opt;
    opt.corr = Correction::R2b;
    score_lines_locked(shots, dets, hoff, hids, nhids, hoff, hids, nhids, pass.data(), opt, act.data(), out.c.data(),
                       false);
    out.applied.resize(shots);
    out.late_off.assign(1, 0);
    out.tau_off.assign(1, 0);
    std::vector<int32_t> buf;
    std::vector<std::pair<int, int>> eta;
    std::vector<uint64_t> tauk;
    for (size_t s = 0; s < shots; ++s) {
        out.applied[s] = act[s] == kLinesApplied;
        size_t nh;
        const int32_t* hv = canon_view(hids + hoff[s], hoff[s + 1] - hoff[s], buf, nh);
        const size_t nlt = (size_t)(std::lower_bound(hv, hv + nh, F_.tc, [](int32_t a, int64_t b) {
                                        return (int64_t)a < b;
                                    }) - hv);
        r2b_k(hv, nlt, eta, &tauk);
        for (const auto& [a, e] : eta) {
            out.late_axis.push_back(a);
            out.late_eta.push_back((int8_t)e);
        }
        out.late_off.push_back((int64_t)out.late_axis.size());
        for (size_t w = 0; w < tauk.size(); ++w)
            for (uint64_t y = tauk[w]; y; y &= y - 1) out.tau_axis.push_back((int32_t)(w * 64 + __builtin_ctzll(y)));
        out.tau_off.push_back((int64_t)out.tau_axis.size());
    }
}

XdemCounters XdemSampler::counters() const {
    std::lock_guard<std::mutex> lk(mu_);
    XdemCounters c;
    for (const auto& T : ts_) {
        c.shots += T->shots;
        c.ext_shots += T->ext_shots;
        c.coin_shots += T->coin_shots;
        c.cache_hits += T->hits;
        c.cache_misses += T->misses;
        c.cache_clears += T->clears;
        c.cache_entries += T->entries.size();
    }
    c.cache_cap = cap_;
    c.lines_shots = lines_shots_;
    c.lines_applied = lines_applied_;
    c.lines_withheld = lines_withheld_;
    c.lines_coin_after = lines_coin_after_;
    c.lines_outside = lines_outside_;
    c.lines_lossy = lines_lossy_;
    c.kmemo_entries = km_ ? km_->entries.size() : 0;
    c.kmemo_clears = km_ ? km_->clears : 0;
    c.kmemo_law_clears = km_ ? km_->law_clears : 0;
    c.kfast_laws = km_ ? km_->fast_laws : 0;
    for (const auto& M : km_extra_) {
        c.kmemo_entries += M->entries.size();
        c.kmemo_clears += M->clears;
        c.kmemo_law_clears += M->law_clears;
        c.kfast_laws += M->fast_laws;
    }
    c.num_cspaces = centries_.size();
    c.thread_slots = ts_.size();
    return c;
}

void score_plain(size_t shots, int O, const uint8_t* obs, const uint8_t* flips, double* out) {
    const size_t nbO = (size_t)(O + 7) / 8;
    for (size_t s = 0; s < shots; ++s) {
        bool ok = true;
        const uint8_t* f = flips + s * (size_t)O;
        for (int o = 0; o < O; ++o) {
            if (f[o] > 1) throw std::invalid_argument("score_plain: flips must be 0 or 1");
            const int v = (obs[s * nbO + (size_t)(o >> 3)] >> (o & 7)) & 1;
            ok &= v == (int)f[o];
        }
        out[s] = ok ? 1.0 : 0.0;
    }
}

}  // namespace qeccore::xdem
