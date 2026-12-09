// test_pext_plan — the xdem sampler's PextPlan software bit compress (Hacker's Delight 7-4), which the portable
// wheels (no -march, so no __BMI2__) and ARM64 run in place of _pext_u64. It is forced here on any host through
// PextPlan::apply_soft and compared, value for value, with
//  * _pext_u64 (the path of a -march=native build on a BMI2 host), when this test is compiled with __BMI2__, and
//  * a bit-by-bit reference compress, everywhere;
// and apply() (whatever this build selects) equals both.
// Masks: 0, ~0, every single bit, every contiguous run, alternating / sparse patterns and 20000 random masks of
// densities 1/64 .. 63/64; values: 0, ~0, the mask, its complement and random words.
// Must end main() with REPORT() — see check.hpp.
#include "check.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "qeccore/xdem_sampler.hpp"

using qeccore::xdem::PextPlan;

static uint64_t ref_pext(uint64_t v, uint64_t m) {
    uint64_t out = 0;
    int k = 0;
    for (int b = 0; b < 64; ++b) {
        if ((m >> b) & 1u) {
            out |= ((v >> b) & 1u) << k;
            ++k;
        }
    }
    return out;
}

static long long g_cases = 0;
static long long g_bad = 0;

static void check_mask(uint64_t m, std::mt19937_64& rng) {
    const PextPlan p = PextPlan::make(m);
    CHECK(p.mask == m);
    std::vector<uint64_t> vals = {0ull, ~0ull, m, ~m, 0x5555555555555555ull, 0xAAAAAAAAAAAAAAAAull};
    for (int i = 0; i < 24; ++i) vals.push_back(rng());
    for (uint64_t v : vals) {
        const uint64_t soft = p.apply_soft(v);
        const uint64_t ref = ref_pext(v, m);
        bool ok = soft == ref && p.apply(v) == ref;
#if defined(__BMI2__)
        ok = ok && soft == _pext_u64(v, m);
#endif
        ++g_cases;
        if (!ok) {
            if (g_bad < 5)
                std::printf("pext mismatch: mask %016llx v %016llx soft %016llx ref %016llx\n",
                            (unsigned long long)m, (unsigned long long)v, (unsigned long long)soft,
                            (unsigned long long)ref);
            ++g_bad;
        }
    }
}

int main() {
    std::mt19937_64 rng(0x7065787450ull);
    check_mask(0ull, rng);
    check_mask(~0ull, rng);
    for (int b = 0; b < 64; ++b) check_mask(1ull << b, rng);
    for (int lo = 0; lo < 64; ++lo)
        for (int len = 1; lo + len <= 64; ++len)
            check_mask((len == 64 ? ~0ull : ((1ull << len) - 1)) << lo, rng);
    for (uint64_t m : {0x5555555555555555ull, 0xAAAAAAAAAAAAAAAAull, 0x0101010101010101ull, 0x8000000000000001ull,
                       0xF0F0F0F0F0F0F0F0ull, 0x00000000FFFFFFFFull, 0xFFFFFFFF00000000ull, 0x8421084210842108ull})
        check_mask(m, rng);
    for (int i = 0; i < 20000; ++i) {
        const int dens = 1 + i % 63;   // P(bit set) = dens / 64
        uint64_t m = 0;
        for (int b = 0; b < 64; ++b)
            if ((int)(rng() % 64) < dens) m |= 1ull << b;
        check_mask(m, rng);
    }
#if defined(__BMI2__)
    std::printf("pext_plan: %lld cases vs _pext_u64 and the reference, %lld mismatches (BMI2 build)\n", g_cases, g_bad);
#else
    std::printf("pext_plan: %lld cases vs the reference, %lld mismatches (no BMI2 in this build)\n", g_cases, g_bad);
#endif
    CHECK(g_bad == 0);
    CHECK(g_cases > 600000);
    REPORT();
}
