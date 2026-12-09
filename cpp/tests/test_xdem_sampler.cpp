// test_xdem_sampler — qeccore::xdem::XdemSampler (SPEC §1.2, §4.7).
//
//  * ordered composition (Review Focus 1): the ORDER file (lines 0 and 2 share p = 0.5, so one chain walked first;
//    line 1, p = 0.6, negates line 2's rotation): every shot that fired all three lines has D0 = 0 (the file-order
//    composite; the walk order 0, 2, 1 gives D0 = 1), over 2e4 shots on both paths; and the forced sets {0, 2} -> D0 = 1,
//    {0, 1, 2} in any order -> D0 = 0, {0, 0, 1, 2, 2} -> {1} -> D0 = 0 on every shot; sample() without fired lists
//    gives the fired call's bytes;
//  * stream identity: identical bytes (dets, obs, cspace, C table) at threads 1/2/8 and on a repeated call, both paths;
//    different bytes for seeds 1 and 2; sample(n) is a prefix of sample(m); first_block = b returns shots
//    [1024 b, ...) of the stream; fired = true gives the same bytes;
//  * lossy_frame_e4 (ERRATA E4): the optimal correction's frame on lossy observables, both law paths;
//  * malformed_file_refused_by_name: an empty src_line + p outside [0, 1] is refused by name (no out-of-bounds read).
// argv[1] = tests/data/xdem. Must end main() with REPORT() — see check.hpp.
#include "check.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#if defined(__GLIBC__)
#include <malloc.h>   // malloc_usable_size (the padded-block check)
#endif
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>   // getpid (POSIX: the tests build on Linux and macOS)
#include <unordered_map>
#include <vector>

#include "qeccore/xdem_file.hpp"
#include "qeccore/xdem_sampler.hpp"

using namespace qeccore::xdem;

static std::string g_dir;

// A temp file with a name unique to this process and call (fix round, review M9): concurrent runs (ctest -j, the base
// and head builds of the ARM kit, two agents) never share a name. Removed when it goes out of scope.
struct TempXdem {
    std::filesystem::path p;
    TempXdem(const std::string& tag, const std::string& content) {
        static std::mt19937_64 rng((uint64_t)std::random_device{}() ^ ((uint64_t)getpid() << 20));
        char sfx[24];
        std::snprintf(sfx, sizeof sfx, "%016llx", (unsigned long long)rng());
        p = std::filesystem::temp_directory_path() /
            ("xtim_test_" + std::to_string((long long)getpid()) + "_" + sfx + "_" + tag + ".xdem");
        std::ofstream os(p, std::ios::binary);
        os.write(content.data(), (std::streamsize)content.size());
    }
    ~TempXdem() {
        std::error_code ec;
        std::filesystem::remove(p, ec);
    }
    TempXdem(const TempXdem&) = delete;
    TempXdem& operator=(const TempXdem&) = delete;
    std::string str() const { return p.string(); }
};

static std::string slurp(const std::string& name) {
    std::ifstream f(g_dir + "/" + name);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static const char* kOrder =
    "xdem 1 detectors 1 observables 0 gauge 1 hidden 1 tc 3\n"
    "axis Q0 img D0 gauge g0\n"
    "axis Q1 img D0 gauge g0 hidden h0\n"
    "error(0.5) rot +Q1\n"
    "error(0.6) x Q0\n"
    "error(0.5) rot +Q0\n";

struct Out {
    std::vector<uint8_t> d, o;
    std::vector<int32_t> c;
    std::vector<std::vector<uint64_t>> table;
    XdemFired f;
};

static Out run(XdemSampler& S, size_t n, uint64_t seed, int threads, uint64_t fb = 0, bool fired = false) {
    Out r;
    r.d.resize(n * S.det_bytes());
    r.o.resize(n * S.obs_bytes());
    r.c.resize(n);
    S.sample(n, seed, threads, r.d.data(), r.o.data(), r.c.data(), fb, fired ? &r.f : nullptr);
    r.table = S.cspaces();
    return r;
}

static void ordered_composition() {
    for (bool general : {false, true}) {
        XdemSampler S(parse(kOrder), kDefaultCacheCap, general);
        CHECK(S.fast_path() == !general);
        const size_t n = 20000;
        const Out r = run(S, n, 1, 1, 0, true);
        size_t all3 = 0, bad = 0;
        for (size_t s = 0; s < n; ++s) {
            const int64_t a = r.f.off[s], b = r.f.off[s + 1];
            if (b - a == 3 && r.f.ids[a] == 0 && r.f.ids[a + 1] == 1 && r.f.ids[a + 2] == 2) {
                ++all3;
                bad += r.d[s] & 1u;
            }
        }
        std::fprintf(stderr, "  ORDER (%s): %zu of %zu shots fired lines 0, 1, 2; D0 = 1 on %zu of them\n",
                     general ? "general" : "fast", all3, n, bad);
        CHECK(all3 > 1000);
        CHECK_EQ(bad, (size_t)0);
        const Out plain = run(S, n, 1, 1);   // sample() (no fired lists: the walk-gather path) gives the same bytes
        CHECK(plain.d == r.d);
        const std::vector<std::pair<std::vector<int>, int>> fixed = {
            {{0, 2}, 1}, {{0, 1, 2}, 0}, {{2, 1, 0}, 0}, {{1, 2, 0}, 0}, {{0, 0, 1, 2, 2}, 0}, {{0, 2, 1, 1}, 1}};
        for (const auto& [ids, want] : fixed) {
            XdemSampler F(parse(kOrder), kDefaultCacheCap, general);
            std::vector<uint8_t> d(500), o(0);
            std::vector<int32_t> c(500);
            F.sample_fixed(ids, 500, 3, d.data(), o.data(), c.data());
            size_t wrong = 0;
            for (uint8_t x : d) wrong += (int)(x & 1u) != want;
            CHECK_EQ(wrong, (size_t)0);
        }
    }
}

static void stream_identity(const char* file, bool general) {
    const std::string text = slurp(file);
    const size_t n = 20000;
    Out ref;
    {
        XdemSampler S(parse(text), kDefaultCacheCap, general);
        CHECK(S.fast_path() == !general);
        ref = run(S, n, 1, 1);
    }
    for (int th : {2, 8}) {
        XdemSampler S(parse(text), general ? 3 : kDefaultCacheCap, general);   // general: a tiny cache, same bytes
        const Out r = run(S, n, 1, th);
        CHECK(r.d == ref.d && r.o == ref.o && r.c == ref.c && r.table == ref.table);
    }
    {
        XdemSampler S(parse(text), kDefaultCacheCap, general);
        const Out a = run(S, n, 1, 8);
        const Out b = run(S, n, 1, 1);   // repeated call, same seed
        CHECK(a.d == ref.d && b.d == ref.d && a.o == b.o && a.c == b.c);
        const Out c = run(S, n, 2, 8);
        CHECK(c.d != ref.d);
        const Out f = run(S, n, 1, 3, 0, true);   // fired: the same bytes
        CHECK(f.d == ref.d && f.o == ref.o && f.c == ref.c);
        CHECK_EQ(f.f.off.size(), n + 1);
    }
    {
        XdemSampler S(parse(text), kDefaultCacheCap, general);
        const Out p = run(S, 5000, 1, 3);   // prefix
        CHECK(std::memcmp(p.d.data(), ref.d.data(), p.d.size()) == 0);
        CHECK(std::memcmp(p.o.data(), ref.o.data(), p.o.size()) == 0);
        const Out q = run(S, 4096, 1, 4, 7);   // first_block = 7: shots [7168, 11264)
        const size_t s0 = 7 * 1024;
        CHECK(std::memcmp(q.d.data(), ref.d.data() + s0 * S.det_bytes(), q.d.size()) == 0);
        CHECK(std::memcmp(q.o.data(), ref.o.data() + s0 * S.obs_bytes(), q.o.size()) == 0);
    }
}

static void stream_identities() {
    for (const char* f : {"cultivation_d5.xdem", "ex422_obs.xdem", "synth/boundary_r64.xdem"})
        for (bool g : {false, true}) stream_identity(f, g);
}

// Task 12 fix round 1: after sampling at 8 threads (plain, then fired, then plain), no 64-byte line holds per-shot
// scratch of two different thread slots (the false sharing that cost +33-40 % at 8-16 threads), and every scratch
// block is 64-byte aligned. Time-free: addresses only.
static void slot_scratch_lines_are_private() {
    XdemSampler S(parse(slurp("cultivation_d3_faithful.xdem")));
    for (int fired = 0; fired < 3; ++fired) run(S, 40000, 5 + (uint64_t)fired, 8, 0, fired == 1);
    const auto sp = S.slot_scratch_spans();
    CHECK(sp.size() == 8);
    std::unordered_map<uintptr_t, size_t> owner;   // cache line -> slot
    bool shared = false, aligned = true;
    for (size_t t = 0; t < sp.size(); ++t)
        for (const auto& [a, n] : sp[t]) {
            aligned = aligned && a % 64 == 0;
            for (uintptr_t l = a / 64; l <= (a + n - 1) / 64; ++l) {
                auto it = owner.emplace(l, t).first;
                shared = shared || it->second != t;
            }
        }
    CHECK(aligned);
    CHECK(!shared);
#if defined(__GLIBC__)
    // the padded block itself (fr1 re-review m3): every scratch block owns whole lines, so no foreign allocation can
    // sit in the tail of a scratch line. slot_scratch_spans reports each block padded to whole lines; the heap block
    // behind it must be at least that large (a mutant that keeps the alignment but drops the round-up fails here).
    bool padded = true;
    for (const auto& v : sp)
        for (size_t i = 1; i < v.size(); ++i)   // [0] = the ThreadState (alignas(64): sizeof is whole lines)
            padded = padded && v[i].second % 64 == 0 && malloc_usable_size((void*)v[i].first) >= v[i].second;
    CHECK(padded);
    for (size_t n : {1, 2, 7, 8, 9, 16, 17}) {   // the allocator directly: a 64-byte aligned block of whole lines
        XdemLineAlloc<uint64_t> a;
        uint64_t* p = a.allocate(n);
        const size_t want = (n * 8 + 63) / 64 * 64;
        CHECK((uintptr_t)p % 64 == 0 && malloc_usable_size(p) >= want);
        a.deallocate(p, n);
    }
#endif
}

// Task 12 fix round 1: the general path computes its laws over kappa re-based to a lower-weight gauge basis. The
// weight never rises and falls on the canonical files whose basis is dense; on 300 random fired sets per file the
// general path's status (offset modulo the coins, coin span, C id content) equals the fast path's (file basis).
static std::vector<std::vector<uint64_t>> span_rref(std::vector<Bits> v) {   // fully reduced, pivot = highest bit
    std::vector<std::vector<uint64_t>> b;
    for (auto& x : v) {
        std::vector<uint64_t> y = x.w;
        for (const auto& r : b) {
            int p = -1;
            for (size_t w = r.size(); w-- > 0 && p < 0;)
                if (r[w]) p = (int)(w * 64 + 63 - (size_t)__builtin_clzll(r[w]));
            if ((y[(size_t)p >> 6] >> (p & 63)) & 1ull)
                for (size_t w = 0; w < y.size(); ++w) y[w] ^= r[w];
        }
        bool nz = false;
        for (uint64_t w : y) nz = nz || w;
        if (!nz) continue;
        int p = -1;
        for (size_t w = y.size(); w-- > 0 && p < 0;)
            if (y[w]) p = (int)(w * 64 + 63 - (size_t)__builtin_clzll(y[w]));
        for (auto& r : b)
            if ((r[(size_t)p >> 6] >> (p & 63)) & 1ull)
                for (size_t w = 0; w < y.size(); ++w) r[w] ^= y[w];
        b.push_back(y);
    }
    std::sort(b.begin(), b.end(), [](const auto& x, const auto& y) {
        return std::lexicographical_compare(x.rbegin(), x.rend(), y.rbegin(), y.rend());
    });
    return b;
}

static std::vector<uint64_t> reduce_by(std::vector<uint64_t> x, const std::vector<std::vector<uint64_t>>& b) {
    for (const auto& r : b) {
        int p = -1;
        for (size_t w = r.size(); w-- > 0 && p < 0;)
            if (r[w]) p = (int)(w * 64 + 63 - (size_t)__builtin_clzll(r[w]));
        if ((x[(size_t)p >> 6] >> (p & 63)) & 1ull)
            for (size_t w = 0; w < x.size(); ++w) x[w] ^= r[w];
    }
    return x;
}

static void general_path_rebasing() {
    long long fell = 0;
    uint64_t rng = 12345;
    auto next = [&] { return rng = rng * 6364136223846793005ull + 1442695040888963407ull; };
    for (const char* f : {"cultivation_d5.xdem", "color5_cultivation.xdem", "cultivation_d3_faithful.xdem",
                          "miniature_oracle.xdem", "ex422_obs.xdem"}) {
        const std::string text = slurp(f);
        XdemSampler G(parse(text), kDefaultCacheCap, true), Q(parse(text));
        CHECK(!G.fast_path() && Q.fast_path());
        const auto [wf, wl] = G.law_kappa_weights();
        std::fprintf(stderr, "  %s: kappa weight file %lld, re-based %lld\n", f, wf, wl);
        CHECK(wl <= wf);
        fell += wl < wf;
        CHECK(Q.law_kappa_weights() == std::make_pair(0LL, 0LL));
        size_t bad = 0;
        for (int t = 0; t < 300; ++t) {
            std::vector<int> ids;
            const int k = 1 + (int)(next() >> 60);
            for (int i = 0; i < k; ++i) ids.push_back((int)((next() >> 33) % G.num_lines()));
            Bits og, oq;
            std::vector<Bits> cg, cq;
            const int ig = G.status_of(ids, og, cg), iq = Q.status_of(ids, oq, cq);
            const auto bg = span_rref(cg), bq = span_rref(cq);
            bad += bg != bq || reduce_by(og.w, bg) != reduce_by(oq.w, bq) ||
                   G.cspaces_snapshot((size_t)ig, 1) != Q.cspaces_snapshot((size_t)iq, 1);
        }
        CHECK_EQ(bad, (size_t)0);
    }
    CHECK(fell > 0);
}

// fr1 re-review m4: r > 64 (multiword kappa, no fast path to compare with). On synth/boundary_r65 the forced general
// path's status_of (lookup) and law_of (the cache entry) equal the law over the FILE basis, law(F, compose(F, ids)):
// same coin span, same offset modulo the coins, and law_of's dim C = rank(coins) - rank(coins restricted to D).
static void general_path_rebasing_r65() {
    const std::string text = slurp("synth/boundary_r65.xdem");
    const File F = parse(text);
    CHECK(F.r > 64);
    XdemSampler G(parse(text), kDefaultCacheCap, true);
    CHECK(!G.fast_path());
    const auto [wf, wl] = G.law_kappa_weights();
    std::fprintf(stderr, "  boundary_r65 (r = %d): kappa weight file %lld, re-based %lld\n", F.r, wf, wl);
    CHECK(wl <= wf && wf > 0);
    uint64_t rng = 777;
    auto next = [&] { return rng = rng * 6364136223846793005ull + 1442695040888963407ull; };
    size_t bad = 0, nontrivial = 0;
    const size_t nw = words_for((long long)F.D + F.O);
    for (int t = 0; t < 2000; ++t) {
        std::vector<int> ids;
        const int k = 1 + (int)(next() >> 60);
        for (int i = 0; i < k; ++i) ids.push_back((int)((next() >> 33) % G.num_lines()));
        const Law ref = law(F, compose(F, ids));
        std::vector<Bits> rc = ref.coins;
        const auto br = span_rref(rc);
        nontrivial += !br.empty();
        Bits os, ol;
        std::vector<Bits> cs, cl;
        G.status_of(ids, os, cs);
        const int dimc = G.law_of(ids, ol, cl);
        const auto bs = span_rref(cs), bl = span_rref(cl);
        const auto ro = reduce_by(ref.offset.w, br);
        bad += bs != br || bl != br || reduce_by(os.w, bs) != ro || reduce_by(ol.w, bl) != ro;
        std::vector<Bits> cd = ref.coins;   // restricted to the detector bits
        for (auto& c : cd)
            for (size_t w = 0; w < nw; ++w) {
                const long long lo = 64LL * (long long)w;
                if (lo >= F.D) c.w[w] = 0;
                else if (lo + 64 > F.D) c.w[w] &= (1ull << (F.D - lo)) - 1;
            }
        bad += dimc != (int)br.size() - (int)span_rref(cd).size();
    }
    std::fprintf(stderr, "  boundary_r65: %zu of 2000 sets with coins\n", nontrivial);
    CHECK(nontrivial > 0);
    CHECK_EQ(bad, (size_t)0);
}

// ERRATA E4: the optimal correction's frame on lossy observables = the point of law([h, K])'s support restricted to
// them at d nearest h's flips (observable 0 first). kPair: L0 + L1 = d, both lossy; at d = 1 the frame is (0, 1) and
// the pass 1/2 (f_K = 0 and "none" score 0). kIndep: independent lossy observables, 1/4, frame = h's flips (1, 0).
static void lossy_frame_e4() {
    static const char* kPair =
        "xdem 1 detectors 1 observables 2 gauge 2 hidden 0 tc 1\n"
        "axis Q0 img D0 L0 gauge g0\n"
        "axis Q1 img D0 L1 gauge g1\n"
        "error(0.3) rot +Q0 +Q1\n";
    static const char* kIndep =
        "xdem 1 detectors 2 observables 2 gauge 4 hidden 0 tc 1\n"
        "axis Q0 img D0 L0 gauge g0\n"
        "axis Q1 img D0 gauge g1\n"
        "axis Q2 img D1 L1 gauge g2\n"
        "axis Q3 img D1 gauge g3\n"
        "error(0.3) L0 rot +Q0 +Q1 +Q2 +Q3\n";
    struct Case {
        const char* text;
        uint8_t d;
        double opt, none;
        uint8_t f0, f1;
    };
    const Case cases[] = {{kPair, 0, 0.5, 0.5, 0, 0}, {kPair, 1, 0.5, 0.0, 0, 1}, {kIndep, 0, 0.25, 0.25, 1, 0},
                          {kIndep, 3, 0.25, 0.25, 1, 0}};
    for (const Case& c : cases)
        for (bool general : {false, true}) {
            XdemSampler S(parse(c.text), 65536, general);
            const int64_t off[2] = {0, 1};
            const int32_t ids[1] = {0};
            const uint8_t dets[1] = {c.d};
            double p = -1;
            XdemLinesOptions o;
            S.score_lines(1, dets, off, ids, 1, off, ids, 1, &p, o);
            CHECK_EQ(p, c.opt);
            o.corr = Correction::None;
            S.score_lines(1, dets, off, ids, 1, off, ids, 1, &p, o);
            CHECK_EQ(p, c.none);
            XdemCorrectionOut x;
            S.correction(1, dets, off, ids, 1, Correction::Optimal, x);
            CHECK(x.lossy.size() == 2 && x.lossy[0] && x.lossy[1]);
            CHECK(x.frame.size() == 2 && x.frame[0] == c.f0 && x.frame[1] == c.f1);
            std::vector<KObs> k;
            const uint64_t sw[2] = {c.d, 0};
            S.k_optimal(ids, 1, sw, k);
            CHECK(k.size() == 2 && k[0].frame == c.f0 && k[1].frame == c.f1);
        }
    // E4 fix round 1 (SPEC §7 Q1): d outside law(h)'s detector support -> c = 0 on the lossy observables. kIndep plus
    // D2, flipped by line 1 only: h = {0}, d = D2 is outside (f_h = L0 would give frame (1, 0))
    static const char* kOut =
        "xdem 1 detectors 3 observables 2 gauge 4 hidden 0 tc 2\n"
        "axis Q0 img D0 L0 gauge g0\n"
        "axis Q1 img D0 gauge g1\n"
        "axis Q2 img D1 L1 gauge g2\n"
        "axis Q3 img D1 gauge g3\n"
        "error(0.3) L0 rot +Q0 +Q1 +Q2 +Q3\n"
        "error(0.1) D2\n";
    for (bool general : {false, true}) {
        XdemSampler S(parse(kOut), 65536, general);
        const int64_t off[2] = {0, 1};
        const int32_t ids[1] = {0};
        const uint8_t dets[1] = {4};
        XdemCorrectionOut x;
        S.correction(1, dets, off, ids, 1, Correction::Optimal, x);
        CHECK(x.frame.size() == 2 && x.frame[0] == 0 && x.frame[1] == 0);
        std::vector<KObs> k;
        const uint64_t sw[2] = {4, 0};
        S.k_optimal(ids, 1, sw, k);
        CHECK(k.size() == 2 && k[0].frame == 0 && k[1].frame == 0);
    }
}

// Review M3 (3c0c55c): construct() reads the file facts (r2b_available etc.) before the probability-range refusal. A
// programmatically built File with an empty src_line, lines at / after tc and a p outside [0, 1] must still be refused
// by name, with no out-of-bounds read of src_line first (an empty vector's data() is null: the old read crashed).
static void malformed_file_refused_by_name() {
    File F = parse("xdem 1 detectors 1 observables 0 gauge 1 hidden 1 tc 1\n"
                   "axis Q0 img D0 gauge g0\n"
                   "axis Q1 img D0 gauge g0 hidden h0\n"
                   "error(0.5) rot +Q1\n"
                   "error(0.6) x Q0\n"
                   "error(0.5) rot +Q0\n");
    CHECK(r2b_available(F).first == false);   // lines >= tc carry rotations: the reason text names the line
    CHECK(r2b_available(F).second == "line 6 (index \xe2\x89\xa5 tc) carries a rotation");
    F.src_line.clear();
    CHECK(r2b_available(F).second == "line 0 (index \xe2\x89\xa5 tc) carries a rotation");
    F.p[2] = 1.5;
    std::string msg;
    try {
        XdemSampler S(std::move(F));
    } catch (const XdemFileError& e) {
        msg = e.what();
    }
    CHECK(msg == "xdem: line 0: error probability outside [0, 1]");
}

// Synthetic CW >= 2 generator: builds a valid xdem v1 file with configurable (D, O, rD, rhoL, extra_g, extra_axes, p)
// that obeys header rank condition §3.5(b) and includes b=1 axes, non-trivial gauge completions (gc_eq_kg false when
// extra_g > 0), and interleaved x/rot lines.
static std::string make_synth_mw_xdem(int D, int O, int rD, int rhoL, int extra_g, int extra_axes, double p,
                                      uint64_t seed) {
    const int rho = rD + rhoL;
    const int r = rho + extra_g;
    const int A = rho + extra_axes;
    uint64_t s = seed ? seed : 1ull;
    auto next = [&] {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    };
    std::ostringstream os;
    os << "xdem 1 detectors " << D << " observables " << O << " gauge " << r << " hidden 0 tc 0\n";
    // First rD axes have independent detector images (plus some observable bits); next rhoL axes have pure-observable
    // independent images. Extra axes are random XOR combinations of the first rho axes (preserving §3.5(b)) with
    // optional extra gauge bits so gc_eq_kg_ = false when extra_g > 0.
    std::vector<std::vector<int>> img_d((size_t)A), img_l((size_t)A), g_bits((size_t)A);
    for (int a = 0; a < rD; ++a) {
        img_d[(size_t)a].push_back(a);
        if (O > 0 && (next() & 3u) == 0) img_l[(size_t)a].push_back((int)(next() % (uint64_t)O));
        g_bits[(size_t)a].push_back(a);
        if (extra_g > 0 && (next() & 1u)) g_bits[(size_t)a].push_back(rho + (int)(next() % (uint64_t)extra_g));
    }
    for (int k = 0; k < rhoL; ++k) {
        const int a = rD + k;
        if (k > 0 && (next() & 3u) == 0) img_l[(size_t)a].push_back(k - 1);
        img_l[(size_t)a].push_back(k);
        g_bits[(size_t)a].push_back(a);
        if (extra_g > 0 && (next() & 1u)) g_bits[(size_t)a].push_back(rho + (int)(next() % (uint64_t)extra_g));
    }
    for (int e = 0; e < extra_axes; ++e) {
        const int a = rho + e;
        const int ncomb = 2 + (int)(next() % 3);
        std::vector<uint8_t> dflg((size_t)D, 0), lflg((size_t)O, 0), gflg((size_t)r, 0);
        for (int c = 0; c < ncomb; ++c) {
            const int src = (int)(next() % (uint64_t)rho);
            for (int d : img_d[(size_t)src]) dflg[(size_t)d] ^= 1;
            for (int l : img_l[(size_t)src]) lflg[(size_t)l] ^= 1;
            for (int g : g_bits[(size_t)src]) gflg[(size_t)g] ^= 1;
        }
        if (extra_g > 0) gflg[(size_t)(rho + (e % extra_g))] ^= 1;
        for (int d = 0; d < D; ++d)
            if (dflg[(size_t)d]) img_d[(size_t)a].push_back(d);
        for (int l = 0; l < O; ++l)
            if (lflg[(size_t)l]) img_l[(size_t)a].push_back(l);
        for (int g = 0; g < r; ++g)
            if (gflg[(size_t)g]) g_bits[(size_t)a].push_back(g);
    }
    for (int a = 0; a < A; ++a) {
        os << "axis Q" << a;
        if (next() & 1u) os << " sign -";
        os << " img";
        for (int d : img_d[(size_t)a]) os << " D" << d;
        for (int l : img_l[(size_t)a]) os << " L" << l;
        os << " gauge";
        for (int g : g_bits[(size_t)a]) os << " g" << g;
        os << "\n";
    }
    // Emit ~2*A error lines with varied rot/late combinations (every axis rotated at least once).
    for (int a = 0; a < A; ++a) {
        os << "error(" << p << ")";
        if (D > 0 && (next() & 1u)) os << " D" << (next() % (uint64_t)D);
        if (O > 0 && (next() & 3u) == 0) os << " L" << (next() % (uint64_t)O);
        const int a2 = (a + 1 + (int)(next() % (uint64_t)std::max(1, A - 1))) % A;
        const int lo = std::min(a, a2), hi = std::max(a, a2);
        os << " rot " << ((next() & 1u) ? "+" : "-") << "Q" << lo;
        if (hi != lo) os << " " << ((next() & 1u) ? "+" : "-") << "Q" << hi;
        os << "\n";
    }
    for (int k = 0; k < A / 2; ++k) {
        const int a1 = (int)(next() % (uint64_t)A);
        const int a2 = (int)(next() % (uint64_t)A);
        const int a3 = (int)(next() % (uint64_t)A);
        std::vector<int> q = {a1, a2, a3};
        std::sort(q.begin(), q.end());
        q.erase(std::unique(q.begin(), q.end()), q.end());
        os << "error(" << (p * 0.75) << ") rot";
        for (int a : q) os << ((next() & 1u) ? " +Q" : " -Q") << a;
        os << "\n";
    }
    return os.str();
}

// CW == 2 post_multi128 exact bit-for-bit parity vs force_general across BOTH rD < rhoL (dual) and rD >= rhoL
// (primal), with both gc_eq_kg = true and gc_eq_kg = false, at 1T and 4T, for sample() and sample_ps().
static void post_multi128_dual_and_primal_exact_parity() {
    struct Cfg {
        const char* name;
        int D, O, rD, rhoL, extra_g, extra_axes;
        double p;
        uint64_t seed;
    };
    const Cfg cfgs[] = {
        {"dual_eq", 16, 60, 10, 60, 0, 12, 0.20, 101},
        {"dual_neq", 16, 60, 10, 60, 3, 12, 0.20, 102},
        {"primal_eq", 60, 20, 54, 16, 0, 10, 0.25, 103},
        {"primal_neq", 60, 20, 54, 16, 4, 10, 0.12, 104},
    };
    const size_t n = 400;
    for (const Cfg& c : cfgs) {
        const std::string text = make_synth_mw_xdem(c.D, c.O, c.rD, c.rhoL, c.extra_g, c.extra_axes, c.p, c.seed);
        XdemSampler F(parse(text), kDefaultCacheCap, false);
        XdemSampler G(parse(text), kDefaultCacheCap, true);
        CHECK(F.fast_path() && F.coord_words() == 2);
        CHECK(!G.fast_path());
        for (int thr : {1, 4}) {
            std::vector<uint8_t> df(n * F.det_bytes()), of(n * F.obs_bytes());
            std::vector<uint8_t> dg(n * G.det_bytes()), og(n * G.obs_bytes());
            std::vector<int32_t> cf(n), cg(n);
            F.sample(n, 77 + c.seed, thr, df.data(), of.data(), cf.data());
            G.sample(n, 77 + c.seed, thr, dg.data(), og.data(), cg.data());
            CHECK(df == dg);
            CHECK(of == og);
            CHECK(cf == cg);
            CHECK(F.cspaces() == G.cspaces());
        }
        // Postselection parity (mask first 3 detectors).
        std::vector<uint8_t> mask((size_t)F.num_detectors(), 0);
        for (int d = 0; d < std::min(3, F.num_detectors()); ++d) mask[(size_t)d] = 1;
        XdemSampler Fp(parse(text), kDefaultCacheCap, false);
        XdemSampler Gp(parse(text), kDefaultCacheCap, true);
        std::vector<uint8_t> df(n * Fp.det_bytes()), of(n * Fp.obs_bytes());
        std::vector<uint8_t> dg(n * Gp.det_bytes()), og(n * Gp.obs_bytes());
        std::vector<int32_t> cf(n), cg(n);
        XdemPsCounts pf, pg;
        Fp.sample_ps(n, 99 + c.seed, 4, mask, df.data(), of.data(), cf.data(), pf);
        Gp.sample_ps(n, 99 + c.seed, 4, mask, dg.data(), og.data(), cg.data(), pg);
        CHECK_EQ(pf.passed, pg.passed);
        CHECK_EQ(pf.early, pg.early);
        CHECK(std::equal(df.begin(), df.begin() + (long)(pf.passed * Fp.det_bytes()), dg.begin()));
        CHECK(std::equal(of.begin(), of.begin() + (long)(pf.passed * Fp.obs_bytes()), og.begin()));
        CHECK(std::equal(cf.begin(), cf.begin() + (long)pf.passed, cg.begin()));
        CHECK(Fp.cspaces() == Gp.cspaces());
    }
}

// Helper: unpack packed shot (dets, obs) into File-layout Bits (detectors 0..D-1, observables D..D+O-1).
static Bits pack_shot_bits(const uint8_t* drow, const uint8_t* orow, int D, int O) {
    Bits b;
    b.w.assign(words_for((long long)D + O), 0ull);
    for (int d = 0; d < D; ++d)
        if ((drow[d >> 3] >> (d & 7)) & 1u) b.w[(size_t)(d >> 6)] |= 1ull << (d & 63);
    for (int o = 0; o < O; ++o)
        if ((orow[o >> 3] >> (o & 7)) & 1u) {
            const int j = D + o;
            b.w[(size_t)(j >> 6)] |= 1ull << (j & 63);
        }
    return b;
}

// Opt-in fast_dual_m: exact affine-law equivalence and identical canonical status C across CW == 2 (ax_dw == 0 and
// ax_dw == 1) and CW == 4 (ax_dw == 3 >= 2, gc_eq_kg false), at 1T & 4T and under postselection.
static void fast_dual_m_exact_law_equivalence() {
    struct Cfg {
        int D, O, rD, rhoL, extra_g, extra_axes, want_cw;
        double p;
        uint64_t seed;
    };
    const Cfg cfgs[] = {
        {4, 70, 0, 70, 0, 10, 2, 0.04, 201},       // CW == 2, ax_dw == 0
        {16, 65, 10, 65, 3, 12, 2, 0.04, 202},     // CW == 2, ax_dw == 1, gc_eq_kg == false
        {140, 70, 132, 68, 4, 15, 4, 0.015, 203},  // CW == 4, ax_dw == 3 (>= 2), gc_eq_kg == false
    };
    const size_t n = 300;
    for (const Cfg& c : cfgs) {
        const std::string text = make_synth_mw_xdem(c.D, c.O, c.rD, c.rhoL, c.extra_g, c.extra_axes, c.p, c.seed);
        XdemSampler ref(parse(text));
        XdemSampler dm(parse(text));
        CHECK_EQ(ref.coord_words(), c.want_cw);
        CHECK(!dm.fast_dual_m());
        dm.set_fast_dual_m(true);
        CHECK(dm.fast_dual_m());
        for (int thr : {1, 4}) {
            std::vector<uint8_t> dr(n * ref.det_bytes()), or_(n * ref.obs_bytes());
            std::vector<uint8_t> dd(n * dm.det_bytes()), od(n * dm.obs_bytes());
            std::vector<int32_t> cr(n), cd(n);
            XdemFired fr, fd;
            ref.sample(n, 300 + c.seed, thr, dr.data(), or_.data(), cr.data(), 0, &fr);
            dm.sample(n, 300 + c.seed, thr, dd.data(), od.data(), cd.data(), 0, &fd);
            CHECK(fr.off == fd.off);
            CHECK(fr.ids == fd.ids);
            size_t checked_ext = 0, nontrivial_c = 0;
            for (size_t s = 0; s < n; ++s) {
                // Canonical status C basis must match exactly for every shot.
                const auto sr = ref.cspace_span(cr[s]);
                const auto sd = dm.cspace_span(cd[s]);
                CHECK_EQ(sr.second, sd.second);
                CHECK(sr.second == 0 || std::equal(sr.first, sr.first + sr.second, sd.first));
                CHECK_EQ(ref.cspace_dim(cr[s]), dm.cspace_dim(cd[s]));
                if (sr.second > 0) ++nontrivial_c;
                // Sampled (dets, obs) must lie in the exact reference affine coset offset + span(coins).
                std::vector<int> fired(fd.ids.begin() + fd.off[s], fd.ids.begin() + fd.off[s + 1]);
                if (!fired.empty()) ++checked_ext;
                Bits off;
                std::vector<Bits> coins;
                ref.law_of(fired, off, coins);
                const auto basis = span_rref(coins);
                const Bits got = pack_shot_bits(&dd[s * dm.det_bytes()], &od[s * dm.obs_bytes()], c.D, c.O);
                CHECK(reduce_by(got.w, basis) == reduce_by(off.w, basis));
            }
            CHECK(checked_ext > 0);
            CHECK(nontrivial_c > 0);
        }
        // Toggling fast_dual_m back off restores bit-for-bit parity with ref.
        dm.set_fast_dual_m(false);
        std::vector<uint8_t> dr(n * ref.det_bytes()), or_(n * ref.obs_bytes());
        std::vector<uint8_t> dd(n * dm.det_bytes()), od(n * dm.obs_bytes());
        std::vector<int32_t> cr(n), cd(n);
        ref.sample(n, 555 + c.seed, 2, dr.data(), or_.data(), cr.data());
        dm.sample(n, 555 + c.seed, 2, dd.data(), od.data(), cd.data());
        CHECK(dr == dd);
        CHECK(or_ == od);
    }
}

// Single-pass streaming sampler_only loader: exact bit-for-bit parity on .xdem fixtures, unrotated-axis masking,
// duplicate records across non-commuting x lines (both dense WA <= 16 and sparse WA > 16 fallback!), plain DEM &
// repeat-block fallback, require_full_mode guards, and malformed-input refusals.
static void streaming_sampler_only_parity() {
    auto verify_parity = [](const std::string& text, bool expect_sampler_only, size_t n = 1000) {
        XdemSampler full(parse(text));
        std::istringstream iss(text);
        auto so = XdemSampler::from_stream_sampler_only(iss);
        CHECK_EQ(so->sampler_only(), expect_sampler_only);
        for (int thr : {1, 4}) {
            std::vector<uint8_t> d1(n * full.det_bytes()), o1(n * full.obs_bytes());
            std::vector<uint8_t> d2(n * so->det_bytes()), o2(n * so->obs_bytes());
            std::vector<int32_t> c1(n), c2(n);
            XdemFired f1, f2;
            full.sample(n, 42, thr, d1.data(), o1.data(), c1.data(), 0, &f1);
            so->sample(n, 42, thr, d2.data(), o2.data(), c2.data(), 0, &f2);
            CHECK(d1 == d2);
            CHECK(o1 == o2);
            CHECK(c1 == c2);
            CHECK(f1.off == f2.off);
            CHECK(f1.ids == f2.ids);
            CHECK(full.cspaces() == so->cspaces());
            std::vector<uint8_t> flips(n * (size_t)full.num_observables(), 0);
            std::vector<double> p1(n), p2(n);
            full.score(n, o1.data(), c1.data(), flips.data(), p1.data());
            so->score(n, o2.data(), c2.data(), flips.data(), p2.data());
            CHECK(p1 == p2);
        }
        // status_of and law_of parity on a small line subset.
        if (full.num_lines() >= 3) {
            const std::vector<int> ids = {0, 1, 2};
            Bits off1, off2, lo1, lo2;
            std::vector<Bits> cs1, cs2, lc1, lc2;
            CHECK_EQ(full.status_of(ids, off1, cs1), so->status_of(ids, off2, cs2));
            CHECK(off1.w == off2.w);
            CHECK_EQ(full.law_of(ids, lo1, lc1), so->law_of(ids, lo2, lc2));
            CHECK(lo1.w == lo2.w);
        }
        if (expect_sampler_only) {   // refusals by name (XdemFileError -> XtimXdemError; review M1)
            bool threw = false;
            try { (void)so->device_tables(); } catch (const XdemFileError&) { threw = true; }
            CHECK(threw);
            threw = false;
            try {
                std::vector<KObs> ko;
                const uint64_t sw[2] = {0, 0};
                so->k_optimal(nullptr, 0, sw, ko);
            } catch (const XdemFileError&) { threw = true; }
            CHECK(threw);
        }
    };

    // 1. Real .xdem fixtures via from_file_sampler_only.
    for (const char* name : {"cultivation_d3_faithful.xdem", "synth/boundary_r65.xdem"}) {
        const std::string path = g_dir + "/" + name;
        XdemSampler full(parse(slurp(name)));
        auto so = XdemSampler::from_file_sampler_only(path);
        CHECK(so->sampler_only());
        const size_t n = 1500;
        std::vector<uint8_t> d1(n * full.det_bytes()), o1(n * full.obs_bytes());
        std::vector<uint8_t> d2(n * so->det_bytes()), o2(n * so->obs_bytes());
        std::vector<int32_t> c1(n), c2(n);
        full.sample(n, 17, 4, d1.data(), o1.data(), c1.data());
        so->sample(n, 17, 4, d2.data(), o2.data(), c2.data());
        CHECK(d1 == d2);
        CHECK(o1 == o2);
        CHECK(c1 == c2);
        CHECK(full.cspaces() == so->cspaces());
    }

    // 2. Unrotated axes + comments + duplicate (rot, tau) records interleaved with non-commuting x lines.
    const std::string unrot_and_dup =
        "# comment line\n"
        "xdem 1 detectors 2 observables 1 gauge 2 hidden 1 tc 4\n"
        "\n"
        "axis Q0 img D0 L0 gauge g0\n"
        "axis Q1 img D1 gauge g1 hidden h0\n"
        "error(0.5) rot +Q0\n"
        "error(0.6) x Q0 Q1\n"   // Q1 is never rotated; Q0 anticommutes with line 0 and line 2!
        "error(0.5) rot +Q0\n"   // identical record to line 0, MUST sort after line 1!
        "error(0.4) D0 x Q1\n";  // pure unrotated tau -> becomes non-extended after masking
    verify_parity(unrot_and_dup, true, 4000);

    // 3. Sparse WA > 16 fallback (A = 1050 axes) with duplicate (rot) records interleaved with non-commuting x line!
    // Exercises chronological ext_ord_of_ -> ext_xo_ indirection when build_dense_xa() declines WA > 16.
    {
        std::ostringstream os;
        const int A = 1050;
        os << "xdem 1 detectors 2 observables 1 gauge 2 hidden 0 tc 4\n";
        os << "axis Q0 img D0 L0 gauge g0\n";
        for (int a = 1; a < A; ++a) os << "axis Q" << a << " img D1 gauge g1\n";
        os << "error(0.5) rot +Q0\n";
        os << "error(0.6) x Q0\n";
        os << "error(0.5) rot +Q0\n";
        os << "error(0.5) rot +Q1049\n";
        verify_parity(os.str(), true, 3000);
    }

    // 4. Plain Stim DEM and repeat-block DEM automatically fall back to full parse().
    verify_parity("error(0.2) D0 L0\nerror(0.3) D1\n", false, 500);
    verify_parity("repeat 3 {\n  error(0.2) D0\n  shift_detectors 1\n}\n", false, 500);
    {
        const std::string dem_path = g_dir + "/synth/surface_d5r5.dem";
        auto so = XdemSampler::from_file_sampler_only(dem_path);
        CHECK(!so->sampler_only());
        CHECK(!so->extended());
    }

    // 5. Malformed inputs and missing file throw XdemFileError.
    for (const char* bad : {
             "xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 5\naxis Q0 img D0 gauge g0\nerror(0.1) D0\n",
             "xdem 1 detectors 1 observables 0 gauge 1 hidden 0 tc 1\naxis Q0 img D0 gauge g0\nerror(0.1) rot +Q0 x Q0\n",
         }) {
        bool threw = false;
        try {
            std::istringstream iss(bad);
            (void)XdemSampler::from_stream_sampler_only(iss);
        } catch (const XdemFileError&) { threw = true; }
        CHECK(threw);
    }
    bool missing_threw = false;
    try {
        (void)XdemSampler::from_file_sampler_only(g_dir + "/does_not_exist_12345.xdem");
    } catch (const XdemFileError&) { missing_threw = true; }
    CHECK(missing_threw);
}

// No-cspace fast path: cspace == nullptr (per call) produces bit-for-bit identical dets/obs (and postselect counts)
// while leaving num_cspaces() == 1, on cw == 1 and cw == 2, fast and force_general.
static void no_cspace_and_null_cspace_parity() {
    const std::string files[] = {
        slurp("cultivation_d3_faithful.xdem"),
        slurp("synth/boundary_r65.xdem"),
    };
    const size_t n = 1500;
    for (const std::string& text : files) {
        for (bool force_gen : {false, true}) {
            XdemSampler full(parse(text), kDefaultCacheCap, force_gen);
            XdemSampler nocs_null(parse(text), kDefaultCacheCap, force_gen);

            for (int thr : {1, 4}) {
                std::vector<uint8_t> d0(n * full.det_bytes()), o0(n * full.obs_bytes());
                std::vector<uint8_t> d1(n * full.det_bytes()), o1(n * full.obs_bytes());
                std::vector<int32_t> c0(n);
                full.sample(n, 88, thr, d0.data(), o0.data(), c0.data());
                nocs_null.sample(n, 88, thr, d1.data(), o1.data(), nullptr);   // per call: no C (no sampler mode)
                CHECK(d0 == d1);
                CHECK(o0 == o1);
                CHECK_EQ(nocs_null.num_cspaces(), (size_t)1);
            }
            // Postselection with cspace == nullptr and compute_cspace == false.
            std::vector<uint8_t> mask((size_t)full.num_detectors(), 0);
            if (!mask.empty()) mask[0] = 1;
            std::vector<uint8_t> d0(n * full.det_bytes()), o0(n * full.obs_bytes());
            std::vector<uint8_t> d1(n * full.det_bytes()), o1(n * full.obs_bytes());
            std::vector<int32_t> c0(n);
            XdemPsCounts p0, p1;
            full.sample_ps(n, 91, 4, mask, d0.data(), o0.data(), c0.data(), p0);
            nocs_null.sample_ps(n, 91, 4, mask, d1.data(), o1.data(), nullptr, p1);
            CHECK_EQ(p0.passed, p1.passed);
            CHECK_EQ(p0.early, p1.early);
            CHECK(std::equal(d0.begin(), d0.begin() + (long)(p0.passed * full.det_bytes()), d1.begin()));
            CHECK(std::equal(o0.begin(), o0.begin() + (long)(p0.passed * full.obs_bytes()), o1.begin()));
            CHECK_EQ(nocs_null.num_cspaces(), (size_t)1);
        }
    }
}

// Multi-call C-table determinism at 1T vs 4T on reused samplers (covering fresh_1t adoption, subsequent chunk merges,
// y_is_id == true and y_is_id == false, status_of interleaved with sample, and force_general).
static void multi_call_cspace_determinism() {
    // Non-identity beta_L observable matrix (2 observables with overlapping images so y_is_id == false).
    const std::string non_id =
        "xdem 1 detectors 2 observables 3 gauge 4 hidden 0 tc 4\n"
        "axis Q0 img D0 L0 gauge g0\n"
        "axis Q1 img D1 L1 gauge g1\n"
        "axis Q2 img L0 L1 gauge g2\n"
        "axis Q3 img L1 L2 gauge g3\n"
        "error(0.4) rot +Q0 +Q2\n"
        "error(0.4) rot +Q1 +Q3\n"
        "error(0.4) rot +Q2 +Q3\n"
        "error(0.4) x Q0 rot +Q1 +Q2\n";
    const std::string cases[] = {slurp("cultivation_d5.xdem"), non_id, slurp("synth/boundary_r65.xdem")};
    const size_t n = 1500;
    for (const std::string& text : cases) {
        for (bool force_gen : {false, true}) {
            XdemSampler s1(parse(text), kDefaultCacheCap, force_gen);
            XdemSampler s4(parse(text), kDefaultCacheCap, force_gen);
            for (int call = 0; call < 3; ++call) {
                if (call == 1 && s1.num_lines() >= 2) {
                    Bits off1, off4;
                    std::vector<Bits> c1, c4;
                    CHECK_EQ(s1.status_of({0, 1}, off1, c1), s4.status_of({0, 1}, off4, c4));
                }
                std::vector<uint8_t> d1(n * s1.det_bytes()), o1(n * s1.obs_bytes());
                std::vector<uint8_t> d4(n * s4.det_bytes()), o4(n * s4.obs_bytes());
                std::vector<int32_t> cs1(n), cs4(n);
                s1.sample(n, 1000 + (uint64_t)call, 1, d1.data(), o1.data(), cs1.data());
                s4.sample(n, 1000 + (uint64_t)call, 4, d4.data(), o4.data(), cs4.data());
                CHECK(d1 == d4);
                CHECK(o1 == o4);
                CHECK(cs1 == cs4);
                CHECK_EQ(s1.num_cspaces(), s4.num_cspaces());
                CHECK(s1.cspaces() == s4.cspaces());
                for (size_t id = 0; id < s1.num_cspaces(); ++id) {
                    const auto a = s1.cspace_span((int)id);
                    const auto b = s4.cspace_span((int)id);
                    CHECK_EQ(a.second, b.second);
                    CHECK(a.second == 0 || std::equal(a.first, a.first + a.second, b.first));
                }
            }
        }
    }
}

// Review C1 (structural, fix round 1 M7): over 2000 calls on one sampler the C table stores exactly its distinct
// entries (the chunks' words equal the entries' words after every call: no per-call copy of the recurring C's, the
// 9606af8 chunk adoption kept whole per-call arenas), a call that adds no C adds no chunk (9606af8 left an empty slot
// per thread per call), and the merged per-call arenas are released (the thread-local capacity after call 2000 is no
// more than its maximum over the first 100 calls: it does not grow with the number of calls). synth/bh_like_k6:
// about 300 distinct C per 1024-shot call, mostly recurring, about one new C per call.
// Fix round 1 (FIX-REVIEW Minor-6): the thread-local bound no longer depends on scheduling. A slot's local capacity is
// the most it ever needed in one call, and at 4 threads which blocks a slot claims varies run to run (one slot can
// take 2 or more of a call's 4 blocks after call 100), so "final <= max over the first 100 calls" failed about 1 run
// in 10. The bound now comes from deterministic runs: one slot doing all 4096 shots of every call (threads 1, 4096
// shots: the most any one slot can need in any call; its own flatness, final <= its first-100 maximum, is checked) gives
// cap1, and the 4 slots of the 4-thread run hold at most 4 x cap1, whatever the block mapping. A per-call leak still
// fails it (2000 calls).
static void c_table_storage_flat_over_calls() {
    const std::string text = slurp("synth/bh_like_k6.xdem");
    size_t cap1 = 0;   // the single-slot, all-blocks capacity (deterministic)
    for (int leg = 0; leg < 3; ++leg) {
        const int thr = leg == 2 ? 4 : 1;
        const bool all_blocks = leg == 1;   // 4096 shots (4 blocks) in one slot
        XdemSampler S(parse(text));
        const size_t n = all_blocks ? 4096 : 1024 * (size_t)thr;   // one 1024-shot block per thread
        std::vector<uint8_t> d(n * S.det_bytes()), o(n * S.obs_bytes());
        std::vector<int32_t> c(n);
        size_t stored_bad = 0, chunk_bad = 0, local_early = 0;
        for (int k = 0; k < 2000; ++k) {
            const size_t n0 = S.num_cspaces(), c0 = S.cspace_storage().chunks;
            S.sample(n, 7000 + (uint64_t)k, thr, d.data(), o.data(), c.data());
            const XdemSampler::Storage st = S.cspace_storage();
            stored_bad += st.stored_words != st.entry_words;
            chunk_bad += S.num_cspaces() == n0 && st.chunks != c0;
            if (k < 100) local_early = std::max(local_early, st.local_words);
        }
        const XdemSampler::Storage st = S.cspace_storage();
        std::fprintf(stderr, "  C1 threads %d, %zu shots: %zu entries, %zu chunks, stored %zu = entry %zu words; local "
                     "%zu words (max of the first 100 calls %zu); calls with stored != entry words %zu, with a chunk "
                     "added and no new C %zu\n", thr, n, st.entries, st.chunks, st.stored_words, st.entry_words, st.local_words,
                     local_early, stored_bad, chunk_bad);
        CHECK_EQ(stored_bad, (size_t)0);
        CHECK_EQ(chunk_bad, (size_t)0);
        if (thr == 1) {
            CHECK(st.local_words <= local_early);   // deterministic: one slot, the same blocks every run
            if (all_blocks) cap1 = st.local_words;
        } else {
            CHECK(cap1 > 0);
            CHECK(st.local_words <= 4 * cap1);       // each of the 4 slots needs at most cap1, whatever it claimed
        }
        CHECK_EQ(st.entries, S.num_cspaces());
    }
}

// Fix round 1 (review M1): an out-of-memory failure in the end-of-call C-table merge (the test hook makes one
// allocation fail) is refused by name (XdemCapacityError) and leaves the table as before the call: the same entries,
// stored == entry words, and the next calls give the bytes of a sampler that never made the failed call. Each merge
// route: the fresh one-thread adoption (call 0), the staged merge at 1 and 4 threads (copied and kept arenas), and
// the general path (force_general).
static void c_table_merge_out_of_memory_rolls_back() {
    const std::string text = slurp("synth/bh_like_k6.xdem");
    for (bool general : {false, true})
        for (int thr : {1, 4})
            for (int fail_call : {0, 2})
                for (int nth : {1, 2, 5}) {
                    XdemSampler A(parse(text), kDefaultCacheCap, general), B(parse(text), kDefaultCacheCap, general);
                    const size_t n = 1024 * (size_t)thr;
                    std::vector<uint8_t> da(n * A.det_bytes()), oa(n * A.obs_bytes()), db(da), ob(oa);
                    std::vector<int32_t> ca(n), cb(n);
                    bool refused = false;
                    for (int k = 0; k < 4; ++k) {
                        if (k == fail_call) {
                            A.set_test_merge_failure(nth);
                            const size_t e0 = A.num_cspaces();
                            try {
                                A.sample(n, 500 + (uint64_t)k, thr, da.data(), oa.data(), ca.data());
                            } catch (const XdemCapacityError& e) {
                                refused = std::strstr(e.what(), "out of memory merging") != nullptr;
                            }
                            A.set_test_merge_failure(0);
                            const XdemSampler::Storage st = A.cspace_storage();
                            CHECK_EQ(st.stored_words, st.entry_words);
                            if (refused) {
                                CHECK_EQ(A.num_cspaces(), e0);
                                continue;
                            }   // fewer allocations than nth: the call succeeded, B makes it too
                            B.sample(n, 500 + (uint64_t)k, thr, db.data(), ob.data(), cb.data());
                            CHECK(ca == cb);
                            continue;
                        }
                        A.sample(n, 500 + (uint64_t)k, thr, da.data(), oa.data(), ca.data());
                        B.sample(n, 500 + (uint64_t)k, thr, db.data(), ob.data(), cb.data());
                        CHECK(da == db);
                        CHECK(ca == cb);
                        CHECK(A.cspaces() == B.cspaces());
                    }
                    if (!refused)
                        std::fprintf(stderr, "  M1: general %d threads %d call %d nth %d: no allocation failed\n",
                                     (int)general, thr, fail_call, nth);
                    CHECK(refused || nth > 1);   // the first allocation point is always reached
                }
}

// Review I2 / M1: the sampler-only loader skips the file facts late_axes, invisible_residues and r2b_available; their
// getters refuse by name (XdemFileError) on a sampler-only object instead of returning a wrong value.
static void sampler_only_file_facts_refuse() {
    auto so = XdemSampler::from_file_sampler_only(g_dir + "/cultivation_d5.xdem");
    CHECK(so->sampler_only());
    int refused = 0;
    try { (void)so->late_axes(); } catch (const XdemFileError& e) { refused += std::strstr(e.what(), "late_axes") != nullptr; }
    try { (void)so->invisible_residues(); } catch (const XdemFileError& e) { refused += std::strstr(e.what(), "invisible_residues") != nullptr; }
    try { (void)so->r2b_available(); } catch (const XdemFileError& e) { refused += std::strstr(e.what(), "r2b_available") != nullptr; }
    CHECK_EQ(refused, 3);
    XdemSampler full(parse(slurp("cultivation_d5.xdem")));
    CHECK_EQ(full.invisible_residues(), 1);
}

// Review I5: the streaming loader's refusal equals parse()'s (type and text) on inputs where the old stream reported
// a different line or cause: a header-rank violation and an operator violation each followed by a syntax error, and
// a dc-DEM v1 file.
static void streaming_refusals_equal_parse() {
    const std::string ex = slurp("ex422_obs.xdem");
    auto edit = [](std::string t, const std::string& a, const std::string& b) {
        const size_t at = t.find(a);
        CHECK(at != std::string::npos);
        if (at != std::string::npos) t.replace(at, a.size(), b);
        return t;
    };
    const std::string cases[] = {
        edit(ex, "axis Q1 img D1 D2 gauge g1", "axis Q1 img D0 D2 gauge g1") + "foo 1\n",
        edit(ex, "D2 L0 x Q2 Q3", "D2 L0 x Q2 Q3 Q4") + "foo 1\n",
        slurp("v1/cultivation_d3_faithful.dem"),
    };
    for (const std::string& t : cases) {
        std::string want = "(accepted)", got = "(accepted)";
        try { (void)parse(t); } catch (const XdemFileError& e) { want = e.what(); }
        try {
            std::istringstream iss(t);
            (void)XdemSampler::from_stream_sampler_only(iss);
        } catch (const XdemFileError& e) { got = e.what(); }
        CHECK(want != "(accepted)");
        CHECK(got == want);
        if (got != want) std::fprintf(stderr, "  parse: %s\n  stream: %s\n", want.c_str(), got.c_str());
    }
}

// Helper: build a valid synthetic .xdem v1 circuit with controllable (n_det, n_obs, r, n_axes, p_rot, sym, extra_rot).
static std::string make_synth_xdem(int n_det, int n_obs, int r, int n_axes, double p_rot, bool sym, bool add_signs) {
    // Axis a < rho (= n_det + n_obs) gets primary bit a in img and g_a in gauge (plus a couple of overlaps for
    // rich off-diagonal G structure); if !sym, r > rho so extra completing gauge qubits exist on a >= rho.
    const int rho = n_det + n_obs;
    std::ostringstream os;
    std::vector<std::string> err_lines;
    os << "xdem 1 detectors " << n_det << " observables " << n_obs << " gauge " << r << " hidden 0 tc ";
    // Emit lines after building so tc is exact.
    std::ostringstream body;
    for (int a = 0; a < n_axes; ++a) {
        body << "axis Q" << a;
        if (add_signs && (a % 3 == 1)) body << " sign -";
        body << " img";
        std::vector<int> cols;
        if (a < rho) {
            cols.push_back(a);
            if (a + 1 < rho && (a % 2 == 0)) cols.push_back(a + 1);
            if (a + 5 < rho && (a % 4 == 0)) cols.push_back(a + 5);
        } else {
            cols.push_back((a * 7) % rho);
            cols.push_back((a * 13 + 3) % rho);
            cols.push_back((a * 17 + 5) % rho);
        }
        std::sort(cols.begin(), cols.end());
        cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        for (int c : cols) {
            if (c < n_det) body << " D" << c;
            else body << " L" << (c - n_det);
        }
        body << " gauge";
        std::vector<int> gs = cols;
        if (!sym && a >= rho && r > rho) {
            gs.push_back(rho + (a - rho) % (r - rho));
        }
        std::sort(gs.begin(), gs.end());
        gs.erase(std::unique(gs.begin(), gs.end()), gs.end());
        for (int g : gs) body << " g" << g;
        body << "\n";
    }
    int n_err = 0;
    // Rotate every axis via multi-axis error lines + non-commuting x lines (which are operators because ker(kappa)=0
    // for the first rho axes; for a >= rho when sym, x lines must be orthogonal to ker(kappa), so emit x only on
    // pure rot lines or when n_axes == rho!).
    for (int i = 0; i < n_axes; ++i) {
        const int a0 = i;
        const int a1 = (i + 7) % n_axes;
        const int a2 = (i + 19) % n_axes;
        std::vector<int> ax = {a0, a1, a2};
        std::sort(ax.begin(), ax.end());
        ax.erase(std::unique(ax.begin(), ax.end()), ax.end());
        body << "error(" << p_rot << ")";
        if (n_det > 0) body << " D" << (i % n_det);
        if (n_obs > 0 && (i % 3 == 0)) body << " L" << (i % n_obs);
        body << " rot";
        for (size_t k = 0; k < ax.size(); ++k) body << ((k & 1) ? " -Q" : " +Q") << ax[k];
        if (i % 5 == 0) body << " late -Q" << ax[0];   // exercises rot+late cancellation / mod-4 sum
        body << "\n";
        ++n_err;
    }
    os << n_err << "\n" << body.str();
    return os.str();
}

// Fix round 1 (FIX-REVIEW Minor-2): an exact byte oracle for the one-word bit-sliced path. FNV-1a 64 over a fixed call
// sequence on a fresh sampler: sample 1000 shots (seed 2024) at threads 1 and 4, the fired lists at threads 1 (seed
// 2025), sample_fixed of lines 0..11 on 140 shots (seed 31); dets, obs, C ids, fired lists and the C table. The pins
// were computed by 5a2d1e8 (before the bit-sliced kernels; fix/pin_cw1.cpp, a copy of this function and of
// make_synth_xdem, linked against the 5a2d1e8 library): any change of a coin draw (bias, a missed direction) or of a
// C changes the hash. Deterministic: no false positives; a wrong byte passes only by a 64-bit hash collision.
static uint64_t cw1_pin_hash(const std::string& text, XdemSampler::PathCounts* pc_out) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](const void* p, size_t n) {
        const unsigned char* b = static_cast<const unsigned char*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
    };
    XdemSampler S(parse(text));
    for (int thr : {1, 4}) {
        const size_t n = 1000;
        std::vector<uint8_t> d(n * S.det_bytes()), o(n * S.obs_bytes());
        std::vector<int32_t> c(n);
        S.sample(n, 2024, thr, d.data(), o.data(), c.data());
        mix(d.data(), d.size());
        mix(o.data(), o.size());
        mix(c.data(), c.size() * 4);
    }
    {
        const size_t n = 300;
        std::vector<uint8_t> d(n * S.det_bytes()), o(n * S.obs_bytes());
        std::vector<int32_t> c(n);
        XdemFired f;
        S.sample(n, 2025, 1, d.data(), o.data(), c.data(), 0, &f);
        mix(d.data(), d.size());
        mix(c.data(), c.size() * 4);
        mix(f.off.data(), f.off.size() * 8);
        mix(f.ids.data(), f.ids.size() * 4);
    }
    {
        std::vector<int> fx;
        for (int k = 0; k < 12; ++k) fx.push_back(k);
        const size_t n = 140;
        std::vector<uint8_t> d(n * S.det_bytes()), o(n * S.obs_bytes());
        std::vector<int32_t> c(n);
        S.sample_fixed(fx, n, 31, d.data(), o.data(), c.data());
        mix(d.data(), d.size());
        mix(o.data(), o.size());
        mix(c.data(), c.size() * 4);
    }
    for (const auto& e : S.cspaces()) {
        const uint64_t len = e.size();
        mix(&len, 8);
        mix(e.data(), e.size() * 8);
    }
    if (pc_out) *pc_out = S.path_counts();
    return h;
}

static void cw1_bitsliced_bytes_pinned_to_5a2d1e8() {
    const struct {
        const char* name;
        std::string text;
        uint64_t pin;
    } cases[] = {
        {"WA18", make_synth_xdem(36, 16, 52, 1088, 0.06, true, true), 0xb50ca88f35acc29cull},
        {"rho32", make_synth_xdem(20, 12, 32, 48, 0.35, true, true), 0x6ca957cbe5adffceull},
    };
    for (const auto& c : cases) {
        XdemSampler::PathCounts pc;
        const uint64_t h = cw1_pin_hash(c.text, &pc);
        if (h != c.pin)
            std::fprintf(stderr, "  %s: %016llx, pinned %016llx\n", c.name, (unsigned long long)h,
                         (unsigned long long)c.pin);
        CHECK(h == c.pin);
        CHECK(pc.bs_batches > 0);   // the pinned bytes went through the 128-shot bit-sliced batches
    }
}

// Fix round 1 (review I3): an oracle independent of the fast path's kernels. The one-word path draws its coins in its
// own basis, so its bytes differ from the general path's by design (the C table does not): instead every shot of a
// (fired = true) call lies in the general path's law of its fired lines (status_of on a force_general sampler:
// offset + span(coins)), and its status C has the same content. Returns the shots that fail either.
static size_t shots_outside_general_law(XdemSampler& fast, XdemSampler& gen, const Out& a, size_t n) {
    const int D = fast.num_detectors(), O = fast.num_observables();
    const size_t nbD = fast.det_bytes(), nbO = fast.obs_bytes(), nw = words_for((long long)D + O);
    size_t bad = 0;
    for (size_t s = 0; s < n; ++s) {
        const std::vector<int> ids(a.f.ids.begin() + a.f.off[s], a.f.ids.begin() + a.f.off[s + 1]);
        Bits off;
        std::vector<Bits> coins;
        const int gid = gen.status_of(ids, off, coins);
        std::vector<uint64_t> v(nw, 0ull);
        for (int d = 0; d < D; ++d)
            if ((a.d[s * nbD + (size_t)(d >> 3)] >> (d & 7)) & 1u) v[(size_t)d >> 6] ^= 1ull << (d & 63);
        for (int o = 0; o < O; ++o)
            if ((a.o[s * nbO + (size_t)(o >> 3)] >> (o & 7)) & 1u) v[(size_t)(D + o) >> 6] ^= 1ull << ((D + o) & 63);
        for (size_t w = 0; w < nw && w < off.w.size(); ++w) v[w] ^= off.w[w];
        // v in span(coins): an echelon of the coins (pivot = lowest bit), then reduce v
        std::vector<std::vector<uint64_t>> basis;
        std::vector<size_t> piv;
        auto reduce = [&](std::vector<uint64_t>& x) {
            for (size_t k = 0; k < basis.size(); ++k)
                if ((x[piv[k] >> 6] >> (piv[k] & 63)) & 1ull)
                    for (size_t w = 0; w < nw; ++w) x[w] ^= basis[k][w];
        };
        for (const Bits& c : coins) {
            std::vector<uint64_t> x(nw, 0ull);
            for (size_t w = 0; w < nw && w < c.w.size(); ++w) x[w] = c.w[w];
            reduce(x);
            for (size_t w = 0; w < nw; ++w)
                if (x[w]) {
                    piv.push_back(w * 64 + (size_t)__builtin_ctzll(x[w]));
                    basis.push_back(x);
                    break;
                }
        }
        reduce(v);
        bool in_law = true;
        for (uint64_t x : v) in_law &= x == 0;
        const auto ge = gen.cspace_span(gid);
        const std::vector<uint64_t> gC(ge.first, ge.first + ge.second);
        const bool same_c = a.c[s] >= 0 && (size_t)a.c[s] < a.table.size() && a.table[(size_t)a.c[s]] == gC;
        bad += !(in_law && same_c);
    }
    return bad;
}

// 128-shot bit-sliced buildG exact parity vs force_general across cw == 0 and cw == 2 (primal & dual,
// non-multiple-of-8 r_dim, tails < 64, partial batch 64..127, multi-batch 150/300, KEEP=true, PS=true,
// cspace == nullptr, sample_fixed, 1T/4T, and non-dense WA > 16).
static void bitsliced_exact_parity_cw0_cw2_tails_keep_and_ps() {
    std::vector<std::pair<std::string, int>> cases = {
        {slurp("cultivation_d5.xdem"), 1},
        {slurp("color5_cultivation.xdem"), 1},
        // Symmetric cw == 2 primal (rD = 51 > rhoL = 16, r_dim = 67 non-multiple of 8)
        {make_synth_xdem(51, 16, 67, 140, 0.35, true, true), 2},
        // Symmetric cw == 2 dual (rD = 19 < rhoL = 74, r_dim = 93 non-multiple of 8)
        {make_synth_xdem(19, 74, 93, 180, 0.35, true, true), 2},
        // Sparse batch fallback (very low p_rot so batch_m_sum < bs_min_m_sum)
        {make_synth_xdem(51, 16, 67, 140, 0.004, true, true), 2},
    };
    // Also test non-dense xa_ (WA > 16, A = 1088 axes, cw == 1, rho = 52) exercising xa_dense_vn_ == 0 zeroing.
    cases.push_back({make_synth_xdem(36, 16, 52, 1088, 0.06, true, true), 1});
    // Fix round 1 (review I3): a symmetric one-word file (rho = 32 <= 64, r = 32) on the cw == 0 bit-sliced path
    cases.push_back({make_synth_xdem(20, 12, 32, 48, 0.35, true, true), 1});

    XdemSampler::PathCounts total;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const std::string& text = cases[ci].first;
        const int want_cw = cases[ci].second;
        XdemSampler fast(parse(text), kDefaultCacheCap, false);
        XdemSampler pershot(parse(text), kDefaultCacheCap, false);
        XdemSampler gen(parse(text), kDefaultCacheCap, true);
        CHECK_EQ(fast.coord_words(), want_cw);
        CHECK_EQ(gen.coord_words(), 0);
        const std::vector<uint8_t> no_mask((size_t)fast.num_detectors(), 0);
        size_t gen_byte_eq = 0, gen_byte_ne = 0;

        // Helper: run per-shot post_fast / post_multi128 via sample_ps with empty mask (100% survival, bypasses
        // 128-shot bit-sliced batching while consuming the exact same coin stream on every shot!).
        auto run_pershot = [&](size_t n, uint64_t seed, int thr, bool fired) {
            Out r;
            r.d.resize(n * pershot.det_bytes());
            r.o.resize(n * pershot.obs_bytes());
            r.c.resize(n);
            XdemPsCounts pc;
            pershot.sample_ps(n, seed, thr, no_mask, r.d.data(), r.o.data(), r.c.data(), pc, 0,
                              fired ? &r.f : nullptr);
            CHECK_EQ(pc.passed, n);
            r.table = pershot.cspaces();
            return r;
        };

        for (size_t n : {(size_t)10, (size_t)80, (size_t)150, (size_t)300}) {
            for (int thr : {1, 4}) {
                const uint64_t seed = 42 + ci * 10 + n;
                const Out a = run(fast, n, seed, thr, 0, false);
                const Out b = run_pershot(n, seed, thr, false);
                CHECK(a.d == b.d);
                CHECK(a.o == b.o);
                CHECK(a.c == b.c);
                CHECK(a.table == b.table);
                if (want_cw >= 2) {
                    const Out g = run(gen, n, seed, thr, 0, false);
                    CHECK(a.d == g.d && a.o == g.o && a.c == g.c && a.table == g.table);
                } else {
                    // On cw == 1, status C is coin-basis-independent and must match force_general exactly.
                    const Out g = run(gen, n, seed, thr, 0, false);
                    CHECK(a.c == g.c && a.table == g.table);
                    if (a.d == g.d && a.o == g.o) ++gen_byte_eq;
                    else ++gen_byte_ne;
                }
            }
            // KEEP = true (fired lists) and cspace == nullptr on 150 shots (full 128-shot batch + 22-shot tail).
            if (n == 150) {
                const uint64_t seed = 99 + ci;
                const Out a = run(fast, n, seed, 2, 0, true);
                const Out b = run_pershot(n, seed, 2, true);
                const Out g = run(gen, n, seed, 2, 0, true);
                CHECK(a.d == b.d && a.o == b.o && a.c == b.c && a.table == b.table);
                CHECK(a.f.off == b.f.off && a.f.ids == b.f.ids);
                CHECK(a.f.off == g.f.off && a.f.ids == g.f.ids);
                XdemSampler gen2(parse(text), kDefaultCacheCap, true);
                CHECK_EQ(shots_outside_general_law(fast, gen2, a, n), (size_t)0);
                if (want_cw >= 2) {
                    CHECK(a.d == g.d && a.o == g.o && a.c == g.c && a.table == g.table);
                } else {
                    CHECK(a.c == g.c && a.table == g.table);
                }
                std::vector<uint8_t> dn(n * fast.det_bytes()), on(n * fast.obs_bytes());
                fast.sample(n, seed, 2, dn.data(), on.data(), nullptr);
                CHECK(dn == b.d && on == b.o);
            }
        }
        // Real postselection (PS = true) and sample_fixed (140 shots -> full 128-shot batch + 12-shot tail).
        std::vector<uint8_t> mask((size_t)fast.num_detectors(), 0);
        if (!mask.empty()) mask[0] = 1;
        const size_t nps = 200;
        std::vector<uint8_t> da(nps * fast.det_bytes()), oa(nps * fast.obs_bytes());
        std::vector<uint8_t> db(da), ob(oa);
        std::vector<int32_t> ca(nps), cb(nps);
        XdemPsCounts pa, pb;
        fast.sample_ps(nps, 77 + ci, 2, mask, da.data(), oa.data(), ca.data(), pa);
        if (want_cw >= 2) {
            gen.sample_ps(nps, 77 + ci, 2, mask, db.data(), ob.data(), cb.data(), pb);
            CHECK_EQ(pa.passed, pb.passed);
            CHECK_EQ(pa.early, pb.early);
            CHECK(std::equal(da.begin(), da.begin() + (long)(pa.passed * fast.det_bytes()), db.begin()));
            CHECK(std::equal(oa.begin(), oa.begin() + (long)(pa.passed * fast.obs_bytes()), ob.begin()));
            CHECK(std::equal(ca.begin(), ca.begin() + (long)pa.passed, cb.begin()));
            CHECK(fast.cspaces() == gen.cspaces());
        } else {
            pershot.sample_ps(nps, 77 + ci, 2, mask, db.data(), ob.data(), cb.data(), pb);
            CHECK_EQ(pa.passed, pb.passed);
            CHECK_EQ(pa.early, pb.early);
            CHECK(std::equal(da.begin(), da.begin() + (long)(pa.passed * fast.det_bytes()), db.begin()));
            CHECK(std::equal(oa.begin(), oa.begin() + (long)(pa.passed * fast.obs_bytes()), ob.begin()));
            CHECK(std::equal(ca.begin(), ca.begin() + (long)pa.passed, cb.begin()));
            CHECK(fast.cspaces() == pershot.cspaces());
        }

        std::vector<int> fx;
        for (int k = 0; k < std::min<int>(12, (int)fast.num_lines()); ++k) fx.push_back(k);
        std::vector<uint8_t> fda(140 * fast.det_bytes()), foa(140 * fast.obs_bytes());
        std::vector<uint8_t> fdb(fda), fob(foa);
        std::vector<int32_t> fca(140), fcb(140);
        fast.sample_fixed(fx, 140, 31 + ci, fda.data(), foa.data(), fca.data());
        if (want_cw >= 2) {
            gen.sample_fixed(fx, 140, 31 + ci, fdb.data(), fob.data(), fcb.data());
            CHECK(fda == fdb && foa == fob && fca == fcb && fast.cspaces() == gen.cspaces());
        } else {
            // Prefix shots [0..50) from per-shot sample_fixed (< 64) must match bit-sliced sample_fixed(140) exactly.
            XdemSampler f1(parse(text), kDefaultCacheCap, false), f2(parse(text), kDefaultCacheCap, false);
            std::vector<uint8_t> d140(140 * f1.det_bytes()), o140(140 * f1.obs_bytes());
            std::vector<uint8_t> d50(50 * f2.det_bytes()), o50(50 * f2.obs_bytes());
            std::vector<int32_t> c140(140), c50(50);
            f1.sample_fixed(fx, 140, 31 + ci, d140.data(), o140.data(), c140.data());
            f2.sample_fixed(fx, 50, 31 + ci, d50.data(), o50.data(), c50.data());
            CHECK(std::equal(d50.begin(), d50.end(), d140.begin()));
            CHECK(std::equal(o50.begin(), o50.end(), o140.begin()));
            CHECK(std::equal(c50.begin(), c50.end(), c140.begin()));
            CHECK(f1.cspaces() == f2.cspaces());
        }
        const XdemSampler::PathCounts pc = fast.path_counts();
        std::fprintf(stderr, "  case %zu (cw %d): bit-sliced batches %llu, sparse fallbacks %llu; vs force_general "
                     "bytes equal %zu, differ %zu\n", ci, want_cw, (unsigned long long)pc.bs_batches,
                     (unsigned long long)pc.bs_fallbacks, gen_byte_eq, gen_byte_ne);
        total.bs_batches += pc.bs_batches;
        total.bs_fallbacks += pc.bs_fallbacks;
        // the branches each case is meant to cover ran (review I3): the synthetic cw == 2 and cw == 1 cases batch
        // (the WA > 16 one included), the low-p_rot case falls back (cultivation_d5 and color5 are not bit-sliced)
        if (ci == 2 || ci == 3 || ci == 5 || ci == 6) CHECK(pc.bs_batches > 0);
        if (ci == 4) CHECK(pc.bs_batches == 0 && pc.bs_fallbacks > 0);
        // review M4: a slot gets its bit-sliced scratch on its first batch, not at creation (sample_ps never batches)
        if (ci == 6) {
            XdemSampler lazy(parse(text));
            auto span_bytes = [&]() {
                size_t b = 0;
                for (const auto& sl : lazy.slot_scratch_spans())
                    for (const auto& sp : sl) b += sp.second;
                return b;
            };
            const size_t nps2 = 300;
            std::vector<uint8_t> d2(nps2 * lazy.det_bytes()), o2(nps2 * lazy.obs_bytes());
            std::vector<int32_t> c2(nps2);
            XdemPsCounts p2;
            lazy.sample_ps(nps2, 5, 1, no_mask, d2.data(), o2.data(), c2.data(), p2);
            const size_t before = span_bytes();
            CHECK_EQ(lazy.path_counts().bs_batches, (uint64_t)0);
            (void)run(lazy, nps2, 5, 1);
            CHECK(lazy.path_counts().bs_batches > 0);
            const size_t after = span_bytes();
            std::fprintf(stderr, "  M4: slot scratch %zu bytes after sample_ps, %zu after the first batch\n", before,
                         after);
            CHECK(after > before + 32 * 32 * 16);   // at least G (rho x rho lanes of 16 bytes, rho = 32)
        }
    }
    CHECK(total.bs_batches > 0 && total.bs_fallbacks > 0);
}

// cw >= 3 sparse zero-Kt exact parity vs force_general (primal & dual rD-elimination, symmetric & asymmetric).
static void cw_ge_3_sparse_exact_parity_primal_and_dual() {
    const std::string cases[] = {
        // cw == 3 primal symmetric (rD = 115 > rhoL = 25, rho = 140)
        make_synth_xdem(115, 25, 140, 180, 0.025, true, true),
        // cw == 3 dual symmetric (rD = 18 < rhoL = 122, rho = 140)
        make_synth_xdem(18, 122, 140, 180, 0.025, true, true),
        // cw == 3 primal asymmetric (r = 152 > rho = 140)
        make_synth_xdem(115, 25, 152, 180, 0.025, false, true),
        // cw == 3 dual asymmetric (r = 152 > rho = 140)
        make_synth_xdem(18, 122, 152, 180, 0.025, false, true),
        // cw == 4 dual symmetric (rD = 20 < rhoL = 180, rho = 200)
        make_synth_xdem(20, 180, 200, 240, 0.015, true, true),
    };
    for (size_t ci = 0; ci < std::size(cases); ++ci) {
        XdemSampler fast(parse(cases[ci]), kDefaultCacheCap, false);
        XdemSampler gen(parse(cases[ci]), kDefaultCacheCap, true);
        CHECK(fast.coord_words() >= 3);
        const size_t n = 300;
        const Out a = run(fast, n, 200 + ci, 2);
        const Out b = run(gen, n, 200 + ci, 2);
        CHECK(a.d == b.d);
        CHECK(a.o == b.o);
        CHECK(a.c == b.c);
        CHECK(a.table == b.table);
        CHECK(fast.num_cspaces() > 1);
        // cspace == nullptr
        std::vector<uint8_t> dn(n * fast.det_bytes()), on(n * fast.obs_bytes());
        fast.sample(n, 200 + ci, 2, dn.data(), on.data(), nullptr);
        CHECK(dn == b.d && on == b.o);
        // PS = true
        std::vector<uint8_t> mask((size_t)fast.num_detectors(), 0);
        mask[0] = 1;
        std::vector<uint8_t> da(n * fast.det_bytes()), oa(n * fast.obs_bytes());
        std::vector<uint8_t> db(da), ob(oa);
        std::vector<int32_t> ca(n), cb(n);
        XdemPsCounts pa, pb;
        fast.sample_ps(n, 300 + ci, 2, mask, da.data(), oa.data(), ca.data(), pa);
        gen.sample_ps(n, 300 + ci, 2, mask, db.data(), ob.data(), cb.data(), pb);
        CHECK_EQ(pa.passed, pb.passed);
        CHECK(std::equal(da.begin(), da.begin() + (long)(pa.passed * fast.det_bytes()), db.begin()));
        CHECK(std::equal(oa.begin(), oa.begin() + (long)(pa.passed * fast.obs_bytes()), ob.begin()));
        CHECK(std::equal(ca.begin(), ca.begin() + (long)pa.passed, cb.begin()));
        CHECK(fast.cspaces() == gen.cspaces());
        const XdemSampler::PathCounts pc = fast.path_counts();
        std::fprintf(stderr, "  cw>=3 case %zu: dual %llu, primal %llu\n", ci, (unsigned long long)pc.cw3_dual,
                     (unsigned long long)pc.cw3_primal);
        // review I3: the primal cases (rD > rhoL) take the primal embedding, the dual ones the rD-elimination
        const bool dual = ci == 1 || ci == 3 || ci == 4;
        CHECK(dual ? (pc.cw3_dual > 0 && pc.cw3_primal == 0) : (pc.cw3_primal > 0 && pc.cw3_dual == 0));
    }
}

// Fast zero-alloc score() across WO == 1, WO == 2, and WO == 3: exact parity with reference RREF check + refusals.
static void score_fast_path_wo1_wo2_wo3_and_refusals() {
    const int obs_counts[] = {12, 95, 150};
    for (int O : obs_counts) {
        const std::string text = make_synth_xdem(8, O, 8 + O, 8 + O + 20, 0.08, true, true);
        XdemSampler S(parse(text));
        const size_t n = 400;
        const Out r = run(S, n, 55 + (uint64_t)O, 2);
        CHECK(S.num_cspaces() > 1);
        const size_t nbO = S.obs_bytes();
        const size_t WO = S.obs_words();
        // Construct flips: even shots match obs (should score 2^-dim), odd shots flip one bit (mix of in/out of C).
        std::vector<uint8_t> flips(n * (size_t)O, 0);
        for (size_t s = 0; s < n; ++s) {
            for (int o = 0; o < O; ++o)
                flips[s * (size_t)O + (size_t)o] = (uint8_t)((r.o[s * nbO + (size_t)(o >> 3)] >> (o & 7)) & 1u);
            if (s & 1u) flips[s * (size_t)O + (s % (size_t)O)] ^= 1u;
        }
        std::vector<double> got(n, -1.0);
        S.score(n, r.o.data(), r.c.data(), flips.data(), got.data());

        // Independent reference check.
        const auto tab = S.cspaces();
        for (size_t s = 0; s < n; ++s) {
            std::vector<uint64_t> w(WO, 0ull);
            for (int o = 0; o < O; ++o) {
                const uint64_t ob = (r.o[s * nbO + (size_t)(o >> 3)] >> (o & 7)) & 1ull;
                const uint64_t fb = flips[s * (size_t)O + (size_t)o];
                if (ob ^ fb) w[(size_t)o >> 6] |= 1ull << (o & 63);
            }
            const auto& C = tab[(size_t)r.c[s]];
            const int dim = (int)(C.size() / WO);
            for (int i = 0; i < dim; ++i) {
                int piv = -1;
                for (int k = (int)WO; k-- > 0;)
                    if (C[(size_t)i * WO + (size_t)k]) {
                        piv = k * 64 + 63 - __builtin_clzll(C[(size_t)i * WO + (size_t)k]);
                        break;
                    }
                CHECK(piv >= 0);
                if ((w[(size_t)piv >> 6] >> (piv & 63)) & 1ull)
                    for (size_t k = 0; k < WO; ++k) w[k] ^= C[(size_t)i * WO + k];
            }
            bool nz = false;
            for (uint64_t x : w) nz |= (x != 0);
            const double want = nz ? 0.0 : std::ldexp(1.0, -dim);
            CHECK(got[s] == want);
        }
        // Invalid cspace id -> out_of_range
        std::vector<int32_t> bad_cs = r.c;
        bad_cs[3] = (int32_t)S.num_cspaces();
        bool id_refused = false;
        try {
            S.score(n, r.o.data(), bad_cs.data(), flips.data(), got.data());
        } catch (const std::out_of_range& e) {
            id_refused = std::strstr(e.what(), "cspace id") != nullptr;
        }
        CHECK(id_refused);
        // Invalid flip value -> invalid_argument
        std::vector<uint8_t> bad_flips = flips;
        bad_flips[2 * (size_t)O + (size_t)(O - 1)] = 2;
        bool flip_refused = false;
        try {
            S.score(n, r.o.data(), r.c.data(), bad_flips.data(), got.data());
        } catch (const std::invalid_argument& e) {
            flip_refused = std::strstr(e.what(), "flips must be 0 or 1") != nullptr;
        }
        CHECK(flip_refused);
    }
}

// Parallel chunked dense .xdem v1 loader (>512 KiB): exact parity with full parse(), unrotated axis compaction,
// KEEP=true, PS=true, sample_fixed, fallback on comments/^, and verbatim refusal text on malformed >512 KiB files.
static void parallel_dense_loader_parity_and_refusals() {
    // Build a >600 KiB valid .xdem v1 file with op_kw > 0 (Q2 = Q0 + Q1 on gauge, no hidden), unrotated axis Q5,
    // rot+late cancellation, and varied probabilities across >12,000 error lines.
    auto make_large_xdem = [](bool add_mid_comment_sep, const std::string& tail_fault) {
        std::ostringstream body;
        body << "axis Q0 img D0 L0 gauge g0\n";
        body << "axis Q1 img D1 gauge g1\n";
        body << "axis Q2 img D0 D1 L0 gauge g0 g1\n";   // ker(kappa|sigma) = {Q0 + Q1 + Q2} -> op_kw == 1
        body << "axis Q3 sign - img D2 L1 gauge g2\n";
        body << "axis Q4 img D3 L0 L1 gauge g3\n";
        body << "axis Q5 img D4 gauge g4\n";            // declared but never rotated -> exercises any_unrot!
        const int n_lines = 22000;
        for (int i = 0; i < n_lines; ++i) {
            if (add_mid_comment_sep && i == 11000) {
                body << "error(0.002) D0 ^ D1 rot +Q0 # inline comment triggers fallback\n";
                continue;
            }
            const double p = (i % 4 == 0) ? 0.0005 : (i % 4 == 1) ? 0.0008 : (i % 4 == 2) ? 0.0003 : 0.0006;
            body << "error(" << p << ") D" << (i % 5);
            if (i % 3 == 0) body << " L" << (i % 2);
            if (i % 2 == 0) {
                // Valid operator x fields: {Q0, Q1} (even overlap with Q0+Q1+Q2) or {Q3, Q5} (0 overlap)
                if (i % 6 == 0) body << " x Q0 Q1 Q5";
                else body << " x Q3 Q5";
            }
            if (i % 5 != 0) {
                body << " rot +Q" << (i % 5);
                if (i % 7 == 0 && (i % 5) < 4) body << " -Q" << ((i % 5) + 1);
            }
            if (i % 11 == 0) body << " late -Q" << (i % 5);
            body << "\n";
        }
        int total_lines = n_lines;
        if (!tail_fault.empty()) {
            body << tail_fault;
            ++total_lines;
        }
        std::ostringstream hdr;
        hdr << "xdem 1 detectors 5 observables 2 gauge 5 hidden 0 tc " << total_lines << "\n" << body.str();
        return hdr.str();
    };

    // 1. Valid >600 KiB fast parallel path + fallback path (with mid-file comment & ^).
    for (bool fallback_case : {false, true}) {
        const std::string text = make_large_xdem(fallback_case, "");
        CHECK(text.size() > 550 * 1024);
        TempXdem tf(fallback_case ? "par_fb" : "par_ok", text);
        XdemSampler full(parse(text));
        auto so = XdemSampler::from_file_sampler_only(tf.str());
        CHECK(so->sampler_only());
        CHECK_EQ(so->num_lines(), full.num_lines());
        CHECK_EQ(so->num_rotating(), full.num_rotating());

        for (int thr : {1, 4}) {
            const Out a = run(full, 500, 123, thr, 0, thr == 1);
            const Out b = run(*so, 500, 123, thr, 0, thr == 1);
            CHECK(a.d == b.d && a.o == b.o && a.c == b.c && a.table == b.table);
            if (thr == 1) CHECK(a.f.off == b.f.off && a.f.ids == b.f.ids);
        }
        // sample_fixed & law_of
        const std::vector<int> fx = {0, 2, 6, 11, 100};
        std::vector<uint8_t> da(100 * full.det_bytes()), oa(100 * full.obs_bytes()), db(da), ob(oa);
        std::vector<int32_t> ca(100), cb(100);
        full.sample_fixed(fx, 100, 7, da.data(), oa.data(), ca.data());
        so->sample_fixed(fx, 100, 7, db.data(), ob.data(), cb.data());
        CHECK(da == db && oa == ob && ca == cb && full.cspaces() == so->cspaces());
        Bits lo0, lo1;
        std::vector<Bits> lc0, lc1;
        CHECK_EQ(full.law_of(fx, lo0, lc0), so->law_of(fx, lo1, lc1));
        CHECK(lo0.w == lo1.w && lc0.size() == lc1.size());
    }

    // 2. Malformed >600 KiB files: parallel loader refuses with parse()'s EXACT error text.
    const std::string faults[] = {
        "error(0.001) D0 x Q0\n",                     // operator violation (odd overlap with Q0+Q1+Q2)
        "error(0.001) D0 rot +Q0 x Q0 Q1\n",          // fields out of order
        "bogus_instr 123\n",                          // syntax error near end of >600 KiB file
    };
    for (size_t fi = 0; fi < std::size(faults); ++fi) {
        const std::string text = make_large_xdem(false, faults[fi]);
        CHECK(text.size() > 550 * 1024);
        TempXdem tf("par_bad_" + std::to_string(fi), text);
        std::string want = "(accepted)", got = "(accepted)";
        try { (void)parse(text); } catch (const XdemFileError& e) { want = e.what(); }
        try { (void)XdemSampler::from_file_sampler_only(tf.str()); } catch (const XdemFileError& e) {
            got = e.what();
        }
        CHECK(want != "(accepted)");
        CHECK(got == want);
        if (got != want) std::fprintf(stderr, "  par_bad[%zu] parse: %s\n  got: %s\n", fi, want.c_str(), got.c_str());
    }
}

// ---- fix round 1 on the bit-sliced / parallel-loader branch (review I1, I2, M8, M9)

// A .xdem v1 text of n error lines over three axes with independent gauges (no operator constraint on x). rot = false:
// x-only lines on never-rotated axes, masked to zero, so no line is extended (review I1). rot = true: rot / late on Q0
// and Q1, x on the never-rotated Q2. special (when at >= 0) replaces error line `at`. About 24 bytes per line: 30000
// lines are about 720 KB, above the parallel loader's 512 KiB switch; 2000 lines are below it.
static std::string make_edge_xdem(int n, bool rot, const std::string& special = "", int at = -1) {
    std::string s = "xdem 1 detectors 3 observables 1 gauge 3 hidden 0 tc " + std::to_string(n) +
                    "\naxis Q0 img D0 gauge g0\naxis Q1 img D1 L0 gauge g1\naxis Q2 img D2 gauge g2\n";
    static const char* ps[3] = {"0.001", "0.002", "0.0005"};
    for (int i = 0; i < n; ++i) {
        if (i == at) {
            s += special;
            s += '\n';
            continue;
        }
        s += "error(";
        s += ps[i % 3];
        s += ") D";
        s += std::to_string(i % 3);
        if (i % 4 == 0) s += " L0";
        if (!rot) {
            if (i % 2 == 0) s += " x Q0 Q1";
            else if (i % 5 == 0) s += " x Q2";
        } else {
            if (i % 2 == 0) s += " x Q2";
            if (i % 3 == 1) {
                s += " rot +Q0";
                if (i % 6 == 1) s += " -Q1";
            }
            if (i % 7 == 0) s += " late -Q1";
        }
        s += '\n';
    }
    return s;
}

// t with one comment line appended so that its size is exactly `size` bytes (size >= t.size() + 2)
static std::string pad_to(std::string t, size_t size) {
    CHECK(size >= t.size() + 2);
    if (size < t.size() + 2) return t;
    const size_t need = size - t.size();
    t += '#';
    t.append(need - 2, 'c');
    t += '\n';
    return t;
}

static bool same_bits(const std::vector<Bits>& a, const std::vector<Bits>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].w != b[i].w) return false;
    return true;
}

// The same call sequence on every sampler of `ss` (samplers of the same file, each fresh): sample at threads 1 and 4
// (with the fired lists at 1), then sample_fixed, status_of and law_of on four forced sets; every output, C id and C
// table equal to ss[0]'s.
static void expect_same_sampling(const std::vector<XdemSampler*>& ss) {
    struct Rec {
        std::vector<Out> outs;
        std::vector<std::vector<uint8_t>> fixed;
        std::vector<int> ids;
        std::vector<Bits> offs;
        std::vector<std::vector<Bits>> coins;
        std::vector<std::vector<uint64_t>> table;
    };
    std::vector<Rec> recs;
    for (XdemSampler* S : ss) {
        Rec r;
        for (int thr : {1, 4}) r.outs.push_back(run(*S, 300, 11, thr, 0, thr == 1));
        const int L = (int)S->num_lines();
        const std::vector<std::vector<int>> sets = {{0}, {0, 1, 2, 3, 4, 5, 6}, {1, L / 2, L - 1}, {L / 3, L / 3, L / 2}};
        for (const std::vector<int>& fx : sets) {
            const size_t n = 70;
            std::vector<uint8_t> d(n * S->det_bytes()), o(n * S->obs_bytes());
            std::vector<int32_t> c(n);
            S->sample_fixed(fx, n, 5, d.data(), o.data(), c.data());
            r.fixed.push_back(d);
            r.fixed.push_back(o);
            r.fixed.emplace_back(reinterpret_cast<const uint8_t*>(c.data()),
                                 reinterpret_cast<const uint8_t*>(c.data() + n));
            Bits off;
            std::vector<Bits> cs;
            r.ids.push_back(S->status_of(fx, off, cs));
            r.offs.push_back(off);
            r.coins.push_back(cs);
            r.ids.push_back(S->law_of(fx, off, cs));
            r.offs.push_back(off);
            r.coins.push_back(cs);
        }
        r.table = S->cspaces();
        recs.push_back(std::move(r));
    }
    for (size_t k = 1; k < recs.size(); ++k) {
        const Rec& a = recs[0];
        const Rec& b = recs[k];
        CHECK_EQ(ss[0]->num_lines(), ss[k]->num_lines());
        CHECK_EQ(ss[0]->num_rotating(), ss[k]->num_rotating());
        CHECK_EQ(ss[0]->num_axes(), ss[k]->num_axes());
        for (size_t i = 0; i < a.outs.size(); ++i) {
            CHECK(a.outs[i].d == b.outs[i].d && a.outs[i].o == b.outs[i].o && a.outs[i].c == b.outs[i].c);
            CHECK(a.outs[i].table == b.outs[i].table);
            CHECK(a.outs[i].f.off == b.outs[i].f.off && a.outs[i].f.ids == b.outs[i].f.ids);
        }
        CHECK(a.fixed == b.fixed);
        CHECK(a.ids == b.ids);
        CHECK(a.offs.size() == b.offs.size());
        for (size_t i = 0; i < a.offs.size() && i < b.offs.size(); ++i) CHECK(a.offs[i].w == b.offs[i].w);
        CHECK(a.coins.size() == b.coins.size());
        for (size_t i = 0; i < a.coins.size() && i < b.coins.size(); ++i) CHECK(same_bits(a.coins[i], b.coins[i]));
        CHECK(a.table == b.table);
    }
}

// The refusal text (XdemFileError) of each loader on `text`, or "(accepted)"
static std::string refusal_parse(const std::string& text) {
    try {
        (void)parse(text);
    } catch (const XdemFileError& e) {
        return e.what();
    }
    return "(accepted)";
}
static std::string refusal_file_so(const std::string& path) {
    try {
        (void)XdemSampler::from_file_sampler_only(path);
    } catch (const XdemFileError& e) {
        return e.what();
    }
    return "(accepted)";
}
static std::string refusal_stream_so(const std::string& text) {
    try {
        std::istringstream iss(text);
        (void)XdemSampler::from_stream_sampler_only(iss);
    } catch (const XdemFileError& e) {
        return e.what();
    }
    return "(accepted)";
}

// Full, stream sampler-only and file sampler-only samplers of one text, compared on every sampling API. want_path: the
// loader from_file_sampler_only must have used (-1: the parallel loader iff the text is >= 512 KiB).
static void expect_loaders_agree(const std::string& text, const std::string& tag, int want_path = -1) {
    TempXdem tf(tag, text);
    XdemSampler full(parse(text));
    XdemSampler full4(parse(text, 4));   // rs-audit T1: the parse's threads change no byte
    // rs-audit T1: the chunked loader with 4 workers (threads = 4, asked for) and with the default threads = 1 (the
    // calling thread only); the spawn-failure checks below need the 4-worker load, so it is loaded first
    auto par = XdemSampler::from_file_sampler_only(tf.str(), kDefaultCacheCap, false, 4);
    auto par1 = XdemSampler::from_file_sampler_only(tf.str());
    std::istringstream iss(text);
    auto str = XdemSampler::from_stream_sampler_only(iss);
    CHECK(par->sampler_only());
    CHECK(par1->sampler_only());
    CHECK(str->sampler_only());
    CHECK_EQ(full.load_path(), (int)XdemSampler::kLoadFull);
    CHECK_EQ(str->load_path(), (int)XdemSampler::kLoadStream);
    if (want_path < 0)
        want_path = text.size() >= 512 * 1024 ? XdemSampler::kLoadParallel : XdemSampler::kLoadStream;
    CHECK_EQ(par->load_path(), want_path);
    if (par->load_path() != want_path) std::fprintf(stderr, "  %s: load path %d\n", tag.c_str(), par->load_path());
    expect_same_sampling({&full, &full4, par.get(), par1.get(), str.get()});
}

// Review I1: a >= 512 KiB file with axes and no extended line (x-only lines on never-rotated axes are masked to zero).
// The parallel loader keeps xo_of_ as L zeros, as construct_from_stream does: sample_fixed, status_of and law_of
// (canonical_ids) read no empty table and equal the stream loader and the full loader.
static void parallel_loader_no_extension_keeps_xo_zeros() {
    for (int n : {2000, 30000}) {
        const std::string text = make_edge_xdem(n, false);
        CHECK((n > 10000) == (text.size() >= 512 * 1024));
        expect_loaders_agree(text, "i1_" + std::to_string(n));
    }
}

// Review I2 and M8: a field line's canonical spacing (no tab, double space or trailing space anywhere in its body,
// parentheses included) and the empty probability `error()` (read as 0, as stim) give the same outcome on both sides of
// the 512 KiB switch: a refusal with parse()'s text, or the same samplers.
static void parallel_loader_spacing_and_empty_p_equal_parse() {
    const std::string refused[] = {
        "error(  0.001) D0 rot +Q0", "error(0.001  ) D0 rot +Q0", "error(  0.001) D0 x Q2",
        "error(\t0.001) D0 rot +Q0", "error(0.001) D0 rot +Q0 ", "error(0.001) D0  rot +Q0",
        "error( 0.001) D0 rot  +Q0",
    };
    const std::string accepted[] = {
        "error() D0", "error() D0 rot +Q0", "error( ) D0 rot +Q0", "error(  ) D0", "error()",
        "error( 0.001 ) D0 rot +Q0", "error(  0.001) D0", "error(0.001  ) D1 L0",
    };
    for (int n : {2000, 30000}) {
        for (size_t k = 0; k < std::size(refused); ++k) {
            const std::string text = make_edge_xdem(n, true, refused[k], n / 2);
            TempXdem tf("i2_bad_" + std::to_string(k), text);
            const std::string want = refusal_parse(text);
            const std::string got_file = refusal_file_so(tf.str());
            const int par = XdemSampler::test_last_parallel_result();
            const std::string got_stream = refusal_stream_so(text);
            CHECK(want != "(accepted)");
            CHECK(got_file == want);
            CHECK(got_stream == want);
            if (got_file != want || got_stream != want)
                std::fprintf(stderr, "  n=%d case %zu: parse: %s\n  file: %s\n  stream: %s\n", n, k, want.c_str(),
                             got_file.c_str(), got_stream.c_str());
            // FIX-REVIEW Minor-3: a fault in the head error(p) is a certain refusal (the file goes straight to the
            // full loader: read twice, not three times); one in the rest falls back to the stream loader
            if (text.size() >= 512 * 1024) {
                const int want_par = k <= 3 ? XdemSampler::kParRefused : XdemSampler::kParFallback;
                CHECK_EQ(par, want_par);
            }
        }
        for (size_t k = 0; k < std::size(accepted); ++k) {
            const std::string text = make_edge_xdem(n, true, accepted[k], n / 2);
            CHECK(refusal_parse(text) == "(accepted)");
            expect_loaders_agree(text, "m8_ok_" + std::to_string(k));
        }
    }
}

// Review M9: the parallel loader's switch and its fallbacks. Exact sizes around 512 KiB (511 KiB and 512 KiB - 1:
// the stream loader; 512 KiB and 513 KiB: the parallel loader); a CRLF file; a multi-round file (> 4 MiB: more than
// one round of 4 chunks of <= 1 MiB); a file with more than 65535 distinct tau records (the dense ids' range: the
// parallel loader hands it to the stream loader, whose build_dense_xa keeps the sparse xa_); a failed worker-thread
// creation (review M1: the stream loader). Every sampler equals the full and stream loaders on every sampling API.
static void parallel_loader_boundary_crlf_rounds_and_fallbacks() {
    const std::string base = make_edge_xdem(20000, true);
    CHECK(base.size() + 2 < 511 * 1024);
    for (size_t sz : {(size_t)511 * 1024, (size_t)512 * 1024 - 1, (size_t)512 * 1024, (size_t)513 * 1024}) {
        const std::string text = pad_to(base, sz);
        CHECK_EQ(text.size(), sz);
        expect_loaders_agree(text, "size_" + std::to_string(sz));
    }
    // CRLF line ends throughout (the chunk parser strips the CR as the stream does)
    {
        const std::string lf = make_edge_xdem(30000, true);
        std::string crlf;
        crlf.reserve(lf.size() + 40000);
        for (char ch : lf) {
            if (ch == '\n') crlf += '\r';
            crlf += ch;
        }
        expect_loaders_agree(crlf, "crlf", XdemSampler::kLoadParallel);
    }
    // more than one round of chunks
    {
        const std::string big = make_edge_xdem(220000, true);
        CHECK(big.size() > 4 * 1024 * 1024 + 256 * 1024);
        expect_loaders_agree(big, "rounds", XdemSampler::kLoadParallel);
    }
    // >= 65536 distinct tau records: 20 axes, each rotated, every line a distinct x set
    {
        std::string s = "xdem 1 detectors 20 observables 1 gauge 20 hidden 0 tc 70000\n";
        for (int a = 0; a < 20; ++a)
            s += "axis Q" + std::to_string(a) + " img D" + std::to_string(a) + (a == 3 ? " L0" : "") + " gauge g" +
                 std::to_string(a) + "\n";
        for (int i = 0; i < 70000; ++i) {
            s += "error(0.0007) D" + std::to_string(i % 20) + " x";
            const int bits = i + 1;   // nonempty, distinct
            for (int a = 0; a < 17; ++a)
                if ((bits >> a) & 1) s += " Q" + std::to_string(a);
            s += " rot +Q" + std::to_string(i % 20) + "\n";
        }
        CHECK(s.size() >= 512 * 1024);
        expect_loaders_agree(s, "t65536", XdemSampler::kLoadStream);
    }
    // a failed worker-thread creation (review M1, FIX-REVIEW Important-1). The 30000-line file (about 720 KiB) is read
    // in chunks of about 180 KiB, so a round starts up to 3 workers: nth = 2 fails after worker 1 is running (it must
    // be joined, not destroyed joinable: that would std::terminate). system_error: the stream loader, the same
    // sampler; bad_alloc: XdemCapacityError with the stream's "reading the file" text; either way the next load works.
    {
        const std::string text = make_edge_xdem(30000, true);
        // (threads = 4 asked for explicitly, rs-audit T1: the worker count no longer follows hardware_concurrency)
        for (int nth : {1, 2}) {
            XdemSampler::set_test_loader_spawn_failure(nth, XdemSampler::kSpawnFailSystem);
            expect_loaders_agree(text, "spawnfail_" + std::to_string(nth), XdemSampler::kLoadStream);
            XdemSampler::set_test_loader_spawn_failure(nth, XdemSampler::kSpawnFailBadAlloc);
            TempXdem tf("spawn_oom_" + std::to_string(nth), text);
            std::string got = "(no capacity error)";
            try {
                (void)XdemSampler::from_file_sampler_only(tf.str(), kDefaultCacheCap, false, 4);
            } catch (const XdemCapacityError& e) {
                got = e.what();
            }
            CHECK(got.rfind("xdem: out of memory reading the file at line ", 0) == 0);
            if (got.rfind("xdem: out of memory reading the file at line ", 0) != 0)
                std::fprintf(stderr, "  spawn bad_alloc nth=%d: %s\n", nth, got.c_str());
            XdemSampler::set_test_loader_spawn_failure(0);
            auto again = XdemSampler::from_file_sampler_only(tf.str(), kDefaultCacheCap, false, 4);
            CHECK_EQ(again->load_path(), (int)XdemSampler::kLoadParallel);
        }
    }
}

// Certain refusals (review M6): a >= 512 KiB file with a line the stream loader certainly refuses goes from the
// parallel loader straight to the full loader; the refusal text is parse()'s, as below 512 KiB and on the stream.
static void parallel_loader_certain_refusals_equal_parse() {
    const std::string bad[] = {
        "error(0.001) D7 rot +Q0",          // undeclared detector
        "error(0.001) D0 L3",               // undeclared observable
        "error(0.001) D0 x Q9",             // undeclared axis
        "error(0.001) D0 rot +Q1 +Q0",      // unsorted
        "error(0.001) D0 rot +Q0 +Q0",      // repeated
        "error(0.001) D0 rot late +Q0",     // empty rot field
        "error(0.001) D0 late +Q0 rot +Q1", // fields out of order
        "error(0.001) D0 rot Q0",           // rot token without a sign
        "error(0.001) D0 x",                // empty x field at the end
        "error(0.001) D0 x Q01",            // non-canonical axis id
    };
    for (int n : {2000, 30000}) {
        for (size_t k = 0; k < std::size(bad); ++k) {
            const std::string text = make_edge_xdem(n, true, bad[k], n / 3);
            TempXdem tf("certain_" + std::to_string(k), text);
            const std::string want = refusal_parse(text);
            const std::string got_file = refusal_file_so(tf.str());
            // FIX-REVIEW Minor-3: the shortcut was taken (the stream loader did not read the file)
            if (text.size() >= 512 * 1024) CHECK_EQ(XdemSampler::test_last_parallel_result(), (int)XdemSampler::kParRefused);
            const std::string got_stream = refusal_stream_so(text);
            CHECK(want != "(accepted)");
            CHECK(got_file == want);
            CHECK(got_stream == want);
            if (got_file != want || got_stream != want)
                std::fprintf(stderr, "  n=%d case %zu: parse: %s\n  file: %s\n  stream: %s\n", n, k, want.c_str(),
                             got_file.c_str(), got_stream.c_str());
        }
        // tc beyond the line count: refused after the whole file was read
        std::string t = make_edge_xdem(n, true);
        const std::string hdr_tc = "tc " + std::to_string(n) + "\n";
        t.replace(t.find(hdr_tc), hdr_tc.size(), "tc " + std::to_string(n + 1) + "\n");
        TempXdem tf("certain_tc", t);
        const std::string want = refusal_parse(t);
        CHECK(want != "(accepted)");
        CHECK(refusal_file_so(tf.str()) == want);
        if (t.size() >= 512 * 1024) CHECK_EQ(XdemSampler::test_last_parallel_result(), (int)XdemSampler::kParRefused);
        CHECK(refusal_stream_so(t) == want);
    }
}

int main(int argc, char** argv) {
    g_dir = argc > 1 ? argv[1] : "../tests/data/xdem";
    RUN(malformed_file_refused_by_name);
    RUN(ordered_composition);
    RUN(stream_identities);
    RUN(slot_scratch_lines_are_private);
    RUN(general_path_rebasing);
    RUN(general_path_rebasing_r65);
    RUN(lossy_frame_e4);
    RUN(post_multi128_dual_and_primal_exact_parity);
    RUN(fast_dual_m_exact_law_equivalence);
    RUN(streaming_sampler_only_parity);
    RUN(no_cspace_and_null_cspace_parity);
    RUN(multi_call_cspace_determinism);
    RUN(c_table_storage_flat_over_calls);
    RUN(c_table_merge_out_of_memory_rolls_back);
    RUN(sampler_only_file_facts_refuse);
    RUN(streaming_refusals_equal_parse);
    RUN(bitsliced_exact_parity_cw0_cw2_tails_keep_and_ps);
    RUN(cw1_bitsliced_bytes_pinned_to_5a2d1e8);
    RUN(cw_ge_3_sparse_exact_parity_primal_and_dual);
    RUN(score_fast_path_wo1_wo2_wo3_and_refusals);
    RUN(parallel_dense_loader_parity_and_refusals);
    RUN(parallel_loader_spacing_and_empty_p_equal_parse);
    RUN(parallel_loader_no_extension_keeps_xo_zeros);
    RUN(parallel_loader_boundary_crlf_rounds_and_fallbacks);
    RUN(parallel_loader_certain_refusals_equal_parse);
    REPORT();
}
