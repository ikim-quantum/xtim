// xdem_file.cpp — the xdem reader, the canonical emitter, the composite and the law (see qeccore/xdem_file.hpp;
// SPEC §1.2, §1.3, §3). The law is the dc-DEM v1 reader's law_into (19f2f78) on an AxisView, reading the composite's eta.
#include "qeccore/xdem_file.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <istream>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <type_traits>

// SIMD selection: the same rule as xdem_sampler.cpp (rs-audit E1, REVIEW-C M2). NEON on little-endian aarch64,
// runtime-dispatched SSE2 / AVX2 on x86_64; -DXDEM_SIMD=0 (setup.py: env XDEM_SIMD=0; CMake: -DXDEM_SIMD=OFF) selects
// the portable scalar kernels on every target, -DXDEM_NEON=0 the scalar kernels on aarch64 only. QECCORE_PORTABLE
// only drops -march=native: a portable build keeps the runtime-dispatched kernels (no byte depends on the choice).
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

namespace qeccore::xdem {

namespace {

using SV = std::string_view;

[[noreturn]] void refuse(int line, const std::string& msg) {
    throw XdemFileError("xdem: line " + std::to_string(line) + ": " + msg);
}

inline std::string S(SV s) { return std::string(s); }
inline bool is_ws(char c) { return c == ' ' || c == '\t'; }

inline bool eq_ci(SV a, const char* b) {
    const size_t n = std::strlen(b);
    if (a.size() != n) return false;
    for (size_t i = 0; i < n; ++i) {
        char c = a[i];
        if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
        if (c != b[i]) return false;
    }
    return true;
}

// One non-empty text line: leading whitespace removed; a comment ('#' outside a [tag]) and the whitespace before it
// removed. Trailing whitespace of a line without a comment is kept (the canonical-spacing check reads it).
struct Item {
    int lineno;
    SV body;
};

// An instruction's head: name, optional [tag], optional (args); `rest` = the text after the head.
struct Head {
    SV name, tag, args, rest;
    bool has_tag = false, has_args = false;
};

bool parse_head(SV b, Head& h) {
    size_t i = 0;
    while (i < b.size() && (std::isalnum((unsigned char)b[i]) || b[i] == '_')) ++i;
    if (i == 0) return false;
    h.name = b.substr(0, i);
    if (i < b.size() && b[i] == '[') {
        const size_t e = b.find(']', i);
        if (e == SV::npos) return false;
        h.has_tag = true;
        h.tag = b.substr(i + 1, e - i - 1);
        i = e + 1;
    }
    if (i < b.size() && b[i] == '(') {
        const size_t e = b.find(')', i);
        if (e == SV::npos) return false;
        h.has_args = true;
        h.args = b.substr(i + 1, e - i - 1);
        i = e + 1;
    }
    if (i < b.size() && !is_ws(b[i])) return false;
    h.rest = b.substr(i);
    return true;
}

void split_ws(SV s, std::vector<SV>& out) {
    out.clear();
    size_t i = 0;
    while (i < s.size()) {
        while (i < s.size() && is_ws(s[i])) ++i;
        const size_t b = i;
        while (i < s.size() && !is_ws(s[i])) ++i;
        if (i > b) out.push_back(s.substr(b, i - b));
    }
}

// The number of split_ws tokens of s (a token starts at a non-ws byte that is first or follows a ws byte). Branchless
// over the bytes, so the compiler vectorizes it: the arena pre-count (Reader::run) reads every error line once.
size_t count_ws_tokens(SV s) {
    if (s.empty()) return 0;
    const char* p = s.data();
    size_t c = !is_ws(p[0]);
    for (size_t i = 1; i < s.size(); ++i) c += (size_t)((int)is_ws(p[i - 1]) & (int)!is_ws(p[i]));
    return c;
}

// The position of the first whole token equal to w in s at or after from (npos if none); memchr on w's first byte.
size_t find_ws_token(SV s, SV w, size_t from) {
    for (size_t p = from; (p = s.find(w[0], p)) != SV::npos; ++p)
        if ((p == 0 || is_ws(s[p - 1])) && s.substr(p, w.size()) == w &&
            (p + w.size() == s.size() || is_ws(s[p + w.size()])))
            return p;
    return SV::npos;
}

inline bool all_digits(SV s) {
    if (s.empty()) return false;
    for (char c : s)
        if (c < '0' || c > '9') return false;
    return true;
}

// 64-slot direct-mapped cache for canonical probability strings in [0, 1] (QEC circuits typically share ~10-50 distinct p).
// Returns false for empty, space-padded, >31-char, non-finite, or out-of-range strings so callers fall back cleanly.
struct ProbCache {
    struct Entry {
        uint64_t hash = 0;
        uint8_t len = 0;
        char key[31];
        double val = 0.0;
    };
    std::array<Entry, 64> slots{};

    bool parse(SV raw, double& out) noexcept {
        const size_t n = raw.size();
        if (n == 0 || n > 31) return false;
        const char* p = raw.data();
        uint64_t h = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint8_t)p[i];
            h *= 0x100000001b3ull;
        }
        Entry& e = slots[h & 63u];
        if (e.len == n && e.hash == h && std::memcmp(e.key, p, n) == 0) {
            out = e.val;
            return true;
        }
        for (size_t i = 0; i < n; ++i) {
            const char c = p[i];
            if (!((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-')) return false;
        }
        char buf[32];
        std::memcpy(buf, p, n);
        buf[n] = '\0';
        char* end = nullptr;
        const double v = std::strtod(buf, &end);
        if (end != buf + n || !std::isfinite(v) || !(v >= 0.0 && v <= 1.0)) return false;
        e.hash = h;
        e.len = (uint8_t)n;
        std::memcpy(e.key, p, n);
        e.val = v;
        out = v;
        return true;
    }
};

// 4096-slot direct-mapped cache of tau axis slices already certified by op_member_xor_nonzero == false.
// Exact verification (hash + length + memcmp): zero false positives; arena capped at 65536 entries (~320 KB total).
struct TauOkCache {
    static constexpr size_t kSlots = 4096;
    static constexpr size_t kArenaCap = 65536;
    struct Slot {
        uint64_t hash = 0;
        uint32_t off = 0;
        uint32_t len = 0;
    };
    std::vector<Slot> slots;
    std::vector<int32_t> arena;

    void init() {
        slots.assign(kSlots, Slot{});
        arena.clear();
        arena.reserve(4096);
    }
    static inline uint64_t hash_tau(const int32_t* tau, size_t n) noexcept {
        uint64_t h = 0x9e3779b97f4a7c15ull ^ (uint64_t)n;
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)(uint32_t)tau[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        }
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        return h ? h : 1ull;
    }
    inline bool contains(const int32_t* tau, size_t n, uint64_t h) const noexcept {
        const Slot& s = slots[h & (kSlots - 1)];
        return s.len == n && s.hash == h && std::memcmp(arena.data() + s.off, tau, n * sizeof(int32_t)) == 0;
    }
    inline void insert(const int32_t* tau, size_t n, uint64_t h) {
        if (arena.size() + n > kArenaCap) return;
        const uint32_t off = (uint32_t)arena.size();
        arena.insert(arena.end(), tau, tau + n);
        slots[h & (kSlots - 1)] = Slot{h, off, (uint32_t)n};
    }
};

#if XDEM_X86_SIMD
inline bool cpu_has_avx2_file() noexcept {
    static const bool has = []() -> bool {
#if defined(XDEM_TEST_FORCE_SSE2)
        return false;   // TEST-ONLY build lever: the SSE2 kernels on an AVX2 host (see xdem_sampler.cpp)
#elif defined(__AVX2__)
        return true;
#elif defined(_MSC_VER) && !defined(__clang__)
        int info[4] = {0, 0, 0, 0};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        int info1[4] = {0, 0, 0, 0};
        __cpuid(info1, 1);
        if ((info1[2] & (1 << 27)) == 0) return false;   // OSXSAVE
        if ((_xgetbv(0) & 0x6) != 0x6) return false;     // XMM + YMM state enabled by OS
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
#elif defined(__GNUC__) || defined(__clang__)
        return __builtin_cpu_supports("avx2");
#else
        return false;
#endif
    }();
    return has;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
bool op_member_xor_nonzero_avx2(const uint64_t* op_member, size_t op_kw, const int32_t* tau, size_t ntau,
                                uint64_t* acc) noexcept {
    std::memset(acc, 0, op_kw * sizeof(uint64_t));
    size_t w = 0;
    uint64_t nz = 0;
    for (; w + 4 <= op_kw; w += 4) {
        __m256i v = _mm256_setzero_si256();
        for (size_t i = 0; i < ntau; ++i) {
            const uint64_t* row = op_member + (size_t)tau[i] * op_kw + w;
            v = _mm256_xor_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + w), v);
        if (!_mm256_testz_si256(v, v)) nz = 1;
    }
    for (; w + 2 <= op_kw; w += 2) {
        __m128i v = _mm_setzero_si128();
        for (size_t i = 0; i < ntau; ++i) {
            const uint64_t* row = op_member + (size_t)tau[i] * op_kw + w;
            v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(row)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(acc + w), v);
        nz |= acc[w] | acc[w + 1];
    }
    for (; w < op_kw; ++w) {
        uint64_t v = 0;
        for (size_t i = 0; i < ntau; ++i) v ^= op_member[(size_t)tau[i] * op_kw + w];
        acc[w] = v;
        nz |= v;
    }
    return nz != 0;
}
#endif

// stim's parens arguments (read_parens_arguments / read_normal_double, stim 1.16): comma-separated items, whitespace
// around each skipped; an item is at most 63 characters of [0-9.eE+-] that strtod consumes whole and that is finite
// (so no hex float, inf or nan); an empty item reads as 0 (stim: `error() D0` is `error(0) D0`). Returns false where
// stim refuses; out receives the values.
bool stim_args(SV a, std::vector<double>& out) {
    out.clear();
    for (;;) {
        size_t e = 0;
        while (e < a.size() && a[e] != ',') ++e;
        SV x = a.substr(0, e);
        while (!x.empty() && is_ws(x.front())) x.remove_prefix(1);
        while (!x.empty() && is_ws(x.back())) x.remove_suffix(1);
        if (x.size() > 63) return false;
        for (char c : x)
            if (!((c >= '0' && c <= '9') || c == '.' || c == 'e' || c == 'E' || c == '+' || c == '-')) return false;
        char buf[64];   // as stim's read_normal_double: at most 63 characters, NUL-terminated for strtod
        std::memcpy(buf, x.data(), x.size());
        buf[x.size()] = '\0';
        char* end = nullptr;
        const double v = std::strtod(buf, &end);
        if (end != buf + x.size() || std::isinf(v) || std::isnan(v)) return false;
        out.push_back(v);
        if (e == a.size()) return true;
        a.remove_prefix(e + 1);
    }
}

// stim's target prefixes are case-blind (d/D, l/L): the upper-case prefix of a target token, or 0.
inline char dl_prefix(SV k) {
    if (k.empty()) return 0;
    const char c = k[0] == 'd' ? 'D' : k[0] == 'l' ? 'L' : k[0];
    return c == 'D' || c == 'L' ? c : 0;
}

constexpr long long kIntMax = (1LL << 31) - 1;
constexpr long long kShiftSat = 1LL << 61;
constexpr int64_t kObsTag = 1LL << 40;   // a pending flip target: detector d as d, observable k as kObsTag + k

const char* const kLineFields[3] = {"x", "rot", "late"};
const char* const kAxisFields[4] = {"sign", "img", "gauge", "hidden"};

inline void set_bit(std::vector<uint64_t>& w, size_t j) { w[j >> 6] |= 1ull << (j & 63); }
inline bool any(const uint64_t* w, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (w[i]) return true;
    return false;
}

std::string axis_list(const uint64_t* comb, size_t aw) {
    std::string s;
    for (size_t w = 0; w < aw; ++w)
        for (uint64_t x = comb[w]; x; x &= x - 1) {
            if (!s.empty()) s += ' ';
            s += "Q" + std::to_string(w * 64 + (size_t)__builtin_ctzll(x));
        }
    return s;
}

// Row elimination over GF(2) on the first `kw` words of each row (pivot = lowest set bit), carrying the remaining
// words along, with the combination of input rows tracked in `aw` words. reduce(row) returns true when the key part
// reduces to 0 (the row is then left reduced, its combination in its last aw words); otherwise it is inserted.
struct Elim {
    size_t kw, tw, aw, nrow = 0;   // key words, total words per row (key + carried + combination)
    std::vector<uint64_t> rows;
    std::vector<int32_t> prow;     // pivot bit -> row
    Elim(size_t key_bits, size_t kw_, size_t carried, size_t aw_)
        : kw(kw_), tw(kw_ + carried + aw_), aw(aw_), prow(key_bits, -1) {}
    bool reduce_or_insert(uint64_t* v) {
        for (size_t w = 0; w < kw; ++w) {
            while (v[w]) {
                const size_t p = w * 64 + (size_t)__builtin_ctzll(v[w]);
                const int32_t r = prow[p];
                if (r < 0) {
                    prow[p] = (int32_t)nrow++;
                    rows.insert(rows.end(), v, v + tw);
                    return false;
                }
                const uint64_t* b = &rows[(size_t)r * tw];
                for (size_t t = w; t < tw; ++t) v[t] ^= b[t];
            }
        }
        return true;
    }
};

class Reader {
public:
    explicit Reader(const std::string& text) : text_(text) {}
    File run();
    // run()'s allocation failed (parse reports it as XdemCapacityError): the sizes read up to that point
    std::string capacity_message() const {
        const long long D = ext_ ? F.D : max_det_ + 1, O = ext_ ? F.O : max_obs_ + 1;
        return "xdem: out of memory reading the file at line " + std::to_string(cur_line_) + " (" +
               std::to_string(D) + " detectors, " + std::to_string(O) + " observables, " +
               std::to_string(F.axes.size()) + " axes, " + std::to_string(F.p.size()) +
               " error lines so far, repeat blocks unrolled)";
    }

private:
    const std::string& text_;
    std::vector<Item> items_;
    File F;
    bool ext_ = false;
    int header_line_ = 0;
    long long shift_ = 0;
    bool seen_error_ = false;
    long long max_det_ = -1, max_obs_ = -1;
    int max_line_ = 0;
    int cur_line_ = 0;                   // the line being read (capacity_message)
    std::vector<int> axis_line_;
    std::vector<int64_t> pend_;          // pending flip targets of every line (kObsTag encoding)
    std::vector<uint64_t> pend_off_{0};
    std::vector<SV> tok_;
    std::vector<int64_t> tgt_;
    std::vector<int32_t> fld_;
    std::vector<double> args_;           // parens arguments (stim_args scratch)
    ProbCache pcache_;                   // direct-mapped probability string cache

    void split_lines();
    void recognize_v1();
    void canonical_spacing(const Item& it);
    long long int_token(SV digits, int line, const char* what, SV whole);
    void handle(const Item& it);
    void header(const Item& it);
    void axis(const Item& it, const Head& h);
    void error(const Item& it, const Head& h);
    void finish();
    void check_header_rank();
    void check_operators();
};

void Reader::split_lines() {
    const char* s = text_.data();
    const size_t n = text_.size();
    size_t pos = 0;
    int lineno = 0;
    while (pos < n) {
        size_t nl = text_.find('\n', pos);
        if (nl == std::string::npos) nl = n;
        size_t e = nl;
        if (e > pos && s[e - 1] == '\r') --e;   // CRLF is read as LF
        ++lineno;
        size_t b = pos;
        while (b < e && is_ws(s[b])) ++b;
        bool in_tag = false;
        size_t c = e;
        for (size_t i = b; i < e; ++i) {
            if (s[i] == '[') in_tag = true;
            else if (s[i] == ']') in_tag = false;
            else if (s[i] == '#' && !in_tag) { c = i; break; }
        }
        if (c != e)
            while (c > b && is_ws(s[c - 1])) --c;   // a comment and the whitespace before it
        size_t t = c;
        while (t > b && is_ws(s[t - 1])) --t;
        if (t > b) items_.push_back({lineno, SV(s + b, c - b)});
        pos = nl + 1;
    }
}

// dc v1 recognition (before anything else): the format marker shift_detectors(6463, ...) or a dc:-prefixed tag.
void Reader::recognize_v1() {
    if (text_.find("dc:") == std::string::npos && text_.find("6463") == std::string::npos) return;
    for (const Item& it : items_) {
        Head h;
        if (!parse_head(it.body, h)) continue;
        bool v1 = h.has_tag && h.tag.substr(0, 3) == "dc:";
        if (!v1 && h.has_args && eq_ci(h.name, "shift_detectors")) {
            const std::string a = S(h.args);
            char* end = nullptr;
            const double v = std::strtod(a.c_str(), &end);
            v1 = end != a.c_str() && v == 6463.0;
        }
        if (v1)
            refuse(it.lineno, "dc-DEM v1 file: re-export the circuit with format=\"xdem\" (an xdem cannot be built from "
                              "a v1 file: it lacks the strict tau and the hidden-syndrome register)");
    }
}

void Reader::canonical_spacing(const Item& it) {
    const int f = spacing_fault(it.body.data(), it.body.size());
    if (f != kSpacingOk) refuse(it.lineno, spacing_refuse_text(f));
}

// An unsigned integer token. Extended files: canonical (no leading zero except "0", <= 2^31 - 1); a conventional DEM
// keeps stim's spelling (leading zeros accepted), the bound still applies. Returns -1 when `digits` is not decimal.
long long Reader::int_token(SV digits, int line, const char* what, SV whole) {
    if (!all_digits(digits)) return -1;
    long long v = 0;
    bool over = false;
    for (char c : digits) {
        v = v * 10 + (c - '0');
        if (v > kIntMax) { over = true; break; }
    }
    if (ext_ && (over || (digits.size() > 1 && digits[0] == '0')))
        refuse(line, "non-canonical integer '" + S(digits) + "'");
    if (over) refuse(line, std::string(what) + " '" + S(whole) + "' exceeds 2^31 - 1");
    return v;
}

void Reader::header(const Item& it) {
    header_line_ = it.lineno;
    canonical_spacing(it);
    split_ws(it.body, tok_);
    const int ln = it.lineno;
    if (tok_.size() < 2) refuse(ln, "header field missing (expected the version after 'xdem')");
    const long long v = int_token(tok_[1], ln, "version", tok_[1]);
    if (v < 0) refuse(ln, "unknown xdem version " + S(tok_[1]));
    if (v != 1) refuse(ln, "unknown xdem version " + std::to_string(v));
    const char* names[5] = {"detectors", "observables", "gauge", "hidden", "tc"};
    long long val[5];
    for (int f = 0; f < 5; ++f) {
        const size_t i = 2 + 2 * (size_t)f;
        if (i >= tok_.size()) refuse(ln, std::string("header field missing (expected '") + names[f] + "')");
        if (tok_[i] != names[f])
            refuse(ln, "header field '" + S(tok_[i]) + "' (expected '" + names[f] + "')");
        if (i + 1 >= tok_.size()) refuse(ln, std::string("header field '") + names[f] + "' has no value");
        val[f] = int_token(tok_[i + 1], ln, names[f], tok_[i + 1]);
        if (val[f] < 0) refuse(ln, std::string("header field '") + names[f] + "' has a bad value '" +
                                   S(tok_[i + 1]) + "'");
    }
    if (tok_.size() > 12) refuse(ln, "header field '" + S(tok_[12]) + "' (expected the end of the line)");
    if (val[0] + val[1] > kMaxColumns)
        refuse(ln, std::to_string(val[0] + val[1]) + " readout columns exceed 2^31 - 1");
    F.D = (int)val[0];
    F.O = (int)val[1];
    F.r = (int)val[2];
    F.m = (int)val[3];
    F.tc = val[4];
}

void Reader::axis(const Item& it, const Head& h) {
    const int ln = it.lineno;
    if (!ext_) refuse(ln, "axis line in a file with no xdem header");
    if (seen_error_) refuse(ln, "axis line after the first error line");
    canonical_spacing(it);
    if (h.has_tag) refuse(ln, "tags are not part of xdem 1");
    if (h.has_args) refuse(ln, "an axis line takes no arguments");
    split_ws(h.rest, tok_);
    if (tok_.empty()) refuse(ln, "axis line without an axis id");
    const SV id = tok_[0];
    const long long a = id.size() > 1 && id[0] == 'Q' ? int_token(id.substr(1), ln, "axis id", id) : -1;
    if (a < 0) refuse(ln, "bad axis id '" + S(id) + "'");
    if (a != (long long)F.axes.size())
        refuse(ln, "axis Q" + std::to_string(a) + " out of order (expected Q" + std::to_string(F.axes.size()) + ")");
    Axis ax;
    ax.img.w.assign(words_for((long long)F.D + F.O), 0);
    ax.k.assign(words_for(F.r), 0);
    int cur = -1, next = 0;
    size_t cnt = 0;
    long long prev = -1;
    auto close = [&]() {
        if (cur == 0 && cnt == 0) refuse(ln, "sign takes only '-'");
        if (cur > 0 && cnt == 0) refuse(ln, std::string("empty ") + kAxisFields[cur] + " field");
    };
    for (size_t t = 1; t < tok_.size(); ++t) {
        const SV k = tok_[t];
        int kw = -1;
        for (int f = 0; f < 4; ++f)
            if (k == kAxisFields[f]) kw = f;
        if (kw >= 0) {
            close();
            if (kw < next)
                refuse(ln, std::string(kAxisFields[kw]) +
                               " field out of order (the fields are sign, img, gauge, hidden, each at most once)");
            cur = kw;
            next = kw + 1;
            cnt = 0;
            prev = -1;
            continue;
        }
        if (cur < 0) refuse(ln, "unknown axis field '" + S(k) + "'");
        if (cur == 0) {
            if (k != "-" || cnt) refuse(ln, "sign takes only '-'");
            ax.b = 1;
            ++cnt;
            continue;
        }
        long long col = -1;
        if (cur == 1) {
            const long long j = k.size() > 1 && (k[0] == 'D' || k[0] == 'L')
                                    ? int_token(k.substr(1), ln, "img index", k) : -1;
            if (j < 0) refuse(ln, "img token '" + S(k) + "'");
            if (k[0] == 'D') {
                if (j + shift_ >= F.D)
                    refuse(ln, "undeclared detector D" + std::to_string(j + shift_) + " (header: " +
                                   std::to_string(F.D) + " detectors)");
                col = j + shift_;
            } else {
                if (j >= F.O)
                    refuse(ln, "undeclared observable L" + std::to_string(j) + " (header: " + std::to_string(F.O) +
                                   " observables)");
                col = F.D + j;
            }
        } else {
            const char want = cur == 2 ? 'g' : 'h';
            const long long q = k.size() > 1 && k[0] == want ? int_token(k.substr(1), ln, kAxisFields[cur], k) : -1;
            if (q < 0) refuse(ln, std::string(kAxisFields[cur]) + " token '" + S(k) + "'");
            if (cur == 2 && q >= F.r)
                refuse(ln, "gauge qubit " + S(k) + " out of range (header: gauge " + std::to_string(F.r) + ")");
            if (cur == 3 && q >= F.m)
                refuse(ln, "hidden-syndrome qubit " + S(k) + " out of range (header: hidden " + std::to_string(F.m) +
                               ")");
            col = q;
        }
        if (col == prev) refuse(ln, "duplicate " + S(k) + " in " + kAxisFields[cur] + " field");
        if (col < prev) refuse(ln, std::string("unsorted ") + kAxisFields[cur] + " field");
        prev = col;
        ++cnt;
        if (cur == 1) set_bit(ax.img.w, (size_t)col);
        else if (cur == 2) set_bit(ax.k, (size_t)col);
        else ax.hidden.push_back((int32_t)col);
    }
    close();
    if (!any(ax.img.w.data(), ax.img.w.size()) && !any(ax.k.data(), ax.k.size()) && ax.hidden.empty())
        refuse(ln, "axis Q" + std::to_string(a) + " has no qubit");
    F.axes.push_back(std::move(ax));
    axis_line_.push_back(ln);
}

void Reader::error(const Item& it, const Head& h) {
    const int ln = it.lineno;
    if (h.has_tag && ext_) refuse(ln, "tags are not part of xdem 1");
    if (!h.has_args) refuse(ln, "error instruction needs exactly one probability");
    double p;
    if (!pcache_.parse(h.args, p)) {
        std::vector<double>& v = args_;   // stim's number rule (stim_args): no hex float, inf or nan
        if (!stim_args(h.args, v) || v.size() != 1)
            refuse(ln, "bad error probability '" + S(h.args) + "' (error instruction needs exactly one probability)");
        p = v[0];
        if (!(p >= 0.0 && p <= 1.0)) {
            SV a = h.args;
            while (!a.empty() && is_ws(a.front())) a.remove_prefix(1);
            while (!a.empty() && is_ws(a.back())) a.remove_suffix(1);
            refuse(ln, "error probability " + S(a) + " outside [0, 1]");
        }
    }
    split_ws(h.rest, tok_);
    size_t nt = 0;   // the targets are tok_[0, nt)
    while (nt < tok_.size() && tok_[nt] != "x" && tok_[nt] != "rot" && tok_[nt] != "late") ++nt;
    if (nt < tok_.size()) {
        if (!ext_) refuse(ln, "x/rot/late field in a file with no xdem header");
        if (h.name != "error") refuse(ln, "instruction '" + S(h.name) + "' (xdem spells it 'error')");
        canonical_spacing(it);
    }
    tgt_.clear();
    for (size_t t = 0; t < nt; ++t) {
        const SV k = tok_[t];
        if (k == "^") {   // a decomposition hint: the line flips the XOR of all its targets
            if (t == 0 || t + 1 == nt)   // stim refuses a separator first or last, and two in a row
                refuse(ln, "a separator (^) is the first or last target of the error instruction");
            if (tok_[t - 1] == "^") refuse(ln, "adjacent separators (^ ^) in the error instruction");
            continue;
        }
        const char pre = dl_prefix(k);   // d/D, l/L: stim's target prefixes are case-blind
        const long long j = k.size() > 1 && pre ? int_token(k.substr(1), ln, "target", k) : -1;
        if (j < 0) refuse(ln, "bad error target '" + S(k) + "'");
        if (pre == 'D') {
            const long long d = j + shift_;
            if (ext_ && d >= F.D)
                refuse(ln, "undeclared detector D" + std::to_string(d) + " (header: " + std::to_string(F.D) +
                               " detectors)");
            if (d > max_det_) { max_det_ = d; max_line_ = ln; }
            tgt_.push_back(d);
        } else {
            if (ext_ && j >= F.O)
                refuse(ln, "undeclared observable L" + std::to_string(j) + " (header: " + std::to_string(F.O) +
                               " observables)");
            if (j > max_obs_) { max_obs_ = j; max_line_ = ln; }
            tgt_.push_back(kObsTag + j);
        }
    }
    bool asc = true;
    for (size_t i = 1; i < tgt_.size() && asc; ++i) asc = tgt_[i] > tgt_[i - 1];
    if (ext_) {
        // Extended file: F.D is known from the header, so write directly into F.flip_cols (avoids int64 pend_ copy).
        auto push_col = [&](int64_t v) {
            F.flip_cols.push_back((int32_t)(v >= kObsTag ? F.D + (v - kObsTag) : v));
        };
        if (asc) {
            for (int64_t v : tgt_) push_col(v);
        } else {   // a repeated target cancels mod 2 (also across `^`)
            std::sort(tgt_.begin(), tgt_.end());
            for (size_t i = 0; i < tgt_.size();) {
                size_t j = i;
                while (j < tgt_.size() && tgt_[j] == tgt_[i]) ++j;
                if ((j - i) & 1) push_col(tgt_[i]);
                i = j;
            }
        }
        F.flip_off.push_back(F.flip_cols.size());
    } else {
        if (asc) {
            pend_.insert(pend_.end(), tgt_.begin(), tgt_.end());
        } else {   // a repeated target cancels mod 2 (also across `^`)
            std::sort(tgt_.begin(), tgt_.end());
            for (size_t i = 0; i < tgt_.size();) {
                size_t j = i;
                while (j < tgt_.size() && tgt_[j] == tgt_[i]) ++j;
                if ((j - i) & 1) pend_.push_back(tgt_[i]);
                i = j;
            }
        }
        pend_off_.push_back(pend_.size());
    }
    // fields x, rot, late: each optional, at most once, in this order; tokens ascending by axis, no axis repeated
    int cur = -1, next = 0;
    size_t cnt = 0;
    long long prev = -1;
    const long long A = (long long)F.axes.size();
    auto close = [&]() {
        if (cur >= 0 && cnt == 0) refuse(ln, std::string("empty ") + kLineFields[cur] + " field");
    };
    for (size_t t = nt; t < tok_.size(); ++t) {
        const SV k = tok_[t];
        int kw = -1;
        for (int f = 0; f < 3; ++f)
            if (k == kLineFields[f]) kw = f;
        if (kw >= 0) {
            close();
            if (kw < next)
                refuse(ln, std::string(kLineFields[kw]) +
                               " field out of order (the fields are x, rot, late, each at most once)");
            cur = kw;
            next = kw + 1;
            cnt = 0;
            prev = -1;
            continue;
        }
        long long a = -1;
        uint8_t e = 0;
        if (cur == 0) {
            a = k.size() > 1 && k[0] == 'Q' ? int_token(k.substr(1), ln, "axis id", k) : -1;
            if (a < 0) refuse(ln, "x token '" + S(k) + "'");
        } else {
            a = k.size() > 2 && (k[0] == '+' || k[0] == '-') && k[1] == 'Q' ? int_token(k.substr(2), ln, "axis id", k)
                                                                            : -1;
            if (a < 0) refuse(ln, std::string(kLineFields[cur]) + " token '" + S(k) + "'");
            e = k[0] == '+' ? 1 : 3;
        }
        if (a >= A) refuse(ln, "undeclared axis Q" + std::to_string(a));
        if (a == prev) refuse(ln, "axis Q" + std::to_string(a) + " repeated in " + kLineFields[cur]);
        if (a < prev) refuse(ln, std::string("unsorted ") + kLineFields[cur] + " field");
        prev = a;
        ++cnt;
        if (cur == 0) F.tau_ax.push_back((int32_t)a);
        else if (cur == 1) F.rot.push_back({(int32_t)a, e});
        else F.late.push_back({(int32_t)a, e});
    }
    close();
    F.p.push_back(p);
    F.src_line.push_back(ln);
    F.tau_off.push_back(F.tau_ax.size());
    F.rot_off.push_back(F.rot.size());
    F.late_off.push_back(F.late.size());
    seen_error_ = true;
}

void Reader::handle(const Item& it) {
    const int ln = it.lineno;
    cur_line_ = ln;
    Head h;
    if (!parse_head(it.body, h)) refuse(ln, "unparseable line '" + S(it.body) + "'");
    if (h.name == "xdem") refuse(ln, "an xdem header is only valid as the first line");
    if (eq_ci(h.name, "error")) return error(it, h);
    if (eq_ci(h.name, "axis")) {   // an xdem extension: one spelling (SPEC §3.2), unlike stim's case-blind names
        if (h.name != "axis") refuse(ln, "instruction '" + S(h.name) + "' (xdem spells it 'axis')");
        return axis(it, h);
    }
    if (h.has_tag && ext_) refuse(ln, "tags are not part of xdem 1");
    split_ws(h.rest, tok_);
    // stim's number rule on every instruction's parens arguments
    if (h.has_args && !stim_args(h.args, args_)) refuse(ln, "bad argument '" + S(h.args) + "' (not a real number)");
    if (eq_ci(h.name, "detector")) {
        if (tok_.size() != 1)   // stim: exactly one target
            refuse(ln, "detector takes exactly 1 target, got " + std::to_string(tok_.size()));
        for (SV k : tok_) {
            const long long j = k.size() > 1 && dl_prefix(k) == 'D' ? int_token(k.substr(1), ln, "detector", k) : -1;
            if (j < 0) refuse(ln, "bad detector target '" + S(k) + "'");
            const long long d = j + shift_;
            if (ext_ && d >= F.D)
                refuse(ln, "declares detector D" + std::to_string(d) + " (header: " + std::to_string(F.D) +
                               " detectors)");
            if (d > max_det_) { max_det_ = d; max_line_ = ln; }
        }
    } else if (eq_ci(h.name, "logical_observable")) {
        if (h.has_args) refuse(ln, "logical_observable takes no arguments");   // stim: 0 arguments, 1 target
        if (tok_.size() != 1)
            refuse(ln, "logical_observable takes exactly 1 target, got " + std::to_string(tok_.size()));
        for (SV k : tok_) {
            const long long j = k.size() > 1 && dl_prefix(k) == 'L' ? int_token(k.substr(1), ln, "observable", k) : -1;
            if (j < 0) refuse(ln, "bad logical_observable target '" + S(k) + "'");
            if (ext_ && j >= F.O)
                refuse(ln, "declares observable L" + std::to_string(j) + " (header: " + std::to_string(F.O) +
                               " observables)");
            if (j > max_obs_) { max_obs_ = j; max_line_ = ln; }
        }
    } else if (eq_ci(h.name, "shift_detectors")) {
        if (tok_.size() != 1) refuse(ln, "shift_detectors needs exactly one target");
        const long long k = int_token(tok_[0], ln, "shift_detectors target", tok_[0]);
        if (k < 0) refuse(ln, "bad shift_detectors target '" + S(tok_[0]) + "'");
        shift_ = std::min(shift_ + k, kShiftSat);
    } else {
        refuse(ln, "unknown instruction '" + S(h.name) + "'");
    }
}

File Reader::run() {
    split_lines();
    recognize_v1();
    size_t first = 0;
    if (!items_.empty()) {
        const SV b = items_[0].body;
        size_t e = 0;
        while (e < b.size() && !is_ws(b[e])) ++e;
        if (b.substr(0, e) == "xdem") {
            ext_ = true;
            F.extended = true;
            header(items_[0]);
            first = 1;
        }
    }
    F.flip_off.assign(1, 0);
    F.tau_off.assign(1, 0);
    F.rot_off.assign(1, 0);
    F.late_off.assign(1, 0);
    // blocks: `repeat N {` opens (a line of its own, as stim writes it), a line `}` closes; unrolled in place.
    // Extended files: the same pass also counts the error lines and their flip / x / rot / late tokens, so that F's
    // arenas are reserved once below (no 2x doubling slack, no reallocation copies in walk). A count only sizes a
    // reserve: it is exact on a well-formed file without repeat blocks, and a miscount (a refused or a non-canonical
    // line, flips that cancel) changes capacity, never content.
    const size_t n = items_.size();
    std::vector<long long> count(n, -1);
    std::vector<size_t> close(n, 0), open;
    size_t n_err = 0, n_flip = 0, n_tau = 0, n_rot = 0, n_late = 0;
    bool has_repeat = false;
    for (size_t i = first; i < n; ++i) {
        const Item& it = items_[i];
        const SV b = it.body;
        SV t = b;
        while (!t.empty() && is_ws(t.back())) t.remove_suffix(1);
        if (t == "}") {
            if (open.empty()) refuse(it.lineno, "'}' closes no repeat block");
            close[open.back()] = i;
            open.pop_back();
            count[i] = -2;
            continue;
        }
        if (t.empty() || t.back() != '{') {
            if (t.find('{') != SV::npos || t.find('}') != SV::npos)
                refuse(it.lineno, "bad repeat block line (stim writes `repeat N {` and `}` on lines of their own)");
            if (ext_ && t.size() >= 5 && eq_ci(t.substr(0, 5), "error")) {
                ++n_err;
                const size_t rp = t.find(')');
                if (rp == SV::npos) continue;
                const SV r = t.substr(rp + 1);
                // the field keywords (whole tokens); each field's tokens run to the next keyword
                std::pair<size_t, int> kw[3] = {{find_ws_token(r, "x", 0), 1}, {find_ws_token(r, "rot", 0), 2},
                                                {find_ws_token(r, "late", 0), 3}};
                std::sort(kw, kw + 3);   // by position; an absent keyword (npos) sorts last
                size_t* fld[4] = {&n_flip, &n_tau, &n_rot, &n_late};
                size_t beg = 0;
                int cur = 0;   // the targets, then the field of the keyword that starts the segment
                for (int j = 0; j <= 3; ++j) {
                    const size_t end = j < 3 && kw[j].first != SV::npos ? kw[j].first : r.size();
                    const SV seg = r.substr(beg, end - beg);
                    const size_t tk = count_ws_tokens(seg);
                    if (cur == 0) {   // targets: the separators (^) are not columns
                        const size_t sep = (size_t)std::count(seg.begin(), seg.end(), '^');
                        n_flip += tk > sep ? tk - sep : 0;
                    } else {
                        *fld[cur] += tk - 1;   // the segment starts with its keyword token
                    }
                    if (end == r.size()) break;
                    beg = end;
                    cur = kw[j].second;
                }
            }
            continue;
        }
        Head h;
        if (!parse_head(t.substr(0, t.size() - 1), h) || !eq_ci(h.name, "repeat") || h.has_args)
            refuse(it.lineno, "bad repeat block header '" + S(t) + "'");
        if (h.has_tag && ext_) refuse(it.lineno, "tags are not part of xdem 1");
        split_ws(h.rest, tok_);
        const long long N = tok_.size() == 1 ? int_token(tok_[0], it.lineno, "repeat count", tok_[0]) : -1;
        if (N < 0) refuse(it.lineno, "bad repeat block header '" + S(t) + "'");
        count[i] = N;
        open.push_back(i);
        has_repeat = true;
    }
    if (!open.empty()) refuse(items_[open.back()].lineno, "repeat block not closed");
    if (ext_ && !has_repeat) {   // (with repeat blocks the counts are per text, not per unrolled line: no reserve)
        F.p.reserve(n_err);
        F.src_line.reserve(n_err);
        F.flip_off.reserve(n_err + 1);
        F.tau_off.reserve(n_err + 1);
        F.rot_off.reserve(n_err + 1);
        F.late_off.reserve(n_err + 1);
        F.flip_cols.reserve(n_flip);
        F.tau_ax.reserve(n_tau);
        F.rot.reserve(n_rot);
        F.late.reserve(n_late);
    }
    std::function<void(size_t, size_t)> walk = [&](size_t b, size_t e) {
        for (size_t i = b; i < e; ++i) {
            if (count[i] == -1) {
                handle(items_[i]);
            } else if (count[i] >= 0) {
                for (long long c = 0; c < count[i]; ++c) walk(i + 1, close[i]);
                i = close[i];
            }
        }
    };
    walk(first, n);
    // Release line-index and scratch buffers before finish() checks and vector compaction.
    std::vector<Item>().swap(items_);
    std::vector<long long>().swap(count);
    std::vector<size_t>().swap(close);
    std::vector<size_t>().swap(open);
    std::vector<SV>().swap(tok_);
    std::vector<int64_t>().swap(tgt_);
    std::vector<double>().swap(args_);
    finish();
    return std::move(F);
}

void Reader::finish() {
    const size_t L = F.p.size();
    if (ext_) {
        if (F.tc > (int64_t)L)
            refuse(header_line_, "tc " + std::to_string(F.tc) + " out of range (the file has " + std::to_string(L) +
                                     " error lines)");
    } else {
        const long long D = max_det_ + 1, O = max_obs_ + 1;
        if (D + O > kMaxColumns) refuse(max_line_, std::to_string(D + O) + " readout columns exceed 2^31 - 1");
        F.D = (int)D;
        F.O = (int)O;
        F.r = F.m = 0;
        F.tc = (int64_t)L;
        F.flip_off = std::move(pend_off_);
        F.flip_cols.resize(pend_.size());
        for (size_t t = 0; t < pend_.size(); ++t)
            F.flip_cols[t] = (int32_t)(pend_[t] >= kObsTag ? F.D + (pend_[t] - kObsTag) : pend_[t]);
        std::vector<int64_t>().swap(pend_);
    }
    if (ext_ && !F.axes.empty()) {
        check_header_rank();
        check_operators();
    }
}

// §3.5(b): rank[img | kappa] = rank kappa. Rows (kappa_a | img_a | {a}) eliminated on the kappa columns: a row whose
// kappa part reduces to 0 must have a zero img part.
void Reader::check_header_rank() {
    const size_t A = F.axes.size(), rw = words_for(F.r), nw = words_for((long long)F.D + F.O), aw = words_for((long long)A);
    Elim E(rw * 64, rw, nw, aw);
    std::vector<uint64_t> v(E.tw);
    for (size_t a = 0; a < A; ++a) {
        std::fill(v.begin(), v.end(), 0);
        std::copy(F.axes[a].k.begin(), F.axes[a].k.end(), v.begin());
        std::copy(F.axes[a].img.w.begin(), F.axes[a].img.w.end(), v.begin() + (long)rw);
        set_bit(v, (rw + nw) * 64 + a);
        if (E.reduce_or_insert(v.data()) && any(v.data() + rw, nw))
            refuse(axis_line_[a], "header: rank[img | kappa] != rank kappa (axes " +
                                      axis_list(v.data() + rw + nw, aw) + ": kappa sums to 0, img does not)");
    }
}

// §3.5(c): every line's x field is orthogonal to ker(kappa | sigma): a basis of the kernel (the combinations of the
// rows (kappa_a | sigma_a) that reduce to 0), then one parity per kernel vector per line (bit-sliced over the kernel).
void Reader::check_operators() {
    const size_t A = F.axes.size(), rw = words_for(F.r), mw = words_for(F.m), aw = words_for((long long)A);
    Elim E((rw + mw) * 64, rw + mw, 0, aw);   // key: kappa in words [0, rw), sigma in words [rw, rw + mw)
    std::vector<uint64_t> v(E.tw), ker;   // kernel vectors, aw words each
    size_t nk = 0;
    for (size_t a = 0; a < A; ++a) {
        std::fill(v.begin(), v.end(), 0);
        std::copy(F.axes[a].k.begin(), F.axes[a].k.end(), v.begin());
        for (int32_t hq : F.axes[a].hidden) set_bit(v, rw * 64 + (size_t)hq);
        set_bit(v, (rw + mw) * 64 + a);
        if (E.reduce_or_insert(v.data())) {
            ker.insert(ker.end(), v.begin() + (long)(rw + mw), v.end());
            ++nk;
        }
    }
    if (!nk) return;
    const size_t kw = words_for((long long)nk);
    std::vector<uint64_t> member(A * kw, 0), acc(kw);   // member[a] = the kernel vectors containing axis a
    for (size_t j = 0; j < nk; ++j)
        for (size_t w = 0; w < aw; ++w)
            for (uint64_t x = ker[j * aw + w]; x; x &= x - 1)
                set_bit(member, (w * 64 + (size_t)__builtin_ctzll(x)) * kw * 64 + j);
    TauOkCache ok_tau;
    ok_tau.init();
    for (size_t i = 0; i < F.num_lines(); ++i) {
        const uint64_t t0 = F.tau_off[i], t1 = F.tau_off[i + 1];
        if (t0 == t1) continue;
        const int32_t* tp = F.tau_ax.data() + t0;
        const size_t tn = (size_t)(t1 - t0);
        const uint64_t th = TauOkCache::hash_tau(tp, tn);
        if (ok_tau.contains(tp, tn, th)) continue;
        if (!op_member_xor_nonzero(member.data(), kw, tp, tn, acc.data())) {
            ok_tau.insert(tp, tn, th);
            continue;
        }
        for (size_t w = 0; w < kw; ++w)
            if (acc[w]) {
                const size_t j = w * 64 + (size_t)__builtin_ctzll(acc[w]);
                refuse(F.src_line[i], "x field is not an operator (it anticommutes with an odd number of the axes " +
                                          axis_list(&ker[j * aw], aw) +
                                          ", whose gauge and hidden-syndrome parts sum to 0)");
            }
    }
}

// Fast single-pass / parallel parser for canonical extended .xdem v1 text.
// Returns true on success (filling `out` with exact vector capacities); returns false on any non-xdem,
// non-canonical, repeat, directive, or invalid line so `parse()` falls back to `Reader` for verbatim messages.
// `threads`: parse()'s (the chunk count for a large body; 1 = the calling thread only).
bool try_parse_xdem_v1_fast(const std::string& text, File& out, int threads) {
    const char* const base = text.data();
    const size_t n = text.size();
    if (n == 0) return false;

    auto strip_line_fast = [](const char* p, size_t len, SV& body_out) -> bool {
        if (len > 0 && p[len - 1] == '\r') --len;
        size_t b = 0;
        while (b < len && (p[b] == ' ' || p[b] == '\t')) ++b;
        if (b == len) { body_out = SV(); return true; }
        if (p[b] == '#') { body_out = SV(); return true; }
        const char* hash = static_cast<const char*>(std::memchr(p + b, '#', len - b));
        size_t c = hash ? (size_t)(hash - p) : len;
        if (std::memchr(p + b, '[', c - b) != nullptr) return false;   // tag -> Reader (may be dc: or refusal)
        if (c != len)
            while (c > b && (p[c - 1] == ' ' || p[c - 1] == '\t')) --c;
        body_out = SV(p + b, c - b);
        return true;
    };
    auto int_canon_ok = [](const char* p, size_t len, long long& v_out) noexcept -> bool {
        if (len == 0) return false;
        if (len > 1 && p[0] == '0') return false;
        long long v = 0;
        for (size_t i = 0; i < len; ++i) {
            const unsigned d = (unsigned)(unsigned char)p[i] - (unsigned)'0';
            if (d > 9u) return false;
            v = v * 10 + (long long)d;
            if (v > kIntMax) return false;
        }
        v_out = v;
        return true;
    };

    size_t pos = 0;
    int lineno = 0;
    std::vector<SV> tok;
    tok.reserve(16);

    // 1. Parse xdem 1 header.
    bool got_header = false;
    int D = 0, O = 0, r = 0, m = 0;
    int64_t tc = 0;
    while (pos < n) {
        const char* nl_p = static_cast<const char*>(std::memchr(base + pos, '\n', n - pos));
        const size_t nl = nl_p ? (size_t)(nl_p - base) : n;
        ++lineno;
        SV body;
        if (!strip_line_fast(base + pos, nl - pos, body)) return false;
        pos = nl < n ? nl + 1 : n;
        if (body.empty()) continue;
        if (body.size() < 5 || std::memcmp(body.data(), "xdem ", 5) != 0) return false;
        if (spacing_fault(body.data(), body.size()) != kSpacingOk) return false;
        split_ws(body, tok);
        if (tok.size() != 12) return false;
        long long ver = 0;
        if (!int_canon_ok(tok[1].data(), tok[1].size(), ver) || ver != 1) return false;
        const char* names[5] = {"detectors", "observables", "gauge", "hidden", "tc"};
        long long val[5];
        for (int f = 0; f < 5; ++f) {
            const size_t idx = 2 + 2 * (size_t)f;
            if (tok[idx] != names[f]) return false;
            if (!int_canon_ok(tok[idx + 1].data(), tok[idx + 1].size(), val[f])) return false;
        }
        if (val[0] + val[1] > kMaxColumns) return false;
        D = (int)val[0];
        O = (int)val[1];
        r = (int)val[2];
        m = (int)val[3];
        tc = val[4];
        got_header = true;
        break;
    }
    if (!got_header) return false;

    // 2. Parse axis lines until first non-axis body line.
    std::vector<Axis> axes;
    size_t body_start = pos;
    int body_start_line = lineno;
    while (pos < n) {
        const size_t line_beg = pos;
        const char* nl_p = static_cast<const char*>(std::memchr(base + pos, '\n', n - pos));
        const size_t nl = nl_p ? (size_t)(nl_p - base) : n;
        SV body;
        if (!strip_line_fast(base + pos, nl - pos, body)) return false;
        if (body.empty()) {
            ++lineno;
            pos = nl < n ? nl + 1 : n;
            body_start = pos;
            body_start_line = lineno;
            continue;
        }
        if (body.size() >= 5 && std::memcmp(body.data(), "axis ", 5) == 0) {
            ++lineno;
            pos = nl < n ? nl + 1 : n;
            if (spacing_fault(body.data(), body.size()) != kSpacingOk) return false;
            split_ws(body.substr(5), tok);
            if (tok.empty()) return false;
            const SV id = tok[0];
            long long a = -1;
            if (id.size() <= 1 || id[0] != 'Q' || !int_canon_ok(id.data() + 1, id.size() - 1, a)) return false;
            if (a != (long long)axes.size()) return false;
            Axis ax;
            ax.img.w.assign(words_for((long long)D + O), 0);
            ax.k.assign(words_for(r), 0);
            int cur = -1, next = 0;
            size_t cnt = 0;
            long long prev = -1;
            for (size_t t = 1; t < tok.size(); ++t) {
                const SV k = tok[t];
                int kw = -1;
                for (int f = 0; f < 4; ++f)
                    if (k == kAxisFields[f]) kw = f;
                if (kw >= 0) {
                    if (cur >= 0 && cnt == 0) return false;
                    if (kw < next) return false;
                    cur = kw;
                    next = kw + 1;
                    cnt = 0;
                    prev = -1;
                    continue;
                }
                if (cur < 0) return false;
                if (cur == 0) {
                    if (k != "-" || cnt) return false;
                    ax.b = 1;
                    ++cnt;
                    continue;
                }
                long long col = -1;
                if (cur == 1) {
                    long long j = -1;
                    if (k.size() <= 1 || (k[0] != 'D' && k[0] != 'L') || !int_canon_ok(k.data() + 1, k.size() - 1, j))
                        return false;
                    if (k[0] == 'D') {
                        if (j >= D) return false;
                        col = j;
                    } else {
                        if (j >= O) return false;
                        col = (long long)D + j;
                    }
                } else {
                    const char want = cur == 2 ? 'g' : 'h';
                    long long q = -1;
                    if (k.size() <= 1 || k[0] != want || !int_canon_ok(k.data() + 1, k.size() - 1, q)) return false;
                    if (cur == 2 && q >= r) return false;
                    if (cur == 3 && q >= m) return false;
                    col = q;
                }
                if (col <= prev) return false;
                prev = col;
                ++cnt;
                if (cur == 1) set_bit(ax.img.w, (size_t)col);
                else if (cur == 2) set_bit(ax.k, (size_t)col);
                else ax.hidden.push_back((int32_t)col);
            }
            if ((cur >= 0 && cnt == 0) ||
                (!any(ax.img.w.data(), ax.img.w.size()) && !any(ax.k.data(), ax.k.size()) && ax.hidden.empty()))
                return false;
            axes.push_back(std::move(ax));
            body_start = pos;
            body_start_line = lineno;
            continue;
        }
        body_start = line_beg;
        body_start_line = lineno;
        break;
    }

    // 3. Validate §3.5(b) header rank and build §3.5(c) operator check matrix.
    const size_t A = axes.size();
    const long long A_ll = (long long)A;
    size_t op_kw = 0;
    std::vector<uint64_t> op_member;
    if (A > 0) {
        const size_t rw = words_for(r), nw = words_for((long long)D + O), aw = words_for(A_ll);
        Elim E(rw * 64, rw, nw, aw);
        std::vector<uint64_t> v(E.tw);
        for (size_t a = 0; a < A; ++a) {
            std::fill(v.begin(), v.end(), 0);
            std::copy(axes[a].k.begin(), axes[a].k.end(), v.begin());
            std::copy(axes[a].img.w.begin(), axes[a].img.w.end(), v.begin() + (long)rw);
            set_bit(v, (rw + nw) * 64 + a);
            if (E.reduce_or_insert(v.data()) && any(v.data() + rw, nw)) return false;
        }
        const size_t mw = words_for(m);
        Elim Eo((rw + mw) * 64, rw + mw, 0, aw);
        std::vector<uint64_t> vo(Eo.tw), op_ker;
        size_t nk = 0;
        for (size_t a = 0; a < A; ++a) {
            std::fill(vo.begin(), vo.end(), 0);
            std::copy(axes[a].k.begin(), axes[a].k.end(), vo.begin());
            for (int32_t hq : axes[a].hidden) set_bit(vo, rw * 64 + (size_t)hq);
            set_bit(vo, (rw + mw) * 64 + a);
            if (Eo.reduce_or_insert(vo.data())) {
                op_ker.insert(op_ker.end(), vo.begin() + (long)(rw + mw), vo.end());
                ++nk;
            }
        }
        if (nk > 0) {
            op_kw = words_for((long long)nk);
            op_member.assign(A * op_kw, 0);
            for (size_t j = 0; j < nk; ++j)
                for (size_t w = 0; w < aw; ++w)
                    for (uint64_t x = op_ker[j * aw + w]; x; x &= x - 1)
                        set_bit(op_member, (w * 64 + (size_t)__builtin_ctzll(x)) * op_kw * 64 + j);
        }
    }

    // 4. Split remaining body into newline-aligned chunks and parse error lines: one chunk on the calling thread unless
    // the caller asked for threads > 1 (then `threads` chunks for a body of 256 KiB or more; rs-audit T1: no
    // unrequested threads). Chunks merge in file order, so the result never depends on the chunk count.
    const size_t body_len = n - body_start;
    size_t nchunks = (body_len >= 262144 && threads > 1) ? (size_t)threads : 1;
    std::vector<size_t> cuts;
    cuts.reserve(nchunks + 1);
    cuts.push_back(body_start);
    for (size_t c = 1; c < nchunks; ++c) {
        size_t target = body_start + (body_len * c) / nchunks;
        if (target <= cuts.back()) continue;
        const char* nl_p = static_cast<const char*>(std::memchr(base + target, '\n', n - target));
        if (!nl_p) break;
        const size_t cut = (size_t)(nl_p - base) + 1;
        if (cut < n && cut > cuts.back()) cuts.push_back(cut);
    }
    if (cuts.back() < n) cuts.push_back(n);
    nchunks = cuts.size() > 1 ? cuts.size() - 1 : 0;

    struct Chunk {
        bool ok = true;
        int total_lines = 0;
        std::vector<double> p;
        std::vector<int32_t> src_line;
        std::vector<uint64_t> flip_off, tau_off, rot_off, late_off;
        std::vector<int32_t> flip_cols, tau_ax;
        std::vector<Rot> rot, late;
    };
    std::vector<Chunk> chunks(nchunks);
    std::atomic<bool> failed{false};

    auto parse_chunk = [&](size_t ci) {
        Chunk& C = chunks[ci];
        const size_t beg = cuts[ci], end = cuts[ci + 1];
        const size_t est_lines = (end - beg) / 36 + 16;
        C.p.reserve(est_lines);
        C.src_line.reserve(est_lines);
        C.flip_off.reserve(est_lines);
        C.tau_off.reserve(est_lines);
        C.rot_off.reserve(est_lines);
        C.late_off.reserve(est_lines);
        C.flip_cols.reserve(est_lines * 3);
        if (A > 0) {
            C.tau_ax.reserve(est_lines);
            C.rot.reserve(est_lines);
            C.late.reserve(est_lines / 4 + 8);
        }
        ProbCache pcache;
        TauOkCache ok_tau;
        std::vector<uint64_t> op_acc;
        if (op_kw > 0) {
            ok_tau.init();
            op_acc.resize(op_kw);
        }
        size_t cur_pos = beg;
        int rel_line = 0;
        while (cur_pos < end) {
            if (failed.load(std::memory_order_relaxed)) { C.ok = false; return; }
            const char* nl_p = static_cast<const char*>(std::memchr(base + cur_pos, '\n', end - cur_pos));
            const size_t nl = nl_p ? (size_t)(nl_p - base) : end;
            ++rel_line;
            SV body;
            if (!strip_line_fast(base + cur_pos, nl - cur_pos, body)) {
                C.ok = false; failed.store(true, std::memory_order_relaxed); return;
            }
            cur_pos = nl < end ? nl + 1 : end;
            if (body.empty()) continue;

            const char* s = body.data();
            const size_t slen = body.size();
            if (slen < 8 || std::memcmp(s, "error(", 6) != 0) {
                C.ok = false; failed.store(true, std::memory_order_relaxed); return;
            }
            const char* rp_p = static_cast<const char*>(std::memchr(s + 6, ')', slen - 6));
            if (!rp_p) { C.ok = false; failed.store(true, std::memory_order_relaxed); return; }
            const size_t rp = (size_t)(rp_p - s);
            double pval = 0.0;
            if (!pcache.parse(SV(s + 6, rp - 6), pval)) {
                C.ok = false; failed.store(true, std::memory_order_relaxed); return;
            }
            size_t i = rp + 1;
            const size_t flip_beg = C.flip_cols.size();
            const size_t tau_beg = C.tau_ax.size();
            int32_t prev_flip = -1;
            bool flips_asc = true;
            int cur_fld = -1, next_fld = 0;
            size_t fld_cnt = 0;
            long long prev_ax = -1;
            while (i < slen) {
                if (s[i] != ' ') { C.ok = false; failed.store(true, std::memory_order_relaxed); return; }
                ++i;
                if (i >= slen || s[i] == ' ' || s[i] == '\t') {
                    C.ok = false; failed.store(true, std::memory_order_relaxed); return;
                }
                const size_t tb = i;
                while (i < slen && s[i] != ' ' && s[i] != '\t') ++i;
                const char* tp = s + tb;
                const size_t tlen = i - tb;
                int kw = -1;
                if (tlen == 1 && tp[0] == 'x') kw = 0;
                else if (tlen == 3 && tp[0] == 'r' && tp[1] == 'o' && tp[2] == 't') kw = 1;
                else if (tlen == 4 && tp[0] == 'l' && tp[1] == 'a' && tp[2] == 't' && tp[3] == 'e') kw = 2;

                if (cur_fld < 0) {
                    if (kw >= 0) {
                        cur_fld = kw;
                        next_fld = kw + 1;
                        fld_cnt = 0;
                        prev_ax = -1;
                        continue;
                    }
                    long long j = -1;
                    if (tlen <= 1 || (tp[0] != 'D' && tp[0] != 'L') || !int_canon_ok(tp + 1, tlen - 1, j)) {
                        C.ok = false; failed.store(true, std::memory_order_relaxed); return;
                    }
                    int32_t col;
                    if (tp[0] == 'D') {
                        if (j >= D) { C.ok = false; failed.store(true, std::memory_order_relaxed); return; }
                        col = (int32_t)j;
                    } else {
                        if (j >= O) { C.ok = false; failed.store(true, std::memory_order_relaxed); return; }
                        col = (int32_t)(D + j);
                    }
                    if (col <= prev_flip) flips_asc = false;
                    prev_flip = col;
                    C.flip_cols.push_back(col);
                } else {
                    if (kw >= 0) {
                        if (fld_cnt == 0 || kw < next_fld) {
                            C.ok = false; failed.store(true, std::memory_order_relaxed); return;
                        }
                        cur_fld = kw;
                        next_fld = kw + 1;
                        fld_cnt = 0;
                        prev_ax = -1;
                        continue;
                    }
                    long long ax = -1;
                    uint8_t e = 0;
                    if (cur_fld == 0) {
                        if (tlen <= 1 || tp[0] != 'Q' || !int_canon_ok(tp + 1, tlen - 1, ax)) {
                            C.ok = false; failed.store(true, std::memory_order_relaxed); return;
                        }
                    } else {
                        if (tlen <= 2 || (tp[0] != '+' && tp[0] != '-') || tp[1] != 'Q' ||
                            !int_canon_ok(tp + 2, tlen - 2, ax)) {
                            C.ok = false; failed.store(true, std::memory_order_relaxed); return;
                        }
                        e = tp[0] == '+' ? 1 : 3;
                    }
                    if (ax >= A_ll || ax <= prev_ax) {
                        C.ok = false; failed.store(true, std::memory_order_relaxed); return;
                    }
                    prev_ax = ax;
                    ++fld_cnt;
                    if (cur_fld == 0) C.tau_ax.push_back((int32_t)ax);
                    else if (cur_fld == 1) C.rot.push_back({(int32_t)ax, e});
                    else C.late.push_back({(int32_t)ax, e});
                }
            }
            if (cur_fld >= 0 && fld_cnt == 0) {
                C.ok = false; failed.store(true, std::memory_order_relaxed); return;
            }
            if (!flips_asc) {
                std::sort(C.flip_cols.begin() + (std::ptrdiff_t)flip_beg, C.flip_cols.end());
                size_t wr = flip_beg;
                for (size_t k = flip_beg; k < C.flip_cols.size();) {
                    size_t k2 = k;
                    while (k2 < C.flip_cols.size() && C.flip_cols[k2] == C.flip_cols[k]) ++k2;
                    if ((k2 - k) & 1) C.flip_cols[wr++] = C.flip_cols[k];
                    k = k2;
                }
                C.flip_cols.resize(wr);
            }
            if (op_kw > 0 && C.tau_ax.size() > tau_beg) {
                const int32_t* tp = C.tau_ax.data() + tau_beg;
                const size_t tn = C.tau_ax.size() - tau_beg;
                const uint64_t th = TauOkCache::hash_tau(tp, tn);
                if (!ok_tau.contains(tp, tn, th)) {
                    if (op_member_xor_nonzero(op_member.data(), op_kw, tp, tn, op_acc.data())) {
                        C.ok = false; failed.store(true, std::memory_order_relaxed); return;
                    }
                    ok_tau.insert(tp, tn, th);
                }
            }
            C.p.push_back(pval);
            C.src_line.push_back(rel_line);
            C.flip_off.push_back(C.flip_cols.size());
            C.tau_off.push_back(C.tau_ax.size());
            C.rot_off.push_back(C.rot.size());
            C.late_off.push_back(C.late.size());
        }
        C.total_lines = rel_line;
    };

    std::atomic<bool> oom{false};
    auto parse_chunk_safe = [&](size_t ci) noexcept {
        try {
            parse_chunk(ci);
        } catch (const std::bad_alloc&) {
            oom.store(true, std::memory_order_relaxed);
            failed.store(true, std::memory_order_relaxed);
        } catch (...) {
            failed.store(true, std::memory_order_relaxed);
        }
    };

    if (nchunks == 1) {
        parse_chunk(0);
    } else if (nchunks > 1) {
        std::vector<std::thread> workers;
        workers.reserve(nchunks - 1);
        struct JoinGuard {
            std::vector<std::thread>& ws;
            ~JoinGuard() {
                for (auto& w : ws)
                    if (w.joinable()) w.join();
            }
        } guard{workers};
        size_t spawned = 0;
        try {
            for (size_t ci = 1; ci < nchunks; ++ci) {
                workers.emplace_back(parse_chunk_safe, ci);
                ++spawned;
            }
        } catch (const std::system_error&) {
            // Run any unspawned chunks sequentially on this thread.
            for (size_t ci = 1 + spawned; ci < nchunks; ++ci) parse_chunk_safe(ci);
        }
        parse_chunk_safe(0);
    }

    if (oom.load(std::memory_order_relaxed)) throw std::bad_alloc();
    if (failed.load(std::memory_order_relaxed)) return false;
    for (const Chunk& C : chunks)
        if (!C.ok) return false;

    size_t tot_lines = 0, tot_flips = 0, tot_tau = 0, tot_rot = 0, tot_late = 0;
    for (const Chunk& C : chunks) {
        tot_lines += C.p.size();
        tot_flips += C.flip_cols.size();
        tot_tau += C.tau_ax.size();
        tot_rot += C.rot.size();
        tot_late += C.late.size();
    }
    if (tc > (int64_t)tot_lines) return false;

    out = File{};
    out.extended = true;
    out.D = D;
    out.O = O;
    out.r = r;
    out.m = m;
    out.tc = tc;
    out.axes = std::move(axes);

    // Exact-size allocation guarantees capacity() == size() (pinned by test_xdem_file.cpp).
    // rs-audit M2: merged ONE ARRAY AT A TIME (allocate out's array, copy every chunk's part, free those parts), so
    // the peak is the chunks plus the largest single array, not the chunks plus every array of `out` (all of out used
    // to be sized before any chunk was freed: about twice the line arrays, at every chunk count). The same bytes.
    const size_t nc = chunks.size();
    std::vector<size_t> lb(nc), fb(nc), tb(nc), rb(nc), lab(nc);
    std::vector<int> sb(nc);
    {
        size_t a = 0, f = 0, t = 0, ro = 0, la = 0;
        int s = body_start_line;
        for (size_t i = 0; i < nc; ++i) {
            const Chunk& C = chunks[i];
            lb[i] = a; fb[i] = f; tb[i] = t; rb[i] = ro; lab[i] = la; sb[i] = s;
            a += C.p.size(); f += C.flip_cols.size(); t += C.tau_ax.size(); ro += C.rot.size(); la += C.late.size();
            s += C.total_lines;
        }
    }
    out.p.resize(tot_lines);
    for (size_t i = 0; i < nc; ++i) {
        Chunk& C = chunks[i];
        if (!C.p.empty()) std::memcpy(out.p.data() + lb[i], C.p.data(), C.p.size() * sizeof(double));
        std::vector<double>().swap(C.p);
    }
    out.src_line.resize(tot_lines);
    for (size_t i = 0; i < nc; ++i) {
        Chunk& C = chunks[i];
        for (size_t j = 0; j < C.src_line.size(); ++j) out.src_line[lb[i] + j] = sb[i] + C.src_line[j];
        std::vector<int32_t>().swap(C.src_line);
    }
    auto merge_off = [&](std::vector<uint64_t>& dst, std::vector<uint64_t> Chunk::*field, const std::vector<size_t>& base) {
        dst.resize(tot_lines + 1);
        dst[0] = 0;
        for (size_t i = 0; i < nc; ++i) {
            std::vector<uint64_t>& v = chunks[i].*field;
            for (size_t j = 0; j < v.size(); ++j) dst[lb[i] + 1 + j] = (uint64_t)base[i] + v[j];
            std::vector<uint64_t>().swap(v);
        }
    };
    merge_off(out.flip_off, &Chunk::flip_off, fb);
    merge_off(out.tau_off, &Chunk::tau_off, tb);
    merge_off(out.rot_off, &Chunk::rot_off, rb);
    merge_off(out.late_off, &Chunk::late_off, lab);
    auto merge_arr = [&](auto& dst, auto Chunk::*field, const std::vector<size_t>& base, size_t total) {
        dst.resize(total);
        for (size_t i = 0; i < nc; ++i) {
            auto& v = chunks[i].*field;
            if (!v.empty()) std::memcpy(dst.data() + base[i], v.data(), v.size() * sizeof(v[0]));
            std::remove_reference_t<decltype(v)>().swap(v);
        }
    };
    merge_arr(out.flip_cols, &Chunk::flip_cols, fb, tot_flips);
    merge_arr(out.tau_ax, &Chunk::tau_ax, tb, tot_tau);
    merge_arr(out.rot, &Chunk::rot, rb, tot_rot);
    merge_arr(out.late, &Chunk::late, lab, tot_late);
    return true;
}

// GF(2) rank of rows of nw words each (Elim with the whole row as key, nothing carried or tracked).
size_t rank_of(std::vector<std::vector<uint64_t>> rows, size_t nw) {
    Elim E(nw * 64, nw, 0, 0);
    for (auto& v : rows) E.reduce_or_insert(v.data());
    return E.nrow;
}

}  // namespace

// ---------------------------------------------------------------------------------------------- public

bool op_member_xor_nonzero(const uint64_t* op_member, size_t op_kw, const int32_t* tau, size_t ntau,
                           uint64_t* acc) noexcept {
    if (op_kw == 0 || ntau == 0) return false;
#if XDEM_NEON
    size_t w = 0;
    uint64x2_t nz_v = vdupq_n_u64(0);
    for (; w + 4 <= op_kw; w += 4) {
        uint64x2_t v0 = vdupq_n_u64(0), v1 = vdupq_n_u64(0);
        for (size_t i = 0; i < ntau; ++i) {
            const uint64_t* row = op_member + (size_t)tau[i] * op_kw + w;
            v0 = veorq_u64(v0, vld1q_u64(row));
            v1 = veorq_u64(v1, vld1q_u64(row + 2));
        }
        vst1q_u64(acc + w, v0);
        vst1q_u64(acc + w + 2, v1);
        nz_v = vorrq_u64(nz_v, vorrq_u64(v0, v1));
    }
    for (; w + 2 <= op_kw; w += 2) {
        uint64x2_t v0 = vdupq_n_u64(0);
        for (size_t i = 0; i < ntau; ++i) {
            const uint64_t* row = op_member + (size_t)tau[i] * op_kw + w;
            v0 = veorq_u64(v0, vld1q_u64(row));
        }
        vst1q_u64(acc + w, v0);
        nz_v = vorrq_u64(nz_v, v0);
    }
    uint64_t nz = vgetq_lane_u64(nz_v, 0) | vgetq_lane_u64(nz_v, 1);
    for (; w < op_kw; ++w) {
        uint64_t v = 0;
        for (size_t i = 0; i < ntau; ++i) v ^= op_member[(size_t)tau[i] * op_kw + w];
        acc[w] = v;
        nz |= v;
    }
    return nz != 0;
#elif XDEM_X86_SIMD
    if (op_kw >= 4 && cpu_has_avx2_file()) return op_member_xor_nonzero_avx2(op_member, op_kw, tau, ntau, acc);
    size_t w = 0;
    uint64_t nz = 0;
    for (; w + 2 <= op_kw; w += 2) {
        __m128i v = _mm_setzero_si128();
        for (size_t i = 0; i < ntau; ++i) {
            const uint64_t* row = op_member + (size_t)tau[i] * op_kw + w;
            v = _mm_xor_si128(v, _mm_loadu_si128(reinterpret_cast<const __m128i*>(row)));
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(acc + w), v);
        nz |= acc[w] | acc[w + 1];
    }
    for (; w < op_kw; ++w) {
        uint64_t v = 0;
        for (size_t i = 0; i < ntau; ++i) v ^= op_member[(size_t)tau[i] * op_kw + w];
        acc[w] = v;
        nz |= v;
    }
    return nz != 0;
#else
    uint64_t nz = 0;
    for (size_t w = 0; w < op_kw; ++w) {
        uint64_t v = 0;
        for (size_t i = 0; i < ntau; ++i) v ^= op_member[(size_t)tau[i] * op_kw + w];
        acc[w] = v;
        nz |= v;
    }
    return nz != 0;
#endif
}

File parse(const std::string& text, int threads) {
    if (threads < 1) throw std::invalid_argument("xdem::parse: threads must be >= 1, got " + std::to_string(threads));
    try {
        File fast_out;
        if (try_parse_xdem_v1_fast(text, fast_out, threads)) return fast_out;
    } catch (const std::bad_alloc&) {
        // Fall through to sequential Reader for exact XdemCapacityError message.
    }
    Reader R(text);
    try {
        return R.run();
    } catch (const std::bad_alloc&) {
        throw XdemCapacityError(R.capacity_message());
    }
}

int spacing_fault(const char* b, size_t n) noexcept {
    for (size_t i = 0; i < n; ++i) {
        if (b[i] == '\t') return kSpacingTab;
        if (b[i] == ' ' && i + 1 < n && b[i + 1] == ' ') return kSpacingDouble;
    }
    return n && b[n - 1] == ' ' ? kSpacingTrailing : kSpacingOk;
}

const char* spacing_refuse_text(int fault) noexcept {
    switch (fault) {
        case kSpacingTab: return "tab (tokens are separated by single spaces)";
        case kSpacingDouble: return "double space";
        case kSpacingTrailing: return "trailing space";
        default: return "";
    }
}

bool parse_xdem_v1_stream(std::istream& in, XdemStreamSink& sink) {
    auto strip_line = [](SV raw) -> SV {
        size_t e = raw.size();
        if (e > 0 && raw[e - 1] == '\r') --e;
        size_t b = 0;
        while (b < e && is_ws(raw[b])) ++b;
        bool in_tag = false;
        size_t c = e;
        for (size_t i = b; i < e; ++i) {
            if (raw[i] == '[') in_tag = true;
            else if (raw[i] == ']') in_tag = false;
            else if (raw[i] == '#' && !in_tag) { c = i; break; }
        }
        if (c != e)
            while (c > b && is_ws(raw[c - 1])) --c;
        size_t t = c;
        while (t > b && is_ws(raw[t - 1])) --t;
        return t > b ? raw.substr(b, c - b) : SV();
    };
    auto check_spacing = [](int ln, SV b) {
        const int f = spacing_fault(b.data(), b.size());
        if (f != kSpacingOk) refuse(ln, spacing_refuse_text(f));
    };
    auto int_canon = [](SV digits, int ln) -> long long {
        if (!all_digits(digits)) return -1;
        long long v = 0;
        bool over = false;
        for (char c : digits) {
            v = v * 10 + (c - '0');
            if (v > kIntMax) { over = true; break; }
        }
        if (over || (digits.size() > 1 && digits[0] == '0'))
            refuse(ln, "non-canonical integer '" + S(digits) + "'");
        return v;
    };

    std::string line;
    line.reserve(4096);
    int lineno = 0, header_line = 0;
    int D = 0, O = 0, r = 0, m = 0;
    int64_t tc = 0;
    std::vector<SV> tok;
    std::vector<double> args;

    // Locate first non-empty line and parse the xdem 1 header.
    bool got_header = false;
    while (std::getline(in, line)) {
        ++lineno;
        const SV body = strip_line(line);
        if (body.empty()) continue;
        size_t e = 0;
        while (e < body.size() && !is_ws(body[e])) ++e;
        if (body.substr(0, e) != "xdem") return false;   // plain DEM: fall back to parse()
        header_line = lineno;
        check_spacing(lineno, body);
        split_ws(body, tok);
        if (tok.size() < 2) refuse(lineno, "header field missing (expected the version after 'xdem')");
        const long long v = int_canon(tok[1], lineno);
        if (v < 0) refuse(lineno, "unknown xdem version " + S(tok[1]));
        if (v != 1) refuse(lineno, "unknown xdem version " + std::to_string(v));
        const char* names[5] = {"detectors", "observables", "gauge", "hidden", "tc"};
        long long val[5];
        for (int f = 0; f < 5; ++f) {
            const size_t idx = 2 + 2 * (size_t)f;
            if (idx >= tok.size()) refuse(lineno, std::string("header field missing (expected '") + names[f] + "')");
            if (tok[idx] != names[f])
                refuse(lineno, "header field '" + S(tok[idx]) + "' (expected '" + names[f] + "')");
            if (idx + 1 >= tok.size()) refuse(lineno, std::string("header field '") + names[f] + "' has no value");
            val[f] = int_canon(tok[idx + 1], lineno);
            if (val[f] < 0)
                refuse(lineno, std::string("header field '") + names[f] + "' has a bad value '" + S(tok[idx + 1]) + "'");
        }
        if (tok.size() > 12) refuse(lineno, "header field '" + S(tok[12]) + "' (expected the end of the line)");
        if (val[0] + val[1] > kMaxColumns)
            refuse(lineno, std::to_string(val[0] + val[1]) + " readout columns exceed 2^31 - 1");
        D = (int)val[0];
        O = (int)val[1];
        r = (int)val[2];
        m = (int)val[3];
        tc = val[4];
        got_header = true;
        break;
    }
    if (!got_header) return false;

    std::vector<Axis> axes;
    std::vector<int> axis_line;
    bool axes_finalized = false, seen_error = false;
    long long shift = 0;
    size_t op_kw = 0, op_aw = 0, n_err = 0;
    long long num_axes_ll = 0;
    std::vector<uint64_t> op_ker, op_member, op_acc;
    std::vector<int64_t> tgt;
    std::vector<int32_t> flips, tau;
    std::vector<Rot> rot, late;
    ProbCache pcache;
    TauOkCache ok_tau;
    bool ok_tau_ready = false;

    auto finalize_axes = [&]() {
        if (axes_finalized) return;
        axes_finalized = true;
        const size_t A = axes.size();
        num_axes_ll = (long long)A;
        if (A > 0) {
            const size_t rw = words_for(r), nw = words_for((long long)D + O), aw = words_for((long long)A);
            Elim E(rw * 64, rw, nw, aw);
            std::vector<uint64_t> v(E.tw);
            for (size_t a = 0; a < A; ++a) {
                std::fill(v.begin(), v.end(), 0);
                std::copy(axes[a].k.begin(), axes[a].k.end(), v.begin());
                std::copy(axes[a].img.w.begin(), axes[a].img.w.end(), v.begin() + (long)rw);
                set_bit(v, (rw + nw) * 64 + a);
                if (E.reduce_or_insert(v.data()) && any(v.data() + rw, nw))
                    refuse(axis_line[a], "header: rank[img | kappa] != rank kappa (axes " +
                                             axis_list(v.data() + rw + nw, aw) + ": kappa sums to 0, img does not)");
            }
            const size_t mw = words_for(m);
            Elim Eo((rw + mw) * 64, rw + mw, 0, aw);
            std::vector<uint64_t> vo(Eo.tw);
            size_t nk = 0;
            for (size_t a = 0; a < A; ++a) {
                std::fill(vo.begin(), vo.end(), 0);
                std::copy(axes[a].k.begin(), axes[a].k.end(), vo.begin());
                for (int32_t hq : axes[a].hidden) set_bit(vo, rw * 64 + (size_t)hq);
                set_bit(vo, (rw + mw) * 64 + a);
                if (Eo.reduce_or_insert(vo.data())) {
                    op_ker.insert(op_ker.end(), vo.begin() + (long)(rw + mw), vo.end());
                    ++nk;
                }
            }
            if (nk > 0) {
                op_kw = words_for((long long)nk);
                op_aw = aw;
                op_member.assign(A * op_kw, 0);
                op_acc.assign(op_kw, 0);
                for (size_t j = 0; j < nk; ++j)
                    for (size_t w = 0; w < aw; ++w)
                        for (uint64_t x = op_ker[j * aw + w]; x; x &= x - 1)
                            set_bit(op_member, (w * 64 + (size_t)__builtin_ctzll(x)) * op_kw * 64 + j);
            }
        }
        sink.on_axes(D, O, r, m, tc, std::move(axes));
        axes.clear();
    };

    try {
        while (std::getline(in, line)) {
            ++lineno;
            const SV body = strip_line(line);
            if (body.empty()) continue;
            if (body.find('{') != SV::npos || body.find('}') != SV::npos) return false;   // repeat block -> fallback
            Head h;
            if (!parse_head(body, h)) refuse(lineno, "unparseable line '" + S(body) + "'");
            if (h.name == "xdem") refuse(lineno, "an xdem header is only valid as the first line");
            if (eq_ci(h.name, "axis")) {
                if (h.name != "axis") refuse(lineno, "instruction '" + S(h.name) + "' (xdem spells it 'axis')");
                if (seen_error || axes_finalized) refuse(lineno, "axis line after the first error line");
                check_spacing(lineno, body);
                if (h.has_tag) refuse(lineno, "tags are not part of xdem 1");
                if (h.has_args) refuse(lineno, "an axis line takes no arguments");
                split_ws(h.rest, tok);
                if (tok.empty()) refuse(lineno, "axis line without an axis id");
                const SV id = tok[0];
                const long long a = id.size() > 1 && id[0] == 'Q' ? int_canon(id.substr(1), lineno) : -1;
                if (a < 0) refuse(lineno, "bad axis id '" + S(id) + "'");
                if (a != (long long)axes.size())
                    refuse(lineno, "axis Q" + std::to_string(a) + " out of order (expected Q" +
                                       std::to_string(axes.size()) + ")");
                Axis ax;
                ax.img.w.assign(words_for((long long)D + O), 0);
                ax.k.assign(words_for(r), 0);
                int cur = -1, next = 0;
                size_t cnt = 0;
                long long prev = -1;
                auto close = [&]() {
                    if (cur == 0 && cnt == 0) refuse(lineno, "sign takes only '-'");
                    if (cur > 0 && cnt == 0) refuse(lineno, std::string("empty ") + kAxisFields[cur] + " field");
                };
                for (size_t t = 1; t < tok.size(); ++t) {
                    const SV k = tok[t];
                    int kw = -1;
                    for (int f = 0; f < 4; ++f)
                        if (k == kAxisFields[f]) kw = f;
                    if (kw >= 0) {
                        close();
                        if (kw < next)
                            refuse(lineno, std::string(kAxisFields[kw]) +
                                               " field out of order (the fields are sign, img, gauge, hidden, each at "
                                               "most once)");
                        cur = kw;
                        next = kw + 1;
                        cnt = 0;
                        prev = -1;
                        continue;
                    }
                    if (cur < 0) refuse(lineno, "unknown axis field '" + S(k) + "'");
                    if (cur == 0) {
                        if (k != "-" || cnt) refuse(lineno, "sign takes only '-'");
                        ax.b = 1;
                        ++cnt;
                        continue;
                    }
                    long long col = -1;
                    if (cur == 1) {
                        const long long j = k.size() > 1 && (k[0] == 'D' || k[0] == 'L')
                                                ? int_canon(k.substr(1), lineno) : -1;
                        if (j < 0) refuse(lineno, "img token '" + S(k) + "'");
                        if (k[0] == 'D') {
                            if (j + shift >= D)
                                refuse(lineno, "undeclared detector D" + std::to_string(j + shift) + " (header: " +
                                                   std::to_string(D) + " detectors)");
                            col = j + shift;
                        } else {
                            if (j >= O)
                                refuse(lineno, "undeclared observable L" + std::to_string(j) + " (header: " +
                                                   std::to_string(O) + " observables)");
                            col = D + j;
                        }
                    } else {
                        const char want = cur == 2 ? 'g' : 'h';
                        const long long q = k.size() > 1 && k[0] == want ? int_canon(k.substr(1), lineno) : -1;
                        if (q < 0) refuse(lineno, std::string(kAxisFields[cur]) + " token '" + S(k) + "'");
                        if (cur == 2 && q >= r)
                            refuse(lineno, "gauge qubit " + S(k) + " out of range (header: gauge " +
                                               std::to_string(r) + ")");
                        if (cur == 3 && q >= m)
                            refuse(lineno, "hidden-syndrome qubit " + S(k) + " out of range (header: hidden " +
                                               std::to_string(m) + ")");
                        col = q;
                    }
                    if (col == prev) refuse(lineno, "duplicate " + S(k) + " in " + kAxisFields[cur] + " field");
                    if (col < prev) refuse(lineno, std::string("unsorted ") + kAxisFields[cur] + " field");
                    prev = col;
                    ++cnt;
                    if (cur == 1) set_bit(ax.img.w, (size_t)col);
                    else if (cur == 2) set_bit(ax.k, (size_t)col);
                    else ax.hidden.push_back((int32_t)col);
                }
                close();
                if (!any(ax.img.w.data(), ax.img.w.size()) && !any(ax.k.data(), ax.k.size()) && ax.hidden.empty())
                    refuse(lineno, "axis Q" + std::to_string(a) + " has no qubit");
                axes.push_back(std::move(ax));
                axis_line.push_back(lineno);
                continue;
            }
            if (eq_ci(h.name, "error")) {
                finalize_axes();
                if (h.has_tag) refuse(lineno, "tags are not part of xdem 1");
                if (!h.has_args) refuse(lineno, "error instruction needs exactly one probability");
                double p = 0.0;
                if (!pcache.parse(h.args, p)) {
                    if (!stim_args(h.args, args) || args.size() != 1)
                        refuse(lineno, "bad error probability '" + S(h.args) +
                                           "' (error instruction needs exactly one probability)");
                    p = args[0];
                    if (!(p >= 0.0 && p <= 1.0)) {
                        SV a = h.args;
                        while (!a.empty() && is_ws(a.front())) a.remove_prefix(1);
                        while (!a.empty() && is_ws(a.back())) a.remove_suffix(1);
                        refuse(lineno, "error probability " + S(a) + " outside [0, 1]");
                    }
                }
                tgt.clear();
                tau.clear();
                rot.clear();
                late.clear();
                bool in_fields = false, prev_sep = false;
                size_t t_idx = 0, cnt = 0;
                int cur = -1, next = 0;
                long long prev = -1;
                auto close = [&]() {
                    if (cur >= 0 && cnt == 0) refuse(lineno, std::string("empty ") + kLineFields[cur] + " field");
                };
                const char* s = h.rest.data();
                const size_t slen = h.rest.size();
                size_t pos = 0;
                while (pos < slen) {
                    while (pos < slen && is_ws(s[pos])) ++pos;
                    const size_t b = pos;
                    while (pos < slen && !is_ws(s[pos])) ++pos;
                    if (pos == b) break;
                    const SV k(s + b, pos - b);
                    int kw = -1;
                    if (k[0] == 'x' && k == "x") kw = 0;
                    else if (k[0] == 'r' && k == "rot") kw = 1;
                    else if (k[0] == 'l' && k == "late") kw = 2;
                    if (!in_fields) {
                        if (kw >= 0) {
                            if (prev_sep)
                                refuse(lineno, "a separator (^) is the first or last target of the error instruction");
                            if (h.name != "error")
                                refuse(lineno, "instruction '" + S(h.name) + "' (xdem spells it 'error')");
                            check_spacing(lineno, body);
                            in_fields = true;
                            cur = kw;
                            next = kw + 1;
                            cnt = 0;
                            prev = -1;
                            continue;
                        }
                        if (k == "^") {
                            if (t_idx == 0)
                                refuse(lineno, "a separator (^) is the first or last target of the error instruction");
                            if (prev_sep) refuse(lineno, "adjacent separators (^ ^) in the error instruction");
                            prev_sep = true;
                            ++t_idx;
                            continue;
                        }
                        prev_sep = false;
                        ++t_idx;
                        const char pre = dl_prefix(k);
                        const long long j = k.size() > 1 && pre ? int_canon(k.substr(1), lineno) : -1;
                        if (j < 0) refuse(lineno, "bad error target '" + S(k) + "'");
                        if (pre == 'D') {
                            const long long dd = j + shift;
                            if (dd >= D)
                                refuse(lineno, "undeclared detector D" + std::to_string(dd) + " (header: " +
                                                   std::to_string(D) + " detectors)");
                            tgt.push_back(dd);
                        } else {
                            if (j >= O)
                                refuse(lineno, "undeclared observable L" + std::to_string(j) + " (header: " +
                                                   std::to_string(O) + " observables)");
                            tgt.push_back((int64_t)D + j);
                        }
                        continue;
                    }
                    if (kw >= 0) {
                        close();
                        if (kw < next)
                            refuse(lineno, std::string(kLineFields[kw]) +
                                               " field out of order (the fields are x, rot, late, each at most once)");
                        cur = kw;
                        next = kw + 1;
                        cnt = 0;
                        prev = -1;
                        continue;
                    }
                    long long a = -1;
                    uint8_t e = 0;
                    if (cur == 0) {
                        a = k.size() > 1 && k[0] == 'Q' ? int_canon(k.substr(1), lineno) : -1;
                        if (a < 0) refuse(lineno, "x token '" + S(k) + "'");
                    } else {
                        a = k.size() > 2 && (k[0] == '+' || k[0] == '-') && k[1] == 'Q'
                                ? int_canon(k.substr(2), lineno) : -1;
                        if (a < 0) refuse(lineno, std::string(kLineFields[cur]) + " token '" + S(k) + "'");
                        e = k[0] == '+' ? 1 : 3;
                    }
                    if (a >= num_axes_ll) refuse(lineno, "undeclared axis Q" + std::to_string(a));
                    if (a == prev) refuse(lineno, "axis Q" + std::to_string(a) + " repeated in " + kLineFields[cur]);
                    if (a < prev) refuse(lineno, std::string("unsorted ") + kLineFields[cur] + " field");
                    prev = a;
                    ++cnt;
                    if (cur == 0) tau.push_back((int32_t)a);
                    else if (cur == 1) rot.push_back({(int32_t)a, e});
                    else late.push_back({(int32_t)a, e});
                }
                if (!in_fields && prev_sep)
                    refuse(lineno, "a separator (^) is the first or last target of the error instruction");
                close();
                flips.clear();
                bool asc = true;
                for (size_t i = 1; i < tgt.size() && asc; ++i) asc = tgt[i] > tgt[i - 1];
                if (asc) {
                    for (int64_t v : tgt) flips.push_back((int32_t)v);
                } else {
                    std::sort(tgt.begin(), tgt.end());
                    for (size_t i = 0; i < tgt.size();) {
                        size_t j = i;
                        while (j < tgt.size() && tgt[j] == tgt[i]) ++j;
                        if ((j - i) & 1) flips.push_back((int32_t)tgt[i]);
                        i = j;
                    }
                }
                if (op_kw > 0 && !tau.empty()) {
                    if (!ok_tau_ready) { ok_tau.init(); ok_tau_ready = true; }
                    const uint64_t th = TauOkCache::hash_tau(tau.data(), tau.size());
                    if (!ok_tau.contains(tau.data(), tau.size(), th)) {
                        if (!op_member_xor_nonzero(op_member.data(), op_kw, tau.data(), tau.size(), op_acc.data())) {
                            ok_tau.insert(tau.data(), tau.size(), th);
                        } else {
                            for (size_t w = 0; w < op_kw; ++w)
                                if (op_acc[w]) {
                                    const size_t j = w * 64 + (size_t)__builtin_ctzll(op_acc[w]);
                                    refuse(lineno,
                                           "x field is not an operator (it anticommutes with an odd number of the axes " +
                                               axis_list(&op_ker[j * op_aw], op_aw) +
                                               ", whose gauge and hidden-syndrome parts sum to 0)");
                                }
                        }
                    }
                }
                seen_error = true;
                ++n_err;
                sink.on_error(lineno, p, flips.data(), flips.size(), tau.data(), tau.size(), rot.data(), rot.size(),
                              late.data(), late.size());
                continue;
            }
            if (h.has_tag) refuse(lineno, "tags are not part of xdem 1");
            split_ws(h.rest, tok);
            if (h.has_args && !stim_args(h.args, args))
                refuse(lineno, "bad argument '" + S(h.args) + "' (not a real number)");
            if (eq_ci(h.name, "detector")) {
                if (tok.size() != 1)
                    refuse(lineno, "detector takes exactly 1 target, got " + std::to_string(tok.size()));
                const SV k = tok[0];
                const long long j = k.size() > 1 && dl_prefix(k) == 'D' ? int_canon(k.substr(1), lineno) : -1;
                if (j < 0) refuse(lineno, "bad detector target '" + S(k) + "'");
                if (j + shift >= D)
                    refuse(lineno, "declares detector D" + std::to_string(j + shift) + " (header: " +
                                       std::to_string(D) + " detectors)");
            } else if (eq_ci(h.name, "logical_observable")) {
                if (h.has_args) refuse(lineno, "logical_observable takes no arguments");
                if (tok.size() != 1)
                    refuse(lineno, "logical_observable takes exactly 1 target, got " + std::to_string(tok.size()));
                const SV k = tok[0];
                const long long j = k.size() > 1 && dl_prefix(k) == 'L' ? int_canon(k.substr(1), lineno) : -1;
                if (j < 0) refuse(lineno, "bad logical_observable target '" + S(k) + "'");
                if (j >= O)
                    refuse(lineno, "declares observable L" + std::to_string(j) + " (header: " + std::to_string(O) +
                                       " observables)");
            } else if (eq_ci(h.name, "shift_detectors")) {
                if (h.has_args && !args.empty() && args[0] == 6463.0)
                    refuse(lineno, "dc-DEM v1 file: re-export the circuit with format=\"xdem\" (an xdem cannot be "
                                   "built from a v1 file: it lacks the strict tau and the hidden-syndrome register)");
                if (tok.size() != 1) refuse(lineno, "shift_detectors needs exactly one target");
                const long long k = int_canon(tok[0], lineno);
                if (k < 0) refuse(lineno, "bad shift_detectors target '" + S(tok[0]) + "'");
                shift = std::min(shift + k, kShiftSat);
            } else {
                refuse(lineno, "unknown instruction '" + S(h.name) + "'");
            }
        }
        finalize_axes();
        if (tc > (int64_t)n_err)
            refuse(header_line, "tc " + std::to_string(tc) + " out of range (the file has " + std::to_string(n_err) +
                                    " error lines)");
    } catch (const std::bad_alloc&) {
        // parse()'s text (Reader::capacity_message; fix round 1, review M3): the stream reads no repeat block, so
        // the counts are the lines read so far
        throw XdemCapacityError("xdem: out of memory reading the file at line " + std::to_string(lineno) + " (" +
                                std::to_string(D) + " detectors, " + std::to_string(O) + " observables, " +
                                std::to_string(num_axes_ll) + " axes, " + std::to_string(n_err) +
                                " error lines so far, repeat blocks unrolled)");
    }
    return true;
}

namespace {

// parse_xdem_v1_header's work; lineno: the text lines read so far (the out-of-memory text's line)
bool parse_xdem_v1_header_body(std::istream& in, XdemV1Header& out, int& lineno, bool& finalizing) {
    out = XdemV1Header{};
    auto strip_line = [](SV raw) -> SV {
        size_t e = raw.size();
        if (e > 0 && raw[e - 1] == '\r') --e;
        size_t b = 0;
        while (b < e && is_ws(raw[b])) ++b;
        bool in_tag = false;
        size_t c = e;
        for (size_t i = b; i < e; ++i) {
            if (raw[i] == '[') in_tag = true;
            else if (raw[i] == ']') in_tag = false;
            else if (raw[i] == '#' && !in_tag) { c = i; break; }
        }
        if (c != e)
            while (c > b && is_ws(raw[c - 1])) --c;
        size_t t = c;
        while (t > b && is_ws(raw[t - 1])) --t;
        return t > b ? raw.substr(b, c - b) : SV();
    };
    auto spacing_ok = [](SV b) -> bool { return spacing_fault(b.data(), b.size()) == kSpacingOk; };
    auto int_canon_ok = [](SV digits, long long& v_out) -> bool {
        if (!all_digits(digits)) return false;
        if (digits.size() > 1 && digits[0] == '0') return false;
        long long v = 0;
        for (char c : digits) {
            v = v * 10 + (c - '0');
            if (v > kIntMax) return false;
        }
        v_out = v;
        return true;
    };

    std::string line;
    line.reserve(4096);
    std::vector<SV> tok;
    bool got_header = false;
    while (std::getline(in, line)) {
        ++lineno;
        const SV body = strip_line(line);
        if (body.empty()) continue;
        size_t e = 0;
        while (e < body.size() && !is_ws(body[e])) ++e;
        if (body.substr(0, e) != "xdem") return false;
        if (!spacing_ok(body)) return false;
        split_ws(body, tok);
        if (tok.size() != 12) return false;
        long long ver = 0;
        if (!int_canon_ok(tok[1], ver) || ver != 1) return false;
        const char* names[5] = {"detectors", "observables", "gauge", "hidden", "tc"};
        long long val[5];
        for (int f = 0; f < 5; ++f) {
            const size_t idx = 2 + 2 * (size_t)f;
            if (tok[idx] != names[f]) return false;
            if (!int_canon_ok(tok[idx + 1], val[f])) return false;
        }
        if (val[0] + val[1] > kMaxColumns) return false;
        out.D = (int)val[0];
        out.O = (int)val[1];
        out.r = (int)val[2];
        out.m = (int)val[3];
        out.tc = val[4];
        got_header = true;
        break;
    }
    if (!got_header) return false;

    while (std::getline(in, line)) {
        ++lineno;
        const SV body = strip_line(line);
        if (body.empty()) continue;
        Head h;
        if (!parse_head(body, h)) return false;
        if (h.name == "axis") {
            if (!spacing_ok(body) || h.has_tag || h.has_args) return false;
            split_ws(h.rest, tok);
            if (tok.empty()) return false;
            const SV id = tok[0];
            long long a = -1;
            if (id.size() <= 1 || id[0] != 'Q' || !int_canon_ok(id.substr(1), a)) return false;
            if (a != (long long)out.axes.size()) return false;
            Axis ax;
            ax.img.w.assign(words_for((long long)out.D + out.O), 0);
            ax.k.assign(words_for(out.r), 0);
            int cur = -1, next = 0;
            size_t cnt = 0;
            long long prev = -1;
            for (size_t t = 1; t < tok.size(); ++t) {
                const SV k = tok[t];
                int kw = -1;
                for (int f = 0; f < 4; ++f)
                    if (k == kAxisFields[f]) kw = f;
                if (kw >= 0) {
                    if (cur >= 0 && cnt == 0) return false;
                    if (kw < next) return false;
                    cur = kw;
                    next = kw + 1;
                    cnt = 0;
                    prev = -1;
                    continue;
                }
                if (cur < 0) return false;
                if (cur == 0) {
                    if (k != "-" || cnt) return false;
                    ax.b = 1;
                    ++cnt;
                    continue;
                }
                long long col = -1;
                if (cur == 1) {
                    long long j = -1;
                    if (k.size() <= 1 || (k[0] != 'D' && k[0] != 'L') || !int_canon_ok(k.substr(1), j)) return false;
                    if (k[0] == 'D') {
                        if (j >= out.D) return false;
                        col = j;
                    } else {
                        if (j >= out.O) return false;
                        col = (long long)out.D + j;
                    }
                } else {
                    const char want = cur == 2 ? 'g' : 'h';
                    long long q = -1;
                    if (k.size() <= 1 || k[0] != want || !int_canon_ok(k.substr(1), q)) return false;
                    if (cur == 2 && q >= out.r) return false;
                    if (cur == 3 && q >= out.m) return false;
                    col = q;
                }
                if (col <= prev) return false;
                prev = col;
                ++cnt;
                if (cur == 1) set_bit(ax.img.w, (size_t)col);
                else if (cur == 2) set_bit(ax.k, (size_t)col);
                else ax.hidden.push_back((int32_t)col);
            }
            if ((cur >= 0 && cnt == 0) ||
                (!any(ax.img.w.data(), ax.img.w.size()) && !any(ax.k.data(), ax.k.size()) && ax.hidden.empty()))
                return false;
            out.axes.push_back(std::move(ax));
            continue;
        }
        out.first_body_line = line;
        out.first_body_line.push_back('\n');
        break;
    }
    out.lines_read = out.first_body_line.empty() ? lineno : lineno - 1;
    finalizing = true;   // the axes' checks (the stream's finalize_axes, whose out-of-memory text names the axes)

    const size_t A = out.axes.size();
    if (A > 0) {
        const size_t rw = words_for(out.r), nw = words_for((long long)out.D + out.O), aw = words_for((long long)A);
        Elim E(rw * 64, rw, nw, aw);
        std::vector<uint64_t> v(E.tw);
        for (size_t a = 0; a < A; ++a) {
            std::fill(v.begin(), v.end(), 0);
            std::copy(out.axes[a].k.begin(), out.axes[a].k.end(), v.begin());
            std::copy(out.axes[a].img.w.begin(), out.axes[a].img.w.end(), v.begin() + (long)rw);
            set_bit(v, (rw + nw) * 64 + a);
            if (E.reduce_or_insert(v.data()) && any(v.data() + rw, nw)) return false;
        }
        const size_t mw = words_for(out.m);
        Elim Eo((rw + mw) * 64, rw + mw, 0, aw);
        std::vector<uint64_t> vo(Eo.tw), op_ker;
        size_t nk = 0;
        for (size_t a = 0; a < A; ++a) {
            std::fill(vo.begin(), vo.end(), 0);
            std::copy(out.axes[a].k.begin(), out.axes[a].k.end(), vo.begin());
            for (int32_t hq : out.axes[a].hidden) set_bit(vo, rw * 64 + (size_t)hq);
            set_bit(vo, (rw + mw) * 64 + a);
            if (Eo.reduce_or_insert(vo.data())) {
                op_ker.insert(op_ker.end(), vo.begin() + (long)(rw + mw), vo.end());
                ++nk;
            }
        }
        if (nk > 0) {
            out.op_kw = words_for((long long)nk);
            out.op_member.assign(A * out.op_kw, 0);
            for (size_t j = 0; j < nk; ++j)
                for (size_t w = 0; w < aw; ++w)
                    for (uint64_t x = op_ker[j * aw + w]; x; x &= x - 1)
                        set_bit(out.op_member, (w * 64 + (size_t)__builtin_ctzll(x)) * out.op_kw * 64 + j);
        }
    }
    return true;
}

}   // namespace

bool parse_xdem_v1_header(std::istream& in, XdemV1Header& out) {
    int lineno = 0;
    bool finalizing = false;
    try {
        return parse_xdem_v1_header_body(in, out, lineno, finalizing);
    } catch (const std::bad_alloc&) {
        // the streaming parser's text (fix round 1, review M2), with its numbers: no error line read yet, and the
        // axes are named only once they are being finalized (the stream's num_axes_ll is 0 while it reads them)
        throw XdemCapacityError("xdem: out of memory reading the file at line " + std::to_string(lineno) + " (" +
                                std::to_string(out.D) + " detectors, " + std::to_string(out.O) + " observables, " +
                                std::to_string(finalizing ? out.axes.size() : 0) + " axes, 0 error lines so far, " +
                                "repeat blocks unrolled)");
    }
}

std::string to_hex(const Bits& b) {
    static const char* d = "0123456789abcdef";
    int top = (int)b.w.size() - 1;
    while (top >= 0 && b.w[(size_t)top] == 0) --top;
    if (top < 0) return "0";
    std::string s;
    for (int i = top; i >= 0; --i)
        for (int nib = 15; nib >= 0; --nib) {
            const int v = (int)((b.w[(size_t)i] >> (4 * nib)) & 15u);
            if (s.empty() && v == 0) continue;
            s.push_back(d[v]);
        }
    return s;
}

namespace {
struct EmitBuf {
    std::string buf;
    size_t pos = 0;
    explicit EmitBuf(size_t cap) { buf.resize(cap); }
    inline void ensure(size_t extra) {
        if (pos + extra > buf.size()) buf.resize(std::max(buf.size() * 2, pos + extra + 256));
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

std::string emit(const File& F) {

    auto digits = [](long long v) { size_t d = 1; for (; v >= 10; v /= 10) ++d; return d; };
    const size_t dcol = digits(std::max<long long>({(long long)F.D - 1, (long long)F.O - 1, 0}));
    const size_t dax = digits(std::max<long long>((long long)F.axes.size() - 1, 0));
    const size_t dg = digits(std::max<long long>((long long)F.r - 1, 0));
    const size_t dh = digits(std::max<long long>((long long)F.m - 1, 0));
    size_t est = 256;
    for (const Axis& ax : F.axes) {
        size_t ni = 0, nk = 0;
        for (uint64_t w : ax.img.w) ni += (size_t)__builtin_popcountll(w);
        for (uint64_t w : ax.k) nk += (size_t)__builtin_popcountll(w);
        est += 32 + dax + ni * (2 + dcol) + nk * (2 + dg) + ax.hidden.size() * (2 + dh);
    }
    est += F.num_lines() * 43 + F.flip_cols.size() * (2 + dcol) + F.tau_ax.size() * (2 + dax) +
           (F.rot.size() + F.late.size()) * (3 + dax);
    EmitBuf out(est + 64);
    out.ensure(256);
    out.put_lit("xdem 1 detectors "); out.put_i(F.D);
    out.put_lit(" observables "); out.put_i(F.O);
    out.put_lit(" gauge "); out.put_i(F.r);
    out.put_lit(" hidden "); out.put_i(F.m);
    out.put_lit(" tc "); out.put_i(F.tc);
    out.put_c('\n');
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
        if (pe.len == 0 || pe.bits != pbits) {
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

Composed compose(const File& F, const std::vector<int>& ids_in) {
    for (int id : ids_in)
        if (id < 0 || (size_t)id >= F.num_lines())
            throw XdemFileError("xdem: line id " + std::to_string(id) + " out of range (the file has " +
                                std::to_string(F.num_lines()) + " error lines)");
    std::vector<int> ids(ids_in), order;
    std::sort(ids.begin(), ids.end());
    for (int id : ids) {                                  // file order; a line listed twice cancels (M_i^2 = I)
        if (!order.empty() && order.back() == id) order.pop_back();
        else order.push_back(id);
    }
    const size_t A = F.axes.size();
    Composed c;
    c.flip.w.assign(words_for((long long)F.D + F.O), 0);
    c.tau.assign((A + 63) / 64, 0);
    std::vector<uint8_t> eta(A, 0);
    auto rotate = [&](int id, const std::vector<uint64_t>& off, const std::vector<Rot>& v) {
        for (uint64_t t = off[(size_t)id]; t < off[(size_t)id + 1]; ++t) {
            const int a = v[t].axis;
            const bool neg = (c.tau[(size_t)a >> 6] >> (a & 63)) & 1ull;   // tau of the EARLIER lines only
            eta[(size_t)a] = (uint8_t)((eta[(size_t)a] + (neg ? 4 - v[t].e : v[t].e)) & 3);
        }
    };
    for (int id : order) {
        rotate(id, F.rot_off, F.rot);                     // the rotation acts first (SPEC §1.1) ...
        rotate(id, F.late_off, F.late);
        for (uint64_t t = F.flip_off[(size_t)id]; t < F.flip_off[(size_t)id + 1]; ++t) {
            const int j = F.flip_cols[t];
            c.flip.w[(size_t)j >> 6] ^= 1ull << (j & 63);
        }
        for (uint64_t t = F.tau_off[(size_t)id]; t < F.tau_off[(size_t)id + 1]; ++t) {   // ... then the X part
            const int a = F.tau_ax[t];
            c.tau[(size_t)a >> 6] ^= 1ull << (a & 63);
        }
    }
    for (size_t a = 0; a < A; ++a)
        if (eta[a]) c.eta.emplace_back((int)a, (int)eta[a]);
    return c;
}

// Ported from the dc-DEM v1 reader's law_into (19f2f78, lines 833-993 of its source): (D, O, r, AxisView) for the
// File, c.eta for c.E, and the two W-phase refusals turned into internal errors (unreachable after the header check
// §3.5(b)).
void law_into(int D, int O, int r, const AxisView& ax, const Composed& c, LawScratch& S) {
    const int n = D + O;
    const size_t nw = words_for(n);
    S.off.assign(c.flip.w.begin(), c.flip.w.end());
    S.rank = 0;
    S.odd.clear();
    S.oddE.clear();
    // E_a of an odd axis = the exponent of its FIRST entry in c.eta; c.eta strictly ascending by axis (compose(),
    // the sampler) makes that the entry itself, otherwise the first-entry search below applies.
    bool ascending = true;
    for (size_t i = 0; i < c.eta.size(); ++i) {
        const int a = c.eta[i].first, e = c.eta[i].second;
        if (i && a <= c.eta[i - 1].first) ascending = false;
        if (e == 2) {
            const uint64_t* img = ax[(size_t)a].img.w.data();
            for (size_t w = 0; w < S.off.size(); ++w) S.off[w] ^= img[w];
        } else {
            S.odd.push_back(a);
            S.oddE.push_back(e);
        }
    }
    if (S.odd.empty()) return;
    if (!ascending)
        for (size_t t = 0; t < S.odd.size(); ++t)
            for (const auto& [aa, ee] : c.eta)
                if (aa == S.odd[t]) { S.oddE[t] = ee; break; }
    // coin rows: row_j = XOR over odd a with k_a bit j of img_a (built by iterating each k_a's bits once); coins =
    // their fully reduced RREF, rows processed in order j = 0..r-1, kept in place (coin i = row crow[i]).
    S.rows.assign((size_t)r * nw, 0);
    for (int a : S.odd) {
        const uint64_t* img = ax[(size_t)a].img.w.data();
        const std::vector<uint64_t>& k = ax.kappa((size_t)a);
        for (size_t kw = 0; kw < k.size(); ++kw)
            for (uint64_t y = k[kw]; y; y &= y - 1) {
                uint64_t* row = &S.rows[(kw * 64 + (size_t)__builtin_ctzll(y)) * nw];
                for (size_t w = 0; w < nw; ++w) row[w] ^= img[w];
            }
    }
    // The coins are fully reduced at every step (coin i has bit piv[j] only for j = i), so reducing a vector x
    // modulo the coins is the XOR of the coins whose pivot bit is set in x on entry: one pass over x & pivmask
    // (XOR-ing a coin changes no other pivot bit of x), coin of pivot p = row prow[p].
    S.piv.clear();
    S.crow.clear();
    S.pm.assign(nw, 0);
    S.prow.resize((size_t)n);
    auto reduce = [&](uint64_t* x) {
        for (size_t w = 0; w < nw; ++w)
            for (uint64_t y = x[w] & S.pm[w]; y; y &= y - 1) {
                const uint64_t* ci = &S.rows[(size_t)S.prow[w * 64 + (size_t)__builtin_ctzll(y)] * nw];
                for (size_t v = 0; v < nw; ++v) x[v] ^= ci[v];
            }
    };
    for (int j = 0; j < r; ++j) {
        uint64_t* row = &S.rows[(size_t)j * nw];
        reduce(row);
        int p = -1;
        for (size_t w = nw; w-- > 0;)
            if (row[w]) { p = (int)(w * 64 + 63 - (size_t)__builtin_clzll(row[w])); break; }
        if (p < 0) continue;
        for (size_t i = 0; i < S.piv.size(); ++i) {
            uint64_t* ci = &S.rows[(size_t)S.crow[i] * nw];
            if ((ci[(size_t)p >> 6] >> (p & 63)) & 1ull)
                for (size_t w = 0; w < nw; ++w) ci[w] ^= row[w];
        }
        S.crow.push_back(j);
        S.piv.push_back(p);
        S.pm[(size_t)p >> 6] ^= 1ull << (p & 63);
        S.prow[(size_t)p] = j;
    }
    const size_t nc = S.piv.size();
    // W phases, bit-sliced over the columns j: u_a[j] = parity(s_j . img_a) for the private-pivot W basis s_j
    // (j not a pivot); ph(j) = sum E_a u_a[j] (mod 4) in (lo, hi); bb(j) = XOR b_a u_a[j].
    S.lo.assign(nw, 0);
    S.hi.assign(nw, 0);
    S.bb.assign(nw, 0);
    S.u.resize(nw);
    // linearity: the columns of U (rows u_a, t = row index) span a self-orthogonal space of GF(2)^m
    const size_t m = S.odd.size(), mw = (m + 63) / 64;
    S.cols.assign((size_t)n * mw, 0);
    uint64_t* u = S.u.data();
    for (size_t t = 0; t < m; ++t) {
        const Axis& x = ax[(size_t)S.odd[t]];
        const uint64_t* img = x.img.w.data();
        for (size_t w = 0; w < nw; ++w) u[w] = img[w];
        reduce(u);
        const uint64_t tb = 1ull << (t % 64);
        for (size_t w = 0; w < nw; ++w)
            for (uint64_t y = u[w]; y; y &= y - 1)
                S.cols[(w * 64 + (size_t)__builtin_ctzll(y)) * mw + t / 64] |= tb;
        const uint64_t e3 = S.oddE[t] == 3 ? ~0ull : 0ull, bm = x.b ? ~0ull : 0ull;
        for (size_t w = 0; w < nw; ++w) {
            const uint64_t uw = u[w];
            const uint64_t carry = S.lo[w] & uw;
            S.lo[w] ^= uw;
            S.hi[w] ^= carry ^ (e3 & uw);
            S.bb[w] ^= bm & uw;
        }
    }
    {
        // basis: one flat arena (nb rows of mw words), kept fully reduced, pivot p = lowest set bit of the vector
        // when inserted (bpm = pivot mask, brow[p] = its row); a column is reduced in place in the cols arena in one
        // pass over c & bpm, then checked pairwise and for self-parity, in that order.
        S.basis.clear();
        S.bpm.assign(mw, 0);
        S.brow.resize(m);
        size_t nb = 0;
        for (int j = 0; j < n; ++j) {
            uint64_t* cj = &S.cols[(size_t)j * mw];
            for (size_t w = 0; w < mw; ++w)
                for (uint64_t y = cj[w] & S.bpm[w]; y; y &= y - 1) {
                    const uint64_t* bk = &S.basis[(size_t)S.brow[w * 64 + (size_t)__builtin_ctzll(y)] * mw];
                    for (size_t v = 0; v < mw; ++v) cj[v] ^= bk[v];
                }
            size_t p = SIZE_MAX;
            for (size_t w = 0; w < mw && p == SIZE_MAX; ++w)
                if (cj[w]) p = w * 64 + (size_t)__builtin_ctzll(cj[w]);
            if (p == SIZE_MAX) continue;
            for (size_t k = 0; k < nb; ++k) {
                const uint64_t* bk = &S.basis[k * mw];
                int par = 0;
                for (size_t w = 0; w < mw; ++w) par ^= __builtin_parityll(bk[w] & cj[w]);
                if (par)
                    throw std::logic_error(
                        "xdem law: internal: W phase not linear (the odd axes' images are not pairwise even on W) "
                        "(unreachable after the header check §3.5(b), AUDIT Cor. 1.2(ii))");
            }
            int self = 0;
            for (size_t w = 0; w < mw; ++w) self ^= __builtin_parityll(cj[w]);
            if (self)
                throw std::logic_error(
                    "xdem law: internal: odd phase on W (the file's k vectors admit an odd dependency) "
                    "(unreachable after the header check §3.5(b), AUDIT Cor. 1.2(ii))");
            for (size_t k = 0; k < nb; ++k) {
                uint64_t* bk = &S.basis[k * mw];
                if ((bk[p / 64] >> (p % 64)) & 1ull)
                    for (size_t w = 0; w < mw; ++w) bk[w] ^= cj[w];
            }
            S.basis.insert(S.basis.end(), cj, cj + mw);
            S.bpm[p / 64] |= 1ull << (p % 64);
            S.brow[p] = (int)nb++;
        }
    }
    for (size_t w = 0; w < nw; ++w) {
        if (S.lo[w] & ~S.pm[w])
            throw std::logic_error(
                "xdem law: internal: odd phase on W (the file's k vectors admit an odd dependency) "
                "(unreachable after the header check §3.5(b), AUDIT Cor. 1.2(ii))");
        S.off[w] ^= (S.hi[w] ^ S.bb[w]) & ~S.pm[w];
    }
    reduce(S.off.data());
    // descending pivot order
    S.ord.resize(nc);
    for (size_t i = 0; i < nc; ++i) S.ord[i] = i;
    std::sort(S.ord.begin(), S.ord.end(), [&](size_t x, size_t y) { return S.piv[x] > S.piv[y]; });
    S.coins.resize(nc * nw);
    for (size_t i = 0; i < nc; ++i) {
        const uint64_t* ci = &S.rows[(size_t)S.crow[S.ord[i]] * nw];
        std::copy(ci, ci + nw, &S.coins[i * nw]);
    }
    S.rank = (int)nc;
}

void law_into(const File& F, const Composed& c, LawScratch& S) {
    AxisView v;
    v.base = F.axes.data();
    v.nbase = F.axes.size();
    law_into(F.D, F.O, F.r, v, c, S);
}

Law law(const File& F, const Composed& c) {
    LawScratch S;
    law_into(F, c, S);
    const size_t nw = words_for((long long)F.D + F.O);
    Law L;
    L.offset.w = std::move(S.off);
    L.coins.resize((size_t)S.rank);
    for (size_t i = 0; i < L.coins.size(); ++i)
        L.coins[i].w.assign(S.coins.begin() + (long)(i * nw), S.coins.begin() + (long)((i + 1) * nw));
    return L;
}

std::vector<int> late_axes(const File& F) {
    std::vector<uint8_t> seen(F.axes.size(), 0);
    for (const Rot& x : F.late) seen[(size_t)x.axis] = 1;
    std::vector<int> out;
    for (size_t a = 0; a < seen.size(); ++a)
        if (seen[a]) out.push_back((int)a);
    return out;
}

std::pair<bool, std::string> r2b_available(const File& F) {
    // src_line may be empty on a programmatically built File (the sampler's p-range refusal allows that too): read it
    // only in bounds, and only for the reason text
    auto where = [&](size_t i) {
        return "line " + std::to_string(i < F.src_line.size() ? F.src_line[i] : 0) + " (index \xe2\x89\xa5 tc) ";
    };
    for (size_t i = (size_t)F.tc; i < F.num_lines(); ++i) {
        if (F.flip_off[i] < F.flip_off[i + 1] && F.flip_cols[F.flip_off[i]] < F.D)   // ascending: detectors first
            return {false, where(i) + "flips detector D" + std::to_string(F.flip_cols[F.flip_off[i]])};
        if (F.rot_off[i] < F.rot_off[i + 1] || F.late_off[i] < F.late_off[i + 1])
            return {false, where(i) + "carries a rotation"};
    }
    for (int a : late_axes(F)) {
        const Bits& img = F.axes[(size_t)a].img;
        for (size_t w = 0; w < img.w.size(); ++w)
            if (img.w[w]) {
                const long long j = (long long)(w * 64) + __builtin_ctzll(img.w[w]);
                if (j < F.D)
                    return {false, "late axis Q" + std::to_string(a) + " has detector D" + std::to_string(j) +
                                       " in its img"};
                break;
            }
    }
    return {true, ""};
}

int invisible_residues(const File& F) {
    const size_t nw = words_for((long long)F.D + F.O), dw = words_for(F.D);
    std::vector<uint8_t> in(F.axes.size(), 0);
    for (const Rot& x : F.rot) in[(size_t)x.axis] = 1;
    std::vector<std::vector<uint64_t>> full, det;
    for (size_t a = 0; a < in.size(); ++a) {
        if (!in[a]) continue;
        full.push_back(F.axes[a].img.w);
        std::vector<uint64_t> d(F.axes[a].img.w.begin(), F.axes[a].img.w.begin() + (long)dw);
        if (F.D & 63) d[dw - 1] &= (1ull << (F.D & 63)) - 1;
        det.push_back(std::move(d));
    }
    return (int)rank_of(std::move(full), nw) - (int)rank_of(std::move(det), dw);
}

namespace {
using Vec = std::vector<uint64_t>;
inline bool bit_of(const Vec& v, size_t j) { return (v[j >> 6] >> (j & 63)) & 1; }
inline void xor_into(Vec& a, const Vec& b) { for (size_t w = 0; w < a.size(); ++w) a[w] ^= b[w]; }
// The lowest set bit of v & m, or -1.
long low_masked(const Vec& v, const Vec& m) {
    for (size_t w = 0; w < v.size(); ++w)
        if (const uint64_t x = v[w] & m[w]) return (long)(w * 64 + (size_t)__builtin_ctzll(x));
    return -1;
}
// Echelon form of `rows` with pivots inside the column mask m: P = (pivot, row) in insertion order, each row zero on
// the earlier pivots (so reducing a vector by P in order clears every pivot column); K = the nonzero rows that reduce
// to zero on m. span(rows) = span(P rows) + span(K), and span(K) = the elements of span(rows) vanishing on m.
void split_on(const std::vector<Vec>& rows, const Vec& m, std::vector<std::pair<long, Vec>>& P, std::vector<Vec>& K) {
    P.clear();
    K.clear();
    for (Vec v : rows) {
        for (const auto& [c, b] : P)
            if (bit_of(v, (size_t)c)) xor_into(v, b);
        const long c = low_masked(v, m);
        if (c >= 0) P.push_back({c, std::move(v)});
        else {
            bool nz = false;
            for (uint64_t x : v) nz |= x != 0;
            if (nz) K.push_back(std::move(v));
        }
    }
}
void reduce_by(Vec& v, const std::vector<std::pair<long, Vec>>& P) {
    for (const auto& [c, b] : P)
        if (bit_of(v, (size_t)c)) xor_into(v, b);
}
bool any_masked(const Vec& v, const Vec& m) {
    for (size_t w = 0; w < v.size(); ++w)
        if (v[w] & m[w]) return true;
    return false;
}
}  // namespace

LawSummary law_summary(int D, int O, const Bits& offset, const std::vector<Bits>& coins,
                       const std::vector<uint8_t>& mask) {
    const size_t n = (size_t)D + (size_t)O, W = words_for((long long)n);
    if (offset.w.size() != W || mask.size() != (size_t)D)
        throw std::invalid_argument("xdem law_summary: offset / mask size mismatch");
    LawSummary S;
    // The canonical law: coins RREF with descending pivot (highest column), the offset reduced modulo them.
    std::vector<std::pair<long, Vec>> R;              // (pivot, row), fully reduced
    for (const Bits& cb : coins) {
        if (cb.w.size() != W) throw std::invalid_argument("xdem law_summary: coin size mismatch");
        Vec v = cb.w;
        for (const auto& [c, b] : R)
            if (bit_of(v, (size_t)c)) xor_into(v, b);
        long h = -1;
        for (size_t w = W; w-- > 0;)
            if (v[w]) { h = (long)(w * 64 + 63 - (size_t)__builtin_clzll(v[w])); break; }
        if (h < 0) continue;
        for (auto& [c, b] : R)
            if (bit_of(b, (size_t)h)) xor_into(b, v);
        R.push_back({h, std::move(v)});
    }
    std::sort(R.begin(), R.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    Vec off = offset.w;
    reduce_by(off, R);
    S.offset.w = off;
    std::vector<Vec> basis;
    for (auto& [c, b] : R) { S.coins.push_back(Bits{b}); basis.push_back(b); }
    // Acceptance: eliminate on the masked detectors.
    Vec M(W, 0), Om(W, 0);
    for (int d = 0; d < D; ++d)
        if (mask[(size_t)d]) M[(size_t)d >> 6] |= 1ull << (d & 63);
    for (size_t j = (size_t)D; j < n; ++j) Om[j >> 6] |= 1ull << (j & 63);
    std::vector<std::pair<long, Vec>> P;
    std::vector<Vec> K;
    split_on(basis, M, P, K);
    Vec x = off;
    reduce_by(x, P);
    S.obs_one.assign((size_t)O, std::nan(""));
    if (any_masked(x, M)) {                           // no coin combination zeroes the masked detectors
        S.accept = 0.0;
        S.obs_all_zero = std::nan("");
        return S;
    }
    S.accept = std::ldexp(1.0, -(int)P.size());
    // Given acceptance: uniform on x + span(K) (K vanishes on M, x is an accepted outcome).
    Vec anyK(W, 0);
    for (const Vec& k : K)
        for (size_t w = 0; w < W; ++w) anyK[w] |= k[w];
    for (int o = 0; o < O; ++o) {
        const size_t j = (size_t)D + (size_t)o;
        S.obs_one[(size_t)o] = bit_of(anyK, j) ? 0.5 : (bit_of(x, j) ? 1.0 : 0.0);
    }
    std::vector<std::pair<long, Vec>> P2;
    std::vector<Vec> K2;
    split_on(K, Om, P2, K2);
    Vec y = x;
    reduce_by(y, P2);
    S.obs_all_zero = any_masked(y, Om) ? 0.0 : std::ldexp(1.0, -(int)P2.size());
    return S;
}

}  // namespace qeccore::xdem
