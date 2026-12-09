// xdem_file.hpp — the xdem reader (SPEC §3), the canonical emitter, the composite (§1.2) and the law (§1.3).
//
// Readout qubits: detector d = bit d, observable o = bit D+o (D+O columns, multiword). An axis is the signed Z-string
// (-1)^b Z[img | kappa | sigma] on the readout, gauge and hidden-syndrome qubits. A line's composite with others is
// the cocycle of §1.2 (each later rotation about a is negated once per earlier line whose x field holds a); its law
// is the stabilizer law of §1.3 (offset + coins). Every refusal of the reader is an XdemFileError whose message
// starts "xdem: line <n>: " (n = 1-based text line).
#pragma once
#include <cstdint>
#include <iosfwd>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "qeccore/visibility.hpp"

namespace qeccore::xdem {

struct QECCORE_SHARED_TYPE XdemFileError : std::runtime_error {             // every reader refusal; the binding maps it to XtimXdemError
    explicit XdemFileError(const std::string& m) : std::runtime_error(m) {}
};
// A sampler storage limit (2^31 - 1 error lines, 2^32 - 1 flip entries or extended-record words), refused by name: an
// XdemFileError (XtimXdemError). The streaming loader does not re-read such a file with parse() (it is huge).
struct QECCORE_SHARED_TYPE XdemLimitError : XdemFileError {
    explicit XdemLimitError(const std::string& m) : XdemFileError(m) {}
};
// An allocation failed while reading a file or building its sampler (std::bad_alloc from sizes the file declares or
// implies: a header's counts, a large target index, a repeat count). No size cap: the failure itself is reported,
// naming the sizes. The binding maps it to xtim.XtimCapacityError (a MemoryError).
struct QECCORE_SHARED_TYPE XdemCapacityError : std::runtime_error {
    explicit XdemCapacityError(const std::string& m) : std::runtime_error(m) {}
};

struct Bits { std::vector<uint64_t> w; };                // D+O columns: detector d = bit d, observable o = bit D+o
inline size_t words_for(long long ncols) { return (size_t)((ncols + 63) / 64); }
std::string to_hex(const Bits& b);                       // lower-case hex, "0" when zero (the test API's encoding)

struct Rot { int32_t axis; uint8_t e; };                 // a file holds e = 1 (+Q) or 3 (-Q)

struct Axis {
    Bits img;                                            // readout part of Phi(a)
    std::vector<uint64_t> k;                             // kappa: gauge-qubit bits (r bits)
    std::vector<int32_t> hidden;                         // sigma: hidden-syndrome qubit ids, ascending
    int b = 0;                                           // bhat (sign -)
};

// Read-only view of the axes a law runs over: the file's axes, then `extra` (K's strings, SPEC §4.3 step 6).
// kbase (optional, nbase entries): kappa of the base axes in another gauge basis, read in place of base[a].k (the
// sampler's general path, XdemSampler::build_law_axes); the extra axes always use their own k.
struct AxisView {
    const Axis* base = nullptr; size_t nbase = 0;
    const Axis* extra = nullptr; size_t nextra = 0;
    const std::vector<uint64_t>* kbase = nullptr;
    size_t size() const { return nbase + nextra; }
    const Axis& operator[](size_t a) const { return a < nbase ? base[a] : extra[a - nbase]; }
    const std::vector<uint64_t>& kappa(size_t a) const {
        return a < nbase ? (kbase ? kbase[a] : base[a].k) : extra[a - nbase].k;
    }
};

struct File {
    bool extended = false;                               // the xdem header was present
    int D = 0, O = 0, r = 0, m = 0;
    int64_t tc = 0;                                      // first late line; a conventional DEM: num_lines()
    std::vector<Axis> axes;
    std::vector<double> p;                               // per error line, file order (repeat unrolled)
    std::vector<uint64_t> flip_off; std::vector<int32_t> flip_cols;   // CSR; ascending, distinct (mod-2 reduced)
    std::vector<uint64_t> tau_off;  std::vector<int32_t> tau_ax;      // CSR; ascending
    std::vector<uint64_t> rot_off;  std::vector<Rot> rot;             // E^<; ascending axis
    std::vector<uint64_t> late_off; std::vector<Rot> late;            // E^>; ascending axis
    std::vector<int32_t> src_line;                       // 1-based text line of each error line (messages)
    size_t num_lines() const { return p.size(); }
};

inline constexpr long long kMaxColumns = (1LL << 31) - 1;   // D + O bound (int32 column index), refused by name

// throws XdemFileError (SPEC §3.5). `threads` (>= 1, default 1): the parse runs on the calling thread only unless the
// caller asks for more (owner rule: no unrequested threads); threads > 1 splits a body of 256 KiB or more into
// `threads` newline-aligned chunks parsed concurrently. The result never depends on `threads`.
File parse(const std::string& text, int threads = 1);
// Callback sink for single-pass streaming .xdem v1 parsing (used by XdemSampler::from_file_sampler_only /
// from_stream_sampler_only to avoid holding the raw text and intermediate File line arrays in memory).
struct XdemStreamSink {
    virtual ~XdemStreamSink() = default;
    virtual void on_axes(int D, int O, int r, int m, int64_t tc, std::vector<Axis> axes) = 0;
    virtual void on_error(int lineno, double p, const int32_t* flips, size_t nflips, const int32_t* tau, size_t ntau,
                          const Rot* rot, size_t nrot, const Rot* late, size_t nlate) = 0;
};
// Stream-parse an .xdem v1 stream line-by-line into `sink`. It is a second implementation of parse()'s grammar and
// §3.5 checks (tests/test_xdem_file.py::test_streaming_loader_refuses_as_parse runs both over the refusal list), in
// its own order: on an input with several faults it can name another line or cause than parse()
// (and it has no dc-DEM v1 recognition pass). XdemSampler::from_stream_sampler_only therefore re-reads a refused
// input with parse() and reports parse()'s refusal. Returns true if an .xdem v1 stream without repeat blocks was consumed; returns false if the first non-empty line
// is not an `xdem` header or a repeat block is encountered (caller falls back to parse()).
bool parse_xdem_v1_stream(std::istream& in, XdemStreamSink& sink);
// Parsed .xdem v1 header + finalized axes + operator-check matrix, stopped right at the first non-axis body line
// (used by XdemSampler::from_file_sampler_only's parallel chunked dense loader). Returns false on any non-xdem input
// or construct/fault requiring the sequential streaming loader / full parse().
// lines_read: the text lines read before first_body_line (the header, axis, blank and comment lines; for the out-of-
// memory text's line number). Out of memory: XdemCapacityError with the streaming parser's "reading the file" text.
struct XdemV1Header {
    int D = 0, O = 0, r = 0, m = 0;
    int64_t tc = 0;
    std::vector<Axis> axes;
    size_t op_kw = 0;
    std::vector<uint64_t> op_member;
    std::string first_body_line;
    int lines_read = 0;
};
bool parse_xdem_v1_header(std::istream& in, XdemV1Header& out);
// The canonical-spacing rule of an extended line's body (the text after leading whitespace, up to a comment): the
// first fault scanning left to right, a tab (kSpacingTab) or a space followed by a space (kSpacingDouble), then a
// trailing space (kSpacingTrailing); kSpacingOk if none. One rule for parse() (Reader::canonical_spacing), the
// streaming parser (check_spacing) and the parallel loader's chunk parser (fix round 1, review I2);
// spacing_refuse_text names a fault as the two refusing readers do.
enum : int { kSpacingOk = 0, kSpacingTab = 1, kSpacingDouble = 2, kSpacingTrailing = 3 };
int spacing_fault(const char* b, size_t n) noexcept;
const char* spacing_refuse_text(int fault) noexcept;
// XOR op_member[tau[i] * op_kw .. +op_kw) into acc[0..op_kw) (zeroed on entry) using SIMD (NEON / SSE2 / AVX2).
// Returns true iff any word of acc is nonzero (the tau field fails the §3.5(c) operator check).
bool op_member_xor_nonzero(const uint64_t* op_member, size_t op_kw, const int32_t* tau, size_t ntau,
                           uint64_t* acc) noexcept;
std::string emit(const File& F);                         // canonical text of an extended File (writer; fixed point)

struct Composed {
    Bits flip;                                           // f
    std::vector<uint64_t> tau;                           // tau, (A + 63) / 64 words
    std::vector<std::pair<int, int>> eta;                // (axis, eta mod 4), nonzero, ascending axis
};
Composed compose(const File& F, const std::vector<int>& ids);   // any order; sorted; pairs cancel (§1.2)

struct Law { Bits offset; std::vector<Bits> coins; };   // offset reduced mod coins; coins RREF, descending pivot

// law_into's results in reusable flat buffers (the sampler's per-miss path; law() wraps it): off (D+O words, reduced
// modulo the coins), rank, coins (rank rows of words_for(D+O) words, descending pivot). The other members are
// scratch.
struct LawScratch {
    std::vector<uint64_t> off, coins;
    int rank = 0;
    std::vector<int> odd, oddE, piv, crow, prow, brow;
    std::vector<uint64_t> rows, cols, basis, lo, hi, bb, pm, bpm, u;
    std::vector<size_t> ord;
};
void law_into(int D, int O, int r, const AxisView& ax, const Composed& c, LawScratch& S);
void law_into(const File& F, const Composed& c, LawScratch& S);   // AxisView{F.axes}, no extra
Law law(const File& F, const Composed& c);

// The law of one composite, conditioned on a detector mask (XdemSampler.law, docs/xdem.md §3.1). In: the law
// (offset, any spanning set of the coin span; File bit layout) and mask (D bytes, nonzero = post-selected detector).
// The outcome is uniform on offset + span(coins). Out:
//   offset, coins: the law in canonical form (coins RREF, descending pivot; offset reduced modulo them);
//   accept = Pr(every masked detector is 0) = 2^-rank(coins on M) if offset on M lies in that span, else 0;
//   obs_one[k] = Pr(L_k = 1 | accepted), obs_all_zero = Pr(every observable is 0 | accepted) (NaN when accept = 0).
// Given acceptance the outcome is uniform on x + span(K), x one accepted outcome and K the coin combinations that
// vanish on M; both conditionals are read from that affine space (eliminations restricted to the masked detectors and
// to the observables, whatever the coins' own pivots are), never from the coins' pivot columns.
struct LawSummary {
    Bits offset;
    std::vector<Bits> coins;
    double accept = 1.0;
    std::vector<double> obs_one;
    double obs_all_zero = 1.0;
};
LawSummary law_summary(int D, int O, const Bits& offset, const std::vector<Bits>& coins,
                       const std::vector<uint8_t>& mask);

// The file-level facts the sampler and Python expose (SPEC §4.4, §4.6).
std::vector<int> late_axes(const File& F);               // axes with a nonzero late exponent on some line
std::pair<bool, std::string> r2b_available(const File& F);   // (ok, reason naming the first offending line / axis)
int invisible_residues(const File& F);                   // rank img[A1] - rank img[A1]|_D, A1 = axes in some rot field
}  // namespace qeccore::xdem
