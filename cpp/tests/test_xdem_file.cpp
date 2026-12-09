// test_xdem_file — the xdem reader, emitter and composite (qeccore/xdem_file.hpp) on the SPEC §3.7 worked file:
//  * parse: D O r m tc A L = 3 2 3 2 3 8 3;
//  * compose({0, 1}): eta empty (the two rotations cancel by the cocycle) and the flip of line 2 (the Y2 line);
//  * emit(parse(text)) == text (the canonical text is a fixed point);
//  * `tc 4` is refused by name, naming the header line;
//  * large_extended_parse: a > 1 MiB extended file parses as with the arena reserve skipped (exact on canonical text).
// Must end main() with REPORT() — see check.hpp.
#include "check.hpp"

#include <cmath>
#include <string>
#include <tuple>
#include <vector>

#include "qeccore/xdem_file.hpp"

using namespace qeccore::xdem;

static const std::string kEx422 =
    "xdem 1 detectors 3 observables 2 gauge 3 hidden 2 tc 3\n"
    "axis Q0 img D0 D1 D2 gauge g0\n"
    "axis Q1 img D1 D2 gauge g1\n"
    "axis Q2 img D0 D1 D2 L0 L1 gauge g2\n"
    "axis Q3 img D1 D2 L0 L1 gauge g0 g1 g2\n"
    "axis Q4 sign - img D0 D1 D2 L0 L1 gauge g2 hidden h0\n"
    "axis Q5 sign - img D1 D2 L0 L1 gauge g0 g1 g2 hidden h0\n"
    "axis Q6 sign - img D0 D1 D2 gauge g0 hidden h1\n"
    "axis Q7 sign - img D1 D2 gauge g1 hidden h1\n"
    "error(0.001) D0 D1 L1 x Q2 Q3 rot -Q2 +Q3\n"
    "error(0.001) D2 L0 x Q2 Q3 rot -Q2 +Q3\n"
    "error(0.001) D0 D1 D2 L0 L1\n";

static bool same_rots(const std::vector<Rot>& a, const std::vector<Rot>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i].axis != b[i].axis || a[i].e != b[i].e) return false;
    return true;
}

static bool same_file(const File& a, const File& b) {
    return a.extended == b.extended && a.D == b.D && a.O == b.O && a.r == b.r && a.m == b.m && a.tc == b.tc &&
           a.axes.size() == b.axes.size() && a.p == b.p && a.src_line == b.src_line && a.flip_off == b.flip_off &&
           a.flip_cols == b.flip_cols && a.tau_off == b.tau_off && a.tau_ax == b.tau_ax && a.rot_off == b.rot_off &&
           same_rots(a.rot, b.rot) && a.late_off == b.late_off && same_rots(a.late, b.late) && emit(a) == emit(b);
}

// The reader's arena pre-count (Reader::run, counted in the repeat-block pass; review M1/M4 of 3c0c55c): an extended
// file over 1 MiB parses to the same File as the same text with an empty `repeat 1 { }` block appended (repeat blocks
// skip the reserve; the block adds no line, so every src_line is unchanged). On canonical text the counts are exact
// (capacity == size); on non-canonical text (ERROR spelling, ^ separators, lowercase targets, cancelling flips, extra
// spaces) they only size the reserve, so only the File equality is required.
static void large_extended_parse() {
    const int D = 4000, O = 3, A = 64;
    std::string head = "xdem 1 detectors " + std::to_string(D) + " observables " + std::to_string(O) + " gauge " +
                       std::to_string(A) + " hidden 0 tc ";
    std::string axes;
    for (int a = 0; a < A; ++a)
        axes += "axis Q" + std::to_string(a) + " img D" + std::to_string(a) + " gauge g" + std::to_string(a) + "\n";
    std::string canon, messy;
    uint64_t s = 12345;
    auto rnd = [&](int n) { s = s * 6364136223846793005ull + 1442695040888963407ull; return (int)((s >> 33) % (uint64_t)n); };
    size_t lines = 0;
    auto axes_field = [&](const char* kw, bool signed_) {   // ascending axes, no repeat
        std::string t = kw;
        for (int a = rnd(4); a < A; a += 1 + rnd(12)) t += std::string(signed_ ? (rnd(2) ? " +Q" : " -Q") : " Q") + std::to_string(a);
        return t;
    };
    while (canon.size() < (1u << 20) + 4096) {
        std::string t = "error(0.0" + std::to_string(1 + rnd(9)) + ")";
        for (int d = rnd(40); d < D; d += 1 + rnd(400)) t += " D" + std::to_string(d);
        if (rnd(3) == 0) t += " L" + std::to_string(rnd(O));
        const int f = rnd(8);   // which of x / rot / late the line carries (bit mask)
        if (f & 1) t += axes_field(" x", false);
        if (f & 2) t += axes_field(" rot", true);
        if (f & 4) t += axes_field(" late", true);
        canon += t + "\n";
        ++lines;
    }
    std::string m;
    m += "ERROR(0.01) D1 D7\n";
    m += "error(0.02) D9 D4 D9 L1\n";            // non-ascending, D9 cancels
    m += "error(0.03)   D2    d3 ^ l0\n";       // extra spaces, lowercase, a separator
    m += "error(0.04) D5 x Q1 Q2 rot +Q1 -Q3 late -Q2\n";
    m += "error(0.05) rot +Q0 late +Q0\n";
    while (messy.size() < (1u << 20) + 4096) messy += m;
    const size_t mlines = messy.size() / m.size() * 5;
    for (const auto& [body, nlines, exact] : {std::make_tuple(&canon, lines, true),
                                               std::make_tuple(&messy, mlines, false)}) {
        const std::string text = head + std::to_string(nlines) + "\n" + axes + *body;
        CHECK(text.size() >= (1u << 20));
        const File F = parse(text);
        const File G = parse(text + "repeat 1 {\n}\n");
        CHECK_EQ(F.num_lines(), nlines);
        CHECK(same_file(F, G));
        if (exact) {
            CHECK_EQ(F.flip_cols.capacity(), F.flip_cols.size());
            CHECK_EQ(F.tau_ax.capacity(), F.tau_ax.size());
            CHECK_EQ(F.rot.capacity(), F.rot.size());
            CHECK_EQ(F.late.capacity(), F.late.size());
            CHECK_EQ(F.p.capacity(), F.p.size());
        }
    }
}

int main() {
    RUN(large_extended_parse);
    const File F = parse(kEx422);
    CHECK(F.extended);
    CHECK_EQ(F.D, 3);
    CHECK_EQ(F.O, 2);
    CHECK_EQ(F.r, 3);
    CHECK_EQ(F.m, 2);
    CHECK_EQ(F.tc, (int64_t)3);
    CHECK_EQ(F.axes.size(), (size_t)8);
    CHECK_EQ(F.num_lines(), (size_t)3);

    const Composed c = compose(F, {0, 1});
    CHECK(c.eta.empty());
    const Composed y = compose(F, {2});
    CHECK(c.flip.w == y.flip.w);
    CHECK_EQ(c.flip.w.size(), (size_t)1);
    CHECK_EQ(c.flip.w[0], (uint64_t)0x1f);   // D0 D1 D2 L0 L1

    CHECK(emit(F) == kEx422);

    bool refused = false;
    std::string msg;
    try {
        std::string t = kEx422;
        t.replace(t.find("tc 3"), 4, "tc 4");
        parse(t);
    } catch (const XdemFileError& e) {
        refused = true;
        msg = e.what();
    }
    CHECK(refused);
    CHECK(msg == "xdem: line 1: tc 4 out of range (the file has 3 error lines)");

    // law_summary (XdemSampler.law) on a non-canonical projection: outcomes uniform on {00, 11} over (D0, L0); the
    // coin's pivot is L0, so D0 is no pivot column, yet Pr(D0 = 0) = 1/2 and then L0 = 0 surely.
    {
        const File G = parse("xdem 1 detectors 1 observables 1 gauge 1 hidden 0 tc 1\n"
                             "axis Q0 img D0 L0 gauge g0\nerror(0.1) rot +Q0\n");
        const Law L = law(G, compose(G, {0}));
        const LawSummary on = law_summary(1, 1, L.offset, L.coins, {1});
        CHECK(on.accept == 0.5);
        CHECK(on.obs_one.size() == 1 && on.obs_one[0] == 0.0);
        CHECK(on.obs_all_zero == 1.0);
        const LawSummary off = law_summary(1, 1, L.offset, L.coins, {0});
        CHECK(off.accept == 1.0 && off.obs_one[0] == 0.5 && off.obs_all_zero == 0.5);
        CHECK(off.coins.size() == 1 && off.coins[0].w[0] == 3u);
        // a flipped detector that no coin reaches: acceptance 0, conditionals NaN
        Bits one{{1u}};
        const LawSummary rej = law_summary(1, 1, one, {}, {1});
        CHECK(rej.accept == 0.0 && std::isnan(rej.obs_one[0]) && std::isnan(rej.obs_all_zero));
    }

    REPORT();
}
