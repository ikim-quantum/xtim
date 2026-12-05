// resolve_all_feedback_sources (one forward pass, used by the coherentizer's pass 1 and by
// compile_exact_branch_program in run_stim.cpp) must equal resolve_feedback_source (two O(L) scans per feedback op, kept as the
// oracle) entry for entry, on every ControlledPauli of a circuit.
//
//   1. Random small circuits: mixed measurement bases, `!` inversion, noisy readout M(p), MR, MPP /
//      MZZ, resets, noise, Clifford + T gates, reused controls (gates / resets / feedback on the
//      control between its measurement and the feedback), feedback onto its own control,
//      CX/CY/CZ rec[-k] with random k.
//   2. Unresolved records: the same circuits with a feedback's control_rec_offset forced out of
//      range on either side (acausal: record index < 0; future: offset <= 0).
//   3. Extended random circuits (the review's differential fuzzer, ported): REPEAT blocks with
//      feedback inside and across them, multi-pair feedback lines (`CX rec[-1] 0 rec[-2] 1`), mixed
//      gate + feedback lines (`CX 0 1 rec[-1] 2`), MPAD, MXX / MYY / MPP, 2-qubit noise, E /
//      ELSE_CORRELATED_ERROR, IF blocks, CCZ / CS / CH, `XCZ q rec[-1]`, lookback to exactly the
//      first record, plus random control_rec_offset rewrites (zero, negative, huge, acausal).
//   4. Every .stim under the directories given on the command line (repo examples and test data)
//      that parses and carries feedback.
// Non-vacuity: resolved, unresolved, idle and non-idle entries are each required to occur, and in
// (3) every corner-case construct above is required to occur.
#include "check.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "qeccore/circuit_ir.hpp"
#include "qeccore/coherentize_feedback.hpp"
#include "qeccore/stim_parse.hpp"

using namespace qeccore;

namespace {

struct Tally {
    long cps = 0, resolved = 0, unresolved = 0, idle = 0, non_idle = 0, mismatches = 0;
};

bool same(const FeedbackSource& a, const FeedbackSource& b) {
    return a.resolved == b.resolved && a.measure_stream_index == b.measure_stream_index &&
           a.control_qubit == b.control_qubit && a.basis == b.basis && a.invert == b.invert &&
           a.readout_flip_p == b.readout_flip_p && a.idle == b.idle;
}

void compare(const Circuit& c, Tally& t, const std::string& where) {
    const std::vector<FeedbackSource> all = resolve_all_feedback_sources(c);
    size_t k = 0;
    for (int i = 0; i < (int)c.stream.size(); ++i) {
        if (c.stream[(size_t)i].kind != Instr::Kind::ControlledPauli) continue;
        const FeedbackSource a = resolve_feedback_source(c, i);
        ++t.cps;
        if (k >= all.size()) { ++t.mismatches; continue; }
        const FeedbackSource& b = all[k++];
        if (a.resolved) ++t.resolved; else ++t.unresolved;
        if (a.resolved) { if (a.idle) ++t.idle; else ++t.non_idle; }
        if (!same(a, b)) {
            if (t.mismatches < 5)
                std::fprintf(stderr, "mismatch at %s stream index %d\n", where.c_str(), i);
            ++t.mismatches;
        }
    }
    if (k != all.size()) ++t.mismatches;
}

struct Gen {
    std::mt19937_64 rng;
    explicit Gen(uint64_t seed) : rng(seed) {}
    int below(int n) { return (int)(rng() % (uint64_t)n); }
};

// One random circuit on n qubits as Stim text; *n_meas = number of records it produces.
std::string random_circuit(Gen& g, int n, int len) {
    std::ostringstream o;
    int meas = 0;
    auto q = [&] { return g.below(n); };
    auto pair = [&](int& a, int& b) { a = q(); do { b = q(); } while (b == a); };
    for (int s = 0; s < len; ++s) {
        const int r = g.below(100);
        int a, b;
        if (r < 8) {
            const char* rs[] = {"R", "RX", "RY"};
            o << rs[g.below(3)] << " " << q() << "\n";
        } else if (r < 22) {
            const char* gs[] = {"H", "S", "SQRT_X", "X", "Z", "S_DAG"};
            o << gs[g.below(6)] << " " << q() << "\n";
        } else if (r < 25) {
            o << "T " << q() << "\n";
        } else if (r < 33 && n >= 2) {
            const char* gs[] = {"CX", "CZ", "CY"};
            pair(a, b);
            o << gs[g.below(3)] << " " << a << " " << b << "\n";
        } else if (r < 38) {
            const char* ns[] = {"X_ERROR(0.1)", "Z_ERROR(0.05)", "DEPOLARIZE1(0.02)"};
            o << ns[g.below(3)] << " " << q() << "\n";
        } else if (r < 55) {
            const char* ms[] = {"M", "MX", "MY"};
            o << ms[g.below(3)];
            if (g.below(3) == 0) o << "(0.125)";
            o << " " << (g.below(4) == 0 ? "!" : "") << q() << "\n";
            ++meas;
        } else if (r < 59) {
            o << "MR " << q() << "\n";
            ++meas;
        } else if (r < 62 && n >= 2) {
            pair(a, b);
            if (g.below(2)) o << "MZZ " << a << " " << b << "\n";
            else o << "MPP X" << a << "*Z" << b << "\n";
            ++meas;
        } else if (meas > 0) {
            const char* fs[] = {"CX", "CY", "CZ"};
            // Mostly recent records; sometimes deep lookback (up to every record so far).
            const int k = g.below(3) ? 1 + g.below(std::min(meas, 3)) : 1 + g.below(meas);
            o << fs[g.below(3)] << " rec[-" << k << "] " << q() << "\n";
        }
    }
    return o.str();
}

// The same circuit with ControlledPauli number `which` (stream order) forced unresolvable.
Circuit with_unresolved(const Circuit& c, int which, bool acausal) {
    Circuit u = c;
    int ord = 0, meas_before = 0;
    for (Instr& ins : u.stream) {
        if (ins.kind == Instr::Kind::Measure) ++meas_before;
        if (ins.kind != Instr::Kind::ControlledPauli) continue;
        if (ord++ != which) continue;
        ins.control_rec_offset = acausal ? meas_before + 1 + (which % 3) : -(which % 2);
        break;
    }
    return u;
}

void test_random() {
    Tally t;
    long circuits = 0, unparsed = 0;
    Gen g(0x5eedfeedULL);
    for (int it = 0; it < 3000; ++it) {
        const int n = 1 + g.below(6);
        const int len = 4 + g.below(60);
        const std::string txt = random_circuit(g, n, len);
        ParsedStim p = parse_stim_circuit(txt);
        if (!p.ok()) { ++unparsed; continue; }
        ++circuits;
        compare(p.circuit, t, "random#" + std::to_string(it));
        int ncp = 0;
        for (const Instr& ins : p.circuit.stream)
            if (ins.kind == Instr::Kind::ControlledPauli) ++ncp;
        if (ncp > 0) {
            compare(with_unresolved(p.circuit, it % ncp, true), t, "acausal#" + std::to_string(it));
            compare(with_unresolved(p.circuit, it % ncp, false), t, "future#" + std::to_string(it));
        }
    }
    std::printf("random: circuits=%ld unparsed=%ld cps=%ld resolved=%ld unresolved=%ld idle=%ld "
                "non_idle=%ld mismatches=%ld\n",
                circuits, unparsed, t.cps, t.resolved, t.unresolved, t.idle, t.non_idle,
                t.mismatches);
    CHECK(circuits >= 2500);
    CHECK(t.cps >= 10000);
    CHECK(t.unresolved >= 1000);
    CHECK(t.idle >= 1000);
    CHECK(t.non_idle >= 1000);
    CHECK_EQ(t.mismatches, 0L);
}

// ---- (3) extended generator, ported from the review's fuzzer -------------------------------
struct ExtTally {
    long repeat = 0, multi = 0, mixed = 0, ifb = 0, lookfirst = 0, xcz = 0, mpad = 0, corr = 0, nonclif = 0;
};

// `meas` counts records produced so far in unrolled order (a REPEAT body's records times reps).
void ext_body(Gen& g, std::ostringstream& o, int n, int len, int& meas, int depth, ExtTally& x) {
    auto q = [&] { return g.below(n); };
    for (int s = 0; s < len; ++s) {
        const int r = g.below(130);
        int a = q(), b = q();
        if (n >= 2) while (b == a) b = q();
        if (r < 6) {
            const char* rs[] = {"R", "RX", "RY"};
            o << rs[g.below(3)] << " " << a << "\n";
        } else if (r < 16) {
            const char* gs[] = {"H", "S", "SQRT_X", "X", "Y", "Z", "S_DAG", "SQRT_Y", "H_YZ"};
            o << gs[g.below(9)] << " " << a << (g.below(3) == 0 && n >= 2 ? " " + std::to_string(b) : "") << "\n";
        } else if (r < 19) {
            const char* gs[] = {"T", "T_DAG"};
            o << gs[g.below(2)] << " " << a << "\n";
        } else if (r < 21 && n >= 2) {
            const char* gs[] = {"CS", "CH", "CS_DAG"};
            o << gs[g.below(3)] << " " << a << " " << b << "\n";
            ++x.nonclif;
        } else if (r < 22 && n >= 3) {
            int c = q();
            while (c == a || c == b) c = q();
            o << "CCZ " << a << " " << b << " " << c << "\n";
            ++x.nonclif;
        } else if (r < 28 && n >= 2) {
            const char* gs[] = {"CX", "CZ", "CY", "SWAP", "ISWAP", "CXSWAP", "XCZ", "YCZ"};
            o << gs[g.below(8)] << " " << a << " " << b << "\n";
        } else if (r < 34) {
            const char* ns[] = {"X_ERROR(0.1)", "Z_ERROR(0.05)", "Y_ERROR(0.03)", "DEPOLARIZE1(0.02)",
                                "PAULI_CHANNEL_1(0.01,0.02,0.03)"};
            o << ns[g.below(5)] << " " << a << "\n";
        } else if (r < 37 && n >= 2) {
            const char* ns[] = {"DEPOLARIZE2(0.02)", "PAULI_CHANNEL_2(0.01,0,0,0,0,0,0,0,0,0,0,0,0,0,0.02)"};
            o << ns[g.below(2)] << " " << a << " " << b << "\n";
        } else if (r < 39 && n >= 2) {
            o << "E(0.1) X" << a << " Z" << b << "\n";
            if (g.below(2)) o << "ELSE_CORRELATED_ERROR(0.2) Y" << a << "\n";
            ++x.corr;
        } else if (r < 41) {
            o << "TICK\n";
        } else if (r < 43 && meas > 0) {
            o << "DETECTOR rec[-" << 1 + g.below(meas) << "]\n";
        } else if (r < 44 && meas > 0) {
            o << "OBSERVABLE_INCLUDE(0) rec[-" << 1 + g.below(meas) << "]\n";
        } else if (r < 45) {
            o << "I " << a << "\n";
        } else if (r < 46) {
            o << "I_ERROR(0.1) " << a << "\n";
        } else if (r < 60) {
            const char* ms[] = {"M", "MX", "MY", "MZ"};
            o << ms[g.below(4)];
            if (g.below(3) == 0) o << "(0.125)";
            const int cnt = 1 + (g.below(3) == 0 ? g.below(3) : 0);
            for (int j = 0; j < cnt; ++j) { o << " " << (g.below(4) == 0 ? "!" : "") << q(); ++meas; }
            o << "\n";
        } else if (r < 64) {
            const char* ms[] = {"MR", "MRX", "MRY"};
            o << ms[g.below(3)] << " " << a << "\n";
            ++meas;
        } else if (r < 68 && n >= 2) {
            const int pick = g.below(4);
            if (pick == 0) { o << "MZZ " << a << " " << b << "\n"; ++meas; }
            else if (pick == 1) { o << "MXX " << a << " " << b << "\n"; ++meas; }
            else if (pick == 2) { o << "MPP X" << a << "*Z" << b << " Y" << b << "\n"; meas += 2; }
            else { o << "MYY(0.1) !" << a << " " << b << "\n"; ++meas; }
        } else if (r < 70) {
            const int c = 1 + g.below(3);
            o << "MPAD";
            for (int j = 0; j < c; ++j) o << " " << g.below(2);
            o << "\n";
            meas += c;
            ++x.mpad;
        } else if (r < 72 && n >= 2) {
            o << "SPP X" << a << "*Z" << b << "\n";
        } else if (r < 75 && depth < 3 && len > 3) {
            ++x.repeat;
            const int reps = 1 + g.below(4);
            o << "REPEAT " << reps << " {\n";
            const int m0 = meas;
            ext_body(g, o, n, 1 + g.below(10), meas, depth + 1, x);
            o << "}\n";
            meas = m0 + (meas - m0) * reps;
        } else if (meas > 0) {
            const char* fs[] = {"CX", "CY", "CZ"};
            const int npairs = g.below(3) == 0 ? 2 + g.below(3) : 1;
            if (npairs > 1) ++x.multi;
            o << fs[g.below(3)];
            for (int j = 0; j < npairs; ++j) {
                if (g.below(10) < 2 && n >= 2) {   // a plain gate pair on the same line
                    int u = q(), v = q();
                    while (v == u) v = q();
                    o << " " << u << " " << v;
                    ++x.mixed;
                    continue;
                }
                const int mode = g.below(5);
                int k;
                if (mode == 0) { k = meas; ++x.lookfirst; }   // exactly the first record
                else if (mode == 1) k = 1 + g.below(meas);
                else k = 1 + g.below(std::min(meas, 3));
                o << " rec[-" << k << "] " << q();
            }
            o << "\n";
            if (g.below(8) == 0) { o << "XCZ " << q() << " rec[-1]\n"; ++x.xcz; }
        }
    }
}

void test_random_extended() {
    Tally t;
    ExtTally x;
    long circuits = 0, unparsed = 0;
    Gen g(12345);
    for (int it = 0; it < 4000; ++it) {
        const int n = 1 + g.below(7);
        int meas = 0;
        std::ostringstream o;
        const bool use_if = g.below(6) == 0;
        if (use_if) o << "INPUT_BITS dec 2\n";
        ext_body(g, o, n, 4 + g.below(50), meas, 0, x);
        if (use_if) {
            o << "IF dec[" << g.below(2) << "] {\n";
            ext_body(g, o, n, 1 + g.below(8), meas, 3, x);
            o << "}\n";
            ext_body(g, o, n, 1 + g.below(8), meas, 3, x);
        }
        const std::string txt = o.str();
        ParsedStim p = parse_stim_circuit(txt);
        if (!p.ok()) { ++unparsed; continue; }
        ++circuits;
        if (use_if) ++x.ifb;
        compare(p.circuit, t, "ext#" + std::to_string(it));
        // Random record offsets on the IR: zero, negative, huge, acausal, unchanged.
        Circuit u = p.circuit;
        for (Instr& ins : u.stream) {
            if (ins.kind != Instr::Kind::ControlledPauli || g.below(4) != 0) continue;
            const int m = g.below(5);
            ins.control_rec_offset = m == 0 ? 0 : m == 1 ? -g.below(5) : m == 2 ? 1000000
                                   : m == 3 ? 1 + g.below(200) : ins.control_rec_offset;
        }
        compare(u, t, "ext-offsets#" + std::to_string(it));
    }
    std::printf("extended: circuits=%ld unparsed=%ld cps=%ld resolved=%ld unresolved=%ld idle=%ld "
                "non_idle=%ld repeat=%ld multi=%ld mixed=%ld if=%ld lookfirst=%ld xcz=%ld mpad=%ld "
                "corr=%ld nonclifford=%ld mismatches=%ld\n",
                circuits, unparsed, t.cps, t.resolved, t.unresolved, t.idle, t.non_idle, x.repeat,
                x.multi, x.mixed, x.ifb, x.lookfirst, x.xcz, x.mpad, x.corr, x.nonclif, t.mismatches);
    CHECK(circuits >= 3000);
    CHECK(t.cps >= 10000);
    CHECK(t.unresolved >= 1000);
    CHECK(t.idle >= 1000);
    CHECK(t.non_idle >= 1000);
    CHECK(x.repeat >= 100 && x.multi >= 100 && x.mixed >= 100 && x.ifb >= 100);
    CHECK(x.lookfirst >= 100 && x.xcz >= 100 && x.mpad >= 100 && x.corr >= 100 && x.nonclif >= 100);
    CHECK_EQ(t.mismatches, 0L);
}

void test_real(int argc, char** argv) {
    Tally t;
    long files = 0;
    for (int a = 1; a < argc; ++a) {
        for (const auto& e : std::filesystem::recursive_directory_iterator(argv[a])) {
            if (!e.is_regular_file() || e.path().extension() != ".stim") continue;
            std::ifstream in(e.path());
            std::stringstream ss;
            ss << in.rdbuf();
            ParsedStim p = parse_stim_circuit(ss.str());
            if (!p.ok()) continue;
            bool any = false;
            for (const Instr& ins : p.circuit.stream)
                if (ins.kind == Instr::Kind::ControlledPauli) { any = true; break; }
            if (!any) continue;
            ++files;
            compare(p.circuit, t, e.path().string());
        }
    }
    std::printf("real: files=%ld cps=%ld idle=%ld non_idle=%ld mismatches=%ld\n", files, t.cps,
                t.idle, t.non_idle, t.mismatches);
    if (argc > 1) {
        CHECK(files >= 10);
        CHECK(t.cps >= 500);
    }
    CHECK_EQ(t.mismatches, 0L);
}

}  // namespace

int main(int argc, char** argv) {
    test_random();
    test_random_extended();
    test_real(argc, argv);
    REPORT();
}
