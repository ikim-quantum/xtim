// test_rotation_verify.cpp — lean D1-S1: the ctor's one-time verification of the compact rotation records (decode ==
// fresh recompute, bounds-checked) is a NAMED refusal (setup_error 5 with the text in family_refusal(), which the
// bindings raise), not a stderr line. The test seam g_twirl_rot_rec_test_hook corrupts one record word: a sign word
// (word 0), the token (word 2·TW), the entry count and a channel-entry index. On the same circuit an untouched
// construction serves (setup_error 0) and the records decode (family_rotation_check == (alts, 0)).
// Mutation: drop the family_refusal_ assignment / the check -> RED.
#define REF_COMPILE_NO_MAIN
#include "../apps/ref_compile.cpp"

#include "check.hpp"

#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "qeccore/circuit_ir.hpp"
#include "qeccore/coherentize_feedback.hpp"
#include "qeccore/deferral.hpp"
#include "qeccore/feedback.hpp"
#include "qeccore/normal_form.hpp"
#include "qeccore/normalize.hpp"
#include "qeccore/stim_parse.hpp"
#include "qeccore/twirl_rotation.hpp"
#include "qeccore/twirl_sampler.hpp"
#include "../testapi/twirl_test_access.hpp"

using namespace qeccore;

// T content (CS / T / CCZ), an ANTI extra (the Born observable), several alternatives with S_f != 0
static const char kPairCcz[] =
    "RX 0\nRX 1\nRX 2\nRX 3\nH 1\nX_ERROR(0.3) 3\nDEPOLARIZE1(0.3) 0\nCS 2 0\nX_ERROR(0.3) 2\nZ_ERROR(0.3) 1\nT 3\n"
    "X_ERROR(0.3) 1\nZ_ERROR(0.3) 0\nS 1\nX_ERROR(0.3) 0\nZ_ERROR(0.3) 3\nS 0\nS 2\nX_ERROR(0.3) 0\nCCZ 0 1 2\nMY 1\n"
    "OBSERVABLE_INCLUDE(0) rec[-1]\nR 9\nX_ERROR(0.1) 9\nM 9\nDETECTOR rec[-1]\n";

struct SamplerBundle {
    bool ok = false;
    std::string error;
    Circuit                                     deferred;
    std::vector<std::pair<int, int>>            reads;      // {(int)basis, qubit}
    std::vector<std::vector<int>>               detectors;
    std::vector<std::pair<int, std::vector<int>>> observables; // obs index -> abs meas idxs
    TwirlRecordOptions                          opt;
    std::unique_ptr<FramedSuperposition>        bare;
};

static SamplerBundle compile_bundle(const char* text) {
    SamplerBundle b;
    ParsedStim ps = parse_stim_circuit(text);
    if (!ps.ok()) {
        b.error = "parse failed";
        for (const auto& e : ps.errors)
            b.error += "\n  line " + std::to_string(e.line) + ": " + e.message;
        return b;
    }
    Circuit circ = ps.circuit;
    circ = coherentize_classically_controlled_feedback(circ);
    if (circuit_has_feedback(circ)) circ = strip_feedback(circ);
    NormalizePolicy pol;
    pol.coherentize = true;
    pol.defer = true;
    pol.want_map = true;
    pol.feedback = NormalizePolicy::Feedback::Strip;
    NormalizeResult nr = normalize(circ, pol);
    b.deferred = std::move(nr.normalized);
    // Build reads: {(int)basis, qubit} — mirrors PyTwirlSampler's reads_ construction.
    for (const auto& r : nr.map.terminal_reads)
        b.reads.push_back({(int)r.second, r.first});
    b.detectors = std::move(ps.detectors);
    // Convert observables: map<int, vector<int>> → vector<pair<int, vector<int>>>
    for (const auto& kv : ps.observables)
        b.observables.push_back({kv.first, kv.second});
    // rec_flip / rec_invert from the coherent pre-strip circuit
    for (const auto& ins : nr.coherent.stream)
        if (ins.kind == Instr::Kind::Measure) {
            b.opt.rec_flip.push_back(ins.readout_flip_p);
            b.opt.rec_invert.push_back(ins.invert ? 1 : 0);
        }
    { size_t j = 0;
      for (const auto& ins : b.deferred.stream)
          if (ins.kind == Instr::Kind::Measure) {
              if (j < b.opt.rec_invert.size() && ins.invert) b.opt.rec_invert[j] ^= 1;
              ++j;
          } }
    // decisions (from ps.decisions; empty for our test circuit)
    b.opt.decisions = std::move(ps.decisions);
    b.opt.circuit_channels = true;
    b.opt.selfcheck = 0;
    b.opt.p_factor = 1.0;
    // Build bare state
    BareState bs = build_bare_state(b.deferred);
    if (bs.rejected) {
        b.error = "bare state rejected: " +
                  (bs.reject_reason.empty() ? std::string("unknown cause") : bs.reject_reason);
        return b;
    }
    b.bare = std::make_unique<FramedSuperposition>(FramedSuperposition::from_css(bs.state));
    b.ok = true;
    return b;
}

static int g_hook_calls = 0;

void test_rotation_records_verify_fail_is_a_named_refusal() {
    SamplerBundle bun = compile_bundle(kPairCcz);
    CHECK(bun.ok);
    if (!bun.ok) { std::fprintf(stderr, "compile: %s\n", bun.error.c_str()); return; }
    {   // untouched: served, the model built, every record decodes
        auto s = TwirlRecordSampler::make(*bun.bare, bun.deferred, bun.reads, bun.detectors, bun.observables, 1, bun.opt);
        CHECK_EQ(s->setup_error(), 0);
        const RotationModel& M = TwirlSamplerTestAccess::family_rotation_model(*s);
        CHECK(M.built);
        CHECK(!M.kind2);
        CHECK(M.t > 0);
        CHECK_EQ(M.nx, 1);
        const RotationRecords& R = TwirlSamplerTestAccess::family_rotation_records(*s);
        CHECK(R.num_alts() > 4);
        const auto chk = TwirlSamplerTestAccess::family_rotation_check(*s);
        CHECK_EQ(chk.first, (long)R.num_alts());
        CHECK_EQ(chk.second, 0L);
    }
    // the corruption targets: alt 0's first sign word (word 0) and its token (word 2·TW); the entry count and the
    // first channel-entry index of the first alternative whose frame touches a channel (nz >= 1)
    const auto s0 = TwirlRecordSampler::make(*bun.bare, bun.deferred, bun.reads, bun.detectors, bun.observables, 1, bun.opt);
    const RotationRecords& R0 = TwirlSamplerTestAccess::family_rotation_records(*s0);
    const size_t hdr = (size_t)2 * R0.TW + 2 + (size_t)2 * R0.XR + 1;
    int a1 = -1;
    for (int a = 0; a < R0.num_alts() && a1 < 0; ++a) if (R0.rec[(size_t)R0.off[(size_t)a] + hdr - 1] >= 1) a1 = a;
    CHECK(a1 >= 0);
    if (a1 < 0) return;
    const size_t o1 = R0.off[(size_t)a1];
    const std::pair<size_t, int> targets[4] = {{0, 0}, {(size_t)2 * R0.TW, 0}, {o1 + hdr - 1, a1}, {o1 + hdr, a1}};
    for (const auto& tg : targets) {
        static size_t s_word;
        s_word = tg.first;
        g_twirl_rot_rec_test_hook = [](std::vector<uint32_t>& rec, int chunk) {
            if (chunk != 0) return;                  // every target lives in the first chunk of alternatives
            ++g_hook_calls;
            if (rec.size() > s_word) rec[s_word] ^= 1;
        };
        auto s = TwirlRecordSampler::make(*bun.bare, bun.deferred, bun.reads, bun.detectors, bun.observables, 1, bun.opt);
        g_twirl_rot_rec_test_hook = nullptr;
        CHECK_EQ(s->setup_error(), 5);
        const std::string& w = TwirlSamplerTestAccess::family_refusal(*s);
        CHECK(w.find("twirl_records: ROT RECORD VERIFY FAIL at alt " + std::to_string(tg.second) + ":") != std::string::npos);
        CHECK(w.find("(engine bug)") != std::string::npos);
    }
    CHECK_EQ(g_hook_calls, 4);
}

// XC2-B: the records come from ONE backward sensitivity pass (TermResidual::alt_outputs_backward); the oracle is the forward
// path (family_rotation_check: for_alts' bit-sliced propagation + rot_row_of_, every record decoded against it). Random
// circuits with T / T_DAG / CS / CCZ content, Clifford gates (H, S, S_DAG, CX, CZ), noise on every wire (the
// alternatives), an ancilla parity check per round (detectors) and an observable; plus Clifford-only ones.
static std::string random_circuit(std::mt19937_64& rng, bool magic) {
    const int n = 3 + (int)(rng() % 6), anc = n, ops = 10 + (int)(rng() % 40);
    std::string t;
    for (int q = 0; q < n; ++q) t += (rng() & 1 ? "RX " : "R ") + std::to_string(q) + "\n";
    auto q1 = [&]() { return (int)(rng() % (uint64_t)n); };
    auto q2 = [&](int a) { int b; do b = q1(); while (b == a); return b; };
    const char* noise[] = {"X_ERROR(0.2)", "Z_ERROR(0.2)", "DEPOLARIZE1(0.1)", "Y_ERROR(0.1)"};
    for (int i = 0; i < ops; ++i) {
        const int k = (int)(rng() % (magic ? 12 : 8));
        const int a = q1();
        switch (k) {
            case 0: t += "H " + std::to_string(a) + "\n"; break;
            case 1: t += "S " + std::to_string(a) + "\n"; break;
            case 2: t += "S_DAG " + std::to_string(a) + "\n"; break;
            case 3: t += "CX " + std::to_string(a) + " " + std::to_string(q2(a)) + "\n"; break;
            case 4: t += "CZ " + std::to_string(a) + " " + std::to_string(q2(a)) + "\n"; break;
            case 5: case 6: t += std::string(noise[rng() % 4]) + " " + std::to_string(a) + "\n"; break;
            case 7: { const int b = q2(a); t += "DEPOLARIZE2(0.05) " + std::to_string(a) + " " + std::to_string(b) + "\n"; break; }
            case 8: t += "T " + std::to_string(a) + "\n"; break;
            case 9: t += "T_DAG " + std::to_string(a) + "\n"; break;
            case 10: t += "CS " + std::to_string(a) + " " + std::to_string(q2(a)) + "\n"; break;
            default: {
                if (n < 3) break;
                const int b = q2(a); int c; do c = q1(); while (c == a || c == b);
                t += "CCZ " + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + "\n";
            }
        }
        if (i % 9 == 8) {                         // a Z-parity check of two wires on an ancilla (a detector)
            const int b = q2(a);
            t += "R " + std::to_string(anc) + "\nCX " + std::to_string(a) + " " + std::to_string(anc) + "\nCX " +
                 std::to_string(b) + " " + std::to_string(anc) + "\nX_ERROR(0.05) " + std::to_string(anc) + "\nM " +
                 std::to_string(anc) + "\nDETECTOR rec[-1]\n";
        }
    }
    const int o = q1();
    t += std::string(rng() & 1 ? "MX " : "M ") + std::to_string(o) + "\nOBSERVABLE_INCLUDE(0) rec[-1]\n";
    t += "R " + std::to_string(anc) + "\nX_ERROR(0.1) " + std::to_string(anc) + "\nM " + std::to_string(anc) + "\nDETECTOR rec[-1]\n";
    return t;
}

// One circuit through the backward records and the forward oracle: 1 served (records == oracle), 0 refused; the
// fixture's term-merge counters (the fold / cancel the backward pass must transpose) are added to *folds / *cancels.
static int check_backward_vs_forward(const std::string& text, int k, int* with_rot, long* alts, int* folds = nullptr,
                                     int* cancels = nullptr) {
    SamplerBundle bun = compile_bundle(text.c_str());
    if (!bun.ok) return 0;
    std::unique_ptr<TwirlRecordSampler> s;
    try {
        s = TwirlRecordSampler::make(*bun.bare, bun.deferred, bun.reads, bun.detectors, bun.observables, 1, bun.opt);
    } catch (const std::exception&) { return 0; }
    if (!s || s->setup_error() != 0) return 0;
    const RotationRecords& R = TwirlSamplerTestAccess::family_rotation_records(*s);
    const auto chk = TwirlSamplerTestAccess::family_rotation_check(*s);
    if (chk.first != (long)R.num_alts() || chk.second != 0)
        std::fprintf(stderr, "  backward records != forward oracle on circuit %d:\n%s\n", k, text.c_str());
    CHECK_EQ(chk.first, (long)R.num_alts());
    CHECK_EQ(chk.second, 0L);
    *alts += R.num_alts();
    if (TwirlSamplerTestAccess::family_rotation_model(*s).t > 0) ++*with_rot;
    if (folds && TwirlSamplerTestAccess::family_has_term_view(*s)) {
        const TermResidual::MergeStats& m = TwirlSamplerTestAccess::family_term_axes(*s).merge_stats();
        *folds += m.folds;
        *cancels += m.cancels;
    }
    return 1;
}

void test_rotation_records_backward_vs_forward() {
    std::mt19937_64 rng(0xb4c7);
    int served = 0, with_rot = 0, refused = 0;
    long alts = 0;
    for (int k = 0; k < 600; ++k) {
        const bool magic = k % 4 != 0;
        const int ok = check_backward_vs_forward(random_circuit(rng, magic), k, &with_rot, &alts);
        served += ok;
        refused += 1 - ok;
    }
    std::fprintf(stderr, "[rotation_verify] backward vs forward: %d random circuits served (%d with rotations, %ld "
                 "alternatives), %d refused\n", served, with_rot, alts, refused);
    CHECK(served >= 200);
    CHECK(with_rot >= 100);
}

// REV de17856 Minor 1: the backward pass transposes a FOLD (term_residual.cpp alt_outputs_backward, op kind 2) and runs
// past a CANCELLED pair (kind 3); the random circuits above rarely merge. Fixed fixtures (a merged same-axis pair, then an
// H and a third rotation: one fold, with faults before, between and after) plus circuits that repeat the last magic gate
// (the reviewer's nc-fuzz fold family: T / T_DAG, CS / CS_DAG, CH repeats among Cliffords and noise). Some served fixture
// must fold and some must cancel. Mutation: make the fold a no-op in alt_outputs_backward -> RED (records != oracle).
static std::string fold_circuit(std::mt19937_64& rng) {
    const int n = 2 + (int)(rng() % 3), ops = 6 + (int)(rng() % 17);
    std::string t = "RX";
    for (int q = 0; q < n; ++q) t += " " + std::to_string(q);
    t += "\n";
    std::string prev;
    auto u = [&]() { return (double)(rng() >> 11) * 0x1.0p-53; };
    for (int i = 0; i < ops; ++i) {
        const double k = u();
        const int a = (int)(rng() % (uint64_t)n), b = (a + 1 + (int)(rng() % (uint64_t)(n - 1))) % n;
        const std::string A = std::to_string(a), B = std::to_string(b);
        if (!prev.empty() && u() < 0.35) { t += prev; continue; }   // repeat the last magic gate: a merge candidate
        if (k < 0.3) prev = std::string(rng() & 1 ? "T " : "T_DAG ") + A + "\n";
        else if (k < 0.45) prev = std::string(rng() & 1 ? "CS " : "CS_DAG ") + A + " " + B + "\n";
        else if (k < 0.5) prev = "CH " + A + " " + B + "\n";
        else if (k < 0.75) {
            static const char* c1[] = {"H ", "S ", "S_DAG ", "X ", "Z "};
            t += u() < 0.6 ? std::string(c1[rng() % 5]) + A + "\n"
                           : std::string(rng() & 1 ? "CX " : "CZ ") + A + " " + B + "\n";
            continue;
        } else {
            static const char* nz[] = {"X_ERROR(0.1) ", "Z_ERROR(0.1) ", "Y_ERROR(0.1) ", "DEPOLARIZE1(0.1) "};
            t += std::string(nz[rng() % 4]) + A + "\n";
            continue;
        }
        t += prev;
    }
    t += "MX";
    for (int q = 0; q < n; ++q) t += " " + std::to_string(q);
    t += "\n";
    for (int q = 0; q < n; ++q)
        if (u() < 0.6) t += "DETECTOR rec[-" + std::to_string(q + 1) + "]\n";
    t += "R 9\nX_ERROR(0.1) 9\nM 9\nDETECTOR rec[-1]\n";
    return t;
}

void test_rotation_records_backward_vs_forward_folds() {
    static const char* fixed[] = {
        "RX 0\nX_ERROR(0.1) 0\nT 0\nT 0\nH 0\nT 0\nMX 0\nDETECTOR rec[-1]\n",
        "RX 0\nX_ERROR(0.1) 0\nT 0\nZ_ERROR(0.1) 0\nT 0\nH 0\nT 0\nMX 0\nDETECTOR rec[-1]\n",
        "RX 0\nDEPOLARIZE1(0.1) 0\nT 0\nT 0\nT 0\nT 0\nH 0\nT 0\nX_ERROR(0.1) 0\nMX 0\nDETECTOR rec[-1]\n",
        "RX 0 1\nX_ERROR(0.1) 0 1\nT 0\nT 0\nH 0\nCX 0 1\nT 1\nDEPOLARIZE1(0.1) 0 1\nMX 0 1\nDETECTOR rec[-1]\n"
        "DETECTOR rec[-2]\n",
        "RX 0 1\nX_ERROR(0.1) 0\nCS 0 1\nCS 0 1\nH 0\nT 0\nMX 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]\n",
    };
    int served = 0, with_rot = 0, folds = 0, cancels = 0, fixed_folds = 0, k = 0;
    long alts = 0;
    for (const char* f : fixed) {
        int c = 0;
        CHECK_EQ(check_backward_vs_forward(f, k++, &with_rot, &alts, &fixed_folds, &c), 1);   // every fixture is served
    }
    CHECK(fixed_folds >= 5);
    std::mt19937_64 rng(0xf01d);
    for (int i = 0; i < 1500; ++i) served += check_backward_vs_forward(fold_circuit(rng), k++, &with_rot, &alts, &folds, &cancels);
    std::fprintf(stderr, "[rotation_verify] backward vs forward, folds: %d fixed fixtures (%d folds) + %d served fold "
                 "circuits (%d with rotations, %ld alternatives, %d folds, %d cancels)\n", (int)(sizeof fixed / sizeof *fixed),
                 fixed_folds, served, with_rot, alts, folds, cancels);
    CHECK(folds > 0);
    CHECK(cancels > 0);
    // REV de17856 Minor 3: no alternatives (noise-free, with a rotation and a fold): the backward pass returns at once
    int r0 = 0, f0 = 0, c0 = 0;
    long a0 = 0;
    CHECK_EQ(check_backward_vs_forward("RX 0 1\nT 0\nT 0\nH 0\nT 0\nCX 0 1\nMX 0 1\nDETECTOR rec[-1]\n", k++, &r0, &a0,
                                       &f0, &c0), 1);
    CHECK_EQ(a0, 0L);
    CHECK_EQ(r0, 1);
}

int main() {
    RUN(test_rotation_records_verify_fail_is_a_named_refusal);
    RUN(test_rotation_records_backward_vs_forward);
    RUN(test_rotation_records_backward_vs_forward_folds);
    REPORT();
}
