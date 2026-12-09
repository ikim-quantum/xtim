// test_coset_spotcheck.cpp — F1: the coset-family spot check gauges its probe rays by the SHARED-FORM overlap
// (AffineState::inner_product_shared_form: the probe ray and D_σ·anchor carry the anchor's (R, J, D mod 2) word for
// word, so one G_θ solve of the anchor's PreparedAffine decides ⟨ray_g|D_σ(g) anchor⟩ exactly in O(k²/64)) instead
// of the exact inner_product's joint system, kernel basis and r_ker × r_ker bilinear (O(k³/64) time, O(k²) bytes, with
// r_ker = k ~ the normalised circuit's qubit count on T programs). The exact inner_product stays the ORACLE:
//  A. shared-form overlap == inner_product field for field (is_zero / scale / z8) on random affine states and their
//     ray-construction variants (Paulis, Z-string projections with every outcome pattern, D₂ / b / ω edits), in both
//     orders, multi-word k included; a form change (an H) is std::nullopt.
//  B. CanonicalStabSum::from_coset_family on 64 random coset families (random stabilizer psi, r ∈ 2..5 Z-strings):
//     the production check and the pre-F1 exact check (CosetTrace::exact_spot_check) return the SAME verdict — a pass
//     with identical branches, or the same refusal — under every corruption of a probe ray (×i, −1, ζ8, X_q, Z_q, an
//     H, the ray of another coset, a random Pauli) and of the algebra (a wrong projected Pauli); the phase and the
//     wrong-coset corruptions are always caught.
//  C. the same on the bare state of random Clifford+T circuits (build_bare_state_parity, r ∈ 2..5) and of the d = 3
//     surface-code T⁴ program (argv[1]), corrupting the probes through CosetTrace::corrupt_probe.
//  D. tripwire: on a k ≈ 2000 state the shared-form overlap is at least 5× faster than the exact one.
#include "check.hpp"

#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "qeccore/bare_state_errors.hpp"
#include "qeccore/canonical_stab_sum.hpp"
#include "qeccore/normal_form.hpp"
#include "qeccore/normalize.hpp"
#include "qeccore/pauli.hpp"
#include "qeccore/stab_affine.hpp"
#include "qeccore/stab_generators.hpp"
#include "qeccore/stab_overlap.hpp"
#include "qeccore/stim_parse.hpp"

using namespace qeccore;

namespace {

std::mt19937_64 g_rng(0xF1C05E7ull);
int rnd(int lo, int hi) { return (int)(lo + (int)(g_rng() % (uint64_t)(hi - lo + 1))); }

// A random stabilizer state as an AffineState: an H-rich Clifford circuit on |0^n⟩ (k grows with the H's).
AffineState random_state(int n, int gates) {
    AffineState s(n);
    for (int g = 0; g < gates; ++g) {
        const int u = rnd(0, 9);
        const int q = rnd(0, n - 1);
        if (u < 4) s.apply_h(q);
        else if (u < 6) s.apply_s(q);
        else if (n >= 2) {
            int t = rnd(0, n - 2);
            if (t >= q) ++t;
            if (u < 9) s.apply_cx(q, t); else s.apply_cz(q, t);
        }
    }
    return s;
}

Pauli random_pauli(int n) {
    Pauli P(n);
    for (int q = 0; q < n; ++q) { const int u = rnd(0, 3); if (u & 1) P.setx(q); if (u & 2) P.setz(q); }
    P.phase = rnd(0, 3);
    return P;
}

std::vector<uint8_t> random_zstring(int n) {
    std::vector<uint8_t> m((size_t)n, 0);
    const int w = rnd(1, n);
    for (int t = 0; t < w; ++t) m[(size_t)rnd(0, n - 1)] = 1;
    return m;
}

// parity_assemble.cpp's project_parity (file-static there), verbatim: fan the Z-string's parity into its first
// qubit, Z-project it to (-1)^bit, fan back.
ExactPhase project_parity(AffineState& st, const std::vector<uint8_t>& m, int bit) {
    std::vector<int> qs;
    for (int q = 0; q < st.n_; ++q) if (m[(size_t)q]) qs.push_back(q);
    const int head = qs[0];
    for (size_t i = 1; i < qs.size(); ++i) st.apply_cx(qs[i], head);
    ExactPhase f = st.pauli_project(2, head, bit ? -1 : +1);
    for (size_t i = qs.size(); i-- > 1;) st.apply_cx(qs[i], head);
    return f;
}

bool same_form(const AffineState& a, const AffineState& b) {
    if (a.n_ != b.n_ || a.k_ != b.k_) return false;
    for (int i = 0; i < a.n_; ++i) for (int j = 0; j < a.k_; ++j) if (a.R.get(i, j) != b.R.get(i, j)) return false;
    for (int i = 0; i < a.k_; ++i) for (int j = 0; j < a.k_; ++j) if (a.J.get(i, j) != b.J.get(i, j)) return false;
    for (int j = 0; j < a.k_; ++j) if ((a.D[(size_t)j] ^ b.D[(size_t)j]) & 1) return false;
    return true;
}

// ── A ────────────────────────────────────────────────────────────────────────────────────────────────────────────
struct Tally { int units = 0, zeros = 0, pairs = 0, nullopts = 0, odd_y = 0, j_only = 0; };

void compare_pair(const AffineState& phi, const AffineState& psi, const PreparedAffine& pa, Tally& T) {
    const bool same = same_form(phi, psi);
    for (int dir = 0; dir < 2; ++dir) {
        const AffineState& a = dir ? psi : phi;
        const AffineState& b = dir ? phi : psi;
        std::optional<ExactPhase> sf = a.inner_product_shared_form(b, pa);   // pa: of phi's R == psi's R when same
        if (!same) { CHECK(!sf.has_value()); ++T.nullopts; return; }
        ExactPhase ex = a.inner_product(b);
        CHECK(sf.has_value());
        if (!sf) return;
        if (!sf->exact_eq(ex)) {
            std::fprintf(stderr, "shared-form (zero=%d scale=%d z8=%d) != exact (zero=%d scale=%d z8=%d) n=%d k=%d dir=%d\n",
                         (int)sf->is_zero, sf->scale, sf->z8, (int)ex.is_zero, ex.scale, ex.z8, a.n_, a.k_, dir);
            CHECK(sf->exact_eq(ex));
        }
        ++T.pairs;
        if (ex.is_zero) ++T.zeros; else ++T.units;
    }
}

void shared_form_equals_exact_inner_product() {
    Tally T;
    for (int trial = 0; trial < 300; ++trial) {
        const int n = (trial % 10 == 0) ? rnd(100, 150) : rnd(2, 70);
        AffineState base = random_state(n, rnd(n, 4 * n));
        const int r = rnd(0, 3);
        std::vector<std::vector<uint8_t>> ms;
        for (int i = 0; i < r; ++i) ms.push_back(random_zstring(n));
        // ray(σ): the Z-string projections with outcome pattern σ (a deterministic string with the wrong outcome has
        // no projection — such rays are skipped).
        auto ray = [&](uint32_t sigma, bool& ok) {
            AffineState s = base;
            ok = true;
            for (int i = 0; i < r; ++i) if (project_parity(s, ms[(size_t)i], (int)((sigma >> i) & 1u)).is_zero) ok = false;
            return s;
        };
        bool ok0 = false;
        AffineState phi = ray(0, ok0);
        if (!ok0) continue;
        PreparedAffine pa = PreparedAffine::prepare(phi);
        // every other outcome pattern (orthogonal cosets, or the same state when a string is deterministic)
        for (uint32_t sigma = 1; sigma < (1u << r); ++sigma) {
            bool ok = false;
            AffineState psi = ray(sigma, ok);
            if (!ok) continue;
            compare_pair(phi, psi, pa, T);
            random_pauli(n).apply_to(psi);
            compare_pair(phi, psi, pa, T);
        }
        // the state under a Pauli (unit), under D₂ / b / ω edits, and under an H (another form)
        { AffineState psi = phi; random_pauli(n).apply_to(psi); compare_pair(phi, psi, pa, T); }
        // stabilizer-group Paulis: ψ = P·φ with P a random product of φ's (+1-pinned) stabilizer generators times a random
        // phase — a unit overlap with a definite phase; with an ODD Y count Q_φ(t) is odd, the only pairs on which the SIGN of
        // the phase constant c0 = −Q_φ(t) is exercised (review F1 Important 1: a c0 sign flip survived the previous pair set)
        {
            std::vector<Pauli> gens = stabilizer_generators(phi);
            for (int rep = 0; rep < 3; ++rep) {
                Pauli P(n);
                for (const Pauli& g : gens) if (rnd(0, 1)) P = Pauli::multiply(P, g);
                P.phase = (P.phase + rnd(0, 3)) % 4;
                int ys = 0;
                for (int q = 0; q < n; ++q) ys += (P.xbit(q) && P.zbit(q)) ? 1 : 0;
                AffineState psi = phi;
                P.apply_to(psi);
                compare_pair(phi, psi, pa, T);
                if (ys & 1) ++T.odd_y;
            }
        }
        // a J-only change of form (same R, same D mod 2): must be nullopt — pins the J word-for-word guard (review Minor 2)
        if (phi.k_ >= 2) {
            AffineState psi = phi;
            const int i = rnd(0, phi.k_ - 1);
            int j = rnd(0, phi.k_ - 2);
            if (j >= i) ++j;
            psi.J.flip_sym(i, j);
            CHECK(!same_form(phi, psi));
            compare_pair(phi, psi, pa, T);
            ++T.j_only;
        }
        { AffineState psi = phi; compare_pair(phi, psi, pa, T); }
        if (phi.k_ > 0) {
            AffineState psi = phi;
            for (int e = rnd(1, 3); e > 0; --e) psi.D[(size_t)rnd(0, phi.k_ - 1)] ^= 2;
            compare_pair(phi, psi, pa, T);
        }
        { AffineState psi = phi; for (int e = rnd(1, 3); e > 0; --e) psi.b[(size_t)rnd(0, n - 1)] ^= 1; compare_pair(phi, psi, pa, T); }
        { AffineState psi = phi; psi.omega.add_z8(rnd(0, 7)); compare_pair(phi, psi, pa, T); }
        { AffineState psi = phi; psi.apply_h(rnd(0, n - 1)); compare_pair(phi, psi, pa, T); }
    }
    std::fprintf(stderr, "  A: %d shared-form pairs (%d unit, %d zero; %d stabilizer-group pairs with odd Y count), %d form changes (%d J-only)\n",
                 T.pairs, T.units, T.zeros, T.odd_y, T.nullopts, T.j_only);
    CHECK(T.units >= 200);
    CHECK(T.zeros >= 200);
    CHECK(T.odd_y >= 100);
    CHECK(T.nullopts >= 100);
    CHECK(T.j_only >= 100);
}

// ── B ────────────────────────────────────────────────────────────────────────────────────────────────────────────
struct Family {
    int n = 0, r = 0;
    AffineState psi{1};
    std::vector<std::vector<uint8_t>> ms;
    std::vector<int> cbit;
    std::vector<Pauli> zs;
    std::vector<std::complex<double>> coeffs;
};

std::unique_ptr<AffineState> clean_ray(const Family& F, uint32_t sigma) {
    auto ray = std::make_unique<AffineState>(F.psi);
    for (int i = 0; i < F.r; ++i)
        project_parity(*ray, F.ms[(size_t)i], (int)(((sigma >> i) & 1u) ^ (uint32_t)F.cbit[(size_t)i]));
    return ray;
}

struct Verdict {
    bool threw = false;
    std::string what;      // the refusal
    std::string summary;   // the branches (σ, coefficient bytes), eps, free — when built
};

std::string summary_of(const CanonicalStabSum& s) {
    std::string out;
    for (const auto& br : s.branches) {
        out.append(br.sigma.begin(), br.sigma.end());
        char buf[sizeof(std::complex<double>)];
        std::memcpy(buf, &br.c, sizeof buf);
        out.append(buf, sizeof buf);
        out.push_back('|');
    }
    out.append(s.eps.begin(), s.eps.end());
    for (int f : s.free) out += std::to_string(f) + ",";
    return out;
}

Verdict run_family(const Family& F, const std::function<std::unique_ptr<AffineState>(uint32_t)>& mk,
                   const std::vector<Pauli>& zs, bool exact) {
    CanonicalStabSum::CosetTrace tr;
    tr.exact_spot_check = exact;
    Verdict v;
    try {
        CanonicalStabSum s = CanonicalStabSum::from_coset_family(F.n, F.r, F.psi, zs, mk, F.coeffs, &tr);
        v.summary = summary_of(s);
    } catch (const BareStateInvariantError& e) {
        v.threw = true;
        v.what = e.what();
    }
    return v;
}

bool random_family(Family& F, int r) {
    F.n = rnd(4, 24);
    F.r = r;
    F.psi = random_state(F.n, rnd(2 * F.n, 4 * F.n));
    F.ms.clear(); F.cbit.clear(); F.zs.clear(); F.coeffs.clear();
    for (int i = 0; i < r; ++i) {
        F.ms.push_back(random_zstring(F.n));
        int cb = 0;
        for (int q = 0; q < F.n; ++q) if (F.ms.back()[(size_t)q] && F.psi.b[(size_t)q]) cb ^= 1;
        F.cbit.push_back(cb);
        Pauli Z(F.n);
        for (int q = 0; q < F.n; ++q) if (F.ms.back()[(size_t)q]) Z.setz(q);
        F.zs.push_back(Z);
    }
    const double amp = std::pow(0.5, r / 2.0);
    for (uint32_t g = 0; g < (1u << r); ++g) F.coeffs.push_back(std::polar(amp, 0.3 * (double)rnd(0, 20)));
    // a coset family iff no product of the strings stabilises psi: from_coset_family's (A') rank check decides. Accepted by
    // the EXACT check (the oracle), never by the check under test — a production check that falsely refused sound families
    // would otherwise bias the sample instead of failing the test (review F1 Important 1).
    auto mk = [&](uint32_t g) { return clean_ray(F, g); };
    Verdict v = run_family(F, mk, F.zs, true);
    return !v.threw;
}

void coset_family_check_old_and_new_verdicts_agree() {
    const int kinds = 9;
    std::vector<int> caught((size_t)kinds, 0);
    int families = 0;
    for (int attempt = 0; attempt < 4000 && families < 64; ++attempt) {
        Family F;
        if (!random_family(F, 2 + attempt % 4)) continue;
        ++families;
        const int q = rnd(0, F.n - 1);
        const Pauli P = random_pauli(F.n);
        auto clean = [&](uint32_t g) { return clean_ray(F, g); };
        // the clean family: both checks pass and build the same object
        {
            Verdict a = run_family(F, clean, F.zs, false), b = run_family(F, clean, F.zs, true);
            CHECK(!a.threw); CHECK(!b.threw); CHECK(a.summary == b.summary);
        }
        for (int kind = 0; kind < kinds; ++kind) {
            // corruptions of the PROBE rays (weight >= 2: the only rays the production path materialises besides
            // ray 0) and, kind 8, of the algebra's projected Pauli
            auto mk = [&, kind](uint32_t g) -> std::unique_ptr<AffineState> {
                if (__builtin_popcount(g) < 2) return clean_ray(F, g);
                std::unique_ptr<AffineState> ray = clean_ray(F, kind == 6 ? (g ^ 1u) : g);
                switch (kind) {
                    case 0: ray->omega.add_z8(2); break;                       // × i
                    case 1: ray->omega.add_z8(4); break;                       // × −1
                    case 2: ray->omega.add_z8(1); break;                       // × ζ8
                    case 3: ray->apply_x(q); break;                            // X_q: another coset (or a sign)
                    case 4: ray->apply_z(q); break;                            // Z_q
                    case 5: ray->apply_h(q); break;                            // another form (the fallback path)
                    case 6: break;                                             // the ray of coset g ⊕ e_0
                    case 7: P.apply_to(*ray); break;                           // a random Pauli
                    default: break;                                            // 8: clean rays, wrong zs
                }
                return ray;
            };
            std::vector<Pauli> zs = F.zs;
            if (kind == 8) zs[0].setz(q);   // flips Z_q in the first projected string (an extra Z, or one less)
            Verdict a = run_family(F, mk, zs, false), b = run_family(F, mk, zs, true);
            if (a.threw != b.threw || a.what != b.what || a.summary != b.summary) {
                std::fprintf(stderr, "  B: verdicts differ (family %d kind %d): new threw=%d '%s' / exact threw=%d '%s'\n",
                             families, kind, (int)a.threw, a.what.c_str(), (int)b.threw, b.what.c_str());
                CHECK(false);
            }
            if (kind <= 2 || kind == 6) {
                if (!a.threw) std::fprintf(stderr, "  B: corruption kind %d NOT caught (family %d)\n", kind, families);
                CHECK(a.threw);
            }
            if (a.threw) ++caught[(size_t)kind];
        }
    }
    std::fprintf(stderr, "  B: %d families; caught per kind:", families);
    for (int c : caught) std::fprintf(stderr, " %d", c);
    std::fprintf(stderr, "\n");
    CHECK(families >= 50);
    CHECK(caught[3] > 0); CHECK(caught[4] > 0); CHECK(caught[5] > 0); CHECK(caught[7] > 0); CHECK(caught[8] > 0);
}

// ── C ────────────────────────────────────────────────────────────────────────────────────────────────────────────
Circuit deferred_of(const std::string& text) {
    ParsedStim ps = parse_stim_circuit(text);
    CHECK(ps.ok());
    NormalizePolicy pol;    // normalize_for_twirl's preset (cpp/bindings/twirl_front.hpp)
    pol.coherentize = true;
    pol.coherentize_all = true;
    pol.defer = true;
    pol.want_map = true;
    pol.feedback = NormalizePolicy::Feedback::Reject;
    pol.hoist_feedback_on_class_exit = true;
    return normalize(ps.circuit, pol).normalized;
}

std::string random_clifford_t() {
    const int n = rnd(3, 7);
    std::ostringstream o;
    std::string plus, zero;
    for (int q = 0; q < n; ++q) (rnd(0, 9) < 7 ? plus : zero) += " " + std::to_string(q);
    if (!plus.empty()) o << "RX" << plus << "\n";
    if (!zero.empty()) o << "R" << zero << "\n";
    auto cliffords = [&](int count) {
        for (int g = 0; g < count; ++g) {
            const int u = rnd(0, 5), a = rnd(0, n - 1);
            int b = rnd(0, n - 2); if (b >= a) ++b;
            if (u == 0) o << "H " << a << "\n";
            else if (u == 1) o << "S " << a << "\n";
            else if (u == 2) o << "S_DAG " << a << "\n";
            else if (u == 3) o << "CZ " << a << " " << b << "\n";
            else o << "CX " << a << " " << b << "\n";
        }
    };
    cliffords(rnd(0, 2 * n));
    for (int t = rnd(2, 6); t > 0; --t) o << (rnd(0, 1) ? "T " : "T_DAG ") << rnd(0, n - 1) << "\n";
    cliffords(rnd(0, n));
    o << "M";
    for (int q = 0; q < n; ++q) o << " " << q;
    o << "\n";
    return o.str();
}

struct CVerdict { bool rejected = false, threw = false; int r = -1; std::string what, summary; };

CVerdict run_circuit(const Circuit& c, bool exact, const std::function<void(uint32_t, AffineState&)>& hook) {
    CanonicalStabSum::CosetTrace tr;
    tr.exact_spot_check = exact;
    tr.corrupt_probe = hook;
    CVerdict v;
    try {
        BareState bs = build_bare_state_parity(c, AssemblePath::coset_family, &tr);
        v.rejected = bs.rejected;
        v.r = (int)tr.fs.size() - 1;
        if (!bs.rejected) v.summary = summary_of(bs.state);
    } catch (const BareStateInvariantError& e) {
        v.threw = true;
        v.what = e.what();
    }
    return v;
}

void circuit_old_and_new_verdicts_agree(const Circuit& c, int& r_out, std::vector<int>& caught) {
    // the clean circuit: the exact check passed (acceptance); the production check must pass too and build the same object
    CVerdict a = run_circuit(c, false, nullptr), b = run_circuit(c, true, nullptr);
    CHECK(!a.threw); CHECK(!b.threw); CHECK(a.rejected == b.rejected); CHECK(a.summary == b.summary);
    r_out = a.r;
    if (a.rejected || a.r < 2) return;
    const int kinds = 4;
    for (int kind = 0; kind < kinds; ++kind) {
        int q = -1;
        auto hook = [&, kind](uint32_t, AffineState& ray) {
            if (q < 0) q = rnd(0, ray.n_ - 1);
            switch (kind) {
                case 0: ray.omega.add_z8(2); break;    // × i: always caught
                case 1: ray.omega.add_z8(4); break;    // × −1: always caught
                case 2: ray.apply_x(q); break;         // X_q
                default: ray.apply_h(q); break;        // another form: the fallback path
            }
        };
        CVerdict x = run_circuit(c, false, hook);    // draws q on the first probe
        CVerdict y = run_circuit(c, true, hook);     // the SAME q (the two modes must see the same corruption)
        if (x.threw != y.threw || x.what != y.what || x.summary != y.summary) {
            std::fprintf(stderr, "  C: verdicts differ (kind %d): new threw=%d '%s' / exact threw=%d '%s'\n",
                         kind, (int)x.threw, x.what.c_str(), (int)y.threw, y.what.c_str());
            CHECK(false);
        }
        if (kind <= 1) CHECK(x.threw);
        if (x.threw) ++caught[(size_t)kind];
    }
}

void random_clifford_t_circuits() {
    std::vector<int> caught(4, 0);
    int collected = 0;
    for (int attempt = 0; attempt < 3000 && collected < 50; ++attempt) {
        const std::string text = random_clifford_t();
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) continue;
        Circuit c = deferred_of(text);
        int r = -1;
        CVerdict probe = run_circuit(c, true, nullptr);    // accepted by the EXACT check; production must then agree (below)
        if (probe.threw || probe.rejected || probe.r < 2 || probe.r > 5) continue;
        circuit_old_and_new_verdicts_agree(c, r, caught);
        ++collected;
    }
    std::fprintf(stderr, "  C: %d random Clifford+T circuits with r in 2..5; caught per kind: %d %d %d %d\n",
                 collected, caught[0], caught[1], caught[2], caught[3]);
    CHECK(collected >= 50);
    CHECK(caught[2] > 0); CHECK(caught[3] > 0);
}

std::string g_d3_path;

void surface_d3_t4_program() {
    std::ifstream in(g_d3_path);
    if (!in) { std::fprintf(stderr, "  C: no d = 3 program at '%s'\n", g_d3_path.c_str()); CHECK(in.good()); return; }
    std::stringstream ss;
    ss << in.rdbuf();
    Circuit c = deferred_of(ss.str());
    std::vector<int> caught(4, 0);
    int r = -1;
    circuit_old_and_new_verdicts_agree(c, r, caught);
    std::fprintf(stderr, "  C: surface d=3 T^4 program: r = %d; caught per kind: %d %d %d %d\n", r, caught[0], caught[1], caught[2], caught[3]);
    CHECK_EQ(r, 4);
    CHECK(caught[0] == 1 && caught[1] == 1);
}

// ── D ────────────────────────────────────────────────────────────────────────────────────────────────────────────
void shared_form_is_faster() {
    const int n = 2000;
    AffineState phi = random_state(n, 4 * n);
    AffineState psi = phi;
    random_pauli(n).apply_to(psi);
    PreparedAffine pa = PreparedAffine::prepare(phi);
    using clock = std::chrono::steady_clock;
    const auto t0 = clock::now();
    ExactPhase ex = phi.inner_product(psi);
    const auto t1 = clock::now();
    std::optional<ExactPhase> sf = phi.inner_product_shared_form(psi, pa);
    const auto t2 = clock::now();
    const double exact_s = std::chrono::duration<double>(t1 - t0).count();
    const double shared_s = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "  D: n=%d k=%d exact %.3f s, shared-form %.4f s\n", n, phi.k_, exact_s, shared_s);
    CHECK(sf.has_value() && sf->exact_eq(ex));
    CHECK(shared_s * 5.0 < exact_s);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) g_d3_path = argv[1];
    RUN(shared_form_equals_exact_inner_product);
    RUN(coset_family_check_old_and_new_verdicts_agree);
    RUN(random_clifford_t_circuits);
    if (!g_d3_path.empty()) RUN(surface_d3_t4_program);
    RUN(shared_form_is_faster);
    REPORT();
}
