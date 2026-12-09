// rs-audit E2 (REVIEW-C I3): settle_even_entries must emit aedf8c5's Clifford gate list (the list reaches
// normal_form's output_clifford / cprime_dagger, carried_compose and output_state). Differential test against outputs
// recorded with the aedf8c5 sources (tests/data/settle_gate_list_aedf8c5.txt, written by this program's `record` mode
// compiled against aedf8c5's cpp/; see the file's header):
//   A. settle_even_entries on the rotation form of random Clifford+T / CS / CCZ circuits (every even entry settled;
//      the cliffords list, the remaining terms and the global phase, exact);
//   B. build_parity_form on every tests/data/ladder_settle case (the circuits whose ladder-gap guard fires):
//      output_clifford, cprime_dagger, global phase.
// Usage: test_settle_gate_list <repo root> [record]
#include "check.hpp"

#include <complex>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "qeccore/normal_form.hpp"
#include "qeccore/pauli_rotation_form.hpp"
#include "qeccore/stim_parse.hpp"

using namespace qeccore;

namespace {

std::string g_repo;

std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void put_gates(std::string& s, const std::vector<CliffGate>& gs) {
    s += "[";
    for (const CliffGate& g : gs) {
        s += std::to_string((int)g.kind);
        for (int t : g.targets) s += "," + std::to_string(t);
        s += ";";
    }
    s += "]";
}

void put_phase(std::string& s, std::complex<double> z) {
    char b[96];
    std::snprintf(b, sizeof b, "(%.17g,%.17g)", z.real(), z.imag());
    s += b;
}

std::string pauli_str(const Pauli& p, int n) {
    std::string s = std::to_string(p.phase) + ":";
    for (int q = 0; q < n; ++q) s += (char)('0' + (p.xbit(q) ? 1 : 0) + (p.zbit(q) ? 2 : 0));
    return s;
}

uint64_t fnv(const std::string& s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
    return h;
}

// Random Clifford + T / CS / CCZ circuit (gate text), the even-entry source: repeated T / CS on overlapping Paulis
// merge into even coefficients.
std::string random_circuit(std::mt19937_64& rng, int n) {
    auto ri = [&](int lo, int hi) { return lo + (int)(rng() % (uint64_t)(hi - lo + 1)); };
    static const char* one[] = {"H", "S", "S_DAG", "T", "T_DAG", "SQRT_X", "X", "Z"};
    std::string t;
    const int len = ri(6, 30);
    for (int i = 0; i < len; ++i) {
        const int r = ri(0, 9);
        const int a = ri(0, n - 1);
        int b = ri(0, n - 1);
        if (b == a) b = (a + 1) % n;
        if (r <= 5) t += std::string(one[ri(0, 7)]) + " " + std::to_string(a) + "\n";
        else if (r <= 7) t += std::string(ri(0, 1) ? "CX " : "CZ ") + std::to_string(a) + " " + std::to_string(b) + "\n";
        else if (r == 8) t += std::string(ri(0, 1) ? "CS " : "CS_DAG ") + std::to_string(a) + " " + std::to_string(b) + "\n";
        else if (n >= 3) {
            int c = ri(0, n - 1);
            while (c == a || c == b) c = (c + 1) % n;
            t += "CCZ " + std::to_string(a) + " " + std::to_string(b) + " " + std::to_string(c) + "\n";
        }
    }
    return t;
}

// The "text": "..." strings of a JSON file (the ladder_settle case files), unescaped (\n, \", \\ only).
std::vector<std::pair<std::string, std::string>> json_texts(const std::string& js) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t pos = 0;
    int k = 0;
    while ((pos = js.find("\"text\": \"", pos)) != std::string::npos) {
        pos += 9;
        std::string t;
        while (pos < js.size() && js[pos] != '"') {
            if (js[pos] == '\\' && pos + 1 < js.size()) {
                const char e = js[pos + 1];
                t += e == 'n' ? '\n' : e;
                pos += 2;
            } else {
                t += js[pos++];
            }
        }
        out.push_back({std::to_string(k++), t});
    }
    return out;
}

std::vector<std::pair<std::string, std::string>> items() {
    std::vector<std::pair<std::string, std::string>> out;   // (id, serialized output)
    // A. settle_even_entries on random forms
    std::mt19937_64 rng(20261209ull);
    int settled = 0;
    for (int i = 0; i < 600; ++i) {
        const int n = 2 + (int)(rng() % 5);
        const ParsedStim ps = parse_stim_circuit(random_circuit(rng, n));
        if (!ps.ok()) continue;
        PauliRotationForm f = build_pauli_rotation_form(ps.circuit);
        int even = 0;
        for (const auto& e : f.terms) even += e.coeff % 2 == 0;
        if (even == 0) continue;
        ++settled;
        settle_even_entries(f);
        std::string s;
        put_gates(s, f.cliffords);
        for (const auto& e : f.terms) s += pauli_str(e.pauli, f.n) + "^" + std::to_string(e.coeff) + " ";
        put_phase(s, f.global_phase);
        out.push_back({"A" + std::to_string(i), s});
    }
    std::fprintf(stderr, "  A: %d random forms with even entries settled\n", settled);
    // B. build_parity_form on the ladder-settle cases
    for (const char* file : {"cases.json", "pairs.json"}) {
        for (const auto& [k, text] : json_texts(slurp(g_repo + "/tests/data/ladder_settle/" + file))) {
            const ParsedStim ps = parse_stim_circuit(text);
            std::string s;
            if (!ps.ok()) {
                s = "parse-error";
            } else {
                const ParityForm pf = build_parity_form(ps.circuit);
                if (pf.rejected) {
                    s = "rejected:" + pf.reject_reason;
                } else {
                    put_gates(s, pf.output_clifford);
                    put_gates(s, pf.cprime_dagger);
                    put_phase(s, pf.global_phase);
                }
            }
            out.push_back({std::string("B") + file + ":" + k, s});
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: test_settle_gate_list <repo root> [record]\n"); return 2; }
    g_repo = argv[1];
    const auto its = items();
    if (argc > 2 && std::string(argv[2]) == "record") {
        for (const auto& [id, s] : its) std::printf("%s %016llx %zu\n", id.c_str(), (unsigned long long)fnv(s), s.size());
        return 0;
    }
    std::map<std::string, std::string> want;
    {
        std::ifstream f(g_repo + "/tests/data/settle_gate_list_aedf8c5.txt");
        std::string line;
        while (std::getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            const size_t sp = line.find(' ');
            want[line.substr(0, sp)] = line.substr(sp + 1);
        }
    }
    CHECK(want.size() > 100);
    int diff = 0, settled_b = 0;
    for (const auto& [id, s] : its) {
        char b[64];
        std::snprintf(b, sizeof b, "%016llx %zu", (unsigned long long)fnv(s), s.size());
        auto it = want.find(id);
        if (it == want.end() || it->second != b) {
            if (diff < 10) std::fprintf(stderr, "  %s: %s, aedf8c5 %s\n", id.c_str(), b,
                                        it == want.end() ? "(missing)" : it->second.c_str());
            ++diff;
        }
        if (id[0] == 'B') ++settled_b;
    }
    std::fprintf(stderr, "  %zu items (%d ladder cases), %d differ from aedf8c5\n", its.size(), settled_b, diff);
    CHECK_EQ(its.size(), want.size());
    CHECK_EQ(diff, 0);
    REPORT();
}
