#include "qeccore/stim_parse.hpp"
#include <cstddef>
#include "stim_emit_internal.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <string_view>

namespace qeccore {

namespace {

using stim_detail::RawLine;
using stim_detail::Node;
using stim_detail::kMaxQubitIndex;
using stim_detail::kMaxRepeatDepth;

static inline bool parse_nonneg_ll(std::string_view sv, long long& out) {
    if (sv.empty()) return false;
    size_t i = 0;
    if (sv[0] == '+') {
        if (sv.size() == 1) return false;
        i = 1;
    }
    unsigned long long v = 0;
    constexpr unsigned long long kMax = static_cast<unsigned long long>(LLONG_MAX);
    for (; i < sv.size(); ++i) {
        unsigned d = static_cast<unsigned>(static_cast<unsigned char>(sv[i])) - static_cast<unsigned>('0');
        if (d > 9) return false;
        if (v > (kMax - d) / 10) return false;
        v = v * 10 + d;
    }
    out = static_cast<long long>(v);
    return true;
}

// std::isspace in the "C" locale: what aedf8c5's `istringstream >>` split targets and block headers on (rs-audit P1:
// the string_view rewrite split on ' ' / '\t' only, so `\v` / `\f` stopped separating tokens).
static inline bool is_c_space(char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

static inline std::string_view next_ws_token(std::string_view s, size_t& pos) {
    const size_t n = s.size();
    while (pos < n && is_c_space(s[pos])) ++pos;
    const size_t b = pos;
    while (pos < n && !is_c_space(s[pos])) ++pos;
    return s.substr(b, pos - b);
}

// std::stoll(sv, &pos) with pos == sv.size(), as aedf8c5 read an IF bit and a Pauli factor's qubit (rs-audit P1): an
// optional '+' / '-', then one or more decimal digits, all of `sv`, within long long. ("-0" is 0, as stoll reads it.)
static inline bool parse_stoll_full(std::string_view sv, long long& out) {
    size_t i = 0;
    bool neg = false;
    if (!sv.empty() && (sv[0] == '+' || sv[0] == '-')) { neg = sv[0] == '-'; i = 1; }
    if (i >= sv.size() || !std::isdigit((unsigned char)sv[i])) return false;
    long long v = 0;
    if (!parse_nonneg_ll(sv.substr(i), v)) return false;     // digits only from sv[i] (a digit) on
    out = neg ? -v : v;
    return true;
}

static bool opens_block(std::string_view s, const char* kw) {
    size_t n = std::strlen(kw);
    if (s.size() < n + 1) return false;
    for (size_t i = 0; i < n; ++i) {
        if (std::toupper((unsigned char)s[i]) != (unsigned char)kw[i]) return false;
    }
    return s[n] == ' ' || s[n] == '\t';
}

// ---------- phase 1: the line tree ----------
struct LineSplitter {
    std::vector<std::pair<int, std::string_view>> lines;   // (lineno, view into text) — comments stripped, trimmed
    explicit LineSplitter(const std::string& text) {
        const char* p = text.data();
        const size_t n = text.size();
        lines.reserve(n / 24 + 16);
        size_t pos = 0;
        int no = 0;
        while (pos < n) {
            const void* nl_ptr = std::memchr(p + pos, '\n', n - pos);
            const size_t nl = nl_ptr ? static_cast<size_t>(static_cast<const char*>(nl_ptr) - p) : n;
            ++no;
            size_t end = nl;
            // A `#` starts a comment, except inside a `[...]` span (a tag, `X_ERROR[a#b](p)`, may hold
            // any character but `]`; stim reads it the same way). The common no-`#` line stays one memchr.
            const void* hash_ptr = std::memchr(p + pos, '#', end - pos);
            if (hash_ptr) {
                size_t h = static_cast<size_t>(static_cast<const char*>(hash_ptr) - p);
                if (std::memchr(p + pos, '[', h - pos) != nullptr) {
                    h = end;
                    bool in_br = false;
                    for (size_t j = pos; j < end; ++j) {
                        const char ch = p[j];
                        if (in_br) { if (ch == ']') in_br = false; }
                        else if (ch == '[') in_br = true;
                        else if (ch == '#') { h = j; break; }
                    }
                }
                end = h;
            }
            size_t b = pos;
            while (b < end && (p[b] == ' ' || p[b] == '\t' || p[b] == '\r')) ++b;
            while (end > b && (p[end - 1] == ' ' || p[end - 1] == '\t' || p[end - 1] == '\r')) --end;
            if (b < end) lines.emplace_back(no, std::string_view(p + b, end - b));
            pos = (nl < n) ? (nl + 1) : n;
        }
    }
};

// One `(...)` argument as stim 1.16 reads it (zero heap allocation via 64-byte stack buffer).
static bool parse_stim_double(std::string_view piece, double& v) {
    const size_t n = piece.size();
    size_t a = 0;
    while (a < n && (piece[a] == ' ' || piece[a] == '\t')) ++a;
    size_t b = a;
    while (b < n && (std::isdigit((unsigned char)piece[b]) || piece[b] == '.' || piece[b] == 'e' ||
                     piece[b] == 'E' || piece[b] == '+' || piece[b] == '-')) ++b;
    size_t e = b;
    while (e < n && (piece[e] == ' ' || piece[e] == '\t')) ++e;
    if (e != n || b - a > 63) return false;
    if (b == a) { v = 0.0; return true; }
    char buf[64];
    const size_t len = b - a;
    std::memcpy(buf, piece.data() + a, len);
    buf[len] = '\0';
    char* end = nullptr;
    const double d = std::strtod(buf, &end);
    if (end != buf + len || !std::isfinite(d)) return false;
    v = d;
    return true;
}

// Parse "NAME(arg, arg) tok tok ..." into a RawLine. Returns false + msg on malformed shape.
bool split_instruction(std::string_view s, RawLine& out, std::string& msg) {
    size_t i = 0;
    const size_t sn = s.size();
    while (i < sn && (std::isalnum((unsigned char)s[i]) || s[i] == '_')) ++i;
    if (i == 0) { msg = "expected an instruction name"; return false; }
    out.name.resize(i);
    for (size_t k = 0; k < i; ++k) {
        unsigned char c = static_cast<unsigned char>(s[k]);
        out.name[k] = (c >= 'a' && c <= 'z') ? static_cast<char>(c - ('a' - 'A')) : static_cast<char>(c);
    }
    if (i < sn && s[i] == '[') {
        size_t close = s.find(']', i);
        if (close == std::string_view::npos) { msg = "unterminated '[' tag"; return false; }
        i = close + 1;
    }
    if (i < sn && s[i] == '(') {
        size_t close = s.find(')', i);
        if (close == std::string_view::npos) { msg = "unterminated '(' argument list"; return false; }
        size_t p0 = i + 1;
        while (true) {
            size_t comma = s.find(',', p0);
            const size_t stop = (comma == std::string_view::npos || comma > close) ? close : comma;
            const std::string_view piece = s.substr(p0, stop - p0);
            double v = 0.0;
            if (!parse_stim_double(piece, v)) {
                msg = "bad numeric argument '" + std::string(piece) + "'";
                return false;
            }
            out.args.push_back(v);
            if (stop == close) break;
            p0 = stop + 1;
        }
        i = close + 1;
    }
    if (i < sn && s[i] != ' ' && s[i] != '\t') {
        msg = "expected spacing between '" + std::string(s.substr(0, i)) + "' and its targets";
        return false;
    }
    while (i < sn) {   // targets: split on std::isspace, as aedf8c5's `istringstream >> tok` (rs-audit P1)
        while (i < sn && is_c_space(s[i])) ++i;
        const size_t b = i;
        while (i < sn && !is_c_space(s[i])) ++i;
        if (i > b) out.targets.emplace_back(s.data() + b, i - b);
    }
    return true;
}

// Build the node tree (handles nested REPEAT). Appends errors; returns the tree.
std::vector<Node> build_tree(const std::vector<std::pair<int, std::string_view>>& lines,
                             size_t& idx, bool in_block, std::vector<ParseError>& errors,
                             int depth) {
    std::vector<Node> out;
    if (!in_block) out.reserve(lines.size());
    while (idx < lines.size()) {
        int no = lines[idx].first;
        const std::string_view s = lines[idx].second;
        if (s == "}") {
            if (!in_block) errors.push_back({no, "unmatched '}'"});
            ++idx;
            if (in_block) return out;
            continue;
        }
        if (opens_block(s, "REPEAT")) {
            // rs-audit P1: the header is read as aedf8c5's `istringstream >> kw >> cnt >> brace` read it. `>> long long`
            // takes an optional sign and the digits and stops at the first other character, so `REPEAT 5{` is
            // cnt = 5, brace = "{" (stim accepts it too); a count with no digits, a negative or zero count, or an
            // overflow is malformed. `brace` is then the next whitespace-delimited token.
            size_t pos = 0;
            (void)next_ws_token(s, pos);                       // the keyword
            while (pos < s.size() && is_c_space(s[pos])) ++pos;
            const size_t sign_at = pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            const size_t dig_at = pos;
            while (pos < s.size() && std::isdigit((unsigned char)s[pos])) ++pos;
            long long cnt = -1;
            const bool cnt_ok = pos > dig_at && s[sign_at] != '-' &&
                                parse_nonneg_ll(s.substr(dig_at, pos - dig_at), cnt) && cnt >= 1;
            std::string_view brace = next_ws_token(s, pos);
            if (!cnt_ok || brace != "{") {
                errors.push_back({no, "malformed REPEAT (expected 'REPEAT <n> {')"});
                ++idx;
                if (!s.empty() && s.back() == '{') {
                    int d = 1;
                    while (idx < lines.size() && d > 0) {
                        const std::string_view t = lines[idx].second;
                        if (t == "}") --d;
                        else if (!t.empty() && t.back() == '{') ++d;
                        ++idx;
                    }
                }
                continue;
            }
            ++idx;
            if (depth >= kMaxRepeatDepth) {
                errors.push_back({no, "REPEAT nesting too deep (cap 256)"});
                int d = 1;
                while (idx < lines.size() && d > 0) {
                    const std::string_view t = lines[idx].second;
                    if (t == "}") --d;
                    else if (!t.empty() && t.back() == '{') ++d;
                    ++idx;
                }
                continue;
            }
            Node nd; nd.is_repeat = true; nd.repeat_count = cnt; nd.repeat_lineno = no;
            nd.children = build_tree(lines, idx, true, errors, depth + 1);
            out.push_back(std::move(nd));
            continue;
        }
        if (opens_block(s, "IF")) {
            size_t pos = 0;
            (void)next_ws_token(s, pos);
            std::string_view cond = next_ws_token(s, pos);
            std::string_view brace = next_ws_token(s, pos);
            std::string_view inline_tail = next_ws_token(s, pos);
            bool if_value = true;
            std::string_view rest = cond;
            if (!rest.empty() && rest[0] == '!') { if_value = false; rest.remove_prefix(1); }
            size_t lb = rest.find('[');
            size_t rb = rest.rfind(']');
            bool malformed = (brace != "{" || cond.empty() ||
                              lb == std::string_view::npos || rb == std::string_view::npos || rb <= lb);
            std::string_view if_name_sv;
            int if_bit = 0;
            if (!malformed) {
                if_name_sv = rest.substr(0, lb);
                std::string_view bit_sv = rest.substr(lb + 1, rb - lb - 1);
                long long v = -1;
                // rs-audit P1: std::stoll as in aedf8c5 (an optional sign: `d[-0]` and `d[+0]` are bit 0).
                if (!parse_stoll_full(bit_sv, v) || v < 0) malformed = true;
                // rs-audit P2: a bit index past INT_MAX used to be truncated by (int)v (d[4294967296] was bit 0, a
                // silently wrong circuit); -1 makes the emitter refuse it by name ("IF: bit index out of range").
                else if (v > INT_MAX) if_bit = -1;
                else if_bit = (int)v;
            }
            if (malformed || if_name_sv.empty()) {
                errors.push_back({no, "malformed IF (expected 'IF [!]name[bit] {')"});
                ++idx;
                if (!s.empty() && s.back() == '{') {
                    int d = 1;
                    while (idx < lines.size() && d > 0) {
                        const std::string_view t = lines[idx].second;
                        if (t == "}") --d;
                        else if (!t.empty() && t.back() == '{') ++d;
                        ++idx;
                    }
                }
                continue;
            }
            if (!inline_tail.empty()) {
                errors.push_back({no,
                    "inline IF body unsupported; put the body on separate lines"});
                ++idx;
                continue;
            }
            ++idx;
            if (depth >= kMaxRepeatDepth) {
                errors.push_back({no, "IF nesting too deep (cap 256)"});
                int d = 1;
                while (idx < lines.size() && d > 0) {
                    const std::string_view t = lines[idx].second;
                    if (t == "}") --d;
                    else if (!t.empty() && t.back() == '{') ++d;
                    ++idx;
                }
                continue;
            }
            Node nd; nd.is_if = true; nd.if_name = std::string(if_name_sv); nd.if_bit = if_bit;
            nd.if_value = if_value; nd.repeat_lineno = no;
            nd.children = build_tree(lines, idx, true, errors, depth + 1);
            out.push_back(std::move(nd));
            continue;
        }
        RawLine rl; rl.lineno = no;
        std::string msg;
        if (!split_instruction(s, rl, msg)) errors.push_back({no, msg});
        else { Node nd; nd.line = std::move(rl); out.push_back(std::move(nd)); }
        ++idx;
    }
    if (in_block) errors.push_back({lines.empty() ? 0 : lines.back().first, "REPEAT block not closed"});
    return out;
}

long long scan_max_qubit(const std::vector<Node>& nodes) {
    long long mx = -1;
    auto consider = [&](long long v) { if (v >= 0 && v <= kMaxQubitIndex && v > mx) mx = v; };
    for (const Node& nd : nodes) {
        if (nd.is_repeat || nd.is_if) {
            long long sub = scan_max_qubit(nd.children);
            if (sub > mx) mx = sub;
            continue;
        }
        for (std::string_view t : nd.line.targets) {
            if (t.empty()) continue;
            if (t[0] == '!' && t.size() > 1 && std::isdigit((unsigned char)t[1])) {
                t.remove_prefix(1);
            }
            if (t[0] == '*') {
                size_t b = 0;
                while (b < t.size() && t[b] == '*') ++b;
                if (b == t.size()) continue;
                t.remove_prefix(b);
            }
            const char c0 = t[0];
            if (c0 == '!' || c0 == 'X' || c0 == 'Y' || c0 == 'Z' ||
                c0 == 'x' || c0 == 'y' || c0 == 'z') {
                std::string_view body = (c0 == '!') ? t.substr(1) : t;
                size_t p = 0;
                while (p <= body.size()) {
                    size_t star = body.find('*', p);
                    std::string_view piece = (star == std::string_view::npos) ? body.substr(p) : body.substr(p, star - p);
                    if (!piece.empty() && piece[0] == '!') piece.remove_prefix(1);
                    if (piece.size() >= 2) {
                        char pc = (char)std::toupper((unsigned char)piece[0]);
                        if (pc == 'X' || pc == 'Y' || pc == 'Z') {
                            long long v = 0;
                            if (parse_stoll_full(piece.substr(1), v)) consider(v);   // stoll, as aedf8c5 (P1)
                        }
                    }
                    if (star == std::string_view::npos) break;
                    p = star + 1;
                }
                continue;
            }
            if (!std::isdigit((unsigned char)c0)) continue;
            long long v = 0;
            if (parse_nonneg_ll(t, v)) consider(v);
        }
    }
    return mx;
}

}  // namespace

ParsedStim parse_stim_circuit(const std::string& text) { return parse_stim_circuit(text, false); }

ParsedStim parse_stim_circuit(const std::string& text, bool track_source) {
    ParsedStim out;
    LineSplitter ls(text);
    size_t idx = 0;
    std::vector<Node> tree = build_tree(ls.lines, idx, false, out.errors, 0);
    // Phase 2 (stim_emit.cpp): MPP/SPP ancillas go ABOVE every user qubit so a desugar wire never
    // collides with one the circuit references later (pre-unroll scan is exact: qubit indices are
    // unroll-invariant). run_emitter walks the tree into `out` and sets out.circuit.n.
    out.num_user_qubits = (int)(scan_max_qubit(tree) + 1);
    stim_detail::run_emitter(out, tree, out.num_user_qubits, track_source);
    std::stable_sort(out.errors.begin(), out.errors.end(),  // phase-1 + phase-2 errors in source order
                     [](const ParseError& a, const ParseError& b) { return a.line < b.line; });
    if (!out.errors.empty()) {                              // any error => unusable circuit
        out.circuit = Circuit{};
        out.stream_line.clear();
        out.stream_step.clear();
    }
    return out;
}

}  // namespace qeccore
