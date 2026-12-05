// bare_state_memo.cpp — the process-level framed bare-state memo (see bare_state_memo.hpp).
#include "qeccore/bare_state_memo.hpp"

#include <cctype>
#include <cerrno>
#include <complex>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "qeccore/bare_state_errors.hpp"
#include "qeccore/clifford_tableau.hpp"
#include "qeccore/framed_superposition.hpp"

namespace qeccore {

namespace {

// ── Levers (read once) ────────────────────────────────────────────────────────────────────────
struct MemoConfig {
    bool enabled = true;
    bool verify = false;
    size_t cap_entries = 8;
    size_t cap_bytes = size_t(256) << 20;
    size_t cap_entry_bytes = size_t(16) << 20;
};

size_t parse_size_env(const char* name, size_t dflt) {
    const char* v = std::getenv(name);
    if (!v || !*v) return dflt;
    if (*v == '-' || *v == '+' || std::isspace((unsigned char)*v))
        throw std::invalid_argument(std::string(name) + "='" + v + "' is not a non-negative integer");
    char* end = nullptr;
    errno = 0;
    unsigned long long x = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE)   // refused by name: no silent default
        throw std::invalid_argument(std::string(name) + "='" + v + "' is not a non-negative integer");
    return (size_t)x;
}

const MemoConfig& memo_config() {
    static const MemoConfig cfg = [] {
        MemoConfig c;
        const char* m = std::getenv("XTIM_BARE_MEMO");
        if (m && *m) {
            std::string s(m);
            if (s == "0" || s == "off") c.enabled = false;
            else if (s == "verify") c.verify = true;
            else if (s != "1" && s != "on")   // refused by name: no silent default
                throw std::invalid_argument("XTIM_BARE_MEMO='" + s + "' is not understood (0|off|1|on|verify)");
        }
        c.cap_entries = parse_size_env("XTIM_BARE_MEMO_ENTRIES", c.cap_entries);
        c.cap_bytes = parse_size_env("XTIM_BARE_MEMO_MB", c.cap_bytes >> 20) << 20;
        c.cap_entry_bytes = parse_size_env("XTIM_BARE_MEMO_ENTRY_MB", c.cap_entry_bytes >> 20) << 20;
        return c;
    }();
    return cfg;
}

// ── Captured value: the fresh build's output in PLAIN (non-budgeted) storage ──────────────────
struct Captured {
    Frame U;                                  // the frame in the build's shape (S2-T3: compact), caches not kept
    std::vector<uint8_t> eps;
    std::vector<int> free;
    int chi = 0;
    std::vector<std::vector<uint8_t>> sigma;  // entry i's sign pattern over `free`
    std::vector<std::complex<double>> coeff;  // entry i's coefficient
    size_t bytes = 0;                         // key + value estimate (what the byte cap counts)

    static Captured capture(const FramedBareState& s, size_t key_bytes) {
        Captured c;
        c.U = s.state.U;
        c.U.invalidate_caches();
        c.eps = s.state.eps;
        c.free = s.state.free;
        c.chi = s.chi;
        const int x = s.state.chi();
        c.sigma.reserve((size_t)x);
        c.coeff.reserve((size_t)x);
        for (int i = 0; i < x; ++i) {
            c.sigma.push_back(unpack_key(s.state.key(i), s.state.k()));
            c.coeff.push_back(s.state.coeff(i));
        }
        c.bytes = key_bytes + bare_state_entry_bytes(s);
        return c;
    }

    // Exactly FramedSuperposition::from_css's field assignments, from the captured copies.
    FramedBareState restore() const {
        FramedBareState out;
        FramedSuperposition L(0);                 // U is assigned below: no n-qubit placeholder frame (as from_css)
        L.U = U;
        L.eps = eps;
        L.free = free;
        auto& eb = L.entries();
        eb.resize(sigma.size());
        for (size_t i = 0; i < sigma.size(); ++i) {
            eb[i].first = pack_key(sigma[i], "bare-state memo");
            eb[i].second = coeff[i];
        }
        L.sync_alpha_k();
        out.state = std::move(L);
        out.rejected = false;
        out.reject_gate_index = -1;
        out.chi = chi;
        return out;
    }
};

struct Memo {
    std::mutex m;
    using Entry = std::pair<std::string, std::shared_ptr<const Captured>>;
    std::list<Entry> lru;                                   // front = most recently used
    std::unordered_map<std::string, std::list<Entry>::iterator> index;
    size_t bytes = 0;
    size_t cap_entries = 0, cap_bytes = 0, cap_entry_bytes = 0;
    bool caps_init = false;
    BareStateMemoStats st;

    void init_caps_locked() {
        if (caps_init) return;
        cap_entries = memo_config().cap_entries;
        cap_bytes = memo_config().cap_bytes;
        cap_entry_bytes = memo_config().cap_entry_bytes;
        caps_init = true;
    }
    void evict_to_caps_locked(size_t extra_bytes) {
        while (!lru.empty() && (lru.size() + 1 > cap_entries || bytes + extra_bytes > cap_bytes)) {
            Entry& e = lru.back();
            bytes -= e.second->bytes;
            index.erase(e.first);
            lru.pop_back();
            ++st.evictions;
        }
    }
    std::shared_ptr<const Captured> lookup(const std::string& key) {
        std::lock_guard<std::mutex> g(m);
        init_caps_locked();
        auto it = index.find(key);
        if (it == index.end()) { ++st.misses; return nullptr; }
        lru.splice(lru.begin(), lru, it->second);   // touch
        ++st.hits;
        return it->second->second;
    }
    // Would an entry of `bytes` be stored? Asked BEFORE the capture copy, so a state over the
    // per-entry cap (or the total cap, or with no entry slots) costs nothing on a miss.
    bool admits(size_t bytes) {
        std::lock_guard<std::mutex> g(m);
        init_caps_locked();
        if (bytes > cap_entry_bytes || bytes > cap_bytes || cap_entries == 0) { ++st.skipped; return false; }
        return true;
    }
    void store(const std::string& key, std::shared_ptr<const Captured> c) {
        std::lock_guard<std::mutex> g(m);
        init_caps_locked();
        if (index.count(key)) return;                 // raced: another thread stored it first
        if (c->bytes > cap_entry_bytes || c->bytes > cap_bytes || cap_entries == 0) { ++st.skipped; return; }
        evict_to_caps_locked(c->bytes);
        bytes += c->bytes;
        lru.emplace_front(key, std::move(c));
        index[key] = lru.begin();
        ++st.stores;
    }
};

Memo& memo() {
    static Memo* m = new Memo();   // never destroyed: outlives every static-destruction-order user
    return *m;
}

void put_i32(std::string& s, int v) {
    char b[4];
    std::memcpy(b, &v, 4);
    s.append(b, 4);
}

bool paulis_equal(const Pauli& a, const Pauli& b) {
    return a.n == b.n && a.phase == b.phase && a.x == b.x && a.z == b.z;
}

bool tableaus_identical(const CliffordTableau& A, const CliffordTableau& B, const std::string& tag, std::string* why) {
    auto fail = [&](const std::string& w) { *why = tag + w; return false; };
    if (A.n != B.n) return fail("n");
    if (A.Xrow.size() != B.Xrow.size() || A.Zrow.size() != B.Zrow.size()) return fail("tableau row count");
    for (size_t i = 0; i < A.Xrow.size(); ++i)
        if (!paulis_equal(A.Xrow[i], B.Xrow[i])) return fail("Xrow[" + std::to_string(i) + "]");
    for (size_t i = 0; i < A.Zrow.size(); ++i)
        if (!paulis_equal(A.Zrow[i], B.Zrow[i])) return fail("Zrow[" + std::to_string(i) + "]");
    if (A.dual_valid() != B.dual_valid()) return fail("dual validity");
    if (A.dual_valid())
        for (int i = 0; i < A.n; ++i) {
            if (!paulis_equal(A.xinv_row(i), B.xinv_row(i))) return fail("Xinv[" + std::to_string(i) + "]");
            if (!paulis_equal(A.zinv_row(i), B.zinv_row(i))) return fail("Zinv[" + std::to_string(i) + "]");
        }
    return true;
}

// Field by field when the two frames have the same parts layout (shape, π, the same pending gates C): the blocks
// then decide. Otherwise (one already expanded or flushed by a reader) the dense expansions of copies are compared —
// the bytes every dense reader sees (I2/I3).
bool frames_identical(const Frame& A, const Frame& B, std::string* why) {
    if (A.n != B.n) { *why = "frame n"; return false; }
    bool same_parts = A.expanded() == B.expanded() && A.gates().size() == B.gates().size();
    for (size_t i = 0; same_parts && i < A.gates().size(); ++i) {
        const Frame::LeftGate &ga = A.gates()[i], &gb = B.gates()[i];
        same_parts = ga.kind == gb.kind && ga.a == gb.a && ga.b == gb.b;
    }
    if (!same_parts) {
        Frame a = A, b = B;
        return tableaus_identical(a.dense(), b.dense(), "", why);
    }
    if (!A.expanded()) {
        if (A.support_rows() != B.support_rows()) { *why = "frame support rows"; return false; }
        if (A.support_wires() != B.support_wires()) { *why = "frame support wires"; return false; }
        for (int a = 0; a < A.n; ++a)
            if (A.pi(a) != B.pi(a)) { *why = "frame pi[" + std::to_string(a) + "]"; return false; }
    }
    return tableaus_identical(A.block(), B.block(), A.expanded() ? "" : "block ", why);
}

}  // namespace

// ── Public API ────────────────────────────────────────────────────────────────────────────────

std::string bare_state_memo_key(const Circuit& circ) {
    std::string key;
    key.reserve(4 + 16 * circ.stream.size());
    put_i32(key, circ.n);
    for (const Instr& ins : circ.stream) {
        if (ins.kind != Instr::Kind::Gate) continue;   // the build's read set: Gate instructions only
        put_i32(key, (int)ins.gate);
        put_i32(key, (int)ins.targets.size());
        for (int t : ins.targets) put_i32(key, t);
    }
    return key;
}

size_t bare_state_entry_bytes(const FramedBareState& s) {
    // S2-T3: the frame's parts as captured (the block's rows, its dual when valid, the index maps and C) — a compact
    // Clifford frame is O(n') here, not O(n'²). S2-T10a: Frame::parts_bytes, without the rows / inverse-image caches —
    // the captured copy holds none, and the caller passes the built state (whose caches may exist), not the copy.
    const Frame& F = s.state.U;
    size_t b = sizeof(Captured) + F.parts_bytes();
    b += s.state.eps.size() + s.state.free.size() * sizeof(int);
    const size_t x = (size_t)s.state.chi(), r = (size_t)s.state.k();
    b += x * (sizeof(std::vector<uint8_t>) + sizeof(std::complex<double>) + r + 32 /* heap chunk */);
    return b;
}

bool bare_states_identical(const FramedBareState& a, const FramedBareState& b, std::string* why) {
    auto fail = [&](const std::string& w) { if (why) *why = w; return false; };
    if (a.rejected != b.rejected) return fail("rejected flag");
    if (a.reject_gate_index != b.reject_gate_index) return fail("reject_gate_index");
    if (a.chi != b.chi) return fail("chi field");
    if (a.rejected) return true;
    const FramedSuperposition& A = a.state;
    const FramedSuperposition& B = b.state;
    if (A.n() != B.n()) return fail("n");
    // S2-T3: the Frame field by field — shape (F_S, W_S, π), the pending gates C and the block U0 (rows, dual validity,
    // dual rows). Two frames of different shape are compared on their dense expansions (copies).
    std::string fwhy;
    if (!frames_identical(A.U, B.U, &fwhy)) return fail(fwhy);
    if (A.eps != B.eps) return fail("eps");
    if (A.free != B.free) return fail("free");
    if (A.k() != B.k()) return fail("k");
    if (A.chi() != B.chi()) return fail("chi (entry count)");
    if (A.alpha->k() != B.alpha->k()) return fail("alpha k");
    for (int i = 0; i < A.chi(); ++i) {
        if (A.key(i) != B.key(i)) return fail("sigma[" + std::to_string(i) + "]");
        const std::complex<double>& ca = A.coeff(i);
        const std::complex<double>& cb = B.coeff(i);
        if (std::memcmp(&ca, &cb, sizeof ca) != 0) return fail("coeff[" + std::to_string(i) + "] (bits)");
    }
    return true;
}

BareStateMemoStats bare_state_memo_stats() {
    Memo& M = memo();
    std::lock_guard<std::mutex> g(M.m);
    M.init_caps_locked();
    BareStateMemoStats s = M.st;
    s.entries = M.lru.size();
    s.bytes = M.bytes;
    s.cap_entries = M.cap_entries;
    s.cap_bytes = M.cap_bytes;
    s.cap_entry_bytes = M.cap_entry_bytes;
    s.enabled = memo_config().enabled;
    s.verify = memo_config().verify;
    return s;
}

void bare_state_memo_clear() {
    Memo& M = memo();
    std::lock_guard<std::mutex> g(M.m);
    M.lru.clear();
    M.index.clear();
    M.bytes = 0;
}

void bare_state_memo_reset_stats() {
    Memo& M = memo();
    std::lock_guard<std::mutex> g(M.m);
    M.st = BareStateMemoStats{};
}

void bare_state_memo_set_caps(size_t max_entries, size_t max_bytes) {
    Memo& M = memo();
    std::lock_guard<std::mutex> g(M.m);
    M.init_caps_locked();
    M.cap_entries = max_entries;
    M.cap_bytes = max_bytes;
    // evict_to_caps_locked bounds (size + 1, bytes + extra) for an incoming entry; bound the
    // current contents exactly here.
    while (!M.lru.empty() && (M.lru.size() > M.cap_entries || M.bytes > M.cap_bytes)) {
        Memo::Entry& e = M.lru.back();
        M.bytes -= e.second->bytes;
        M.index.erase(e.first);
        M.lru.pop_back();
        ++M.st.evictions;
    }
}

void bare_state_memo_set_entry_cap(size_t max_entry_bytes) {
    Memo& M = memo();
    std::lock_guard<std::mutex> g(M.m);
    M.init_caps_locked();
    M.cap_entry_bytes = max_entry_bytes;
}

FramedBareState build_bare_state_framed(const Circuit& circ) {
    const MemoConfig& cfg = memo_config();
    Memo& M = memo();
    // Bypass: disabled, or a test seam is installed (g_bare_state_test_hook corrupts the assembled
    // state on purpose — a memoised result would hide it; g_parity_form_general_completion builds the
    // other completion route — a memoised state of either route would hide a difference between them).
    if (!cfg.enabled || g_bare_state_test_hook || g_parity_form_general_completion) {
        { std::lock_guard<std::mutex> g(M.m); ++M.st.bypassed; }
        return build_bare_state_framed_uncached(circ);
    }
    const std::string key = bare_state_memo_key(circ);
    if (std::shared_ptr<const Captured> hit = M.lookup(key)) {
        FramedBareState out = hit->restore();
        if (cfg.verify) {
            FramedBareState fresh = build_bare_state_framed_uncached(circ);
            std::string why;
            if (!bare_states_identical(out, fresh, &why))
                throw BareStateInvariantError(
                    "bare-state memo verify: the memoised state differs from a fresh build (" + why +
                    ") — the memo key does not capture the build's full input; refusing");
        }
        return out;
    }
    FramedBareState out = build_bare_state_framed_uncached(circ);
    if (out.rejected) {
        { std::lock_guard<std::mutex> g(M.m); ++M.st.skipped; }
        return out;
    }
    const size_t nbytes = key.size() + bare_state_entry_bytes(out);
    if (M.admits(nbytes)) {                       // size known before any copy: over a cap = no copy
        auto cap = std::make_shared<const Captured>(Captured::capture(out, key.size()));
        M.store(key, std::move(cap));
    }
    return out;
}

}  // namespace qeccore
