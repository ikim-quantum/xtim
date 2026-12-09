#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include "qeccore/stim_parse.hpp"
#include "qeccore/dem_pe_per_shot.hpp"
#include "qeccore/dem_decompose.hpp"

namespace qeccore {

// EXP-fix (owner): the dimension cap on one fault's DEM support span. A fault whose law spans more
// than 2^kDemSupportCap signatures is refused by name ("the Clifford error this fault leaves
// triggers too many detectors").
constexpr int kDemSupportCap = 12;   // owner 2026-10-22: 10 -> 12

// Test-API census of the per-fault DEM laws (G-DEM-* gates; nullptr in production). One record per
// channel instance that reached the solve, in stream order.
struct DemLawCensus {
    // twirl-routes T1: every Clifford law comes from the ONE stabilizer-twirl routine (fault_record_law.hpp):
    // rho = the fair-coin rank of the fault's record table on its randomized targets, kappa = its Born directions.
    struct Comp {
        char kind;      // 'P' Pauli, 'C' uniform coset (kappa = 0, or a uniform Born quotient), 'M' Born mixture
                        // (kappa > 0, not uniform), 'L' list (per-shot expectation-column law)
        double p;
        int kappa;      // Born directions of the record table (randomized / list), else 0
        int rho;        // fair coins of the record table (the support dimension before any Born law), else 0
        int v;          // the support dimension the cap is applied to (coset v, mixture / list d)
        // demfb G3 (filled only for the census): the alternative's law on the DEM targets (sorted target ids):
        // uniform on off + span(W) ('P': W empty; 'C'), or the points sup (each + span(W), weights) ('M' / 'L').
        std::vector<int> off;
        std::vector<std::vector<int>> W;
        std::vector<std::pair<std::vector<int>, double>> sup;
        std::vector<std::pair<int, int>> fac;   // the alternative: (position in the instance's qubit list, 0 X 1 Y 2 Z)
    };
    struct Inst {
        int k;          // deferred stream index
        int li = -1;    // demfb G2: the noise instruction's ordinal among the deferred stream's noise instructions
        int site = -1;  //   and its user noise site (the ordinal among the user's noise instructions; -1: inserted)
        std::string channel;
        std::string route;    // pauli_old | joint_fwht (all-Pauli instances) | erasure (>= 1 Clifford record)
        std::string status;   // ok | overmix | negative | approx_disjoint | approx_threshold | first_order
        int rank;             // signature rank of the Pauli alternatives' solve, else -1
        std::vector<Comp> comps;
        long long kept = 0;   // erasure: lines the instance's Clifford records emit
        double dropped = 0.0; // erasure: their Clifford mass in patterns of weight > clifford_cutoff
    };
    std::vector<Inst> inst;
    long born_sums = 0;     // Born-law node + leaf evaluations (enumerate) / leaves + cosets (the coset law) per law
    long coset_laws = 0;    // explaw: Born laws (DEM + per-shot column walks) routed to the coset-of-X-span law
    double coset_work = 0;  //   and their work (CosetLawTable::work: O(s d + ... + d 2^d) operations)
    // demfb (option OC): residual classical feedback folded into the record sets.
    long fb_ops = 0;            // residual (non-coherentized) feedback ops relabelled (0: the fold is dead)
    long fb_q_corrections = 0;  // fault alternatives whose L_f != L (some Q_j != I): every alternative, counted up front
    long fb_q_pairs = 0;        //   their (alternative, op) pairs with Q_j != I
    std::vector<int> fb_touched;   // DEM targets whose record functional the fold changed (sorted)
    // The xdem atom census (census only, format="xdem"; test API xdem_atom_lines): every channel alternative with
    // p > 0 and every readout flip, as the exact engine's forced-fault address — a user noise-site alternative (site,
    // target, word; any frame relabelling undone through Instr::frame_prov), or a record flip (record; an M(p) readout
    // flip or its coherentized fold) — with its converter key sig (flips, x ids, tau ids), its readout flips (the
    // key's flip ids) and its x-patterns x ((group, pattern) by group; empty for a readout flip), the xdem error line carrying its own line key (-1: none, or a
    // conventional output) and the user step of its noise site (a readout flip: of its Measure). site = -2: a deferred
    // noise instruction without provenance (unaddressable). Read by NO emission path: the text is unchanged.
    struct Atom {
        int site = -1;
        int target = -1;
        std::string word;
        int record = -1;
        double p = 0.0;
        std::vector<int32_t> sig, flips;
        std::vector<std::pair<int, uint32_t>> x;
        int line = -1;
        int step = -1;
    };
    std::vector<Atom> atoms;
};

// Stim-compatible detector error model export (production roadmap R3).
//
// CONTRACT (2026-06-19, magic-state-prep completeness + reject region — supersedes the
// per-read/per-column "REFUSE" outcomes described in the algebra notes below; the algebra
// itself is unchanged, only what we DO with a non-Pauli effect):
//   * A non-Pauli (odd-S / CZ) effect on a MEASURED DETECTOR read is no longer a refusal. Since
//     3.1.10 the targets fed by such randomized reads get their EXACT joint law (until 3.1.9: each
//     read an independent fair coin — wrong whenever the flips correlate): with A_t = s_t E^dag D_t E
//     the flip pattern's Fourier transform is <prod_{t in S} A_t> on the bare state, supported on
//     the subsets whose frame X-part lies on free generators. This is the stabilizer-twirled
//     Pauli channel of the residual (each stabilizer coset weighted |sum_g c_{Pg} chi(g)|^2, with
//     its deterministic signature). EXP-fix (2026-10-21, design decision, an internal derivation
//     note's "Noise model"): each such fault's law is classified — a uniform coset c' + W (twirl-routes T1:
//     the ONE stabilizer-twirl routine's record table, fault_record_law.hpp: GF(2) coins + a Born law on
//     its kappa <= k directions only) or a Born mixture. dem-erasure (2026-10-30):
//     every such fault is its own tagged RECORD (an unheralded erasure: p, v signature directions,
//     offset), emitted as its patterns of detector weight <= clifford_cutoff at the closed-form q
//     (see kDemCliffordCutoffDefault below); the Pauli alternatives of the instance are solved
//     alone (stim's rules, below). The SUPPORT DIMENSION v is capped at kDemSupportCap = 12 at the
//     exact cutoff and for explicit-support laws ("the Clifford error this fault leaves triggers too
//     many detectors"); at a finite cutoff a coset fault is capped by its candidate count instead.
//   * A fault is classified by the MAGNITUDE of the logical observables (the PAULI_EXPECTATION
//     columns): if every |<P_r>| is preserved it is Pauli-correctable (an ordinary DEM edge, with a
//     logical-observable flip on each sign-changed column); if some |<P_r>| changes it is
//     detectable-but-not-Pauli-correctable -> emitted NOWHERE in the DEM and FLAGGED in
//     `postselect_faults` (its detector signature + probability), so the user chooses to post-select
//     it or budget it. `reject_detectors` is the derived union convenience (the blunt policy), NOT a
//     forced reject — we flag the not-correctable faults, we do not force post-selection.
//   * COMPLETENESS GATE: a fault that changes a magnitude but fires no detector (or whose change
//     survives the accepted branch) is an undetectable logical error -> the export REFUSES loudly
//     (res.error), because the circuit under-declares its post-selection syndrome.
// See cpp/include/qeccore/dem_classify.hpp (the classifier); the full rationale is in an internal
// design note (2026-06-19, not shipped).
//
// Pipeline: parse -> defer_measurements -> build_propagation_table -> per noise channel,
// enumerate the alternatives (the same per-qubit / per-pair channel granularity as the
// sampler) and compute each alternative's DETERMINISTIC record-flip mask from its
// end-of-circuit propagated error D = gamma * X^v * Delta(a, B):
//   * Z-read on wire q:   flip = v[q]          (a and B commute with Z -- always exact);
//   * X-read on wire q:   flip = (a[q] == 2);  REFUSED if a[q] is odd (the error rotates
//                         the read X<->Y: the deviated outcome is a different observable's
//                         coin, NOT a record flip) or if B has any CZ incident on q (the
//                         read operator gains Z_partner: an outcome-conditional flip);
//   * Y-read on wire q:   flip = (a[q] == 2) XOR v[q], same refusal conditions.
// The refusals are the DEM determinism gate: a DEM `error(p) D... L...` line asserts a fixed
// flip set, so any alternative whose effect is outcome-dependent makes the circuit
// NON-EXPRESSIBLE as a DEM and the export fails loudly (never silently approximates).
// The gate is per-read and state-free, hence SOUND but CONSERVATIVE: it can refuse cases
// that are in fact expressible (e.g. a propagated CZ incident on an X read whose partner
// wire is deterministically |0> -- the conditional flip is then a deterministic no-op; or a
// rotated read inside a multi-read parity that stays deterministic jointly). When every
// alternative is accepted, C^dag R_j C = +-R_j exactly per read, so the deviated JOINT read
// distribution is the reference distribution shifted by the flip mask -- exact, including
// detector correlations (verified against exact statevector enumeration on T/CCZ circuits).
//
// CH-class residuals (dem-ch, 2026-11-03): when both diagonal builds reject, the table is rebuilt with the samplers'
// PPR retry. An alternative firing such an atom has a general Clifford end error E (its composed tableau, built per
// alternative); every DEM statement is then about the pullbacks Q = E^dag M E: a read with Q = +-R is a deterministic
// flip, any other read is randomized and the targets it feeds get the null-form record table over the pullbacks
// (build_record_table_pullbacks, record_general.hpp); everything downstream is unchanged. A CH-class circuit with
// RESIDUAL classical feedback is refused by name (the per-fault Q correction is derived for diagonal residuals only).
//
// Circuit-level gate (Stim parity): every detector/observable parity must be DETERMINISTIC
// under noiseless execution -- checked exactly via the Born probability of the parity Pauli
// (product of the read Paulis over the channel's record set) on the deduced bare state.
//
// Probability semantics (pinned against real Stim, see tests/test_dem_stim.py):
//   * within a channel, alternatives with identical (D, L) signatures merge by probability
//     ADDITION (mutually exclusive outcomes of one categorical channel);
//   * a channel with >= 2 distinct signatures is converted EXACTLY to independent error
//     mechanisms by the Walsh-Hadamard solve over the signature group (twirl-routes T3: ONE solver,
//     the fast WHT of solve_mixture_fwht for every all-Pauli instance — the naive 4^m transform it
//     replaced agrees to rounding) (this is what Stim
//     does for DEPOLARIZE1/2 and exactly-convertible PAULI_CHANNEL_1/2: e.g. symmetric
//     depolarize1 with 3 distinct signatures gives q = (1 - sqrt(1 - 4p/3))/2 per
//     mechanism). If the solve fails (a Fourier coefficient <= 0, i.e. over-mixing, or a
//     negative mechanism probability, i.e. the channel is not a product of independent
//     flips -- Stim's `approximate_disjoint_errors` territory), the export REFUSES unless
//     `approximate_disjoint_errors` > 0 (stim's semantics: True = 1; a float t approximates only
//     if every probability argument of the channel is <= t, else refuses naming the argument);
//     the approximation makes each merged signature an independent mechanism with its summed
//     disjoint probability (exact to first order). xtim converts in SIGNATURE space, so it is
//     exact on some channels stim (Pauli space) approximates — e.g. PAULI_CHANNEL_1(0.1,0.1,0)
//     before a Z read is the single mechanism error(0.2);
//   * across channels, mechanisms with identical signatures compose by independent XOR:
//     p (+) q = p + q - 2pq;
//   * empty-signature mechanisms are dropped (Stim drops undetectable errors); detectors /
//     declared observables not covered by any error get bare `detector Dk` /
//     `logical_observable Lk` lines (Stim's convention; coordinates are omitted --
//     parseability, not cosmetics).
//
// PAULI_EXPECTATION L-columns (xtim M2). Each PAULI_EXPECTATION declaration becomes one
// additional L-column, indexed AFTER all OBSERVABLE_INCLUDE observables, both in
// declaration order (THE ordering contract: with O observables and R declarations,
// expectation r is column L(O+r)). The per-mechanism bit asserts "this mechanism flips
// the SIGN of declared Pauli r" — sound because a kept mechanism then satisfies
// E†PE = ±P exactly, so a decoder's predicted flip is exactly a sign on the raw
// per-shot expectation value (no re-simulation).
//
// The ±1-expressibility condition (derived from the conjugation algebra; the same gate
// as the per-read rules above, generalized to a multi-qubit Pauli): write the
// mechanism's end-of-circuit propagated error E = gamma · X^v · Delta(a, B) and the
// declared Pauli P = i^{#Y} X^x Z^z. Since Delta is diagonal,
//     Delta† P Delta = P · (Delta_x† Delta),  Delta_x = X^x Delta X^x,
// and the diagonal correction Delta_x† Delta factorizes per term of Delta's exponent:
//   * S-power a_q on q in supp(x):  factor i^{-a_q} · Z_q^{a_q mod 2}
//       - a_q odd  -> a leftover Z_q (and an i phase): E†PE rotates P to a DIFFERENT
//         observable (the X<->Y rotation), NOT a sign — non-expressible;
//       - a_q == 2 -> scalar -1: a clean sign flip;
//   * CZ-arm B_{ij}: leftover Z_j if exactly one endpoint lies in supp(x), and
//     -Z_i Z_j if both do — either way a leftover Z-dressing on the operator,
//     non-expressible (the flip would be outcome/state-conditional).
// Hence E†PE = ±P  iff  no odd S-power and no CZ-arm of the propagated Delta touches
// supp(x), and then the sign is
//     (-1)^( |{q : v_q ∧ z_q}|  +  |{q in supp(x) : a_q == 2}| )
// (X^v anticommuting with P's Z-content, plus the even-S-power Z-layer on P's
// X-support). Any alternative violating the condition REFUSES the export, naming the
// column and the mechanism (same honest-gate philosophy: never approximate). As with
// the read gate, the condition is per-alternative and state-free — sound, possibly
// conservative.
//
// Declared byproduct frame (3.1.10). A column declared with frame records rec[..] reports
// (-1)^{frame parity}·<P>; in deferred space each frame record is the terminal read R_j of its own
// wire, so the column is the expectation of the frame-folded operator P' = P·Π_{j∈frame} R_j and
// every rule above (the ±1 sign, the magnitude classifier, the completeness gate, beta0) is applied
// to P', not to P. A gate fault that reaches the column only through a frame record (Z before the
// MX of a Bell half) is thereby an ordinary mechanism on L(O+r), exactly like its readout twin
// MX(p); a non-Pauli fault on a frame read (a T-residual S on it) is classified/refused like one on
// P itself. 3.1.4-3.1.9 applied the rules to P alone and dropped such mechanisms.
//
// Meaning of an expectation L-flip (3.1.10, explicit): the mechanism's propagated action
// multiplies P' by -1 (E^dag P' E = -P'), i.e. it multiplies the reported <P> by -1, with the
// records relabelled by the mechanism's own record flips. This is an operator statement, defined
// for ANY noiseless value: 0, 1/sqrt2 (logical Paulis of a magic state) or branch-dependent (a
// column without a frame whose value varies with the records). Such columns are exported, never
// refused. A mechanism whose action on P' is not +-1 (a Clifford residual: odd S-power or CZ arm
// on P''s X-support) is emitted as a sign only when the column's noiseless value is nonzero and
// the magnitude classifier certifies it; on a zero-valued column it is flagged for post-selection
// (it fires a detector) or the export refuses (it fires none).
//
// Back-compat surface (the chosen opt-out): include_expectations defaults ON — a DEM
// asked for on a circuit with PAULI_EXPECTATION declarations speaks for ALL of them or
// refuses loudly. The explicit opt-out (include_expectations = false) reproduces the
// pre-M2 export (expectation channels ignored) byte-for-byte: a consumer that only
// decodes detectors/observables (the classic Stim workflow) is asking a strictly
// weaker, still-honest question, so the opt-out changes the question asked — never the
// fidelity of the answer. A flag (rather than refusal-only) was chosen because the
// non-expressibility of one declared Pauli says nothing about the validity of the
// detector/observable model, which remains exactly as exportable as before.
struct DemExportResult {
    bool ok = false;
    std::string dem;                       // valid iff ok (Stim DEM text)
    std::vector<ParseError> parse_errors;  // non-empty => parse-level failure
    bool rejected = false;                 // pipeline reject (propagation table / bare state)
    int  reject_gate_index = -1;           // valid when rejected
    std::string error;                     // non-expressible diagnostic (!ok, parse ok, !rejected)
    std::vector<int> dropped_observables;  // observable indices removed (gauge observables with drop_gauge_observables=true)
    std::vector<int> reject_detectors;     // detectors to post-select on (not-Pauli-correctable faults)
    // The determinism refusal ("non-deterministic detector D<k> ...", `error` names the first): EVERY checked
    // detector and observable whose noiseless parity is not deterministic, "D<k>" then "L<k>", ascending (the
    // Python XtimDemError hint lists them). Empty on every other outcome.
    std::vector<std::string> nondeterministic_targets;
    // Parallel to nondeterministic_targets: each target's noiseless parity expectation <P>, signed relative to the
    // noiseless reference sample when nondeterministic_sign_known. When the reference is over the capacity limit or
    // the memory budget the sign is unknown (the refusal message prints +-|<P>|): then only the magnitudes are
    // meaningful and nondeterministic_sign_known is false. The Python hint names the magic-readout case first when any
    // magnitude is strictly between 0 and 1.
    std::vector<double> nondeterministic_expectations;
    bool nondeterministic_sign_known = true;
    // Not-Pauli-correctable faults to FLAG (the user chooses to post-select these or budget them).
    // Each: (sorted detector signature it flips/randomizes, probability). reject_detectors above is
    // the derived union convenience only.
    std::vector<std::pair<std::vector<int>, double>> postselect_faults;
    // PAULI_EXPECTATION columns with NO DEM concept (3.1.12 owner rule): (declaration index r,
    // reason). Their noiseless per-shot value varies shot by shot; L(O+r) stays reserved but no
    // line, mechanism, flag or refusal is emitted for it.
    // With include_expectations = false the same field also REPORTS, per (column, fault
    // location), the findings that refuse the export with include_expectations = true (the
    // completeness gate "non-fault-tolerant circuit (<loc>): ..." and the two "accepted branch
    // was not verified" refusals), each suffixed "(reported, not refused:
    // include_expectations=False)". In that mode no expectation column was requested and the
    // detector/observable DEM carries EVERY fault on its det/obs signature: nothing is refused,
    // flagged (postselect_faults / reject_detectors are empty) or dropped on column grounds
    // (owner decision 2026-10-12, coordinator ruling).
    std::vector<std::pair<int, std::string>> dropped_expectation_columns;
    // dem-erasure: the Clifford records (one per twirled Clifford fault, `error[clifford:f<id>]`
    // lines) and their total probability mass in patterns flipping more than clifford_cutoff
    // detectors (dropped; 0 at the exact cutoff). Also in the DEM text's `# clifford` summary line.
    int clifford_faults = 0;
    double clifford_dropped_mass = 0.0;
};

// dem-erasure (design note signed 2026-10-30). Each twirled Clifford fault (a uniform coset c + W of
// dimension v >= 1 on the DEM targets) is its OWN record: never merged across faults (only identical
// laws of one channel instance merge, p1 + p2), never folded into the Pauli mechanisms. Its lines are
// the patterns of c + W, each an independent mechanism at the closed-form q (erasure_q), tagged
// `error[clifford:f<id>](q)` after a `# clifford f<id>: ...` header. clifford_cutoff t keeps the
// patterns flipping <= t DETECTORS (observable-only patterns always); kDemCliffordCutoffExact (-1, opt-in)
// keeps all (the exact split; the kDemSupportCap cap on v applies, its refusal names the exact request as the cause). At a finite t the cap on v is
// lifted for coset laws: a fault is refused only past 2^kDemSupportCap candidate patterns. An explicit-support
// (G / L) record is its own exact FWHT solve, or its disjoint law (`first_order=1`) when that solve is Negative;
// the Pauli alternatives of a mixed instance are solved alone, their disjoint law when Negative (census status
// first_order) — never a refusal the pre-erasure joint solve did not have. The weight counts the offset's
// detectors, so the cutoff equals the exact split only from the largest pattern weight up (which can exceed v).
// Owner 2026-11-02 (stage dem-t2): the default is t = 2 again (graphlike, matching-friendly; dropped patterns can
// lower the suppression order, and the dropped Clifford mass is reported). The EXACT split (kDemCliffordCutoffExact)
// is opt-in (Python clifford_cutoff=math.inf / None, CLI --clifford-cutoff inf).
constexpr int kDemCliffordCutoffExact = -1;
constexpr int kDemCliffordCutoffDefault = 2;

// dem-erasure-out (owner 2026-11-03: a RESEARCH option; the output is NOT ingestible by stim or any decoder).
// erasure = true writes every uniform-COSET Clifford record as ONE line instead of its patterns:
//     erasure[clifford:f<id>](p) <offset targets> | <gen 1 targets> | ... | <gen v targets>
// meaning: with probability p (the record's raw fault probability, not erasure_q's q), flip offset + a uniformly
// random element of span(gens) (offset = c reduced on the generators' pivots, base included; gens = the v rows of
// the weight split; targets D#/L# ascending). No cutoff applies to these lines and nothing is enumerated (cost
// linear in v), so the kDemSupportCap / candidate-count refusals do not apply to coset records here. Explicit-
// support (G / L / Born-mixture) records are not cosets: they keep their pattern lines (cutoff applies) and their
// header says "(not a coset; patterns)". The summary line ends " mode=erasure". erasure = false: byte-identical
// to the pre-option output. erasure with decompose_errors is refused (an erasure line is a law, not a mechanism).

// trusted_detectors / trusted_observables: ids whose determinism has been certified EXTERNALLY
// against the TRUE bare state (e.g. a from_state-compiled sampler's channel_report, whose
// composed state includes a carried INPUT_QUBITS port the text alone cannot express).  For those
// ids the text-only determinism gate is skipped; every other id is still gated.  The error
// mechanisms themselves are state-free Clifford flip propagation, so a trusted id changes ONLY
// the gate, never the emitted DEM columns.  Callers MUST pass only ids certified by an exact
// bare-state check — a wrongly trusted gauge detector yields a silently wrong DEM.
// Output format. Stim (default): the export above, byte for byte.
// Xdem: the xdem text (SPEC-approved-2026-11-15 §2-§3; reader xdem_file.hpp, writer xdem_writer.hpp). The
// alternatives run through the skeleton walk with tau ids appended to the converter key; each converted mechanism
// becomes an xdem line key (flips, strict tau, E^< / E^> split at Gl, each field folded, side of t_c), merged
// strictly and listed in time order. Options (controller ruling B5): the xdem export runs with the default options
// (include_expectations=false: xdem has no expectation columns; approximate_disjoint_errors as given). When its
// output is extended (some line rotates), a set option is refused by name (decompose_errors, erasure,
// drop_gauge_observables, trusted ids, a non-default clifford_cutoff, include_expectations with a PAULI_EXPECTATION)
// and require_canonical=true refuses a non-canonical circuit. Otherwise (no non-Clifford gate, or no rotating line,
// SPEC §3.4) the result is the Stim export with the caller's options, require_canonical never forwarded. Refused
// with non-Clifford gates whatever the output: DECISION columns, a non-diagonal gate, a residue that does not stay
// diagonal, everything the Stim path refuses on the default options.
enum class DemFormat : uint8_t { Stim, Xdem };

DemExportResult export_dem(const std::string& stim_text,
                           bool include_expectations = true,
                           bool decompose_errors = false,
                           bool ignore_decomposition_failures = false,
                           bool drop_gauge_observables = false,
                           const std::vector<int>* trusted_detectors = nullptr,
                           const std::vector<int>* trusted_observables = nullptr,
                           double approximate_disjoint_errors = 0.0,
                           int clifford_cutoff = kDemCliffordCutoffDefault,
                           DemLawCensus* census = nullptr,
                           bool erasure = false,
                           DemFormat format = DemFormat::Stim,
                           bool require_canonical = false);

// LEAN-EXPORT-PLAN: which implementation serves format="xdem". Oracle = the exporter as it was before the plan
// (kept as the byte-identity reference); Lean = the lean route (xdem_lean.hpp). The lean route returns only
// successes: a lean attempt that does not succeed is answered by the oracle route (OD2). format != Xdem: route is
// ignored. lean_used (optional): true iff a lean attempt succeeded and its result is what this call returns.
// lean_exception (optional, TEST visibility): the what() of an exception the lean attempt threw (then swallowed: the
// oracle answered, OD2), or "" when it threw none; "unknown exception" for a non-std throw.
enum class XdemRoute { Lean, Oracle };
DemExportResult export_dem_route(const std::string& stim_text, bool include_expectations, bool decompose_errors,
                                 bool ignore_decomposition_failures, bool drop_gauge_observables,
                                 const std::vector<int>* trusted_detectors,
                                 const std::vector<int>* trusted_observables, double approximate_disjoint_errors,
                                 int clifford_cutoff, DemLawCensus* census, bool erasure, DemFormat format,
                                 bool require_canonical, XdemRoute route, bool* lean_used = nullptr,
                                 std::string* lean_exception = nullptr);

// TEST API (M2; tests/test_dem_compose_cz.cpp): the export's per-alternative composition against the dense chain it
// replaced, kept as the oracle. Mode 0 (production): AltScratch's sparse composition. Mode 1: every diagonal
// alternative takes the dense chain (DiagPauliClifford::then over dense_c_prop) and alt_signature the full read scan,
// the pre-T7 rule. Mode 2: production, and every sparse composition is also composed by the dense chain and compared
// field for field (n, gamma, a, v, B, the residual_normal_form cache, supp a superset of the support); setting mode 2
// zeroes the counts. Process-wide (relaxed atomics); set it only while no other export runs.
void set_dem_compose_mode_for_test(int mode);
struct DemComposeCheckCounts { long long compared = 0, mismatched = 0, with_cz = 0; };
DemComposeCheckCounts dem_compose_check_counts_for_test();

// LM-1: a lean xdem result with no rotating line is answered by the ordinary (stim-format) export, which then runs
// WITHOUT an eager bare state: the lean core's exact determinism certificate (nondeterministic_columns empty over every
// detector and observable) replaces the bare-state determinism gate, and the bare state is built only on a first real
// read (lazy). TEST visibility: dem_lazy_bare_counts_for_test() = {certified exports run, lazy bare builds among them}
// in THIS engine copy (monotone; relaxed atomics). Each extension links its own engine: the test API module's counters
// move only on its own exports (public _xtim calls never move them). Process-wide within that copy and relaxed: a
// delta taken around one call is valid only while exports run one at a time. set_dem_cert_gate_off_for_test(true)
// makes a certified export run its determinism gate on the (then lazily built) bare state anyway, forcing a lazy build
// (bytes must not change). Tests only.
struct DemLazyBareCounts { long long certified = 0, lazy_builds = 0; };
DemLazyBareCounts dem_lazy_bare_counts_for_test();
void set_dem_cert_gate_off_for_test(bool on);

// Exact per-detector / per-observable determinism partition of the NOISELESS circuit.
//
// A detector (resp. a declared OBSERVABLE_INCLUDE observable) is DETERMINISTIC iff its parity
// Pauli — the product of the read Paulis over its record set — is a ±1 eigen-operator (a
// stabilizer) of the noiseless bare reference state, i.e. framed_expectation gives |<P>| == 1.
// Otherwise it is GAUGE (the parity is a fair coin noiselessly).
//
// This is the SAME algebra as export_dem's circuit-level determinism gate (see the header notes
// above), factored out so the verdict can be queried WITHOUT requiring the whole DEM to be
// expressible: determinism depends only on the bare state and the parity Pauli, never on the
// noise channels. So it answers even for circuits whose full DEM refuses (a strong noise channel,
// a probabilistic observable). Exact and shot-free — no sampling, no dependence on how well a
// circuit's noise can be stripped. This is the source-of-truth determinism check (ler's keep mask,
// adaptq; the diagnose report that also consumed it was removed at EXP-fix).
struct DeterminismResult {
    bool ok = false;                        // valid iff parse ok, not rejected, no setup error
    std::vector<ParseError> parse_errors;   // non-empty => parse-level failure
    bool rejected = false;                  // propagation-class / bare-state reject
    int  reject_gate_index = -1;            // valid when rejected
    std::string error;                      // setup diagnostic (!ok, parse ok, !rejected)
    int num_detectors = 0;
    int num_observables = 0;                // max OBSERVABLE_INCLUDE index + 1 (0 if none)
    std::vector<int> deterministic_detectors;   // sorted ascending
    std::vector<int> gauge_detectors;            // sorted ascending
    std::vector<int> deterministic_observables;  // sorted ascending (declared indices only)
    std::vector<int> gauge_observables;          // sorted ascending (declared indices only)
    // Signed parity value per detector (indexed by detector id) and per declared observable
    // (indexed by observable id; NaN for an undeclared/gap index). CONVENTION (the recorded-bit
    // value): the noiseless E (-1)^(XOR of the column's records AS THE SAMPLER RECORDS THEM) — the
    // user's `!`, the sign eliminate_hadamards folds into a read (Z;MX, S_DAG;MY, ...) and classical
    // feedback (`CX rec[-k] q`, driven by the recorded control bit) all included; a measurement-flip
    // probability M(p) is noise and is not. So a deterministic column's value is (-1)^(its constant
    // recorded bit): +1 <=> it always records 0. Exactly: with r = L u, u_k = m_k ^ inv_k (m the
    // deferred read, inv the sampler's rec_invert, L the feedback relabel folding the column's set S
    // into S'), the value is (-1)^(XOR_{S'} inv) <prod_{S'} P_k>. This is NOT the detector-flip
    // convention of the sampler's detector output (bits relative to the noiseless reference record,
    // as stim; export_dem's refusal value), where a deterministic column always reads 0.
    // A deterministic channel has |value| == 1; a gauge channel has |value| < 1 (0 for a fair coin).
    // (Through e4604aa the value ignored `!` and the folded sign: <prod_{S'} P_k> alone.)
    std::vector<double> detector_parity;
    std::vector<double> observable_parity;
};

DeterminismResult detector_determinism(const std::string& stim_text);

// F4 (a) TEST SEAM: true = detector_determinism / expectation_frame_check build their class-check propagation table
// the pre-F4 way (dense atoms, PPR tableaux, the walk's index even when no atom is walked) instead of the sparse forms.
// Same all_in_class and rejects either way; the oracle route of tests/test_f4_determinism_routes.py. Process-global,
// not thread-safe: tests only.
extern bool g_determinism_dense_class_check;
// F5 TEST SEAM: true = detector_determinism reads each channel the pre-F5 way (an O(M) inclusion fill, a dense
// Pauli(n), framed_expectation per channel) instead of the sparse seeds and the one backward sweep export_dem's
// determinism gate uses. Same operators, same Born routine, so every field is bitwise the same; the oracle route of
// tests/test_f5_determinism_sweep.py. Process-global, not thread-safe: tests only.
extern bool g_determinism_dense_reads;

// Exact verify of each declared PAULI_EXPECTATION byproduct-frame (Task 4).
//
// A declared frame (the `rec[-k]` tail of a PAULI_EXPECTATION line) asserts that the per-shot
// SIGN of <P_r> becomes deterministic once the outcomes of the declared records are XOR-folded
// in. This verifier decides, EXACTLY and sampling-free, whether the declared record set is
// SUFFICIENT to determine that sign.
//
// METHOD (a property of the bare state's stabilizer frame, NOT forward propagation): the sign of
// <P_r> is flipped by exactly the FIXED stabilizer generators g_a = U Z_a U† that expP[r]
// anticommutes with. With avec(P)[a] = symplectic(P, g_a) over the fixed (non-`free`) generators
// only, a declared frame S RESOLVES the sign iff every such generator is covered by some declared
// read — i.e. iff  avec(expP[r]) ∈ span{ avec(R_j) : j ∈ S }  over GF(2).
//
// SPAN VERDICT (column_ok): the declared frame is ACCEPTED iff avec(expP[r]) lies in the span of
// the DECLARED reads' avecs (a zero residual after echelon-reducing avec(expP[r]) against the
// declared-read basis). A determinizing SUPERSET spans and thus ACCEPTS; a frame MISSING a
// sign-controlling record leaves an UNRESOLVED generator (nonzero residual) and REJECTS.
//
// DIAGNOSTICS (solvable, required): `solvable` is the GLOBAL span — whether SOME record set can
// determinize the sign (avec(expP) ∈ span of ALL reads); `required` is that global system's
// canonical-minimal solution (deterministic reads whose avec is 0 are never pivots, so excluded).
// These are informational (xtim.extract_frame reads them; the diagnose report that refused a column
// that is `solvable` yet not `column_ok` was removed at EXP-fix): a column that is `solvable` (a
// determinizing frame EXISTS) yet not `column_ok` (the DECLARED frame does not span) has a
// missing/mis-declared frame. A determinizing superset has column_ok=1 while required may be a strict subset of it.
//
// CRITICAL: avec EXCLUDES the `free`/logical tableau rows. Magic (e.g. T|+>) makes expP
// anticommute with a `free` generator — that is the 1/√2 MAGNITUDE, not a sign-frame fact;
// including free rows makes the solve spuriously unsolvable.
//
// `all_ok` is false iff any column's declared frame does not span; `refusal` is a loud diagnostic
// naming each bad column and its unresolved generators (empty when all_ok). Feedback is out of
// scope (refused via `error`).
struct FrameCheckResult {
    bool ok = false;                        // valid iff parse ok, not rejected, no setup error
    std::vector<ParseError> parse_errors;   // non-empty => parse-level failure
    bool rejected = false;                  // propagation-class / bare-state reject
    int  reject_gate_index = -1;            // valid when rejected
    std::string error;                      // setup diagnostic (!ok, parse ok, !rejected)
    int num_columns = 0;                    // number of PAULI_EXPECTATION columns (R)
    std::vector<std::vector<int>> required; // per column: global canonical-minimal determining set
    std::vector<std::vector<int>> declared; // per column: sorted declared frame (obs_frame)
    std::vector<uint8_t> solvable;          // per column: SOME record set determinizes (global span)
    std::vector<uint8_t> column_ok;         // per column: avec(expP) ∈ span(declared reads)
    bool all_ok = false;                    // every column's declared frame spans
    std::string refusal;                    // loud refusal naming unresolved columns (empty if all_ok)
};

FrameCheckResult expectation_frame_check(const std::string& stim_text);

// Layout of the extended DEM produced by export_dem for a module circuit
// (one that declares DECISION).  Column indices below are
// L-indices as emitted in the DEM text (L0 = first observable column).
//
// Column ordering (mandatory contract, tested by mutation):
//   L0 .. L{O-1}               — OBSERVABLE_INCLUDE columns (standard)
//   L{O} .. L{O+R-1}           — PAULI_EXPECTATION columns (R columns)
//   L{n_obs}..                 — DECISION logical-flip columns (one per DECISION index)
// OUTPUT_QUBITS adds no DEM column (declare a PAULI_EXPECTATION for a logical flip).
//
// n_obs = O + R (total existing observable L-columns before the module columns).
// logical_flip[j]  = (decision_k, col_Lindex)
struct DemColumnLayout {
    bool ok = false;
    std::vector<ParseError> parse_errors;
    std::string error;
    bool rejected = false;
    int reject_gate_index = -1;
    int n_obs = 0;                                       // O + R: existing L-columns
    std::vector<std::pair<int,int>> logical_flip;        // (decision_k, col)
};

DemColumnLayout dem_column_layout(const std::string& stim_text);

}  // namespace qeccore
