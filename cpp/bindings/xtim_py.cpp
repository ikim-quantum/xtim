// pybind11 bindings for the xtim Python package (extension module xtim._xtim).
//
// Exposes the engine entry points of the public package:
//   * parse_info        — parse a strict-Stim-superset circuit, line-numbered errors;
//   * export_dem_text   — the Stim-compatible DEM text (run_stim_main --dem semantics);
//   * the twirl record sampler (TwirlSampler), the bare / input / ideal state API and the port contract.
// (exact-out T5: the exact engine's entry points — CompiledProgram, ExactBranchProgram / ExactLawExpander, the
//  .ref surface ref_info / ref_verify_cheap / ref_compile_text / deferred_signature, the TreePlan memo diagnostics —
//  moved to the test API, cpp/testapi/exact_py.cpp. The exact engine itself is the test oracle.)
//
// Contract notes:
//   * Every function returns a plain dict with an "ok" flag and structured error info;
//     the Python layer (xtim/) converts these into the typed exceptions. No exception
//     types are defined here.
//   * The GIL is released around every engine call; results are computed into plain C++
//     structs first, then converted to Python objects.
#include "qeccore/exact_scope.hpp"

#include "qeccore/engine_version.hpp"
#include <cstddef>
#include "qeccore/bare_state_errors.hpp"
#include "qeccore/state_budget.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <chrono>
#include <cmath>
#include <complex>
#include <map>
#include <set>
#include <string>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <tuple>
#include <utility>
#include <type_traits>
#include <vector>

#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>

#include "qeccore/circuit_ir.hpp"
#include "qeccore/deferral.hpp"
#include "qeccore/dem_export.hpp"
#include "qeccore/xdem_file.hpp"
#include "qeccore/xdem_sampler.hpp"
#include "qeccore/xdem_writer.hpp"
#include "qeccore/frame.hpp"
#include "qeccore/twirl_planes.hpp"   // QW-D: group_z_cache_builds
#include "qeccore/framed_superposition.hpp"
#include "qeccore/normal_form.hpp"
#include "qeccore/bare_state_memo.hpp"
#include "qeccore/normalize.hpp"
#include "qeccore/pauli_rotation_form.hpp"
#include "qeccore/port_contract.hpp"
#include "qeccore/propagation_table.hpp"
#include "qeccore/record_fidelity.hpp"
#include "qeccore/ref_io.hpp"
#include "qeccore/resolve_branches.hpp"
#include "qeccore/stim_parse.hpp"
#include "qeccore/twirl_kernel.hpp"
#include "qeccore/twirl_sampler.hpp"

#include "injection.hpp"   // J-b1 P9a: the state-level injection helpers (shared with the test API)
#include "common_py.hpp"   // J-b1 F: the binding helpers (shared with the test API)
#include "framed_py.hpp"   // J-b1 F: PyFramedSuperposition (module_local; shared with the test API)
#include "twirl_front.hpp"   // J-b1 F: normalization presets + refusal text (shared with the legacy sampler)
#include "family_sampler.hpp"   // J-b1 F: THE twirl sampler (the family record law; shared with the test API)
#include "output_state_py.hpp"   // output-state helpers

namespace py = pybind11;
using namespace qeccore;

namespace {

// kEngineVersion (and its history) lives in qeccore/engine_version.hpp.
// engine-9: PAULI_EXPECTATION declared byproduct frames migrated onto the benchmark circuits (code_switching_faithful {16..30} = the full logical MX readout, miniature_oracle {2}); the engine folds each declared frame into the per-shot sign so the noiseless channel is sign-CONSTANT, and diagnose sources the sign from the DECLARED frame (statistical _discover_frame retired) + refuses a frame that does not SPAN the sign-controlling generators via expectation_frames (span verify accepts any determinizing set, incl. supersets).
// engine-8: one engine — the framed circuit-level engine (FramedSuperposition) carries ALL modes (memory R=0 + expectation R>0); the legacy shot loop and LeanState are deleted, chi>2 fully supported, unified TreePlan, .ref format v4 (no anchor block).
// engine-7: parity-native bare-state rebuild (build_frontier/GradedPoly removed; FastTODD-only; chi cap removed -> propagation-class rejection is the sole reject) + lean sampling path + compile-cache.
                                                         // engine-6: ref-format v3 direct-construction
                                                         // gauge (structure-preserving .ref; direct-built
                                                         // CanonicalStabSum by default; gauge-independent
                                                         // verification: NN-1 from_rays ORACLE + NN-2
                                                         // distribution-equivalence gate (e) + NN-3
                                                         // per-pin stream localization). .ref bytes changed
                                                         // (v3 format), invalidating stale engine-5 v2 refs.
                                                         // engine-5: ref-format v2 shared-anchor prep
                                                         // (anchor block + per-branch Pauli suffix) — the
                                                         // .ref byte layout changed, invalidating stale
                                                         // engine-4 v1-format/full-prep cached refs.
                                                         // engine-4: a chi-reduction conditioning pass in
                                                         // build_bare_state lowers the COMPILED reference
                                                         // chi (e.g. cube_ccz 16->8). This is a reference-
                                                         // COMPILE-algorithm change that does NOT change the
                                                         // deferred circuit, so the deferred-signature cache
                                                         // key is unchanged — this version bump is the
                                                         // backstop that invalidates stale engine-3 chi=16 refs.
                                                         // engine-3: Hadamard-minimal MPP desugar (Z-ancilla).
                                                         // engine-2: deduced build_bare_state gauge.

// ── helpers ──────────────────────────────────────────────────────────────────────────


py::list errors_to_py(const std::vector<ParseError>& es) {
    py::list out;
    for (const auto& e : es) out.append(py::make_tuple(e.line, e.message));
    return out;
}

// ── bound functions ──────────────────────────────────────────────────────────────────

py::dict py_parse_info(const std::string& text) {
    ParsedStim p;
    {
        py::gil_scoped_release rel;
        p = parse_stim_circuit(text);
    }
    py::dict d;
    d["ok"] = p.ok();
    d["errors"] = errors_to_py(p.errors);
    if (p.ok()) {
        int meas = 0;
        for (const auto& ins : p.circuit.stream)
            if (ins.kind == Instr::Kind::Measure) ++meas;
        int max_obs = -1;
        for (const auto& kv : p.observables)
            if (kv.first > max_obs) max_obs = kv.first;
        d["n"] = p.circuit.n;
        d["num_measurements"] = meas;
        d["num_detectors"] = (int)p.detectors.size();
        d["num_observables"] = max_obs + 1;
        d["num_expectations"] = (int)p.expectation_labels.size();
        // M-B coordinate surface (shift-resolved; mirrors Stim's get_final_qubit_coordinates /
        // get_detector_coordinates). qubit_coords: dict qubit->list[float]; detector_coords: a
        // list parallel to detectors (declaration order), [] for a coordinate-free DETECTOR.
        py::dict qc;
        for (const auto& kv : p.qubit_coords) {
            py::list cs;
            for (double v : kv.second) cs.append(v);
            qc[py::int_(kv.first)] = std::move(cs);
        }
        d["qubit_coords"] = std::move(qc);
        py::list dc;
        for (const auto& coords : p.detector_coords) {
            py::list cs;
            for (double v : coords) cs.append(v);
            dc.append(std::move(cs));
        }
        d["detector_coords"] = std::move(dc);
    }
    return d;
}


// The provenance block of an extended xdem export (docs/xdem.md §2.1), from the writer's atom map (census.atoms: one
// atom per channel alternative with p > 0 and per readout flip, with the line carrying its own line key, -1: none).
// One comment line per error line that carries atoms, then the atoms with no line of their own:
//   # provenance line <i>: <loc> | <loc> | ...
//   # provenance none: <loc> | ...
// loc = `<NAME> <qubits, comma-joined> <pauli word> @<source line>#<step> p=<p>` for a noise alternative
// (`<NAME>` = the instruction's source spelling up to '(' or a space; the word in the instruction's own qubit order;
// step = the instruction's dispatch ordinal, which tells REPEAT iterations apart), `M rec<j> flip @<line>#<step>
// p=<p>` for a readout flip M(p) of record j.
std::string xdem_provenance_block(const std::string& text, const qeccore::DemLawCensus& c) {
    const qeccore::ParsedStim cp = qeccore::parse_stim_circuit(text, /*track_source=*/true);
    std::vector<std::string> src;                     // source lines, 1-based via [line - 1]
    for (size_t b = 0; b <= text.size();) {
        size_t e = text.find('\n', b);
        if (e == std::string::npos) e = text.size();
        src.push_back(text.substr(b, e - b));
        b = e + 1;
    }
    std::vector<size_t> site_at, rec_at;              // stream index of the s-th Noise / j-th Measure
    for (size_t i = 0; i < cp.circuit.stream.size(); ++i) {
        if (cp.circuit.stream[i].kind == qeccore::Instr::Kind::Noise) site_at.push_back(i);
        if (cp.circuit.stream[i].kind == qeccore::Instr::Kind::Measure) rec_at.push_back(i);
    }
    auto where = [&](size_t i) {
        const int ln = i < cp.stream_line.size() ? cp.stream_line[i] : -1;
        const int st = i < cp.stream_step.size() ? cp.stream_step[i] : -1;
        return " @" + std::to_string(ln) + "#" + std::to_string(st);
    };
    auto name_at = [&](size_t i) {
        const int ln = i < cp.stream_line.size() ? cp.stream_line[i] : -1;
        if (ln < 1 || (size_t)ln > src.size()) return std::string("?");
        const std::string& s = src[(size_t)ln - 1];
        size_t b = s.find_first_not_of(" \t");
        if (b == std::string::npos) return std::string("?");
        size_t e = b;
        while (e < s.size() && s[e] != '(' && s[e] != ' ' && s[e] != '\t' && s[e] != '\r') ++e;
        return s.substr(b, e - b);
    };
    char pb[40];
    std::map<int, std::string> by_line;
    std::string none;
    for (const auto& a : c.atoms) {
        std::string loc;
        if (a.record >= 0) {
            loc = "M rec" + std::to_string(a.record) + " flip";
            if ((size_t)a.record < rec_at.size()) loc += where(rec_at[(size_t)a.record]);
        } else if (a.site >= 0 && (size_t)a.site < site_at.size()) {
            const size_t i = site_at[(size_t)a.site];
            const qeccore::Instr& ins = cp.circuit.stream[i];
            const bool two = ins.channel == qeccore::NoiseChannel::DEPOLARIZE2 ||
                             ins.channel == qeccore::NoiseChannel::PAULI_CHANNEL_2;
            const bool chain = ins.channel == qeccore::NoiseChannel::CORRELATED;
            std::vector<int> qs;
            if (chain) qs = ins.qubits;
            else if (two && (size_t)(2 * a.target + 1) < ins.qubits.size())
                qs = {ins.qubits[(size_t)(2 * a.target)], ins.qubits[(size_t)(2 * a.target + 1)]};
            else if (!two && a.target >= 0 && (size_t)a.target < ins.qubits.size()) qs = {ins.qubits[(size_t)a.target]};
            loc = name_at(i) + " ";
            for (size_t k = 0; k < qs.size(); ++k) loc += (k ? "," : "") + std::to_string(qs[k]);
            loc += " " + a.word + where(i);
        } else {
            loc = "?";
        }
        std::snprintf(pb, sizeof pb, " p=%.17g", a.p);
        loc += pb;
        std::string& dst = a.line >= 0 ? by_line[a.line] : none;
        dst += dst.empty() ? loc : " | " + loc;
    }
    std::string out;
    for (const auto& [l, s] : by_line) out += "# provenance line " + std::to_string(l) + ": " + s + "\n";
    if (!none.empty()) out += "# provenance none: " + none + "\n";
    return out;
}

py::dict py_export_dem_text(const std::string& text,
                            bool include_expectations,
                            bool decompose_errors,
                            bool ignore_decomposition_failures,
                            bool drop_gauge_observables,
                            const std::vector<int>& trusted_detectors,
                            const std::vector<int>& trusted_observables,
                            double approximate_disjoint_errors,
                            int clifford_cutoff,
                            bool erasure,
                            const std::string& format,
                            bool require_canonical,
                            bool provenance) {
    if (provenance && format != "xdem")
        throw std::invalid_argument("export_dem_text: provenance=True is a format=\"xdem\" option");
    if (clifford_cutoff < qeccore::kDemCliffordCutoffExact)
        throw std::invalid_argument("export_dem_text: clifford_cutoff must be >= 0 (or -1 = exact), got " +
                                    std::to_string(clifford_cutoff));
    if (format != "stim" && format != "xdem")
        throw std::invalid_argument("export_dem_text: format must be \"stim\" or \"xdem\", got \"" + format + "\"");
    const qeccore::DemFormat fmt = format == "xdem" ? qeccore::DemFormat::Xdem : qeccore::DemFormat::Stim;
    DemExportResult dr;
    // provenance=True: the same export with the census (the writer's atom map; it runs the oracle route, which writes
    // the same bytes as the lean one), then the provenance comment block. Off: the unchanged call.
    std::unique_ptr<qeccore::DemLawCensus> census;
    if (provenance) census = std::make_unique<qeccore::DemLawCensus>();
    {
        py::gil_scoped_release rel;
        try {
            dr = export_dem(text, include_expectations,
                            decompose_errors, ignore_decomposition_failures,
                            drop_gauge_observables,
                            trusted_detectors.empty() ? nullptr : &trusted_detectors,
                            trusted_observables.empty() ? nullptr : &trusted_observables,
                            approximate_disjoint_errors, clifford_cutoff, census.get(), erasure, fmt,
                            require_canonical);
        } catch (const qeccore::BareStateCapacityError& e) {
            if (!census) throw;
            // the census forces the reference route, which builds the bare state (with its capacity limit)
            throw qeccore::BareStateCapacityError(
                std::string("provenance=True runs the xdem writer's reference route, which builds the noiseless bare "
                            "state; export without provenance=True (the default route usually builds none): ") +
                e.what());
        }
        if (census && dr.ok && dr.dem.rfind("xdem 1", 0) == 0) dr.dem += xdem_provenance_block(text, *census);
    }
    py::dict d;
    d["ok"] = dr.ok;
    d["dem"] = dr.dem;
    d["errors"] = errors_to_py(dr.parse_errors);
    d["rejected"] = dr.rejected;
    d["reject_gate_index"] = dr.reject_gate_index;
    d["error"] = dr.error;
    d["dropped_observables"] = dr.dropped_observables;
    d["reject_detectors"] = dr.reject_detectors;
    d["nondeterministic_targets"] = dr.nondeterministic_targets;
    d["nondeterministic_expectations"] = dr.nondeterministic_expectations;
    d["nondeterministic_sign_known"] = dr.nondeterministic_sign_known;
    d["postselect_faults"] = dr.postselect_faults;
    d["dropped_expectation_columns"] = dr.dropped_expectation_columns;
    d["clifford_faults"] = dr.clifford_faults;
    d["clifford_dropped_mass"] = dr.clifford_dropped_mass;
    return d;
}

// Exact per-detector/observable determinism partition (parity-Pauli Born check on the
// noiseless bare state). Independent of DEM expressibility — answers even when the full DEM
// refuses. Shot-free; the source-of-truth determinism verdict (ler's keep mask; adaptq).
py::dict py_detector_determinism(const std::string& text) {
    DeterminismResult r;
    {
        py::gil_scoped_release rel;
        r = detector_determinism(text);
    }
    py::dict d;
    d["ok"] = r.ok;
    d["errors"] = errors_to_py(r.parse_errors);
    d["rejected"] = r.rejected;
    d["reject_gate_index"] = r.reject_gate_index;
    d["error"] = r.error;
    d["num_detectors"] = r.num_detectors;
    d["num_observables"] = r.num_observables;
    d["deterministic_detectors"] = r.deterministic_detectors;
    d["gauge_detectors"] = r.gauge_detectors;
    d["deterministic_observables"] = r.deterministic_observables;
    d["gauge_observables"] = r.gauge_observables;
    d["detector_parity"] = r.detector_parity;
    d["observable_parity"] = r.observable_parity;
    return d;
}

// Exact verify of each declared PAULI_EXPECTATION byproduct frame (Task 4). Sampling-free;
// answers whether a declared `rec[-k]` frame equals the true sign-controlling record set (a
// property of the bare state's FIXED stabilizer frame). Sibling of detector_determinism.
py::dict py_expectation_frames(const std::string& text) {
    FrameCheckResult r;
    {
        py::gil_scoped_release rel;
        r = expectation_frame_check(text);
    }
    py::dict d;
    d["ok"] = r.ok;
    d["errors"] = errors_to_py(r.parse_errors);
    d["rejected"] = r.rejected;
    d["reject_gate_index"] = r.reject_gate_index;
    d["error"] = r.error;
    d["num_columns"] = r.num_columns;
    d["required"] = r.required;
    d["declared"] = r.declared;
    d["solvable"] = r.solvable;
    d["column_ok"] = r.column_ok;
    d["all_ok"] = r.all_ok;
    d["refusal"] = r.refusal;
    return d;
}

// DEM column layout — structural query for the module-system observable columns.
// Returns a dict with: ok, errors, rejected, reject_gate_index, error, n_obs (O+R),
// logical_flip [(decision_k, col), ...].
py::dict py_dem_column_layout(const std::string& text) {
    DemColumnLayout r;
    {
        py::gil_scoped_release rel;
        r = dem_column_layout(text);
    }
    py::dict d;
    d["ok"] = r.ok;
    d["errors"] = errors_to_py(r.parse_errors);
    d["rejected"] = r.rejected;
    d["reject_gate_index"] = r.reject_gate_index;
    d["error"] = r.error;
    d["n_obs"] = r.n_obs;
    // logical_flip: list of (decision_k, col)
    py::list lf_list;
    for (auto& [k2, c] : r.logical_flip)
        lf_list.append(py::make_tuple(k2, c));
    d["logical_flip"] = lf_list;
    return d;
}

// ── PyFramedSuperposition — Python handle for a FramedSuperposition (S2.1/S2.2) ──────────
// S2.1: opaque handle; created by bare_state_of and passed to TwirlSampler(state,…).
// S2.2 additions: approx_equal (exact_sum_overlap-based, global-phase insensitive) +
//   apply_clifford (for the mutation check: mutate a copy, verify approx_equal fails).
// PyFramedSuperposition: cpp/bindings/framed_py.hpp (J-b1 F; shared with the test API)

// ── S2.1: bare_state_of — build the FramedSuperposition bare state of a circuit ─────────
// Replicates the normalization + build_bare_state path from PyTwirlSampler's circuit-only
// constructor and returns the result as a PyFramedSuperposition. Used by
// compile_twirl_sampler_from_ideal_state (with input_state_of) to inject a pre-built ideal state instead of rebuilding
// it from the deferred circuit each time.
// TEST ORACLE (3.1.8): build the bare state of `text` twice — the production coset-family
// construction and the 3.1.7 per-branch construction (AssemblePath::ray_oracle) — and compare the
// two CanonicalStabSums field by field, coefficients BITWISE. Returns "" when byte-identical, else a
// description of the first difference. Also returns chi.
static std::string css_first_diff(const CanonicalStabSum& a, const CanonicalStabSum& b) {
    a.ensure_frame_current();
    b.ensure_frame_current();
    if (a.n() != b.n()) return "n";
    const int n = a.n();
    auto pauli_eq = [](const Pauli& x, const Pauli& y) {
        return x.n == y.n && (((x.phase - y.phase) % 4 + 4) % 4) == 0 && x.x == y.x && x.z == y.z;
    };
    for (int r = 0; r < n; ++r) {
        if (!pauli_eq(a.U.dense().Zrow[(size_t)r], b.U.dense().Zrow[(size_t)r])) return "U.Zrow[" + std::to_string(r) + "]";
        if (!pauli_eq(a.U.dense().Xrow[(size_t)r], b.U.dense().Xrow[(size_t)r])) return "U.Xrow[" + std::to_string(r) + "]";
    }
    if (a.eps != b.eps) return "eps";
    if (a.free != b.free) return "free";
    const AffineState &p = a.anchor_state(), &q = b.anchor_state();
    if (p.n_ != q.n_ || p.k_ != q.k_ || p.b != q.b || p.D != q.D) return "anchor (n/k/b/D)";
    if (!p.omega.exact_eq(q.omega)) return "anchor omega";
    for (int i = 0; i < p.n_; ++i)
        for (int j = 0; j < p.k_; ++j) if (p.R.get(i, j) != q.R.get(i, j)) return "anchor R";
    for (int i = 0; i < p.k_; ++i)
        for (int j = 0; j < p.k_; ++j) if (p.J.get(i, j) != q.J.get(i, j)) return "anchor J";
    if (a.branches.size() != b.branches.size()) return "chi";
    for (size_t i = 0; i < a.branches.size(); ++i) {
        if (a.branches[i].sigma != b.branches[i].sigma) return "branch " + std::to_string(i) + " sigma";
        if (std::memcmp(&a.branches[i].c, &b.branches[i].c, sizeof(std::complex<double>)) != 0)
            return "branch " + std::to_string(i) + " coefficient bytes";
    }
    return "";
}

py::tuple py_bare_state_oracle_diff(const std::string& text) {
    std::string diff, err;
    int chi = 0;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            err = "parse failed";
        } else {
            NormalizeResult nr = normalize_for_twirl(ps.circuit);
            BareState fast = build_bare_state_parity(nr.normalized, AssemblePath::coset_family);
            BareState slow = build_bare_state_parity(nr.normalized, AssemblePath::ray_oracle);
            if (fast.rejected != slow.rejected) diff = "rejected flag";
            else if (!fast.rejected) {
                chi = fast.chi;
                diff = fast.chi != slow.chi ? std::string("chi") : css_first_diff(fast.state, slow.state);
            }
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    return py::make_tuple(diff, chi);
}

// TEST ORACLE (3.1.9): the production coset-family construction (unit-ray syndromes and weight <= 2
// gauges from the Pauli algebra) vs the 3.1.8 one (the same quantities read off materialised,
// disentangled, inner-producted rays; AssemblePath::coset_rays).  Compares every unit-ray syndrome
// (initial frame), the re-based linear syndrome columns, every weight-1/2 gauge exponent, b_ij, and
// then the whole CanonicalStabSum field by field with coefficient BYTES.  Returns (diff, chi, r).
static std::string coset_trace_first_diff(const CanonicalStabSum::CosetTrace& a,
                                          const CanonicalStabSum::CosetTrace& b) {
    if (a.fs.size() != b.fs.size()) return "unit-ray count";
    for (size_t i = 0; i < a.fs.size(); ++i)
        if (a.fs[i] != b.fs[i]) return i == 0 ? std::string("ray-0 syndrome")
                                              : "unit-ray syndrome e_" + std::to_string(i - 1);
    if (a.u != b.u) return "re-based syndrome columns u";
    for (size_t i = 0; i < std::max(a.a1.size(), b.a1.size()); ++i)
        if (i >= a.a1.size() || i >= b.a1.size() || a.a1[i] != b.a1[i])
            return "weight-1 gauge z8 at e_" + std::to_string(i);
    for (size_t i = 0; i < std::max(a.a2.size(), b.a2.size()); ++i)
        if (i >= a.a2.size() || i >= b.a2.size() || a.a2[i] != b.a2[i])
            return "weight-2 gauge z8 at pair #" + std::to_string(i);
    if (a.b2 != b.b2) return "b_ij";
    return "";
}

py::tuple py_ray_syndrome_oracle_diff(const std::string& text) {
    std::string diff, err;
    int chi = 0, r = -1;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            err = "parse failed";
        } else {
            NormalizeResult nr = normalize_for_twirl(ps.circuit);
            CanonicalStabSum::CosetTrace ta, tb;
            ta.a1.assign(1, -1); tb.a1.assign(1, -2);          // "never filled" differs on purpose
            BareState fast = build_bare_state_parity(nr.normalized, AssemblePath::coset_family, &ta);
            BareState slow = build_bare_state_parity(nr.normalized, AssemblePath::coset_rays, &tb);
            if (fast.rejected != slow.rejected) diff = "rejected flag";
            else if (!fast.rejected) {
                chi = fast.chi;
                r = (int)ta.fs.size() - 1;
                diff = coset_trace_first_diff(ta, tb);
                if (diff.empty())
                    diff = fast.chi != slow.chi ? std::string("chi") : css_first_diff(fast.state, slow.state);
            }
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    return py::make_tuple(diff, chi, r);
}

// TEST ORACLE for build_pauli_rotation_form: the production conjugation into the |0> frame vs the
// 3.1.8 per-gate backward walk (kept as the oracle). Two checks: (1) every magic generator's image,
// term by term, bits AND phase (cross-check mode); (2) the whole form built on the production path
// vs the whole form built on the walk path — terms (Pauli bits, phase, coeff), the Clifford list,
// global-phase BYTES and the reject fields. `normalize` = run normalize_for_twirl first (the
// production input); False feeds the parsed gate stream directly (every Clifford kind, CH, CS).
static std::string rotation_form_first_diff(const PauliRotationForm& a, const PauliRotationForm& b) {
    if (a.n != b.n) return "n";
    if (a.rejected != b.rejected) return "rejected";
    if (a.reject_gate_index != b.reject_gate_index) return "reject_gate_index";
    if (a.reject_reason != b.reject_reason) return "reject_reason";
    if (std::memcmp(&a.global_phase, &b.global_phase, sizeof(a.global_phase)) != 0) return "global_phase bytes";
    if (a.cliffords.size() != b.cliffords.size()) return "cliffords size";
    for (size_t i = 0; i < a.cliffords.size(); ++i)
        if (a.cliffords[i].kind != b.cliffords[i].kind || a.cliffords[i].targets != b.cliffords[i].targets)
            return "clifford " + std::to_string(i);
    if (a.terms.size() != b.terms.size()) return "terms size";
    for (size_t i = 0; i < a.terms.size(); ++i) {
        const Pauli &p = a.terms[i].pauli, &q = b.terms[i].pauli;
        if (p.n != q.n || p.phase != q.phase || p.x != q.x || p.z != q.z) return "term " + std::to_string(i) + " pauli";
        if (a.terms[i].coeff != b.terms[i].coeff) return "term " + std::to_string(i) + " coeff";
    }
    return "";
}

// F3: the production route is the SPARSE frame; the pre-F3 dense frame is the second oracle. `walk` = also build
// on the per-gate walk and compare every image with it (O(terms · |C| · n): the corpus and random circuits, not the
// 10⁵-wire programs, which compare the two frames).
py::tuple py_rotation_form_oracle_diff(const std::string& text, bool normalize, bool walk) {
    std::string diff, err;
    RotationFormCheck chk;
    chk.with_walk = walk;
    size_t nterms = 0;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            err = "parse failed";
        } else {
            Circuit c = normalize ? normalize_for_twirl(ps.circuit).normalized : ps.circuit;
            PauliRotationForm prod = build_pauli_rotation_form(c);
            PauliRotationForm dense = build_pauli_rotation_form(c, RotationFrameRoute::Dense);
            PauliRotationForm cross = build_pauli_rotation_form(c, RotationFrameRoute::Sparse, &chk);
            nterms = prod.terms.size();
            if (!chk.first_diff.empty()) diff = chk.first_diff;
            else {
                diff = rotation_form_first_diff(prod, dense);
                if (!diff.empty()) diff = "dense-frame build differs: " + diff;
                if (diff.empty() && walk) {
                    PauliRotationForm w = build_pauli_rotation_form(c, RotationFrameRoute::Walk);
                    diff = rotation_form_first_diff(prod, w);
                    if (!diff.empty()) diff = "walk build differs: " + diff;
                }
                if (diff.empty()) {
                    std::string d2 = rotation_form_first_diff(prod, cross);
                    if (!d2.empty()) diff = "cross-check build differs: " + d2;
                }
            }
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    return py::make_tuple(diff, chk.terms_checked, chk.frame_terms, nterms);
}

// F3: the sparse frame's rows after a production build (RotationFrameRows). `rows_only`: the check record only
// counts the terms and reports the rows — no dense frame is synced, so the build's footprint is the production one.
py::dict py_rotation_frame_rows(const std::string& text, bool normalize) {
    std::string err;
    RotationFormCheck chk;
    chk.with_walk = false;
    chk.rows_only = true;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) err = "parse failed";
        else {
            Circuit c = normalize ? normalize_for_twirl(ps.circuit).normalized : ps.circuit;
            (void)build_pauli_rotation_form(c, RotationFrameRoute::Sparse, &chk);
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    py::dict d;
    const RotationFrameRows& r = chk.rows;
    d["n"] = r.n; d["synced"] = r.synced; d["rows_dense"] = r.rows_dense; d["rows_sparse"] = r.rows_sparse;
    d["row_bytes"] = r.row_bytes; d["dense_bytes"] = r.dense_bytes; d["rule_violations"] = r.rule_violations;
    d["capacity_bytes"] = r.capacity_bytes; d["header_bytes"] = r.header_bytes;
    d["weight_sum"] = r.weight_sum; d["weight_max"] = r.weight_max;
    return d;
}

// F3: wall seconds of ONE build_pauli_rotation_form on the named route ("sparse" / "dense" / "walk"); the parse and
// the normalization are outside the timer.
double py_rotation_form_build_seconds(const std::string& text, bool normalize, const std::string& route) {
    RotationFrameRoute r;
    if (route == "sparse") r = RotationFrameRoute::Sparse;
    else if (route == "dense") r = RotationFrameRoute::Dense;
    else if (route == "walk") r = RotationFrameRoute::Walk;
    else throw std::invalid_argument("route must be 'sparse', 'dense' or 'walk'");
    std::string err;
    double secs = 0.0;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) err = "parse failed";
        else {
            Circuit c = normalize ? normalize_for_twirl(ps.circuit).normalized : ps.circuit;
            const auto t0 = std::chrono::steady_clock::now();
            PauliRotationForm f = build_pauli_rotation_form(c, r);
            const auto t1 = std::chrono::steady_clock::now();
            (void)f;
            secs = std::chrono::duration<double>(t1 - t0).count();
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    return secs;
}

PyFramedSuperposition py_bare_state_of(const std::string& text) {
    std::string err;
    FramedSuperposition fs(0);
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            err = "parse failed";
            for (const auto& e : ps.errors)
                err += "\n  line " + std::to_string(e.line) + ": " + e.message;
        } else {
            NormalizeResult nr = normalize_for_twirl_sampler(ps.circuit);
            BareState bs = build_bare_state(nr.normalized);
            if (bs.rejected) {
                err = bare_reject_message(bs, nr, ps);
            } else {
                fs = FramedSuperposition::from_css(std::move(bs.state));
                // QW-B fix 1: the build leaves the frame's dual stale (lazy); a returned state is read through
                // pauli_expectation*, which take the cached inverse rows only while the dual is valid
                // (dual_image, O(n²) per read, otherwise). Built once here, as the build did before QW-B.
                fs.U.dense().ensure_dual();
            }
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    return PyFramedSuperposition(std::move(fs));   // S2-T3: moved, no second n'² frame copy
}

// ── Task 2b.2: input_state_of — physical carried state + its output-wire map ────────────
// Builds the frame-explicit bare of `text` (same path as bare_state_of) AND returns the
// deferred-space wire indices of the declared OUTPUT_QUBITS (final_wire[orig], declaration
// order). The ⊗-composition uses this to locate WHERE the carried qubits live in the provided
// state (its content sits at final_wire coords, not the original indices — 2b.2-pre). A text
// with NO trailing measurement on an output qubit keeps that qubit's prep Clifford BAKED into
// the frame, so the returned state carries the physical carried state (e.g. |+>).
py::tuple py_input_state_of(const std::string& text) {
    std::string err;
    FramedSuperposition fs(0);
    std::vector<int> owires;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            err = "parse failed";
            for (const auto& e : ps.errors)
                err += "\n  line " + std::to_string(e.line) + ": " + e.message;
        } else {
            NormalizeResult nr = normalize_for_twirl_sampler(ps.circuit);
            BareState bs = build_bare_state(nr.normalized);
            if (bs.rejected) {
                err = bare_reject_message(bs, nr, ps);
            } else {
                fs = FramedSuperposition::from_css(std::move(bs.state));
                fs.U.dense().ensure_dual();   // QW-B fix 1: as bare_state_of (the returned state's reads)
                const std::vector<int>& fw = nr.map.final_wire;
                for (const OutputPort& p : ps.circuit.outputs)
                    for (int q : p.qubits) {
                        if (q < 0 || q >= (int)fw.size()) {
                            err = "output qubit " + std::to_string(q) + " out of final_wire range";
                            break;
                        }
                        owires.push_back(fw[(size_t)q]);
                    }
            }
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    // Task 4: port-contract validation — the OUTPUT_QUBITS wires must form a separable,
    // stabilizer-backed partition.  This is a compile-time check (rank test on the symplectic
    // frame), so there is no per-shot cost.  Fires for BOTH the public and underscore name.
    {
        PortVerdict v = qeccore::port_contract(fs, owires);
        if (!v.product) {
            const std::string escape_note =
                "\n\nIf this circuit's port only becomes separable AFTER measurement"
                " collapse, this\nstate is the wrong one to validate: build the"
                " post-collapse carried state via\nsample_barrier(...).materialize(i)"
                " and check it with\nport_contract_of_state(state, wires) instead.";
            throw py::value_error(v.witness + escape_note);
        }
    }
    return py::make_tuple(PyFramedSuperposition(std::move(fs)), owires);
}

// ── Task 2b.2: input_qubits — the flattened INPUT_QUBITS port qubit indices (declaration order) ─
std::vector<int> py_input_qubits(const std::string& text) {
    ParsedStim ps;
    {
        py::gil_scoped_release rel;
        ps = parse_stim_circuit(text);
    }
    if (!ps.ok()) {
        std::string msg = "parse failed";
        for (const auto& e : ps.errors)
            msg += "\n  line " + std::to_string(e.line) + ": " + e.message;
        throw py::value_error(msg);
    }
    std::vector<int> out;
    for (const InputPort& p : ps.circuit.inputs)
        if (p.kind == InputPort::Kind::Qubits)
            for (int q : p.qubits) out.push_back(q);
    return out;
}

// Task 4 helper: _output_wires_of(text) — deferred wire indices of OUTPUT_QUBITS without
// building the bare state and WITHOUT running the port-contract validation.  Used by tests
// that need the wire map for entangled circuits (the differential oracle test).
std::vector<int> py_output_wires_of(const std::string& text) {
    std::string err;
    std::vector<int> owires;
    {
        py::gil_scoped_release rel;
        ParsedStim ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            err = "parse failed";
            for (const auto& e : ps.errors)
                err += "\n  line " + std::to_string(e.line) + ": " + e.message;
        } else {
            NormalizeResult nr = normalize_for_twirl(ps.circuit);
            const std::vector<int>& fw = nr.map.final_wire;
            for (const OutputPort& p : ps.circuit.outputs)
                for (int q : p.qubits) {
                    if (q < 0 || q >= (int)fw.size()) {
                        err = "output qubit " + std::to_string(q) + " out of final_wire range";
                        break;
                    }
                    owires.push_back(fw[(size_t)q]);
                }
        }
    }
    if (!err.empty()) throw std::invalid_argument(err);
    return owires;
}

// Task 2 free function: port_contract_of_state(state, wires) -> dict.
// Takes a PyFramedSuperposition and a list of wire indices; returns the port verdict dict.
// Public (the _port_contract_of_state alias was deleted at bloat-cut D). Used by the Task 3 invariance gate
// and by differential tests.
py::dict py_port_contract_of_state(const PyFramedSuperposition& st,
                                   const std::vector<int>& wires) {
    PortVerdict v = qeccore::port_contract(st.state, wires);
    return port_verdict_to_dict(v);
}

// ── Task 5: resolve_branches Python bindings ─────────────────────────────────

// Return list of (port_index, bit_index) tuples for bits driving any IF condition.
py::list py_if_driving_bits(const std::string& text) {
    // An IF block opens only on a line whose trimmed content (the parser's LineSplitter: '\n' lines, " \t\r" trimmed)
    // starts with IF, in any case, followed by a space or tab (stim_parse.cpp build_tree: opens_block(s, "IF") is the
    // only source of IfBegin in a parse). Without such a line the parse cannot yield a driving bit, so an IF-free
    // text skips the full parse (compile_twirl_sampler parses it again anyway). A parse failure of an IF-free text
    // now reads as [] here. Of its three Python callers, two (compile_twirl_sampler, twirl.py; _unresolved_if_conditions,
    // circuit.py) already map a parse failure to [] and leave it to the compile that follows; the third
    // (PartitionedTwirlSampler.__init__, twirl.py) does not catch; compile_twirl_sampler builds it only for a text with
    // IF-driving bits, so the skip leaves its behaviour unchanged.
    {
        bool cand = false;
        for (size_t i = 0, L = text.size(); i < L && !cand;) {
            size_t e = text.find('\n', i);
            if (e == std::string::npos) e = L;
            size_t b = i;
            while (b < e && (text[b] == ' ' || text[b] == '\t' || text[b] == '\r')) ++b;
            if (e - b >= 3 && (text[b] == 'I' || text[b] == 'i') && (text[b + 1] == 'F' || text[b + 1] == 'f') &&
                (text[b + 2] == ' ' || text[b + 2] == '\t'))
                cand = true;
            i = e + 1;
        }
        if (!cand) return py::list();
    }
    ParsedStim ps;
    {
        py::gil_scoped_release rel;
        ps = parse_stim_circuit(text);
    }
    if (!ps.ok()) throw std::invalid_argument("parse failed");
    auto bits = if_driving_bits(ps.circuit);
    py::list out;
    for (const auto& b : bits)
        out.append(py::make_tuple(b.first, b.second));
    return out;
}

// Return list of global bit offsets for IF-driving bits.
py::list py_if_driving_global_offsets(const std::string& text) {
    ParsedStim ps;
    {
        py::gil_scoped_release rel;
        ps = parse_stim_circuit(text);
    }
    if (!ps.ok()) throw std::invalid_argument("parse failed");
    auto offsets = if_driving_global_offsets(ps.circuit);
    py::list out;
    for (int o : offsets) out.append(o);
    return out;
}

// Return total width of all Bits input ports.
int py_bits_total_width(const std::string& text) {
    ParsedStim ps;
    {
        py::gil_scoped_release rel;
        ps = parse_stim_circuit(text);
    }
    if (!ps.ok()) throw std::invalid_argument("parse failed");
    return bits_total_width(ps.circuit);
}

// Resolve IF branches for a given bit_values pattern and re-emit as text.
// pattern_bytes: a Python bytes / list[int] of length bits_total_width(text).
// Task 6: passes pattern_bytes to emit_resolved_text so rec[-k] refs are correctly
// remapped when a measurement-bearing branch is dropped.
std::string py_resolve_branches_text(const std::string& text,
                                     const std::vector<uint8_t>& pattern_bytes) {
    ParsedStim ps;
    std::string result;
    {
        py::gil_scoped_release rel;
        ps = parse_stim_circuit(text);
        if (!ps.ok()) {
            // Exit GIL release scope before throwing to re-acquire the GIL.
        } else {
            Circuit resolved = resolve_branches(ps.circuit, pattern_bytes);
            result = emit_resolved_text(resolved, ps, pattern_bytes);
        }
    }
    // Now that the GIL release scope is closed, raise if parse failed.
    if (!ps.ok()) {
        std::string msg = "parse failed";
        for (const auto& e : ps.errors)
            msg += "\n  line " + std::to_string(e.line) + ": " + e.message;
        throw py::value_error(msg);
    }
    return result;
}

// Task 6: return the IF guard conditions for each detector in the circuit.
// Returns a list (one element per detector) of lists of (global_bit_offset, cond_value).
// An empty inner list means the detector is outside all IF blocks (always active).
// Used by the Python partition layer to build the superset live-mask.
py::list py_detector_branch_spans(const std::string& text) {
    ParsedStim ps;
    {
        py::gil_scoped_release rel;
        ps = parse_stim_circuit(text);
    }
    if (!ps.ok()) {
        std::string msg = "parse failed";
        for (const auto& e : ps.errors)
            msg += "\n  line " + std::to_string(e.line) + ": " + e.message;
        throw py::value_error(msg);
    }
    auto spans = detector_branch_spans(ps);
    py::list result;
    for (const auto& conds : spans) {
        py::list det_conds;
        for (const auto& c : conds)
            det_conds.append(py::make_tuple(c.first, (int)c.second));
        result.append(det_conds);
    }
    return result;
}

}  // namespace

// Raise a typed xtim.errors exception (looked up at raise time; xtim.errors is pure Python and
// always importable once the package is). Falls back to `fallback` if the lookup itself fails.
static void raise_xtim_error(const char* cls, PyObject* fallback, const char* what) {
    try {
        py::object c = py::module_::import("xtim.errors").attr(cls);
        PyErr_SetString(c.ptr(), what);
    } catch (...) {
        PyErr_SetString(fallback, what);
    }
}

// The xdem sampler and the decoder-facing helpers (SPEC §4.6); the public Python wrapper is xtim.XdemSampler.
namespace {

void check_flips(const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& flips, size_t shots, int O,
                 const char* who) {
    if (flips.ndim() != 2 || (size_t)flips.shape(0) != shots || flips.shape(1) != O)
        throw std::invalid_argument(std::string(who) + ": flips must have shape (shots, " + std::to_string(O) +
                                    ") = (" + std::to_string(shots) + ", " + std::to_string(O) + ")");
}
void check_obs(const py::array_t<uint8_t, py::array::c_style | py::array::forcecast>& obs, int O, const char* who) {
    if (obs.ndim() != 2 || obs.shape(1) != (O + 7) / 8)
        throw std::invalid_argument(std::string(who) + ": obs must be bit-packed with shape (shots, " +
                                    std::to_string((O + 7) / 8) + ")");
}

void register_decoder_helpers(py::module_& m) {
    using u8arr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
    // A decoder's per-shot line-id lists as a CSR (xtim.xdem's lines= list path): one pass over the outer
    // sequence with the CPython API (a list / tuple of Python ints per shot costs a few ns per shot; a C-contiguous
    // 1-d int32 / int64 numpy array per shot is read in place, any other integer array is converted first). Ids are
    // range-checked as 64-bit integers before the int32 store; bool and non-integer ids are refused.
    auto lines_csr = [](py::object lines, long long shots, long long num_lines, const std::string& who) {
        PyObject* seq = PySequence_Fast(lines.ptr(), "lines must be a list of int arrays (one per shot) or a CSR pair");
        if (!seq) throw py::error_already_set();
        py::object hold = py::reinterpret_steal<py::object>(seq);
        const Py_ssize_t m = PySequence_Fast_GET_SIZE(seq);
        if (m != shots)
            throw py::value_error(who + ": " + std::to_string(m) + " hypotheses for " + std::to_string(shots) +
                                  " shots (one int array per shot; empty = apply nothing)");
        py::array_t<int64_t> off((py::ssize_t)shots + 1);
        int64_t* op = off.mutable_data();
        op[0] = 0;
        std::vector<int32_t> ids;
        PyObject** items = PySequence_Fast_ITEMS(seq);
        auto put = [&](long long v, Py_ssize_t s) {
            if (v < 0 || v >= num_lines)
                throw py::value_error(who + ": line id " + std::to_string(v) + " at shot " + std::to_string(s) +
                                      " is outside [0, num_lines = " + std::to_string(num_lines) + ")");
            ids.push_back((int32_t)v);
        };
        // zero-copy fast path (Task 16): a C-contiguous, aligned 1-d native-order int32 / int64 numpy array (a
        // per-shot decoder output) is read in place from the array object's own fields (no conversion, no allocation;
        // the buffer protocol was measured at 0.05 us per shot, numpy builds a format string per request). Any other
        // object, dtype, byte order, alignment or layout returns false and takes the general path below.
        auto array_ids = [&](PyObject* it, Py_ssize_t s) {
            if (!py::isinstance<py::array>(it)) return false;
            const py::array a = py::reinterpret_borrow<py::array>(it);
            const int fl = a.flags();   // C-contiguous and aligned (an unaligned view takes the general path)
            if (a.ndim() != 1 || !(fl & py::array::c_style) || !(fl & py::detail::npy_api::NPY_ARRAY_ALIGNED_))
                return false;
            const py::dtype dt = a.dtype();
            const char bo = dt.byteorder();
            if (dt.kind() != 'i' || !(bo == '=' || bo == '|' || bo == (PY_BIG_ENDIAN ? '>' : '<'))) return false;
            const py::ssize_t k = a.shape(0), sz = dt.itemsize();
            if (sz == 4) {
                const int32_t* p = static_cast<const int32_t*>(a.data());
                for (py::ssize_t j = 0; j < k; ++j) put(p[j], s);
                return true;
            }
            if (sz == 8) {
                const int64_t* p = static_cast<const int64_t*>(a.data());
                for (py::ssize_t j = 0; j < k; ++j) put(p[j], s);   // 64-bit range check before the int32 store
                return true;
            }
            return false;
        };
        for (Py_ssize_t s = 0; s < m; ++s) {
            PyObject* it = items[s];
            if (PyList_Check(it) || PyTuple_Check(it)) {
                const Py_ssize_t k = PySequence_Fast_GET_SIZE(it);
                PyObject** e = PySequence_Fast_ITEMS(it);
                for (Py_ssize_t j = 0; j < k; ++j) {
                    if (!PyLong_Check(e[j]) || PyBool_Check(e[j])) {
                        // numpy integer scalars are not PyLong: accept anything with __index__ except bool
                        if (PyBool_Check(e[j]) || !PyIndex_Check(e[j]))
                            throw py::type_error(who + ": line ids must be integers, got " +
                                                 std::string(Py_TYPE(e[j])->tp_name) + " at shot " + std::to_string(s));
                    }
                    int ovf = 0;
                    PyObject* ix = PyNumber_Index(e[j]);
                    if (!ix) throw py::error_already_set();
                    const long long v = PyLong_AsLongLongAndOverflow(ix, &ovf);
                    Py_DECREF(ix);
                    put(ovf ? -1 : v, s);
                }
            } else if (!array_ids(it, s)) {
                py::array a = py::array::ensure(py::reinterpret_borrow<py::object>(it));   // array-like
                if (!a) {
                    PyErr_Clear();
                    throw py::type_error(who + ": shot " + std::to_string(s) + "'s hypothesis is not a sequence of "
                                         "line ids");
                }
                if (a.ndim() == 0)   // a bare id (int or numpy scalar) is not read as a one-id list
                    throw py::type_error(who + ": shot " + std::to_string(s) + "'s hypothesis is a single value, not "
                                         "a sequence of line ids: pass one list per shot, e.g. lines=[[3], [5]] "
                                         "(empty list = apply nothing)");
                if (a.size() && a.dtype().kind() != 'i' && a.dtype().kind() != 'u')
                    throw py::type_error(who + ": line ids must be integers, got dtype " +
                                         std::string(py::str(a.dtype())) + " at shot " + std::to_string(s));
                // the cast keeps an int64 / uint64 C-contiguous array as it is, aligned or not (pybind11 does not
                // check alignment): each id is loaded by memcpy, valid at any address
                if (a.dtype().kind() == 'u' && a.itemsize() == 8) {
                    auto b = a.cast<py::array_t<uint64_t, py::array::c_style | py::array::forcecast>>();
                    const char* p = static_cast<const char*>(static_cast<const py::array&>(b).data());
                    for (py::ssize_t j = 0; j < b.size(); ++j) {
                        uint64_t v;
                        std::memcpy(&v, p + j * (py::ssize_t)sizeof v, sizeof v);
                        put(v > (uint64_t)INT64_MAX ? -1 : (long long)v, s);
                    }
                } else {
                    auto b = a.cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
                    const char* p = static_cast<const char*>(static_cast<const py::array&>(b).data());
                    for (py::ssize_t j = 0; j < b.size(); ++j) {
                        int64_t v;
                        std::memcpy(&v, p + j * (py::ssize_t)sizeof v, sizeof v);
                        put(v, s);
                    }
                }
            }
            op[s + 1] = (int64_t)ids.size();
        }
        py::array_t<int32_t> ia((py::ssize_t)ids.size());
        if (!ids.empty()) std::memcpy(ia.mutable_data(), ids.data(), ids.size() * sizeof(int32_t));
        return py::make_tuple(off, ia);
    };
    const char* lines_csr_doc =
        "(offsets int64[shots + 1], ids int32): a list of per-shot line-id sequences / integer arrays as a CSR, ids "
        "checked in [0, num_lines) (ValueError naming the shot), bool / non-integer ids refused (TypeError).";
    m.def("lines_csr", lines_csr, py::arg("lines"), py::arg("shots"), py::arg("num_lines"), py::arg("who"),
          lines_csr_doc);
    m.def("score_plain", [](const u8arr& obs, const u8arr& flips) {
              if (flips.ndim() != 2) throw std::invalid_argument("score_plain: flips must be uint8[shots, O]");
              const int O = (int)flips.shape(1);
              check_obs(obs, O, "score_plain");
              const size_t n = (size_t)obs.shape(0);
              check_flips(flips, n, O, "score_plain");
              py::array_t<double> out((py::ssize_t)n);
              qeccore::xdem::score_plain(n, O, obs.data(), flips.data(), out.mutable_data());
              return out;
          },
          py::arg("obs"), py::arg("flips"),
          "float64[shots]: 1 if the bit-packed observables equal flips (uint8[shots, O], 0/1) else 0.");
}

// An XdemFired's CSR as numpy arrays (offsets int64[rows + 1], ids int32[total]) that own the vectors (no copy).
py::tuple xdem_fired_arrays(qeccore::xdem::XdemFired&& f) {
    using Off = decltype(f.off);
    using Ids = decltype(f.ids);
    auto* off = new Off(std::move(f.off));
    auto* ids = new Ids(std::move(f.ids));
    py::capsule co(off, [](void* p) { delete static_cast<Off*>(p); });
    py::capsule ci(ids, [](void* p) { delete static_cast<Ids*>(p); });
    return py::make_tuple(py::array_t<int64_t>((py::ssize_t)off->size(), off->data(), co),
                          py::array_t<int32_t>((py::ssize_t)ids->size(), ids->data(), ci));
}

// score_lines' / correction()'s correction name (SPEC §4.6): "none" | "r2b" | "optimal".
qeccore::xdem::Correction xdem_correction(const std::string& name, const std::string& who) {
    if (name == "none") return qeccore::xdem::Correction::None;
    if (name == "r2b") return qeccore::xdem::Correction::R2b;
    if (name == "optimal") return qeccore::xdem::Correction::Optimal;
    throw py::value_error(who + ": correction must be \"none\", \"r2b\" or \"optimal\", got \"" + name + "\"");
}

// A vector as a 1-d numpy array that owns it (no copy).
template <class V>
py::array xdem_owned(V&& v) {
    using T = typename std::decay_t<V>::value_type;
    auto* p = new std::vector<T>(std::move(v));
    py::capsule cap(p, [](void* q) { delete static_cast<std::vector<T>*>(q); });
    return py::array_t<T>((py::ssize_t)p->size(), p->data(), cap);
}

// xdem Task 6 (SPEC §4.7): the file-only sampler of an xdem file or a conventional DEM.
void register_xdem_sampler(py::module_& m) {
    using u8arr = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
    using i32arr = py::array_t<int32_t, py::array::c_style | py::array::forcecast>;
    using i64arr = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;
    using S = qeccore::xdem::XdemSampler;
    py::class_<S>(m, "_XdemSampler", py::module_local(),
        "xdem file-only sampler (internal; reads an xdem or any conventional stim DEM). Refusals raise XtimXdemError.")
        .def(py::init([](const std::string& text, size_t cache_cap, int threads) {
                 // threads (rs-audit T1): the parse's worker count; 1 = the calling thread only (no thread started)
                 return std::make_unique<S>(qeccore::xdem::parse(text, threads), cache_cap);
             }),
             py::arg("text"), py::arg("cache_cap") = qeccore::xdem::kDefaultCacheCap, py::arg("threads") = 1)
        .def_static("from_file_sampler_only", [](const std::string& path, size_t cache_cap, int threads) {
                 py::gil_scoped_release rel;
                 return S::from_file_sampler_only(path, cache_cap, false, threads);
             },
             py::arg("path"), py::arg("cache_cap") = qeccore::xdem::kDefaultCacheCap, py::arg("threads") = 1,
             "Low-memory single-pass streaming loader for .xdem v1 files (sampling only; falls back to parse() on "
             "plain DEMs or repeat blocks). threads: the loader's worker count (1 = the calling thread only).")
        .def_property_readonly("sampler_only", &S::sampler_only)
        .def_property("fast_dual_m", &S::fast_dual_m, &S::set_fast_dual_m)
        .def_property_readonly("extended", &S::extended, "False for a conventional DEM (no xdem header)")
        .def_property_readonly("num_detectors", &S::num_detectors)
        .def_property_readonly("num_observables", &S::num_observables)
        .def_property_readonly("num_gauge", &S::num_gauge)
        .def_property_readonly("num_hidden", &S::num_hidden)
        .def_property_readonly("num_axes", &S::num_axes)
        .def_property_readonly("num_lines", &S::num_lines)
        .def_property_readonly("num_rotating", &S::num_rotating, "error lines with a nonempty rot or late field")
        .def_property_readonly("tc", &S::tc, "the first late line (num_lines for a conventional DEM)")
        .def_property_readonly("fast_path", &S::fast_path)
        .def_property_readonly("late_axes", [](const S& s) {
                 py::tuple t(s.late_axes().size());
                 for (size_t i = 0; i < s.late_axes().size(); ++i) t[i] = s.late_axes()[i];
                 return t;
             },
             "tuple of the axis ids with a nonzero late exponent on some line (docs/xdem.md §4), ascending")
        .def_property_readonly("r2b_available", [](const S& s) {
                 return py::make_tuple(s.r2b_available().first,
                                       s.r2b_available().first ? py::object(py::none())
                                                               : py::object(py::str(s.r2b_available().second)));
             },
             "(True, None), or (False, reason naming the first offending line or axis) (docs/xdem.md §4)")
        .def_property_readonly("invisible_residues", &S::invisible_residues,
             "rank(img[A1]) - rank(img[A1] on the detectors), A1 = the axes in some line's rot field")
        .def("sample", [](S& s, long long shots, uint64_t seed, int threads, uint64_t first_block,
                          bool fired, bool status) -> py::tuple {
                 if (shots < 0) throw std::invalid_argument("_XdemSampler.sample: shots must be >= 0");
                 if (!status && fired)
                     throw std::invalid_argument("_XdemSampler.sample: status=False cannot be combined with fired=True");
                 const size_t n = (size_t)shots;
                 py::array_t<uint8_t> dets({(py::ssize_t)n, (py::ssize_t)s.det_bytes()});
                 py::array_t<uint8_t> obs({(py::ssize_t)n, (py::ssize_t)s.obs_bytes()});
                 uint8_t* dp = dets.mutable_data();
                 uint8_t* op = obs.mutable_data();
                 if (!status) {
                     {
                         py::gil_scoped_release rel;
                         s.sample(n, seed, threads, dp, op, nullptr, first_block);
                     }
                     return py::make_tuple(dets, obs);
                 }
                 py::array_t<int32_t> cs((py::ssize_t)n);
                 int32_t* cp = cs.mutable_data();
                 if (!fired) {
                     {
                         py::gil_scoped_release rel;
                         s.sample(n, seed, threads, dp, op, cp, first_block);
                     }
                     return py::make_tuple(dets, obs, cs);
                 }
                 qeccore::xdem::XdemFired f;
                 {
                     py::gil_scoped_release rel;
                     s.sample(n, seed, threads, dp, op, cp, first_block, &f);
                 }
                 py::tuple fa = xdem_fired_arrays(std::move(f));
                 return py::make_tuple(dets, obs, cs, fa[0], fa[1]);
             },
             py::arg("shots"), py::arg("seed"), py::arg("threads") = 1, py::arg("first_block") = 0,
             py::arg("fired") = false, py::arg("status") = true,
             "(dets uint8[shots, ceil(D/8)], obs uint8[shots, ceil(O/8)], cspace int32[shots]); stim bit packing. "
             "The stream is blocks of 1024 shots, block b keyed by (seed, b); output depends only on (seed, shots, "
             "first_block), never on threads. first_block (INTERNAL): return shots [1024*first_block, "
             "1024*first_block + shots) of the seed's stream. fired=True: also (offsets int64[shots + 1], ids "
             "int32[total]), the CSR of each shot's fired line ids (ascending); the first three arrays are the same "
             "bytes. status=False: skip status-C computation and return (dets, obs).")
        .def("sample_ps", [](S& s, long long shots, uint64_t seed, int threads, uint64_t first_block,
                                 py::object postselect, bool fired, bool status) -> py::tuple {
                 if (shots < 0) throw std::invalid_argument("_XdemSampler.sample_ps: shots must be >= 0");
                 if (!status && fired)
                     throw std::invalid_argument("_XdemSampler.sample_ps: status=False cannot be combined with fired=True");
                 const size_t n = (size_t)shots;
                 // xtim's postselect argument rules and refusal texts (family_sampler.hpp postselect_flags)
                 const std::vector<uint8_t> f = postselect_flags(postselect, s.num_detectors());
                 bool any = false;
                 for (uint8_t x : f) any |= x != 0;
                 py::dict counts;
                 counts["attempts"] = (uint64_t)n;
                 py::array_t<uint8_t> dets({(py::ssize_t)n, (py::ssize_t)s.det_bytes()});
                 py::array_t<uint8_t> obs({(py::ssize_t)n, (py::ssize_t)s.obs_bytes()});
                 uint8_t* dp = dets.mutable_data();
                 uint8_t* op = obs.mutable_data();
                 py::array_t<int32_t> cs((py::ssize_t)(status ? n : 0));
                 int32_t* cp = status ? cs.mutable_data() : nullptr;
                 qeccore::xdem::XdemFired fr;
                 if (!any) {   // no detector flagged: every shot passes; sample()'s call and bytes
                     {
                         py::gil_scoped_release rel;
                         s.sample(n, seed, threads, dp, op, cp, first_block, fired ? &fr : nullptr);
                     }
                     counts["passed"] = (uint64_t)n;
                     counts["discarded"] = (uint64_t)0;
                     counts["early"] = (uint64_t)0;
                 } else {
                     // rows for every attempted shot (only the survivors' are written), then shrunk in place
                     qeccore::xdem::XdemPsCounts k;
                     {
                         py::gil_scoped_release rel;
                         s.sample_ps(n, seed, threads, f, dp, op, cp, k, first_block, fired ? &fr : nullptr);
                     }
                     const py::ssize_t mm = (py::ssize_t)k.passed;
                     dets.resize({mm, (py::ssize_t)s.det_bytes()}, false);
                     obs.resize({mm, (py::ssize_t)s.obs_bytes()}, false);
                     if (status) cs.resize({mm}, false);
                     counts["passed"] = k.passed;
                     counts["discarded"] = k.attempts - k.passed;
                     counts["early"] = k.early;
                 }
                 if (!status) return py::make_tuple(dets, obs, counts);
                 if (!fired) return py::make_tuple(dets, obs, cs, counts);
                 py::tuple fa = xdem_fired_arrays(std::move(fr));
                 return py::make_tuple(dets, obs, cs, counts, fa[0], fa[1]);
             },
             py::arg("shots"), py::arg("seed"), py::arg("threads"), py::arg("first_block"), py::arg("postselect"),
             py::arg("fired") = false, py::arg("status") = true,
             "(dets, obs, cspace, counts) of the shots whose flagged detectors are all 0, in shot order; the survivors "
             "have the law of sample(shots, seed, threads, first_block) followed by the filter; counts {attempts, "
             "passed, discarded, early}. postselect: a dtype=bool mask of length num_detectors or distinct detector "
             "indices (xtim's postselect rules). fired=True: also the survivors' fired-line CSR.")
        .def("law", [](S& s, const std::vector<int>& ids, py::object postselect) -> py::dict {
                 const int D = s.num_detectors(), O = s.num_observables();
                 const std::vector<uint8_t> f = postselect.is_none() ? std::vector<uint8_t>((size_t)D, 0)
                                                                     : postselect_flags(postselect, D);
                 qeccore::xdem::LawSummary L;
                 {
                     py::gil_scoped_release rel;
                     qeccore::xdem::Bits off;
                     std::vector<qeccore::xdem::Bits> coins;
                     s.law_of(ids, off, coins);     // the production law (the sampler's own path, no coin draw)
                     L = qeccore::xdem::law_summary(D, O, off, coins, f);
                 }
                 const size_t n = (size_t)D + (size_t)O;
                 auto bits = [&](const qeccore::xdem::Bits& b, uint8_t* p) {
                     for (size_t j = 0; j < n; ++j) p[j] = (b.w[j >> 6] >> (j & 63)) & 1;
                 };
                 py::array_t<uint8_t> offset((py::ssize_t)n);
                 bits(L.offset, offset.mutable_data());
                 py::array_t<uint8_t> coins({(py::ssize_t)L.coins.size(), (py::ssize_t)n});
                 for (size_t i = 0; i < L.coins.size(); ++i) bits(L.coins[i], coins.mutable_data() + i * n);
                 py::dict d;
                 d["offset"] = offset;
                 d["coins"] = coins;
                 d["accept"] = L.accept;
                 d["obs_one"] = xdem_owned(std::move(L.obs_one));
                 d["obs_all_zero"] = L.obs_all_zero;
                 return d;
             },
             py::arg("ids"), py::arg("postselect") = py::none(),
             "The law of the composite of the line ids (any order; repeats cancel) with an optional postselect mask "
             "(xtim's postselect rules): dict(offset uint8[D+O], coins uint8[dim, D+O] (RREF, descending pivot), "
             "accept, obs_one float64[O] = Pr(L_k = 1 | accepted), obs_all_zero = Pr(all L = 0 | accepted)); "
             "docs/xdem.md §3.1. An id outside [0, num_lines) raises IndexError.")
        .def("cspaces", [](const S& s, size_t first, long long n) {
                 std::vector<std::vector<uint64_t>> tab;
                 {
                     py::gil_scoped_release rel;
                     tab = s.cspaces_snapshot(first, n < 0 ? SIZE_MAX : (size_t)n);
                 }
                 py::list out;
                 const int O = s.num_observables();
                 const size_t WO = s.obs_words();
                 for (const auto& c : tab) {
                     const size_t dim = WO ? c.size() / WO : 0;
                     py::array_t<uint8_t> a({(py::ssize_t)dim, (py::ssize_t)O});
                     uint8_t* ap = a.mutable_data();
                     for (size_t i = 0; i < dim; ++i)
                         for (int o = 0; o < O; ++o)
                             ap[i * (size_t)O + (size_t)o] = (c[i * WO + (size_t)o / 64] >> (o % 64)) & 1;
                     out.append(a);
                 }
                 return out;
             },
             py::arg("first") = 0, py::arg("n") = -1,
             "Entries [first, first + n) (n < 0: to the end) of the sampler's append-only table of distinct C (entry "
             "i = basis uint8[dim, O], fully reduced RREF, pivot = highest observable, descending); entry 0 = {0}.")
        .def("num_cspaces", [](const S& s) {
                 py::gil_scoped_release rel;
                 return s.num_cspaces();
             },
             "The C table's current size (read under the sampler's lock).")
        .def("cspace_storage", [](const S& s) {
                 S::Storage st;
                 {
                     py::gil_scoped_release rel;
                     st = s.cspace_storage();
                 }
                 py::dict d;
                 d["entries"] = st.entries;
                 d["chunks"] = st.chunks;
                 d["stored_words"] = st.stored_words;
                 d["entry_words"] = st.entry_words;
                 d["capacity_words"] = st.capacity_words;
                 d["local_words"] = st.local_words;
                 return d;
             },
             "The C table's storage (a memory-accounting probe): entries, chunks, stored_words (chunk sizes), "
             "entry_words (sum of the entries' lengths; equal to stored_words), capacity_words, local_words (the "
             "thread slots' local C tables). Words are 8 bytes.")
        .def("device_tables", [](const S& s) {
                 qeccore::xdem::XdemDeviceTables t = s.device_tables();
                 py::dict d;
                 d["D"] = t.D;
                 d["O"] = t.O;
                 d["W"] = t.W;
                 d["WD"] = t.WD;
                 d["WO"] = t.WO;
                 d["WF"] = t.WF;
                 d["A"] = t.A;
                 d["WA"] = t.WA;
                 d["rho"] = t.rho;
                 d["rhoL"] = t.rhoL;
                 d["r"] = t.r;
                 d["coord_words"] = t.coord_words;
                 d["fast"] = t.fast;
                 d["rmask"] = t.rmask;
                 d["mean_fired"] = t.mean_fired;
                 d["mean_ext"] = t.mean_ext;
                 d["chain_p"] = xdem_owned(std::move(t.chain_p));
                 d["chain_off"] = xdem_owned(std::move(t.chain_off));
                 d["mem_beg"] = xdem_owned(std::move(t.mem_beg));
                 d["mem_cnt"] = xdem_owned(std::move(t.mem_cnt));
                 d["mem_xo"] = xdem_owned(std::move(t.mem_xo));
                 d["mem_line"] = xdem_owned(std::move(t.mem_line));
                 d["ent_mask"] = xdem_owned(std::move(t.ent_mask));
                 d["ent_word"] = xdem_owned(std::move(t.ent_word));
                 d["xa"] = xdem_owned(std::move(t.xa));
                 d["Tc"] = xdem_owned(std::move(t.Tc));
                 d["Kc"] = xdem_owned(std::move(t.Kc));
                 d["bb"] = xdem_owned(std::move(t.bb));
                 d["beta"] = xdem_owned(std::move(t.beta));
                 d["betaO"] = xdem_owned(std::move(t.betaO));
                 d["bLo"] = xdem_owned(std::move(t.bLo));
                 d["pL"] = xdem_owned(std::move(t.pL));
                 d["KcW"] = xdem_owned(std::move(t.KcW));
                 d["GcW"] = xdem_owned(std::move(t.GcW));
                 d["gamma"] = xdem_owned(std::move(t.gamma));
                 d["GbW"] = xdem_owned(std::move(t.GbW));
                 return d;
             },
             "INTERNAL (GPU sampler): the compiled tables as a dict keyed by XdemDeviceTables' members "
             "(xdem_sampler.hpp); arrays as 1-d numpy arrays of the members' dtypes.")
        .def("span_tables", [](const S& s, const u8arr& flags) {
                 if (flags.ndim() != 1 || flags.shape(0) != s.num_detectors())
                     throw std::invalid_argument("_XdemSampler.span_tables: flags must be uint8[num_detectors = " +
                                                 std::to_string(s.num_detectors()) + "]");
                 const std::vector<uint8_t> f(flags.data(), flags.data() + flags.shape(0));
                 qeccore::xdem::XdemSpanTables t = s.span_tables(f);
                 py::dict d;
                 d["widx"] = xdem_owned(std::move(t.widx));
                 d["wmask"] = xdem_owned(std::move(t.wmask));
                 d["basis"] = xdem_owned(std::move(t.basis));
                 d["piv_word"] = xdem_owned(std::move(t.piv_word));
                 d["piv_bit"] = xdem_owned(std::move(t.piv_bit));
                 d["rank"] = t.rank;
                 return d;
             },
             py::arg("flags"),
             "INTERNAL (GPU sampler): the postselection span test of the mask flags (uint8[D], nonzero = detector in "
             "M) as a dict keyed by XdemSpanTables' members; built afresh (sample_ps's cached test is not touched).")
        .def("cspace_of_keys", [](S& s, const py::array_t<uint64_t, py::array::c_style | py::array::forcecast>& keys) {
                 if (keys.ndim() != 2)
                     throw std::invalid_argument("_XdemSampler.cspace_of_keys: keys must be uint64[n, k]");
                 const size_t n = (size_t)keys.shape(0), k = (size_t)keys.shape(1);
                 const size_t cw = (size_t)std::max(1, s.coord_words());   // words per key vector
                 if (k % cw)
                     throw std::invalid_argument("_XdemSampler.cspace_of_keys: a key row holds vectors of "
                                                 "coord_words = " + std::to_string(cw) + " words");
                 py::array_t<int32_t> out((py::ssize_t)n);
                 int32_t* op = out.mutable_data();
                 const uint64_t* kp = keys.data();
                 {
                     py::gil_scoped_release rel;
                     std::map<std::vector<uint64_t>, int32_t> seen;   // rows deduplicated by their nonzero vectors
                     std::vector<uint64_t> key;
                     for (size_t i = 0; i < n; ++i) {
                         key.clear();
                         for (size_t j = 0; j < k; j += cw) {
                             const uint64_t* v = kp + i * k + j;
                             bool nz = false;
                             for (size_t u = 0; u < cw; ++u) nz = nz || v[u];
                             if (nz) key.insert(key.end(), v, v + cw);
                         }
                         auto it = seen.find(key);
                         if (it == seen.end())
                             it = seen.emplace(key, (int32_t)s.cspace_of_beta_key(key.data(),
                                                                                  (int)(key.size() / cw))).first;
                         op[i] = it->second;
                     }
                 }
                 return out;
             },
             py::arg("keys"),
             "INTERNAL (GPU sampler): int32[n], the global C id of each row's status key (its nonzero vectors of "
             "coord_words words each, consecutive: the fully reduced basis of C in beta_L coordinates, descending; a "
             "zero row -> 0). A C not yet in the table is appended. Rows are deduplicated inside.")
        .def("score", [](const S& s, const u8arr& obs, const i32arr& cspace, const u8arr& flips) {
                 const int O = s.num_observables();
                 check_obs(obs, O, "_XdemSampler.score");
                 const size_t n = (size_t)obs.shape(0);
                 if (cspace.ndim() != 1 || (size_t)cspace.shape(0) != n)
                     throw std::invalid_argument("_XdemSampler.score: cspace must have shape (shots,)");
                 check_flips(flips, n, O, "_XdemSampler.score");
                 py::array_t<double> out((py::ssize_t)n);
                 double* outp = out.mutable_data();
                 {
                     py::gil_scoped_release rel;
                     s.score(n, obs.data(), cspace.data(), flips.data(), outp);
                 }
                 return out;
             },
             py::arg("obs"), py::arg("cspace"), py::arg("flips"),
             "float64[shots]: 2^-dim C if (v XOR flips) in C else 0 (flips uint8[shots, O], 0/1).")
        .def("score_lines", [](S& s, const u8arr& dets, const i64arr& foff, const i32arr& fids, const i64arr& hoff,
                               const i32arr& hids, const std::string& correction, int threads) {
                 qeccore::xdem::XdemLinesOptions opt;
                 opt.corr = xdem_correction(correction, "_XdemSampler.score_lines");
                 if (dets.ndim() != 2 || (size_t)dets.shape(1) != s.det_bytes())
                     throw std::invalid_argument("_XdemSampler.score_lines: dets must have shape (shots, ceil(D/8))");
                 const size_t n = (size_t)dets.shape(0);
                 if (foff.ndim() != 1 || (size_t)foff.shape(0) != n + 1 || hoff.ndim() != 1 ||
                     (size_t)hoff.shape(0) != n + 1 || fids.ndim() != 1 || hids.ndim() != 1)
                     throw std::invalid_argument("_XdemSampler.score_lines: offsets must have shape (shots + 1,) and "
                                                 "ids be 1-d");
                 py::array_t<double> out((py::ssize_t)n);
                 double* outp = out.mutable_data();
                 {
                     py::gil_scoped_release rel;
                     s.score_lines(n, dets.data(), foff.data(), fids.data(), (size_t)fids.shape(0), hoff.data(),
                                   hids.data(), (size_t)hids.shape(0), outp, opt, nullptr, nullptr, threads);
                 }
                 return out;
             },
             py::arg("dets"), py::arg("fired_offsets"), py::arg("fired_ids"), py::arg("offsets"), py::arg("ids"),
             py::arg("correction"), py::arg("threads") = 1,
             "float64[shots]: Pr(o = c | d, the fired lines, K) (docs/xdem.md §4) for the hypothesis CSR "
             "(offsets int64[shots + 1], ids int32; any order, repeats cancel) against the shots' fired CSR and "
             "detector rows. correction: \"none\" | \"r2b\" | \"optimal\" (c = 0).")
        .def("correction", [](S& s, const u8arr& dets, const i64arr& hoff, const i32arr& hids,
                              const std::string& correction) {
                 const auto corr = xdem_correction(correction, "_XdemSampler.correction");
                 if (dets.ndim() != 2 || (size_t)dets.shape(1) != s.det_bytes())
                     throw std::invalid_argument("_XdemSampler.correction: dets must have shape (shots, ceil(D/8))");
                 const size_t n = (size_t)dets.shape(0);
                 if (hoff.ndim() != 1 || (size_t)hoff.shape(0) != n + 1 || hids.ndim() != 1)
                     throw std::invalid_argument("_XdemSampler.correction: offsets must have shape (shots + 1,) and "
                                                 "ids be 1-d");
                 qeccore::xdem::XdemCorrectionOut o;
                 {
                     py::gil_scoped_release rel;
                     s.correction(n, dets.data(), hoff.data(), hids.data(), (size_t)hids.shape(0), corr, o);
                 }
                 py::dict d;
                 if (corr == qeccore::xdem::Correction::Optimal) {
                     d["axes_off"] = xdem_owned(std::move(o.axes_off));
                     d["axes"] = xdem_owned(std::move(o.axes));
                     d["piv_off"] = xdem_owned(std::move(o.piv_off));
                     d["piv"] = xdem_owned(std::move(o.piv));
                     d["y"] = xdem_owned(std::move(o.y));
                     d["frame"] = xdem_owned(std::move(o.frame));
                     d["lossy"] = xdem_owned(std::move(o.lossy));
                 } else {
                     d["late_off"] = xdem_owned(std::move(o.late_off));
                     d["late_axis"] = xdem_owned(std::move(o.late_axis));
                     d["late_eta"] = xdem_owned(std::move(o.late_eta));
                     d["tau_off"] = xdem_owned(std::move(o.tau_off));
                     d["tau_axis"] = xdem_owned(std::move(o.tau_axis));
                     d["applied"] = xdem_owned(std::move(o.applied));
                     d["c"] = xdem_owned(std::move(o.c));
                 }
                 return d;
             },
             py::arg("dets"), py::arg("offsets"), py::arg("ids"), py::arg("correction"),
             "The correction per shot for a physical implementation (docs/xdem.md §5), as numpy arrays keyed by "
             "XdemCorrectionOut's members. \"optimal\": per (shot, observable) row = shot * O + k: axes_off / axes "
             "(S_k), piv_off / piv (P_k, detector ids), y, frame, lossy. \"r2b\": per shot late_off / late_axis / "
             "late_eta (eta^>), tau_off / tau_axis (tau_K), applied, c (shots * O). \"none\": ValueError.")
        .def("counters", [](const S& s) {
            const auto c = s.counters();
            py::dict d;
            d["shots"] = c.shots;
            d["ext_shots"] = c.ext_shots;
            d["coin_shots"] = c.coin_shots;
            d["cache_hits"] = c.cache_hits;
            d["cache_misses"] = c.cache_misses;
            d["cache_clears"] = c.cache_clears;
            d["cache_entries"] = c.cache_entries;
            d["cache_cap"] = c.cache_cap;
            d["num_cspaces"] = c.num_cspaces;
            d["thread_slots"] = c.thread_slots;
            d["fast_path"] = s.fast_path();
            d["lines_shots"] = c.lines_shots;
            d["lines_applied"] = c.lines_applied;
            d["lines_withheld"] = c.lines_withheld;
            d["lines_coin_after"] = c.lines_coin_after;
            d["lines_lossy"] = c.lines_lossy;
            d["lines_outside"] = c.lines_outside;
            d["kmemo_entries"] = c.kmemo_entries;
            d["kmemo_clears"] = c.kmemo_clears;
            d["kmemo_law_clears"] = c.kmemo_law_clears;
            d["kfast_laws"] = c.kfast_laws;
            return d;
        });
}

}  // namespace

PYBIND11_MODULE(_xtim, m) {
    // Record-key byte layout of BarrierBuffer.record_keys()/record_groups(): 3 (J-b1 F, design §4) = [kind u8][len
    // u32 LE] plan content ‖ P_rec words ‖ y words (sigma retired). Readers check it (xtim.port).
    m.attr("RECORD_KEY_LAYOUT") = xtim_api::kRecordKeyLayout;
    // Bare-state refusals surface as TYPED errors that engine="auto" does not swallow (it only
    // reroutes ValueError/RuntimeError to the exact engine — which cannot represent the state
    // either): capacity -> xtim.XtimCapacityError (MemoryError), invariant -> XtimInvariantError.
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const qeccore::BareStateCapacityError& e) {
            raise_xtim_error("XtimCapacityError", PyExc_MemoryError, e.what());
        } catch (const qeccore::BareStateInvariantError& e) {
            raise_xtim_error("XtimInvariantError", PyExc_AssertionError, e.what());
        } catch (const qeccore::xdem::XdemFileError& e) {
            raise_xtim_error("XtimXdemError", PyExc_ValueError, e.what());
        } catch (const qeccore::xdem::XdemCapacityError& e) {
            raise_xtim_error("XtimCapacityError", PyExc_MemoryError, e.what());
        }
    });
    m.doc() = "xtim engine bindings: parse / twirl record sampling / DEM export / state API.";
    m.attr("ENGINE_VERSION") = kEngineVersion;
    m.attr("NOISELESS_PREFIX_CONTRACT") = kNoiselessPrefixContract;   // the noiseless-coin keying contract (X1-X5)
    // J-b1 P13: the runtime exact-construction counter and the explicit-exact scope (xtim/_exact_scope.py).
    // FFS: the dict of a TwirlSampler._plan_structure_blob blob (plan_structure_dict on the blob's plan export).
    m.def("_plan_structure_unpack", [](const py::bytes& blob) {
        return xtim_api::plan_structure_unpack(blob.cast<std::string>());
    }, py::arg("blob"));
    m.def("_exact_constructions", []() { return qeccore::exact_constructions(); });
    m.def("_reset_exact_constructions", []() { qeccore::reset_exact_constructions(); });
    m.def("_explicit_exact_enter", []() { qeccore::explicit_exact_enter(); });
    m.def("_explicit_exact_exit", []() { qeccore::explicit_exact_exit(); });
    // S2-T4b: compact -> expanded frame transitions in this process (the no-expansion pin of compile / DEM export).
    m.def("_frame_expansions", []() { return qeccore::frame_expansions(); });
    m.def("_reset_frame_expansions", []() { qeccore::reset_frame_expansions(); });
    // QW-D: G_z cache builds in this process (the pin that a Clifford sampler never builds it).
    m.def("_group_z_cache_builds", []() { return qeccore::group_z_cache_builds(); });
    // QW-D: twirl-sampler propagation-table builds (the pin that a Clifford sampler at selfcheck 0 builds none).
    m.def("_sampler_table_builds", []() { return qeccore::sampler_table_builds(); });

    mdef(m, "live_state_bytes", []() { return (long long)qeccore::live_state_bytes(); },
          "Bytes of chi-scaled state storage (bare-state branches, FramedSuperposition amplitude "
          "entries, parsed reference branches, build transients, the measurement kernels' "
          "per-thread scratch, live branch_frames() arrays) currently live in this process — "
          "the quantity the state-memory budget bounds.");
    mdef(m, "state_budget_bytes", []() { return (long long)qeccore::state_budget_bytes(); },
          "The process-wide state-memory budget in bytes: XTIM_MAX_STATE_BYTES (read once) or 2 GiB. "
          "An allocation that would push live_state_bytes() over it raises XtimCapacityError first.");
    mdef(m, "_release_thread_state_scratch", []() { qeccore::release_thread_state_scratch(); },
          "Free this thread's chi-scaled measurement scratch and reusable entry list now "
          "(diagnostics; 3.1.10 releases it automatically when no Python-held xtim object is left).");
    mdef(m, "_thread_scratch_bytes", []() { return (long long)qeccore::thread_scratch_bytes(); },
          "Bytes of chi-scaled measurement scratch charged by THIS thread (part of live_state_bytes).");
    mdef(m, "_scratch_owner_count", []() { return (long long)qeccore::scratch_owner_count(); },
          "Live Python-held xtim owners (samplers, states, buffers, compiled programs).");
    mdef(m, "parse_info", &py_parse_info, py::arg("text"),
          "Parse a circuit; returns {ok, errors=[(line, message)...], counts...}.");
    // Canonical single-stage form (public wrapper: xtim.xdem.canonical_report).
    auto canonical_report = [](const std::string& text) {
        qeccore::ParsedStim p;
        {
            py::gil_scoped_release rel;
            p = qeccore::parse_stim_circuit(text, /*track_source=*/true);
        }
        py::dict d;
        d["errors"] = errors_to_py(p.errors);
        d["reason"] = p.ok() ? qeccore::xdem::canonical_violation(p) : std::string();
        return d;
    };
    const char* canonical_report_doc =
        "The writer's canonical-form check without exporting: {errors: parse errors, reason: \"\" iff canonical, "
        "else the cause require_canonical=True refuses with}.";
    mdef(m, "canonical_report", canonical_report, py::arg("text"), canonical_report_doc);
    mdef(m, "export_dem_text", &py_export_dem_text, py::arg("text"),
          py::arg("include_expectations") = true,
          py::arg("decompose_errors") = false,
          py::arg("ignore_decomposition_failures") = false,
          py::arg("drop_gauge_observables") = false,
          py::arg("trusted_detectors") = std::vector<int>{},
          py::arg("trusted_observables") = std::vector<int>{},
          py::arg("approximate_disjoint_errors") = 0.0,
          py::arg("clifford_cutoff") = qeccore::kDemCliffordCutoffDefault,
          py::arg("erasure") = false,
          py::arg("format") = std::string("stim"),
          py::arg("require_canonical") = false,
          py::arg("provenance") = false,
          "Stim-compatible DEM text export (run_stim_main --dem semantics). "
          "provenance=True (xdem only): an extended output ends with `# provenance` comment lines mapping each error "
          "line to the circuit fault locations it carries (docs/xdem.md §2.1). "
          "format=\"xdem\": the xdem text (qeccore/xdem_file.hpp); a circuit with no rotating fault gets the "
          "format=\"stim\" export with the same options; on an extended output a set option is refused by name. "
          "require_canonical=True (xdem only): refuse a circuit not in canonical single-stage form (error names "
          "the cause; see canonical_report; checked only when the output is extended). "
          "erasure=True (research option, not stim/decoder-ingestible): each coset Clifford record is ONE "
          "`erasure[clifford:f<id>](p) <offset> | <gen 1> | ... | <gen v>` line (no cutoff, no enumeration). "
          "clifford_cutoff: each twirled Clifford fault is its own record (`error[clifford:f<id>]` "
          "lines) keeping its patterns that flip <= clifford_cutoff detectors (default 2 = graphlike, can lower "
          "the suppression order, the dropped mass is reported; -1 = every pattern, the exact split); result keys "
          "clifford_faults / clifford_dropped_mass. "
          "approximate_disjoint_errors: 0 = refuse a channel with no exact conversion into "
          "independent mechanisms (default); t in (0, 1] = stim's approximate_disjoint_errors "
          "(True = 1): such a channel is approximated (each merged signature an independent "
          "mechanism with its disjoint probability) if every probability argument is <= t. "
          "include_expectations: PAULI_EXPECTATION L-columns after the observables "
          "(default ON; False reproduces the observable/detector-only export). "
          "trusted_detectors/trusted_observables: ids whose determinism is certified "
          "externally against the TRUE composed bare state (from_state channel_report) — "
          "the text-only determinism gate is skipped for exactly those ids; mechanisms "
          "are state-free and unchanged.");
    mdef(m, "detector_determinism", &py_detector_determinism, py::arg("text"),
          "Exact per-detector/observable determinism partition of the noiseless circuit "
          "(parity-Pauli Born check on the bare state). Shot-free, and answers even when the "
          "full DEM refuses. Keys: ok, deterministic_detectors, gauge_detectors, "
          "deterministic_observables, gauge_observables, detector_parity, observable_parity, "
          "num_detectors, num_observables, rejected, reject_gate_index, error, errors. "
          "detector_parity / observable_parity: the noiseless E (-1)^(XOR of the column's "
          "records as the sampler records them; `!`, folded read signs and feedback included).");
    mdef(m, "expectation_frames", &py_expectation_frames, py::arg("text"),
          "Exact verify of each declared PAULI_EXPECTATION byproduct frame. Sampling-free: "
          "decides whether the declared rec[-k] frame equals the true sign-controlling record "
          "set (a property of the bare state's fixed stabilizer frame; free/logical rows "
          "excluded). Keys: ok, num_columns, required, declared, solvable, column_ok, all_ok, "
          "refusal, rejected, reject_gate_index, error, errors. all_ok False => refusal names "
          "the mismatched columns and their missing/spurious records.");
    mdef(m, "dem_column_layout", &py_dem_column_layout, py::arg("text"),
          "DEM column layout for a module-system circuit (structural query, no DEM export). "
          "Keys: ok, errors, rejected, reject_gate_index, error, n_obs (O+R, existing L-columns), "
          "logical_flip [(decision_k, col), ...] (DECISION logical-flip columns). "
          "OUTPUT_QUBITS adds no DEM column.");
    mdef(m, "bare_state_memo_stats", []() {
            qeccore::BareStateMemoStats s = qeccore::bare_state_memo_stats();
            py::dict d;
            d["hits"] = s.hits; d["misses"] = s.misses; d["stores"] = s.stores;
            d["skipped"] = s.skipped; d["evictions"] = s.evictions; d["bypassed"] = s.bypassed;
            d["entries"] = s.entries; d["bytes"] = s.bytes;
            d["cap_entries"] = s.cap_entries; d["cap_bytes"] = s.cap_bytes;
            d["cap_entry_bytes"] = s.cap_entry_bytes;
            d["enabled"] = s.enabled; d["verify"] = s.verify;
            return d;
          },
          "Counters and bounds of the process-level framed bare-state memo (bare_state_memo.hpp): "
          "hits/misses/stores/skipped/evictions/bypassed, entries, bytes, caps (entries, bytes, "
          "bytes per entry), enabled, verify.");
    mdef(m, "bare_state_memo_reset_stats", []() { qeccore::bare_state_memo_reset_stats(); },
          "Zero the bare-state memo counters (entries kept).");
    mdef(m, "bare_state_memo_set_entry_cap", [](size_t max_entry_bytes) {
            qeccore::bare_state_memo_set_entry_cap(max_entry_bytes); },
          py::arg("max_entry_bytes"),
          "Per-entry byte cap of the bare-state memo: a larger state is never captured.");
    bind_framed_superposition(m);   // J-b1 F: cpp/bindings/framed_py.hpp
    // J-b1 F (fixplan-F-materialize-c0hat r2 item 1): the layout-3 BarrierBuffer returns THIS extension's handle.
    xtim_api::wrap_state_hook() = [](FramedSuperposition&& st) -> py::object {
        return py::cast(PyFramedSuperposition(std::move(st)));
    };
    // ── State-in / port-contract API naming convention ──────────────────────────
    // Public names only (bare_state_of, input_state_of, port_contract_of_state); bloat-cut D deleted the
    // _underscore back-compat aliases. _output_wires_of is INTENTIONALLY private with no public twin: it is
    // a non-validating wire-lookup for test harnesses that must inspect states the validating API refuses.

    // S2.1: bare_state_of.
    const char* bare_state_of_doc =
        "Build and return the FramedSuperposition bare state of `circuit_text` "
        "(the same build_bare_state(deferred) path as compile_twirl_sampler). "
        "(compile_twirl_sampler_from_ideal_state takes an ideal state from input_state_of / ideal_state()). "
        "Raises ValueError on parse failure or bare-state rejection.";
    mdef(m, "framed_from_rows",
          [](int n, const std::vector<std::vector<uint8_t>>& zx, const std::vector<std::vector<uint8_t>>& zz,
             const std::vector<int>& zph, const std::vector<std::vector<uint8_t>>& xx,
             const std::vector<std::vector<uint8_t>>& xz, const std::vector<int>& xph,
             const std::vector<uint8_t>& eps, const std::vector<int>& free,
             const std::vector<std::pair<std::vector<uint8_t>, std::complex<double>>>& entries) {
              return PyFramedSuperposition(framed_from_rows(n, zx, zz, zph, xx, xz, xph, eps, free, entries));
          },
          py::arg("n"), py::arg("zx"), py::arg("zz"), py::arg("zph"), py::arg("xx"), py::arg("xz"),
          py::arg("xph"), py::arg("eps"), py::arg("free"), py::arg("entries"),
          "Harness continuation (2026-10-07): a FramedSuperposition from explicit frame rows "
          "(Zrow[a] = i^zph X^zx Z^zz, Xrow[a] likewise), eps, free row indices and amplitude "
          "entries (sigma over free, coeff). Validated symplectic frame, Hermitian rows, unit norm. "
          "adaptq's port restriction (the carried state rebuilt on the port wires only).");
    mdef(m, "bare_state_of",  &py_bare_state_of, py::arg("circuit_text"), bare_state_of_doc);
    mdef(m, "_rotation_form_oracle_diff", &py_rotation_form_oracle_diff, py::arg("circuit_text"),
          py::arg("normalize") = true, py::arg("walk") = true,
          "TEST ORACLE: (diff, terms_checked, frame_terms, n_terms) — diff is '' iff the production "
          "rotation form (the sparse frame, F3) equals the pre-F3 dense frame's and, with walk=True, the "
          "per-gate-walk oracle's, term by term (bits AND phase) and as a whole form (terms, coeffs, "
          "Clifford list, global-phase bytes, reject fields).");
    mdef(m, "_rotation_frame_rows", &py_rotation_frame_rows, py::arg("circuit_text"), py::arg("normalize") = true,
          "TEST ONLY (F3): the sparse frame's rows after the production build (nothing else is synced: the "
          "production footprint) — n, synced, rows_dense, rows_sparse, row_bytes (the payload), capacity_bytes "
          "(what the rows' vectors allocate; == row_bytes), header_bytes (the Row array + out-of-line dense Paulis), "
          "dense_bytes (the dense frame's), rule_violations (0), weight_sum, weight_max.");
    mdef(m, "_rotation_form_build_seconds", &py_rotation_form_build_seconds, py::arg("circuit_text"),
          py::arg("normalize") = true, py::arg("route") = "sparse",
          "TEST ONLY (F3): wall seconds of one build_pauli_rotation_form on route 'sparse' / 'dense' / 'walk'.");
    mdef(m, "_bare_state_oracle_diff", &py_bare_state_oracle_diff, py::arg("circuit_text"),
          "TEST ORACLE: (diff, chi) — diff is '' iff the production (coset-family) bare state is "
          "byte-identical to the 3.1.7 per-branch construction (frame, eps, free, anchor, branch "
          "sigma, coefficient bytes).");
    mdef(m, "_ray_syndrome_oracle_diff", &py_ray_syndrome_oracle_diff, py::arg("circuit_text"),
          "TEST ORACLE: production coset-family construction (Pauli algebra) vs the 3.1.8 materialised "
          "weight<=2 rays — unit-ray syndromes, gauge exponents, b_ij, then the whole state BYTES. "
          "Returns (first_diff or '', chi, r).");

    // ── J-b1 F: THE twirl sampler — the family record law with every record class (plan §2.2), the layout-3
    //    BarrierBuffer and the layout-3 RecordFidelity (cpp/bindings/record_buffer.hpp). The binding source is the
    //    test API's (cpp/bindings/family_sampler.hpp), so F-B1a compares one code path. ──
    xtim_api::bind_record_buffer(m);
    py::class_<PyIdealState>(m, "IdealState", py::module_local(),
        "An ideal (carried) state: the frame-explicit state of a producer's OUTPUT_QUBITS (the post-barrier ideal "
        "state of TwirlSampler.ideal_state(), or a rows-only state from a FramedSuperposition), its wires and its "
        "frame token. Consumers compile against it (TwirlSampler.from_ideal_state); it is branch 0 of their branch "
        "table, and add_branch registers the producer's other record handles.")
        .def_property_readonly("token", [](const PyIdealState& i) { return PyFamilySampler::dbytes_(i.tok.d); })
        .def_property_readonly("provenance", [](const PyIdealState& i) { return i.tok.producer; })
        .def_property_readonly("wires", [](const PyIdealState& i) { return i.wires; });
    m.def("ideal_state_of_state", [](const PyFramedSuperposition& st, const std::vector<int>& wires) {
              for (int w : wires)
                  if (w < 0 || w >= st.state.n())
                      throw std::invalid_argument("ideal_state_of_state: a carried wire is out of range");
              PyIdealState i;
              i.fs = st.state;
              i.wires = wires;
              i.tok = frame_token_rows(i.fs);
              i.producer = py::none();
              return i;
          }, py::arg("state"), py::arg("wires"),
          "A rows-only ideal state (no producer provenance: branch 0 only) from a FramedSuperposition and its "
          "carried wires (xtim.input_state_of(text) gives both).");
    auto twirl_ctor = [](const std::string& text, double p_factor, long selfcheck, bool decisions,
                         const PyIdealState* ideal) {
        std::unique_ptr<PyFamilySampler> s;
        {
            qeccore::ScratchCallScope scope;
            s = std::make_unique<PyFamilySampler>(text, p_factor, selfcheck, /*oracle_all_shots=*/false, decisions,
                                                  /*seed=*/1, /*record_route_term=*/false, ideal);
        }
        if (ideal) {
            s->btab_ = std::make_shared<BranchTable>(ideal->tok);
            s->producer_ = ideal->producer;
        }
        return s;
    };
    // scaling fix-3: an opaque saved sampler state (TwirlSampler._save_call_state / _restore_call_state)
    py::class_<PyFamilySampler::CallStateHandle>(m, "_CallState", py::module_local());
    py::class_<PyFamilySampler>(m, "TwirlSampler", py::module_local(),
          "The twirl record sampler (qeccore::TwirlRecordSampler, the family record law; design "
          "docs/twirl_record_sampler.md). Every DETECTOR / OBSERVABLE / DECISION column is a record of the law: "
          "deterministic channels exact, gauge (LOGICAL) detectors exact Born records, ANTI detectors and second "
          "LOGICAL / ANTI observables served, Born decisions and retention on CH / PPR circuits served. Circuits "
          "outside the twirl class raise xtim.errors.XtimTwirlRefusal by name at construction. Thread safety: one "
          "call at a time per sampler (a concurrent call raises XT_SAMPLER_BUSY); threads= parallelises inside a call "
          "(byte-identical for every count); separate samplers are independent.")
        .def(py::init([twirl_ctor](const std::string& text, double p_factor, long selfcheck, bool decisions) {
                 return twirl_ctor(text, p_factor, selfcheck, decisions, nullptr);
             }),
             py::arg("circuit_text"), py::arg("p_factor") = 1.0, py::arg("selfcheck") = 2000,
             py::arg("decisions") = true)
        .def_static("from_ideal_state",
             [twirl_ctor](const PyIdealState& ideal_state, const std::string& circuit_text, double p_factor,
                          long selfcheck, bool decisions) {
                 return twirl_ctor(circuit_text, p_factor, selfcheck, decisions, &ideal_state);
             },
             py::kw_only(), py::arg("ideal_state"), py::arg("circuit_text"), py::arg("p_factor") = 1.0,
             py::arg("selfcheck") = 2000, py::arg("decisions") = true,
             py::keep_alive<0, 1>(),
             "A consumer sampler whose INPUT_QUBITS carry `ideal_state` (branch 0, state-level injection; every "
             "carried state, single-qubit stabilizer states included). DETECTOR / OBSERVABLE columns are "
             "reference-relative (the noiseless run from the ideal state); add_branch registers producer branches.")
        .def("sample", [](PyFamilySampler& s, long shots, py::object seed, py::object input_pauli,
                          py::object input_branch, py::object postselect, py::object threads) -> py::tuple {
                 const int nt = threads_arg(threads);
                 if (!postselect.is_none()) {       // early-reject: only the accepted shots, then the counts
                     const std::vector<uint8_t> f = postselect_flags(postselect, s.num_det_);
                     PyFamilySampler::PsCounts pc;
                     // scaling fix-4 (C): the result (with its counts) is built before the call commits
                     const std::function<void(py::tuple&)> fin = [&](py::tuple& t) {
                         if (s.num_dec_ > 0) t = py::make_tuple(t[0], t[1], t[2], ps_counts_dict(pc));
                         else t = py::make_tuple(t[0], t[1], ps_counts_dict(pc));
                     };
                     return budget_poison_on_refusal(s, [&] {
                         qeccore::ScratchCallScope scope;
                         return s.sample_ps(shots, seed, input_pauli, input_branch, f, pc, nt, &fin);
                     });
                 }
                 // Task 2b.1: (dets, obs, decisions); decision-free: (dets, obs) — built before the call commits
                 const std::function<void(py::tuple&)> fin = [&](py::tuple& t) {
                     if (s.num_dec_ == 0) t = py::make_tuple(t[0], t[1]);
                 };
                 return budget_poison_on_refusal(s, [&] {
                     qeccore::ScratchCallScope scope;
                     return s.sample(shots, seed, false, input_pauli, input_branch, nt, &fin);
                 });
             },
             py::arg("shots"), py::arg("seed") = py::none(), py::arg("input_pauli") = py::none(),
             py::arg("input_branch") = py::none(), py::kw_only(), py::arg("postselect") = py::none(),
             py::arg("threads") = 1,
             "Sample -> (detectors, observables[, decisions]), Stim-b8-packed uint8 arrays (shots, ceil(K/8)). "
             "seed=None continues the stream; an explicit seed reseeds in place (same seed -> same bytes). "
             "input_pauli: optional uint8 (shots, 2*support) per-shot Pauli frame on the INPUT_QUBITS port (X part "
             "then Z part). input_branch: optional int32 (shots,) per-shot carried branch (0 = the ideal state; "
             "from_ideal_state samplers). postselect (keyword): a boolean (dtype=bool) mask of length num_detectors, "
             "or a sequence of distinct detector indices (any non-bool array is read as indices; duplicate or "
             "out-of-range indices are refused, so pass a 0/1 mask as bool; empty: no detector flagged); returns only the shots whose flagged detectors are all 0 (in shot order, "
             "byte-identical to filtering an unmasked call) and appends the counts {attempts, passed, discarded, "
             "early} (early: shots rejected before any plan work). threads (keyword): an int >= 1 or \"auto\" (the "
             "CPUs this process may use); the call's shots run on up to that many threads with byte-identical output "
             "for every count (one call at a time per sampler: threads parallelise inside it). record_report()"
             "['threads'] gives the call's effective count and, when it is lower, why (runs the lanes do not serve run "
             "serially; the state budget caps the lanes).")
        .def("sample_barrier", [](py::object self, long shots, py::object seed, py::object input_pauli, bool compact,
                                  py::object input_branch, py::object postselect, py::object threads) {
                 PyFamilySampler& s = self.cast<PyFamilySampler&>();
                 const int nt = threads_arg(threads);
                 std::vector<uint8_t> f;
                 if (!postselect.is_none()) f = postselect_flags(postselect, s.num_det_);
                 return budget_poison_on_refusal(s, [&] {
                     qeccore::ScratchCallScope scope;
                     return family_sample_barrier_ps(self, shots, seed, input_pauli, compact, input_branch,
                                                     postselect.is_none() ? nullptr : &f, nt);
                 });
             },
             py::arg("shots"), py::arg("seed") = py::none(), py::arg("input_pauli") = py::none(),
             py::arg("compact") = true, py::arg("input_branch") = py::none(), py::kw_only(),
             py::arg("postselect") = py::none(), py::arg("threads") = 1, py::keep_alive<0, 1>(),
             "Sample shots keeping every shot's layout-3 record -> BarrierBuffer (dets / obs / decisions in sample()'s "
             "format and law; a recording run draws the FULL noise channel table (its P_rec exact, faults no record "
             "sees included) while sample() draws the pruned mechanism table, so for the same seed the two calls' "
             "bytes differ in general; "
             "per shot the record key [kind][len] content ‖ P_rec ‖ y and the outcomes u ‖ z; materialize(i) rebuilds "
             "the retained state from the record). A layout-3 buffer is always compact (compact=False is refused). "
             "postselect (keyword, as sample()): the buffer holds only the accepted shots; buffer.postselection "
             "carries the counts. threads (keyword, as sample()): byte-identical records for every count.")
        .def("_save_call_state", &PyFamilySampler::save_call_state_,
             "scaling fix-3: the sampler's state (stream, shot index, seed, per-shot counters) for a multi-call rollback")
        .def("_restore_call_state", &PyFamilySampler::restore_call_state_, py::arg("state"),
             "PRIVATE (scaling fix-3/4): put this sampler back to a state its own _save_call_state returned, for a "
             "Python-level multi-call operation that failed (PartitionedTwirlSampler.sample) — the failed call commits "
             "nothing. A state saved from another sampler is refused by name (ValueError). Not a public replay API: "
             "only the stream position, shot index, seed and per-shot counters are restored, never cached plans.")
        .def("record_fidelity", &family_record_fidelity_l3, py::arg("max_bytes") = (size_t)0,
             py::arg("cache_budget") = py::none(),
             "The layout-3 reference RecordFidelity evaluator (use xtim.RecordFidelity).")
        .def("record_report", [](const PyFamilySampler& s) {
                 const BusyHold h = s.hold_("record_report");
                 return BudgetGuard<&PyFamilySampler::record_report>::call(s); },
             "Record classes and run counters (exact at a fixed seed; cumulative since construction / the last "
             "seeded call): classes {detectors, observables, decisions: {index: deterministic | coin | born}}, "
             "nondeterministic_detectors, nondeterministic_observables, route_counts {route: shots}, counters, used, "
             "plans, plan_misses {kappa0, kappa_pos, fallback}, born_trie, structural_shots, rec, plan_memory, "
             "feedback_hoisted, branches (branch counters), branch_table_digest. born_trie's node_evals / "
             "passes / chi_j / max_support count the evaluations run; roots served by the root memo are counted "
             "in root_memo_hits only.")
        .def("set_plan_payload_budget", [](PyFamilySampler& s, py::object nbytes) {
                 const BusyHold h = s.hold_("set_plan_payload_budget"), hc = s.hold_cache_("set_plan_payload_budget");
                 const size_t b = cache_budget_arg(nbytes, "plan_payload_budget");
                 s.opt_.plan_payload_budget = b;
                 s.s_->set_plan_payload_budget(b);
             }, py::arg("nbytes"),
             "S0(c) / D6: caller byte budget for plan PAYLOADS and the term route's dispatch entries (None = the "
             "default, 2 GiB; math.inf = unbounded; 0 refused). Evicted entries are rebuilt on demand: byte-identical output for every "
             "budget.")
        .def("set_branch_budget", [](PyFamilySampler& s, py::object nbytes) {
                 const BusyHold h = s.hold_("set_branch_budget");
                 std::vector<std::unique_ptr<BusyHold>> hin;      // the E-class samplers' own flags
                 for (auto& ec : s.eclass_)
                     hin.push_back(std::make_unique<BusyHold>(ec.s->busy_, "XT_SAMPLER_BUSY", "sampler", "set_branch_budget"));
                 const size_t b = nbytes.is_none() ? SIZE_MAX : nbytes.cast<size_t>();
                 BA_::family_set_branch_budget(*s.s_, b);
                 for (auto& ec : s.eclass_) BA_::family_set_branch_budget(*ec.s->s_, b);
             }, py::arg("nbytes"),
             "D6: byte budget for carried-branch payloads (None = unbounded, the default). "
             "An evicted branch is re-supplied inside run() by the same pure construction: byte-identical output.")
        .def("channel_one_counts", [](const PyFamilySampler& s) {
                 const BusyHold h = s.hold_("channel_one_counts");
                 py::list out;
                 for (auto x : s.s_->channel_one_counts()) out.append(x);
                 return out;
             },
             "Per-channel fired-count list, accumulated only while the selfcheck window runs (the window's observable; "
             "all-zero at selfcheck=0 and once the window is spent). The family run accumulates it in its window "
             "too.")
        .def_property_readonly("num_detectors", [](const PyFamilySampler& s) { return s.num_det_; })
        .def_property_readonly("num_observables", [](const PyFamilySampler& s) { return s.num_obs_; })
        .def_property_readonly("num_decisions", [](const PyFamilySampler& s) { return s.num_dec_; },
             "Number of declared DECISION output bits (max DECISION index + 1).")
        .def_property_readonly("carried_route", [](const PyFamilySampler& s) -> py::object {
                 if (s.inject_route_.empty()) return py::none();
                 return py::str(s.inject_route_);
             },
             "How an ideal-state sampler (compile_twirl_sampler_from_ideal_state) placed its carried state: \"inject\" "
             "(no non-Clifford gate of the consumer touches a port wire or a wire a multi-qubit gate joined to one: "
             "the carried state is tensored in and the port Cliffords applied) or \"compose\" (the consumer's "
             "non-Clifford gates on carried wires are composed on the carried free register). None for a sampler "
             "compiled from text alone. Read-only; fixed at construction. On the inject route every refusal of "
             "compile_twirl_sampler_from_ideal_state depends only on the consumer text, its ports and wire set, and "
             "the qubit count, apart from capacity (free rows <= 64, state memory < XTIM_MAX_STATE_BYTES): the same "
             "consumer is accepted or refused alike for every carried state that fits. On the compose route the "
             "carried-axis refusal (LAW_LIMITATION_CARRIED_AXIS, carried_free_x) depends on the carried state.")
        .def("output_wires", &PyFamilySampler::output_wires,
             "Deferred-space wire indices of the declared OUTPUT_QUBITS (flattened, declaration order).")
        .def("output_ports", &PyFamilySampler::output_ports,
             "[(name, circuit qubits, deferred wires)] of the declared OUTPUT_QUBITS.")
        .def("record_operators", &PyFamilySampler::record_operators,
             "The record operators M_c (storage column order) as (x sites, z sites, phase).")
        .def("record_reads", &PyFamilySampler::record_reads,
             "Per measurement record: deferred wire, basis (0 X / 1 Y / 2 Z), invert, readout-flip probability.")
        .def("record_layout", [](const PyFamilySampler& s) {
                 const int n = s.bare_->n();
                 return xtim_api::record_layout_dict(n, (int)s.s_->record_operators().size(), (n + 63) / 64,
                                                     s.s_->record_value_words());
             }, "The layout-3 record key and outcome order (static).")
        .def("plan_structure", &Busy<&PyFamilySampler::plan_structure_of_content>::call, py::arg("plan_content"),
             "plan_structure() (design §4 fields) of a layout-3 plan content (BarrierBuffer.plan_content(i)[0]); "
             "no buffer needed.")
        .def("_plan_structure_blob", &Busy<&PyFamilySampler::plan_structure_blob_of_content>::call,
             py::arg("plan_content"),
             "(xtim.port's memo): plan_structure(plan_content) as a compact blob; "
             "_xtim._plan_structure_unpack(blob) returns the identical dict.")
        .def("born_dec", [](const PyFamilySampler& s) { return xtim_api::born_dec_dict(s.s_->born_dec_ops()); },
             "The Born-measured DECISION operators (identical dict to BarrierBuffer.born_dec).")
        // J-b1 final review m6: the Born-trie test oracles (_born_trie_check / _born_trie_oracle) are test-API only
        // (xtim._xtim_testapi.compile_family_sampler(...)._born_trie_check()).
        .def("ideal_state", [](py::object self, bool provenance) {
                 const PyFamilySampler& s = self.cast<const PyFamilySampler&>();
                 const BusyHold h = s.hold_("ideal_state");
                 PyIdealState i;
                 i.fs = s.ideal_fs();
                 i.wires = s.out_wires_;
                 if (provenance) { i.tok = s.own_token_(); i.producer = self; }
                 else { i.tok = frame_token_rows(i.fs); i.producer = py::none(); }
                 return i;
             }, py::arg("provenance") = true,
             "The post-barrier ideal state of this producer's OUTPUT_QUBITS (provenance=True: a producer token, "
             "this sampler kept alive for branch rebuilds; False: a rows-only token, branch 0 only).")
        .def("branch_handles", [](const PyFamilySampler& s, const py::object& buf) {
                 const BusyHold h = s.hold_("branch_handles");
                 return s.branch_handles(*records_arg(buf)); }, py::arg("buffer"),
             "Per record of a BarrierBuffer: its branch handle {token, digest, z} (add_branch's argument).")
        .def("branches", [](const PyFamilySampler& s, const py::object& buf) {
                 const BusyHold h = s.hold_("branches");
                 return s.branches(*records_arg(buf)); }, py::arg("buffer"),
             "(handles, frames uint8[shots, 2, n_out]): per record its branch handle and the shot's Pauli frame "
             "P_rec·W(u) on the OUTPUT_QUBITS (X row, Z row) — the consumer's input_pauli.")
        .def("add_branch", &Busy<&PyFamilySampler::add_branch>::call, py::arg("handle"), py::arg("vector") = py::none(),
             "Register a producer branch handle on this consumer (from_ideal_state samplers); returns its branch id "
             "(input_branch value). Branches outside the carried-branch law are refused by name "
             "(XtimTwirlRefusal LAW_LIMITATION_CARRIED_AXIS).")
        .def("branch_counters", &Busy<&PyFamilySampler::branch_counters>::call)
        .def("branch_table_digest", [](const PyFamilySampler& s) {
                 if (!s.btab_) throw std::invalid_argument("branch_table_digest: not an ideal-state sampler");
                 return PyFamilySampler::dbytes_(s.btab_->digest()); })
#ifdef XTIM_BENCH_REPLAY
        // BENCH-ONLY (-DXTIM_BENCH_REPLAY): the ledger's replay hooks (record a run's fired events, replay them).
        .def("_bench_record", [](PyFamilySampler& s, bool on) { s.s_->bench_record(on); }, py::arg("on"))
        .def("_bench_recorded", [](const PyFamilySampler& s) {
                 const auto& off = s.s_->bench_rec_off();
                 const auto& ev = s.s_->bench_rec_ev();
                 py::array_t<int32_t> o((py::ssize_t)off.size()), e((py::ssize_t)ev.size());
                 std::copy(off.begin(), off.end(), o.mutable_data());
                 std::copy(ev.begin(), ev.end(), e.mutable_data());
                 return py::make_tuple(o, e); })
        .def("_bench_replay", [](PyFamilySampler& s, py::object off, py::object ev) {
                 if (off.is_none()) { s.s_->bench_replay({}, {}); return; }
                 auto o = py::cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>(off);
                 auto e = py::cast<py::array_t<int32_t, py::array::c_style | py::array::forcecast>>(ev);
                 s.s_->bench_replay(std::vector<int32_t>(o.data(), o.data() + o.size()),
                                    std::vector<int32_t>(e.data(), e.data() + e.size()));
             }, py::arg("off"), py::arg("ev"))
        .def("_bench_times", [](const PyFamilySampler& s) {
                 return py::make_tuple(s.s_->wall_seconds(), s.s_->draw_seconds()); })
        .def("_bench_fingerprint", [](const PyFamilySampler& s) { return s.s_->bench_fingerprint(); })
        .def("_bench_build_plans", [](PyFamilySampler& s, const py::list& keys) {   // S8-0b t_build (redefined)
                 std::vector<std::string> k;
                 for (const auto& o : keys) k.push_back(o.cast<std::string>());
                 return s.s_->bench_build_plans(k); }, py::arg("keys"))
        .def("_bench_noise_only", [](PyFamilySampler& s, long shots) {
                 long ev = 0; double sec;
                 { py::gil_scoped_release rel; sec = s.s_->bench_noise_only(shots, &ev); }
                 return py::make_tuple(sec, ev); }, py::arg("shots"))
#endif
        ;

    // Task 2b.2 / Task 4: physical carried input state + its OUTPUT_QUBITS wire map (for ⊗-composition).
    // Validation runs in C++ inside py_input_state_of.
    const char* input_state_of_doc =
        "Build the frame-explicit bare state of `circuit_text` AND return the deferred-space "
        "wire indices of its declared OUTPUT_QUBITS (final_wire[orig], declaration order). "
        "Returns (FramedSuperposition, list[int]). The state carries the PHYSICAL carried "
        "qubits when the prep has no trailing measurement on them (frame-baked). Used by "
        "compile_twirl_sampler_from_ideal_state(..., ideal_state=input_state_of(prep)) to locate the carried "
        "qubits in the provided state. "
        "Raises ValueError on parse failure, bare-state rejection, or an entangled / "
        "non-stabilizer-rest port.";
    mdef(m, "input_state_of",  &py_input_state_of, py::arg("circuit_text"), input_state_of_doc);
    // Output-state helpers (xtim/output_helpers.py; docs/usage.md "Output state").
    mdef(m, "output_candidates", &py_output_candidates, py::arg("text"),
         "Live qubits at the end of the circuit (no measurement or reset on them after their last gate), ascending.");
    mdef(m, "output_state_check", &py_output_state_check, py::arg("text"), py::arg("qubits"),
         "(deterministic, message): the exact purity / outcome-independence check of the noiseless output on qubits.");
    mdef(m, "output_state", &py_output_state, py::arg("text"), py::arg("qubits"),
         "dict(rotations, pauli_stabilizers, clifford_paulis: [(pauli, sign)]) of the noiseless output.");
    mdef(m, "input_qubits", &py_input_qubits, py::arg("text"),
          "Return the flattened INPUT_QUBITS port qubit indices (declaration order). "
          "Empty for a port-free circuit. Raises ValueError on parse failure.");
    mdef(m, "_output_wires_of", &py_output_wires_of, py::arg("text"),
          "Return the deferred-space wire indices of the OUTPUT_QUBITS in `text` WITHOUT "
          "building the bare state and WITHOUT running port-contract validation. "
          "Used by tests that need the wire map for entangled circuits.");

    // port_contract_of_state — public free function for computing the port-verdict.
    const char* _port_contract_docstring =
        "Compute the port-contract verdict for a (state, wires) pair.\n\n"
        "The verdict is a property of a (state, wires) pair, not of a compiled program.\n"
        "For a circuit containing measurements the BARE state is not the carried state,\n"
        "so callers must pass a post-collapse state (e.g. BarrierBuffer.materialize(i)),\n"
        "and the wires are deferred-space indices as returned by TwirlSampler.output_wires().\n\n"
        "Returns a dict with keys: product (bool), k_port (int), "
        "stabilized (list of (q, axis, sign) int tuples; axis 0=X/1=Y/2=Z, sign 0=+/1=-), "
        "port_wires (list of int; deferred-space wire indices), witness (str; empty iff product).";
    mdef(m, "port_contract_of_state", &py_port_contract_of_state,
          py::arg("state"), py::arg("wires"),
          _port_contract_docstring);

    // Task 5: IF branch resolver helpers
    mdef(m, "if_driving_bits", &py_if_driving_bits, py::arg("text"),
          "Return list of (port_index, bit_index) tuples for decision bits that "
          "appear in any IF condition in the circuit. Duplicates deduplicated; "
          "raises ValueError on parse failure of a text with an IF line (a text with no IF "
          "line returns [] without a full parse).");
    mdef(m, "if_driving_global_offsets", &py_if_driving_global_offsets, py::arg("text"),
          "Return list of global bit offsets (sum of prior Bits port widths + bit_idx) "
          "for IF-driving bits. Order matches if_driving_bits(). Raises ValueError on parse failure.");
    mdef(m, "bits_total_width", &py_bits_total_width, py::arg("text"),
          "Return total width (sum of widths) of all INPUT_BITS ports in the circuit. "
          "This is the required column count for decision_bits arrays. "
          "Raises ValueError on parse failure.");
    mdef(m, "resolve_branches_text", &py_resolve_branches_text,
          py::arg("text"), py::arg("pattern_bytes"),
          "Resolve all IF spans in `text` using `pattern_bytes` (list[int] or bytes, "
          "indexed by global decision-bit offset) and return the branch-free circuit "
          "as a Stim-superset text string suitable for compile_twirl_sampler. "
          "Task 6: rec[-k] references are correctly remapped when measurement-bearing "
          "branches are dropped (pattern_bytes forwarded to emit_resolved_text). "
          "Raises ValueError on parse failure.");
    mdef(m, "detector_branch_spans", &py_detector_branch_spans, py::arg("text"),
          "Task 6: return the IF conditions for each detector in the circuit. "
          "Returns list[list[tuple[int,int]]]: for each detector (in declaration order), "
          "a list of (global_bit_offset, cond_value) pairs that must ALL hold for that "
          "detector to be active.  An empty inner list means always active (not inside any IF). "
          "Used by the Python partition layer to build the superset live-mask. "
          "Raises ValueError on parse failure.");
    register_decoder_helpers(m);
    register_xdem_sampler(m);
}
