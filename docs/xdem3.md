# `xdem 3` Format and v5.0 API Reference

`xdem 3` (`FactoredXdem`) is a time-local, purely Clifford factored extended detector error model for noisy Clifford + `T`, `CS`, `CCZ`, `CCX`, and `CH` circuits (with commuting magic axes and noiseless deterministic detectors/observables). Rather than expanding every fault into dense global rotation exponents (flat `xdem 1`), each fault carries sparse local toggles into an acyclic XOR DAG (`F`/`B`) that drives controlled $\pm\pi/4$ Pauli rotations.

## 1. Grammar and Record Types

An `xdem 3` model consists of a header followed by five record types (`axis`, `F`/`B`, `rot`, `input`, `error`):

```text
xdem 3 detectors <D> observables <O> gauge <r> hidden <m> tc <tc> rtc <rtc> fwd <Nf> bwd <Nb>
axis Q<a> [sign -] [img D.. L..] [gauge g..] [hidden h..] [x F<p> [^ B<q>] | x B<q>]
axis Q<a> = Q<p0> ^ Q<p1> [^ Q<p2>]
F<dst> = F<a> ^ F<b>
B<dst> = B<a> ^ B<b>
rot +Q<a> if F<k>          # or: rot -Q<a> if F<k>
input <ext_id> [D..] [L..] [F..] [B..]
error(<p>) [D..] [L..] [F..] [B..]
```

Header counts: `D` detectors (`D0..D<D-1>`), `O` observables (`L0..L<O-1>`), `r` gauge qubits (`g0..g<r-1>`), `m` hidden-syndrome qubits (`h0..h<m-1>`), causal-cut counts `tc` (lines) and `rtc` (rotations), and DAG sizes `Nf` (`F0..F<Nf-1>`) and `Nb` (`B0..B<Nb-1>`).

The five record types:

1. **`axis`**: defines a signed commuting $Z$-axis $Q_a$ over readout (`D`/`L`), gauge (`g`), and hidden (`h`) qubits, with optional strict-sign parity (`x F<p> [^ B<q>]`). Primitive axes come first; derived axes are XOR products of 2 or 3 earlier axes (`Q<a> = Q<p0> ^ Q<p1> [^ Q<p2>]`, e.g., from `CCZ`).
2. **`F` / `B`**: sparse binary XOR DAG equations in strictly ascending index order (`a, b < dst`). `F` tracks forward anticommutation parities driving rotations; `B` tracks backward sign parities.
3. **`rot`**: a controlled $\pm\pi/4$ rotation $\exp(\pm i\frac{\pi}{4} Q_a)$ active when forward bit $F_k = 1$.
4. **`input`**: a zero-probability external line (`ext_id`) used for decoder-fired mid-circuit correction handles. Compiling with `handles=True` converts single-qubit `X_ERROR(0.25)`, `Y_ERROR(0.25)`, `Z_ERROR(0.25)` sites (`HANDLE_P = 0.25`) into `input` lines.
5. **`error`**: an independent stochastic fault firing with probability `p`, listing its readout flips (`D..`, `L..`) and initial `F`/`B` toggle indices.

### Semantics

Given a fired line subset $S$:

1. Raw flips $f = \bigoplus_{i \in S} f_i$ on `D0..D<D-1>, L0..L<O-1>`.
2. Evaluate `F` and `B` in index order: $F_k = \text{toggle}_k(S) \oplus F_{a(k)} \oplus F_{b(k)}$ (and likewise $B_k$).
3. Per-axis exponents $\eta_a = \sum_{\text{rot } r \text{ on } a} c_r F_{k(r)} \pmod 4$, where $c_r \in \{+1, -1\}$.
4. Effective operator $E = P_{\mathrm{end}} \prod_a \exp(i\frac{\pi}{4}\eta_a Q_a)$ with strict axis sign $\tau_{\mathrm{end}}(Q_a) = F_{x(a)} \oplus B_{x(a)}$ (XOR of parents for derived axes).
5. The outcome distribution is uniform over the affine $\mathbb{F}_2$-subspace of `(D, L)` determined by $(f, \eta, \tau_{\mathrm{end}})$.

### Example

Compiling a single-qubit `T` circuit (`RX 0; T 0; DEPOLARIZE1(0.01) 0; T_DAG 0; MX 0; OBSERVABLE_INCLUDE(0) rec[-1]`) yields:

```text
xdem 3 detectors 0 observables 1 gauge 1 hidden 0 tc 0 rtc 0 fwd 1 bwd 0
axis Q0 img L0 gauge g0 x F0
rot -Q0 if F0
error(0.003344519141621982) F0
error(0.0033445191416220377) L0
error(0.0033445191416220377) L0 F0
```

An `X` fault toggles `F0` and triggers `rot -Q0 if F0` (flipping `L0` with probability $1/2$ via gauge `g0`); a `Z` fault flips `L0` deterministically; a `Y` fault does both (still $1/2$), giving total logical error rate $\frac{2}{3}p$.

## 2. Canonical Text (`.xdem3`) and Binary Cache (`.xdem3b`)

- **Canonical text (`.xdem3`)** is normative: header, axes, `F`, `B`, `rot`, then lines, with all target lists strictly ascending. The parser accepts arbitrary record and target ordering while rejecting duplicates, out-of-range indices, cycles, and causality violations.
- **Binary cache (`.xdem3b`)** is a versioned (`XDEM3BIN`, v2), checksummed, varint + delta-encoded representation (~3–4× smaller than text, sub-second warm load). `FactoredXdem.load`, `FactoredXdem.from_bytes`, and `XdemSampler(data)` detect text vs binary automatically and validate integrity on load.
- **Validation & lowering**: `FactoredXdem.validate(flat=False, r2b=False)` (CLI: `xtim-xdem validate-v3`) checks structure, causality, optional flat-lowerability, and R2b invariants; `FactoredXdem.lower_v1()` (CLI: `xtim-xdem lower-v1`) emits flat `xdem 1` text.

## 3. v5.0 Python and Rust API Map

| Capability | Python (`xtim`) | Rust (`xtim_rs` / `xtim-xdem`) |
|---|---|---|
| Parse & compile | `Circuit(text)`, `Circuit.from_file(path)`, `c.compile_xdem(handles=False, approximate_disjoint_errors=False)`, `compile_xdem3(...)` | `compile_stim_to_xdem3(text, CompileV3Options)` / `xtim-xdem compile` |
| Model I/O & lowering | `FactoredXdem.{from_text,from_bytes,load,to_text,to_bytes,save,validate,lower_v1}` | `xdem3::{text,bin,validate,lower}` / `validate-v3`, `lower-v1` |
| Sampling & post-selection | `model.sampler(backend="auto", shots_hint=0)`, `XdemSampler(src)`, `s.sample(shots, seed=0, threads=1, postselect=None)`, `s.sample_stats(...)`, `PsSampleResult` | `SamplerV3::{new,with_shots,sample,sample_ps,sample_stats}` / `xtim-xdem sample`, `xtim-xdem bench` |
| Causal step-by-step | `c.compile_causal_model(handles=True)`, `CausalModel.{sample_noise,shot,query}`, `CausalShot.{restart,advance,advance_tape,finish,fire,fire_lines,toggle_lines,bit,present_lines,observables_zero_probability,observables_target_probabilities}` | `CausalModelV3`, `CausalShotV3` (also `advance_forced` in Rust) / `causal-bench-v3` |
| Sparse queries | `model.query()`, `Query.{line_prob,line_flips,axis_image,compose_sparse,compose_short,short_legs,law_sparse}` | `QueryRef`, `QueryV3`, `QueryScratch`, `SparseComposed`, `SparseLaw` |
| Hypothesis scoring | `model.scorer()`, `Scorer.score(truth, hyp, dets, correction="r2b")`, `model.score(...)` | `ScorerV3::score` (`Correction::{R2b,Optimal,None}`) |
| Sparse Blossom MWPM | `SparseMwpm.from_edges(n, edges)`, `decode_pairs`, `decode_edges(dets, overrides=..., mode="guided")`, `decode_batch` | `SparseMwpmGraph` (also `run_logged`, `set_edge`, `decode_pairs_bounded` in Rust) |
| Analysis & DEM export | `c.detector_determinism()`, `c.canonical_report()`, `c.output_state()`, `c.resolve_branches(bits)`, `c.detector_error_model_text(format="xdem3"\|"xdem1"\|"stim")`, `c.detector_error_model()` | `detector_determinism`, `canonical_report`, `analyze_output`, `resolve_branches_text`, `export_dem` / `xtim-xdem dem`, `determinism`, `output-state`, `resolve` |

### Runtime Notes

- **Backends**: `backend="auto"` selects among `"flat"` (dense flat tables for small models), `"bitsliced"` (64-shot word-parallel evaluation), and `"sparse"` (sparse forward propagation + sparse elimination).
- **Bit packing & seeding**: `XdemSampler.sample` returns Stim `b8`-packed `uint8` arrays of shape `(shots, ceil(D/8))` and `(shots, ceil(O/8))` (unpack via `np.unpackbits(arr, axis=1, bitorder="little")`). Seeded draws are thread-count invariant.
- **Post-selection**: pass `postselect="all"` or a boolean/`uint8` mask of length `num_detectors`; returns a `PsSampleResult` (`dets`, `obs`, `passed`, `attempts`, `early`, `acceptance_rate`), which also unpacks as `dets, obs = ps`.
- **Short CCZ form**: on pure-`CCZ` circuits (`q.short_gates is not None`), `Query.compose_short` and `Query.short_legs` contract each 7-rotation `CCZ` gadget into 3 rotations.
- **Exceptions**: `XtimError` base class with subclasses `XtimParseError`, `XtimXdemError`, and `XtimDemError`.

## 4. Legacy v4.x Compatibility

`xtim` 5.0 is a pure-Rust `xdem 3` core with zero external C++/GPU dependencies. Users who need legacy v4.x interfaces (`xtim.port`, `RecordFidelity`, or GPU samplers) can pin the final v4 release:

```bash
pip install "xtim==4.4.0"
```
