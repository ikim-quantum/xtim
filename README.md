# xtim

[![License](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/ikim-quantum/xtim/blob/main/LICENSE)

A fast, exact compiler and sampler for noisy quantum circuits with `T`, `CS`, `CCZ`, `CCX`, and `CH` gates, built around the factored extended detector error model (**`xdem 3`**).

`xtim` 5.0 is a ground-up Rust core (zero external dependencies) with thin Python bindings via PyO3/maturin. Legacy C++ v4.x features (`xtim.port`, `RecordFidelity`, GPU samplers) remain available via `pip install "xtim==4.4.0"`.

## Install

### Python

```bash
pip install xtim              # wheels for Linux x86_64 and macOS arm64, CPython 3.11-3.14
pip install "xtim[decode]"    # adds stim, pymatching
```

From source (requires a Rust toolchain and `maturin`):

```bash
git clone https://github.com/ikim-quantum/xtim.git
cd xtim
pip install .
```

### Rust & CLI

```bash
cargo test --release
cargo build --release --bin xtim-xdem
./target/release/xtim-xdem compile examples/cultivation_d3_faithful.stim --out out.xdem3 --bin out.xdem3b
./target/release/xtim-xdem sample out.xdem3b --shots 1000000 --threads 4
```

## Python quick start

```python
import numpy as np
import xtim

circuit = """
RX 0
T 0
DEPOLARIZE1(0.01) 0
T_DAG 0
MX 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""

c = xtim.Circuit(circuit)
model = c.compile_xdem()                          # FactoredXdem (xdem 3)
sampler = model.sampler()                         # XdemSampler (auto backend)
dets, obs = sampler.sample(1_000_000, seed=1)     # Stim b8-packed uint8 NumPy arrays
flips = np.unpackbits(obs, axis=1, bitorder="little")[:, 0]
print(f"logical error rate {flips.mean():.2e}")
```

### Post-selection, causal decoding, and sparse queries

```python
# Exact early-reject post-selection on all detectors (or a boolean mask)
ps = sampler.sample(1_000_000, seed=1, postselect="all")
print(ps.passed, ps.attempts, ps.acceptance_rate)

# Step-by-step causal simulation with mid-circuit feedback handles
cm = c.compile_causal_model(handles=True)
lines, _ = cm.sample_noise(1)
shot = cm.shot(lines, seed=1)
shot.advance(cm.num_detectors)
p_zero = shot.observables_zero_probability()

# Sparse fault composition & law queries (plus 3-rotation CCZ short form)
q = cm.query()
flips, eta = q.compose_sparse(lines)
law = q.law_sparse(lines)
```

## Examples, documentation & benchmarks

- [`examples/`](examples/) — representative `.stim` circuits (`ccz_toy_obs`, `ch_cultivation`, `distillation_15_1_3_gatenoise`, `cultivation_d3_faithful`, `cultivation_d5`) and runnable Python scripts (`01_quickstart.py`, `02_causal_and_mwpm.py`, `03_queries_and_scoring.py`).
- [`docs/xdem3.md`](docs/xdem3.md) — `xdem 3` format specification (the 5 record types, `.xdem3` / `.xdem3b`) and v5.0 Python & Rust API map.
- [`docs/performance.md`](docs/performance.md) — throughput, compile-time, and memory benchmarks for `xtim` 5.0.
- [`benchmarks/bench_xtim.py`](benchmarks/bench_xtim.py) — reproducible Python benchmark runner (`python benchmarks/bench_xtim.py`, or `./target/release/xtim-xdem bench examples` in Rust).

## Core capabilities

- **`xdem 3` factored model (`FactoredXdem`)**: time-local purely Clifford representation (`axis`, `F`/`B` parity equations, controlled $\pm\pi/4$ `rot`, `input`, `error`), canonical text (`.xdem3`) and compact binary cache (`.xdem3b`), plus lowering to flat `xdem 1`.
- **Adaptive sampling (`XdemSampler`)**: auto-dispatches between dense flat tables, 64-shot word-parallel evaluation, and sparse forward propagation + sparse elimination, with exact early-reject post-selection (`postselect=...`) and thread-invariant seeded blocks.
- **Causal simulation, scoring & decoder toolkit (`CausalModel`, `CausalShot`, `Query`, `Scorer`, `SparseMwpm`)**: incremental detector revelation (`advance`, `advance_tape`), conditional observable probabilities (`observables_target_probabilities`), contracted 3-rotation `CCZ` composition (`compose_short`, `short_legs`), cached hypothesis scoring (`Scorer`), and an exact Sparse Blossom MWPM solver (`decode_edges`, `decode_pairs`, `decode_batch`, live weight overrides). In Rust, `CausalShotV3::advance_forced` and `SparseMwpmGraph::run_logged` are also exposed.
- **Circuit analysis & DEM export**: `detector_determinism`, `canonical_report`, `output_state`, `resolve_branches`, and plain Stim DEM export (`format="stim"`).

## Citation

If you use `xtim`, please cite *Extended detector error model*, I. H. Kim, [arXiv:2612.09313](https://arxiv.org/abs/2612.09313) (see [`CITATION.cff`](CITATION.cff)).
