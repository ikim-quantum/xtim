# Performance

Reference single-threaded numbers for `xtim 5.0.0` (pure-Rust `xdem 3` core), measured on an Apple M3 Max laptop. The throughput table below matches Table 2 of *Extended detector error model* ([arXiv:2612.09313](https://arxiv.org/abs/2612.09313)).

## Single-Thread Throughput (Apple M3 Max)

Circuit-level depolarizing noise at $p = 10^{-3}$, single thread (`threads=1`), best of 5 runs. Each shot returns all detector and observable outcomes; postselected runs condition on every detector being `0`.

| Circuit | Qubits | $T$-gates | $D$ | Mechanisms | Build (ms) | All shots ($\mu$s) | Postselected ($\mu$s) | Fastest other: all / ps ($\mu$s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 15-to-1 distillation | 30 | 30 | 4 | 15 | 0.13 | 0.0024 | 0.0028 | 0.0071 (c) / 0.023 (c) |
| Cultivation, $d=3$ | 22 | 29 | 20 | 742 | 0.92 | 0.019 | 0.011 | 0.042 (t) / 0.035 (t) |
| Cultivation, $d=5$ | 61 | 91 | 107 | 4,644 | 5.8 | 0.12 | 0.033 | 0.92 (t) / 0.060 (t) |
| Cultivation, $\mathbb{RP}^2$ $d=5$ | 87 | 102 | 132 | 5,000 | 5.2 | 0.15 | 0.047 | 14 (c) / 0.13 (c) |
| Fold-transversal, $d=5$ | 97 | 90\* | 118 | 5,288 | 11 | 0.12 | 0.041 | 10 (t) / 0.14 (c) |
| Code switching, $[[27,3,3]]$ | 135 | 420 | 72 | 20,937 | 41 | 0.39 | 0.075 | 1,100 (m) / 930 (m) |
| Code switching, $[[81,3,5]]$ | 405 | 1,176 | 234 | 128,133 | 548 | 2.5 | 0.31 | 15,000 (m) / 14,000 (m) |
| Surface code memory, $d=7$ | 118 | 0 | 336 | 5,471 | 3.0 | 0.029 | 0.028 | 0.063 (t) / 0.063 (t) |

\*Fold-transversal, $d=5$ also contains 40 `CCZ` gates. The $T$-gate counts include the logical measurement. "Fastest other" is the fastest completing simulator among Clifft 0.14.0 (c), tsim 1.1.0 (t), SymFT 2026.10.8, and Merlin 0.2.0 (m) under a 300 s timeout.

- **Build breakdown**: `Build (ms)` is `compile_xdem()` plus `model.sampler(shots_hint=1_000_000)`. Compiling the factored `xdem 3` model itself takes `< 100 ms` on all 8 workloads (`92 ms` on $[[81,3,5]]$); for large shot counts, `backend="auto"` spends the remaining build time expanding the model into packed `flat` tables.
- **Pure factored mode (`shots_hint=0`)**: Skipping dense table expansion selects `bitsliced` on the three largest non-Clifford circuits, keeping build time under 100 ms at moderate per-shot cost:
  - Fold-transversal, $d=5$: `7.5 ms` build, `0.28 µs` all / `0.12 µs` postselected
  - Code switching, $[[27,3,3]]$: `15 ms` build, `1.0 µs` all / `0.25 µs` postselected
  - Code switching, $[[81,3,5]]$: `98 ms` build, `8.6 µs` all / `0.57 µs` postselected

## Factored `xdem 3` vs. Flat `xdem 1`

In flat `xdem 1`, pushing each Pauli fault past every later non-Clifford gate causes model size and compile memory to grow quadratically ($\Theta(R^2)$) with circuit depth $R$. Factored `xdem 3` keeps faults local in spacetime using linear `F`/`B` parity DAGs.

End-to-end single-threaded Rust CLI compilation (`xtim-xdem compile` writing text to disk) on Apple M3 Max:

| Workload | Axes ($A$) | Gauge ($r$) | `xdem 1` compile | `xdem 3` compile | `xdem 1` peak RSS | `xdem 3` peak RSS | `.xdem` text | `.xdem3` / `.xdem3b` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Code switching, $[[81,3,5]]$ | 924 | 87 | 646 ms | 176 ms | 382 MB | 76 MB | 84.1 MB | 14.8 MB / 3.2 MB |
| In-place `CCZ`, $d=5$ (circuit-level) | 5,890 | 653 | 747 ms | 131 ms | 329 MB | 81 MB | 82.4 MB | 10.6 MB / 2.2 MB |
| In-place `CCZ`, $d=7$ (circuit-level) | 16,499 | 1,732 | 4.70 s | 452 ms | 1.35 GB | 258 MB | 366.5 MB | 35.2 MB / 7.2 MB |
| In-place `CCZ`, $d=9$ (circuit-level) | 35,396 | 3,603 | 21.5 s | 1.13 s | 4.45 GB | 561 MB | 1.09 GB | 84.2 MB / 17.1 MB |
| In-place `CCZ`, $d=13$ (phenomenological) | 96,136 | 10,585 | 92.9 s | 1.21 s | 8.74 GB | 266 MB | 127.7 MB | 20.6 MB / 5.1 MB |

In-memory `compile_xdem()` without text emission takes `92 ms` on $[[81,3,5]]$ and `101 ms` / `372 ms` / `949 ms` / `1.16 s` on the four in-place `CCZ` circuits. Compact `.xdem3b` binary caches are 4–5× smaller than `.xdem3` text and 25–65× smaller than flat `.xdem`.

## Sampler Backends and Scaling

`model.sampler(backend="auto", shots_hint=...)` chooses both the error composer and the $\mathbb{F}_2$ outcome-law solver:

- **`flat`**: lowers small or high-shot flat-lowerable models into dense SIMD tables; fastest steady-state sampling when $A$ and $r$ are moderate.
- **`bitsliced`**: 64-shot word-parallel evaluation of the `F` parity DAG and controlled rotations, feeding dense `u64`/`u128` law kernels ($r \le 128$) or sparse elimination ($r > 128$).
- **`sparse`**: per-shot dirty-bitmap topological propagation into sparse elimination; avoids sweeping inactive parity nodes on very wide or low-rate circuits.
- **Multithreading**: shots are partitioned into independently seeded blocks (`1024` shots, or `64` for sparse elimination), so output bits depend only on `(seed, shots, backend)` and are invariant to `threads`.

## Reproducing Benchmarks

### Python (`benchmarks/bench_xtim.py`)

Runs on the bundled [`examples/`](../examples/) circuits by default, or any `.stim` files / directory:

```bash
# Bundled examples (default: 200,000 shots, 1 thread, best of 3 repeats)
python benchmarks/bench_xtim.py

# Custom directory, high shot count, JSONL output
python benchmarks/bench_xtim.py --dir path/to/circuits --shots 1000000 --repeats 5 --threads 1 --json bench.jsonl

# Compare pure factored mode (no dense table expansion) or force a backend
python benchmarks/bench_xtim.py --shots 1000000 --shots-hint 0
python benchmarks/bench_xtim.py --backend bitsliced --ps both
```

### Rust CLI (`xtim-xdem bench`)

```bash
cargo build --release --bin xtim-xdem

# Default xdem 3 benchmark on examples/
./target/release/xtim-xdem bench examples --shots 200000 --threads 1

# Force a specific backend or compare against legacy flat xdem 1
./target/release/xtim-xdem bench examples --shots 200000 --backend bitsliced
./target/release/xtim-xdem bench examples --shots 200000 --v1
```
