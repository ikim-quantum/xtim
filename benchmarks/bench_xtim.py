#!/usr/bin/env python3
"""Minimal reproducible benchmark for xtim 5.0 (xdem 3).

Usage:
    python benchmarks/bench_xtim.py
    python benchmarks/bench_xtim.py --dir examples --shots 200000 --repeats 3
    python benchmarks/bench_xtim.py examples/cultivation_d5.stim --backend bitsliced --ps both
"""
from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import xtim


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0


def collect_circuits(paths: list[str], directory: str | None) -> list[Path]:
    sources: list[Path] = []
    if directory is not None:
        sources.append(Path(directory))
    sources.extend(Path(p) for p in paths)
    if not sources:
        sources.append(Path(__file__).resolve().parent.parent / "examples")

    found: list[Path] = []
    for src in sources:
        if src.is_dir():
            stims = sorted(p for p in src.glob("*.stim") if p.is_file())
            if not stims:
                raise SystemExit(f"error: no *.stim files found in {src}")
            found.extend(stims)
        elif src.is_file():
            found.append(src)
        else:
            raise SystemExit(f"error: path not found: {src}")
    return found


def time_runs(fn, repeats: int) -> tuple[float, float, object]:
    times: list[float] = []
    last: object = None
    for r in range(repeats):
        t0 = time.perf_counter()
        last = fn(r)
        times.append(time.perf_counter() - t0)
    return min(times), statistics.median(times), last


def bench_circuit(
    path: Path, *, shots: int, threads: int, repeats: int, backend: str,
    shots_hint: int, ps_mode: str, seed: int,
) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    comp_min, _, model = time_runs(lambda _: xtim.Circuit(text).compile_xdem(), repeats)
    t0 = time.perf_counter()
    sampler = model.sampler(backend=backend, shots_hint=shots_hint)
    init_ms = (time.perf_counter() - t0) * 1e3

    warmup = min(shots, 1024)
    sample_ns = sample_med_ns = ps_ns = ps_med_ns = accept_pct = None

    if ps_mode in ("none", "both"):
        sampler.sample(warmup, seed=seed, threads=threads)
        mn, md, _ = time_runs(
            lambda r: sampler.sample(shots, seed=seed + r + 1, threads=threads), repeats
        )
        sample_ns, sample_med_ns = mn * 1e9 / shots, md * 1e9 / shots

    if ps_mode in ("all", "both"):
        sampler.sample(warmup, seed=seed, threads=threads, postselect="all")
        mn, md, ps_res = time_runs(
            lambda r: sampler.sample(shots, seed=seed + r + 1, threads=threads, postselect="all"),
            repeats,
        )
        ps_ns, ps_med_ns = mn * 1e9 / shots, md * 1e9 / shots
        accept_pct = 100.0 * ps_res.acceptance_rate

    return {
        "circuit": path.stem,
        "D": model.num_detectors,
        "O": model.num_observables,
        "r": model.num_gauge,
        "m": model.num_hidden,
        "lines": model.num_lines,
        "backend": sampler.backend,
        "law_backend": sampler.law_backend,
        "compile_ms": comp_min * 1e3,
        "init_ms": init_ms,
        "sample_ns": sample_ns,
        "sample_med_ns": sample_med_ns,
        "ps_ns": ps_ns,
        "ps_med_ns": ps_med_ns,
        "accept_pct": accept_pct,
        "peak_rss_mb": peak_rss_mb(),
        "shots": shots,
        "threads": threads,
        "repeats": repeats,
        "version": xtim.__version__,
    }


def format_markdown(rows: list[dict[str, object]]) -> str:
    cols = [
        ("circuit", "---"), ("D", "---:"), ("O", "---:"), ("r", "---:"), ("m", "---:"),
        ("lines", "---:"), ("backend", "---"), ("compile ms", "---:"),
        ("sample ns/shot", "---:"), ("post-select ns/shot", "---:"),
        ("accept %", "---:"), ("peak RSS MB", "---:"),
    ]
    lines = [
        "| " + " | ".join(h for h, _ in cols) + " |",
        "| " + " | ".join(a for _, a in cols) + " |",
    ]
    for r in rows:
        cells = [
            f"`{r['circuit']}`", str(r["D"]), str(r["O"]), str(r["r"]), str(r["m"]),
            str(r["lines"]), str(r["backend"]), f"{r['compile_ms']:.2f}",
            "—" if r["sample_ns"] is None else f"{r['sample_ns']:.1f}",
            "—" if r["ps_ns"] is None else f"{r['ps_ns']:.1f}",
            "—" if r["accept_pct"] is None else f"{r['accept_pct']:.2f}%",
            f"{r['peak_rss_mb']:.1f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark xtim 5.0 (xdem 3) on .stim circuits.")
    p.add_argument("circuits", nargs="*", help=".stim files or directories (default: examples/)")
    p.add_argument("--dir", dest="directory", help="directory of .stim circuits")
    p.add_argument("--shots", type=int, default=200_000, help="shots per repeat (default: 200000)")
    p.add_argument("--threads", type=int, default=1, help="sampling threads (default: 1)")
    p.add_argument("--repeats", type=int, default=3, help="timed repeats, reporting best (default: 3)")
    p.add_argument("--backend", choices=("auto", "flat", "bitsliced", "sparse"), default="auto")
    p.add_argument("--shots-hint", type=int, default=None, help="shots_hint for sampler() (default: --shots)")
    p.add_argument("--ps", choices=("none", "all", "both"), default="both", help="post-selection mode")
    p.add_argument("--seed", type=int, default=42, help="base RNG seed (default: 42)")
    p.add_argument("--json", dest="json_out", help="optional path to write JSONL results")
    args = p.parse_args(argv)
    if args.shots < 1 or args.threads < 1 or args.repeats < 1:
        p.error("--shots, --threads, and --repeats must be >= 1")
    if args.seed < 0 or (args.shots_hint is not None and args.shots_hint < 0):
        p.error("--seed and --shots-hint must be >= 0")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    circuits = collect_circuits(args.circuits, args.directory)
    hint = args.shots if args.shots_hint is None else args.shots_hint
    rows = [
        bench_circuit(
            p, shots=args.shots, threads=args.threads, repeats=args.repeats,
            backend=args.backend, shots_hint=hint, ps_mode=args.ps, seed=args.seed,
        )
        for p in circuits
    ]
    print(
        f"xtim {xtim.__version__} | shots={args.shots} | threads={args.threads} | "
        f"repeats={args.repeats} (best) | backend={args.backend} | ps={args.ps}\n"
    )
    print(format_markdown(rows))
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
