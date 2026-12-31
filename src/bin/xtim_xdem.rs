//! `xtim_xdem`: standalone CLI for compiling `.stim -> .xdem3`, sampling / post-selecting,
//! and running compile/sample/RSS benchmarks.

use std::env;
use std::fs;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::process;
use std::time::Instant;

use xtim_rs::xdem3::peak_rss_mb;
use xtim_rs::{
    analyze_output_from_parsed, canonical_report_from_parsed, compile_stim_to_xdem3,
    compile_stim_to_xdem_file, compile_stim_to_xdem_text, detector_determinism_from_parsed,
    export_dem, hermitian_sign, output_candidates, parse_stim_circuit, resolve_branches_text,
    Backend, CompileOptions, CompileV3Options, DemFormat, DemOptions, FiredLines, OutputVerdict,
    SamplerV3, XdemSampler, DEFAULT_CACHE_CAP,
};

fn usage_text() -> String {
    format!(
        "Usage:\n  \
         xtim-xdem compile <in.stim> [--out <out.xdem3>] [--bin <out.xdem3b>] [--handles] [--validate] [--approx <thresh>] [--v1|--legacy] [--canonical]\n  \
         xtim-xdem sample <in.xdem3|in.xdem3b|in.xdem|in.stim> [--shots N] [--seed S] [--threads T] [--backend auto|flat|bitsliced|sparse] [--ps-all] [--hash] [--v1|--legacy] [--fired] [--full-tables] [--fast-dual-m] [--no-cspace]\n  \
         xtim-xdem dem <in.stim> [--out <out.dem>] [--format stim|xdem] [--decompose] [--ignore-decomp-failures] [--erasure] [--clifford-cutoff N|inf] [--drop-gauge-obs] [--approx P] [--canonical]\n  \
         xtim-xdem determinism <in.stim>\n  \
         xtim-xdem output-state <in.stim> [--qubits q0,q1,...] [--check-only]\n  \
         xtim-xdem resolve <in.stim> [--bits 0,1,...] [--out <out.stim>]\n  \
         xtim-xdem bench [dir] [--shots N] [--threads T] [--seed S] [--backend auto|flat|bitsliced|sparse] [--v1|--legacy]\n\
         {}\n  \
         xtim-xdem --help | -h",
        xtim_rs::xdem3::cli::USAGE
    )
}

fn usage() -> ! {
    eprintln!("{}", usage_text());
    process::exit(2);
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
    }
    if matches!(args[1].as_str(), "--help" | "-h" | "help")
        || args.iter().skip(2).any(|a| a == "--help" || a == "-h")
    {
        println!("{}", usage_text());
        process::exit(0);
    }
    if xtim_rs::xdem3::cli::is_v3_command(args[1].as_str()) {
        process::exit(xtim_rs::xdem3::cli::run(args[1].as_str(), &args[2..]));
    }
    match args[1].as_str() {
        "compile" => cmd_compile(&args[2..]),
        "dem" => cmd_dem(&args[2..]),
        "determinism" => cmd_determinism(&args[2..]),
        "output-state" => cmd_output_state(&args[2..]),
        "resolve" => cmd_resolve(&args[2..]),
        "sample" => cmd_sample(&args[2..]),
        "bench" => cmd_bench(&args[2..]),
        _ => usage(),
    }
}

fn cmd_compile(args: &[String]) {
    if args.is_empty() {
        usage();
    }
    let in_path = &args[0];
    let mut out_path: Option<String> = None;
    let mut bin_path: Option<String> = None;
    let mut handles = false;
    let mut do_validate = false;
    let mut legacy_v1 = false;
    let mut approx = 0.0f64;
    let mut require_canonical = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--bin" => {
                i += 1;
                bin_path = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--handles" => handles = true,
            "--validate" => do_validate = true,
            "--v1" | "--legacy" => legacy_v1 = true,
            "--approx" => {
                i += 1;
                approx = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--canonical" => {
                require_canonical = true;
                legacy_v1 = true;
            }
            _ => usage(),
        }
        i += 1;
    }
    let text = fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("failed to read {in_path}: {e}");
        process::exit(1);
    });
    if legacy_v1 {
        if bin_path.is_some() || handles || do_validate {
            eprintln!("error: --bin, --handles, and --validate are only supported for xdem 3");
            process::exit(2);
        }
        let opts = CompileOptions {
            approximate_disjoint_errors: approx,
            require_canonical,
        };
        let t0 = Instant::now();
        let res = compile_stim_to_xdem_text(&text, opts).unwrap_or_else(|e| {
            eprintln!("compile error: {e}");
            process::exit(1);
        });
        drop(text);
        let dt = t0.elapsed();
        if let Some(op) = out_path {
            fs::write(&op, &res.text).unwrap_or_else(|e| {
                eprintln!("failed to write {op}: {e}");
                process::exit(1);
            });
            eprintln!(
                "compiled {in_path} -> {op} (xdem 1) in {:.2} ms (extended={}, D={}, O={}, r={}, m={}, axes={}, lines={}, bytes={}, peak_rss={:.1} MB)",
                dt.as_secs_f64() * 1e3,
                res.extended,
                res.d,
                res.o,
                res.r,
                res.m,
                res.num_axes,
                res.num_lines,
                res.text.len(),
                peak_rss_mb()
            );
        } else {
            print!("{}", res.text);
        }
        return;
    }

    // Default: compile to factored `xdem 3`.
    let src_hash = if bin_path.is_some() {
        xtim_rs::xdem3::bin::hash_bytes(text.as_bytes())
    } else {
        0
    };
    let opts = CompileV3Options {
        handles,
        approximate_disjoint_errors: approx,
        trace: false,
    };
    let t0 = Instant::now();
    let res = compile_stim_to_xdem3(&text, opts).unwrap_or_else(|e| {
        eprintln!("compile error: {e}");
        process::exit(1);
    });
    drop(text);
    let dt = t0.elapsed();
    let f = &res.model;
    let mut flags = 0u32;
    if do_validate {
        xtim_rs::xdem3::validate::validate_load(f).unwrap_or_else(|e| {
            eprintln!("validation error: {e}");
            process::exit(1);
        });
        flags |= xtim_rs::xdem3::bin::FLAG_VALIDATED;
    }
    if let Some(bp) = bin_path.as_deref() {
        let meta = xtim_rs::xdem3::bin::CacheMeta {
            flags,
            src_hash,
            opts: u64::from(handles),
            compiler: 0,
        };
        xtim_rs::xdem3::bin::write_file(bp, f, meta).unwrap_or_else(|e| {
            eprintln!("failed to write {bp}: {e}");
            process::exit(1);
        });
    }
    if let Some(op) = out_path {
        let out_text = xtim_rs::xdem3::text::emit(f);
        fs::write(&op, &out_text).unwrap_or_else(|e| {
            eprintln!("failed to write {op}: {e}");
            process::exit(1);
        });
        eprintln!(
            "compiled {in_path} -> {op} (xdem 3) in {:.2} ms (D={}, O={}, r={}, m={}, axes={}, fwd={}, bwd={}, rots={}, lines={}, bytes={}, peak_rss={:.1} MB)",
            dt.as_secs_f64() * 1e3,
            f.d,
            f.o,
            f.r,
            f.m,
            f.num_axes(),
            f.nf,
            f.nb,
            f.num_rots(),
            f.num_lines(),
            out_text.len(),
            peak_rss_mb()
        );
    } else if let Some(bp) = bin_path.as_deref() {
        let bytes = fs::metadata(bp).map(|m| m.len()).unwrap_or(0);
        eprintln!(
            "compiled {in_path} -> {bp} (xdem 3b) in {:.2} ms (D={}, O={}, r={}, m={}, axes={}, fwd={}, bwd={}, rots={}, lines={}, bytes={}, peak_rss={:.1} MB)",
            dt.as_secs_f64() * 1e3,
            f.d,
            f.o,
            f.r,
            f.m,
            f.num_axes(),
            f.nf,
            f.nb,
            f.num_rots(),
            f.num_lines(),
            bytes,
            peak_rss_mb()
        );
    } else {
        let out_text = xtim_rs::xdem3::text::emit(f);
        let mut out = BufWriter::new(io::stdout().lock());
        out.write_all(&out_text).unwrap_or_else(|e| {
            eprintln!("failed to write stdout: {e}");
            process::exit(1);
        });
    }
}

fn is_xdem3_file(path: &str) -> bool {
    use std::io::Read;
    let Ok(mut f) = fs::File::open(path) else {
        return false;
    };
    let mut buf = [0u8; 64];
    let Ok(n) = f.read(&mut buf) else {
        return false;
    };
    let head = &buf[..n];
    if head.starts_with(xtim_rs::xdem3::bin::MAGIC) {
        return true;
    }
    let trimmed = head.trim_ascii_start();
    if let Some(rest) = trimmed.strip_prefix(b"xdem 3") {
        rest.is_empty() || rest[0].is_ascii_whitespace()
    } else {
        false
    }
}

fn cmd_sample(args: &[String]) {
    if args.is_empty() {
        usage();
    }
    let in_path = &args[0];
    let mut shots = 100_000usize;
    let mut seed = 1u64;
    let mut threads = 1usize;
    let mut ps_all = false;
    let mut fired = false;
    let mut show_hash = false;
    let mut sampler_only = true;
    let mut fast_dual_m = false;
    let mut no_cspace = false;
    let mut legacy_v1 = false;
    let mut backend_str: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--shots" => {
                i += 1;
                shots = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--backend" => {
                i += 1;
                backend_str = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--v1" | "--legacy" => legacy_v1 = true,
            "--ps-all" => ps_all = true,
            "--fired" => fired = true,
            "--hash" => show_hash = true,
            "--full-tables" => sampler_only = false,
            "--fast-dual-m" => fast_dual_m = true,
            "--no-cspace" => no_cspace = true,
            _ => usage(),
        }
        i += 1;
    }
    if threads == 0 {
        eprintln!("--threads must be >= 1");
        process::exit(1);
    }

    let is_stim = Path::new(in_path).extension().and_then(|s| s.to_str()) == Some("stim");
    let v1_only_flags = fired || fast_dual_m || no_cspace || !sampler_only;
    let use_v3 = if legacy_v1 {
        false
    } else if is_stim {
        !v1_only_flags
    } else {
        is_xdem3_file(in_path)
    };

    if use_v3 {
        if v1_only_flags {
            eprintln!("error: --fired, --full-tables, --fast-dual-m, and --no-cspace are only supported for legacy xdem 1 (pass --v1)");
            process::exit(2);
        }
        let backend = Backend::parse(backend_str.as_deref().unwrap_or("auto")).unwrap_or_else(|| {
            eprintln!("bad --backend (auto|flat|bitsliced|sparse)");
            process::exit(1);
        });
        let t_init = Instant::now();
        let model = if is_stim {
            let text = fs::read_to_string(in_path).unwrap_or_else(|e| {
                eprintln!("failed to read {in_path}: {e}");
                process::exit(1);
            });
            compile_stim_to_xdem3(&text, CompileV3Options::default())
                .unwrap_or_else(|e| {
                    eprintln!("compile error: {e}");
                    process::exit(1);
                })
                .model
        } else {
            let bytes = fs::read(in_path).unwrap_or_else(|e| {
                eprintln!("failed to read {in_path}: {e}");
                process::exit(1);
            });
            let (f, meta) = xtim_rs::xdem3::bin::load_any(&bytes).unwrap_or_else(|e| {
                eprintln!("load error: {e}");
                process::exit(1);
            });
            if meta.is_none() {
                xtim_rs::xdem3::validate::validate_load(&f).unwrap_or_else(|e| {
                    eprintln!("validation error: {e}");
                    process::exit(1);
                });
            }
            f
        };
        let num_det = model.d;
        let mut sampler = SamplerV3::with_shots(&model, backend, shots as u64).unwrap_or_else(|e| {
            eprintln!("sampler init error: {e}");
            process::exit(1);
        });
        drop(model);
        let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
        let t0 = Instant::now();
        if ps_all {
            let mask = vec![1u8; num_det];
            let ps = sampler.sample_ps(shots, seed, threads, &mask).unwrap_or_else(|e| {
                eprintln!("sample_ps error: {e}");
                process::exit(1);
            });
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "ps-all (xdem 3, backend={}): passed={}/{} ({:.4}%), early={}, init={:.1} ms, {:.1} ns/shot, {:.3} s, peak_rss={:.1} MB",
                sampler.backend_name(),
                ps.passed,
                shots,
                100.0 * ps.passed as f64 / shots.max(1) as f64,
                ps.early,
                init_ms,
                dt * 1e9 / shots.max(1) as f64,
                dt,
                peak_rss_mb()
            );
            return;
        }
        let st = sampler.sample_stats(shots, seed, threads).unwrap_or_else(|e| {
            eprintln!("sample error: {e}");
            process::exit(1);
        });
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
        let sps = shots as f64 / (dt_ms / 1e3).max(1e-12);
        if show_hash {
            println!(
                "sampled {} shots (xdem 3, backend={}) in {:.2} ms ({:.0} shots/s, init={:.2} ms, det_ones={}, obs_ones={}, hash={:016x}, peak_rss={:.1} MB)",
                shots, sampler.backend_name(), dt_ms, sps, init_ms, st.det_ones, st.obs_ones, st.hash, peak_rss_mb()
            );
        } else {
            println!(
                "sampled {} shots (xdem 3, backend={}) in {:.2} ms ({:.0} shots/s, init={:.2} ms, det_ones={}, obs_ones={}, peak_rss={:.1} MB)",
                shots, sampler.backend_name(), dt_ms, sps, init_ms, st.det_ones, st.obs_ones, peak_rss_mb()
            );
        }
        return;
    }

    if backend_str.is_some() {
        eprintln!("error: --backend is only supported for xdem 3");
        process::exit(2);
    }

    let t_init = Instant::now();
    let mut sampler = if sampler_only && !is_stim {
        XdemSampler::from_xdem_file_sampler_only_with_threads(in_path, DEFAULT_CACHE_CAP, threads)
            .unwrap_or_else(|e| {
                eprintln!("sampler init error: {e}");
                process::exit(1);
            })
    } else {
        let text = fs::read_to_string(in_path).unwrap_or_else(|e| {
            eprintln!("failed to read {in_path}: {e}");
            process::exit(1);
        });
        let file = if is_stim {
            compile_stim_to_xdem_file(&text, CompileOptions::default()).unwrap_or_else(|e| {
                eprintln!("compile error: {e}");
                process::exit(1);
            })
        } else {
            xtim_rs::parse(&text).unwrap_or_else(|e| {
                eprintln!("parse error: {e}");
                process::exit(1);
            })
        };
        drop(text);
        if sampler_only {
            XdemSampler::new_sampler_only(file, DEFAULT_CACHE_CAP)
        } else {
            XdemSampler::new(file, DEFAULT_CACHE_CAP)
        }
        .unwrap_or_else(|e| {
            eprintln!("sampler init error: {e}");
            process::exit(1);
        })
    };
    if fast_dual_m {
        sampler.set_fast_dual_m(true);
    }
    if no_cspace {
        sampler.set_compute_cspace(false);
    }
    let init_ms = t_init.elapsed().as_secs_f64() * 1e3;
    let t0 = Instant::now();
    // Chunk in multiples of BLOCK_SHOTS (1024) for bounded RAM with bit-for-bit identical RNG/FNV outputs.
    const CHUNK_SHOTS: usize = 65_536;
    let buf_shots = shots.min(CHUNK_SHOTS).max(1);
    let det_bytes = sampler.det_bytes();
    let obs_bytes = sampler.obs_bytes();
    let mut dets = vec![0u8; buf_shots * det_bytes];
    let mut obs = vec![0u8; buf_shots * obs_bytes];
    let mut cspace = vec![0i32; buf_shots];
    let mut fired_buf = fired.then(FiredLines::default);
    if ps_all {
        let mask = vec![1u8; sampler.num_detectors()];
        let mut total_passed = 0u64;
        let mut total_early = 0u64;
        let mut done = 0usize;
        while done < shots {
            let cur = (shots - done).min(CHUNK_SHOTS);
            let fb = (done / 1024) as u64;
            let counts = sampler
                .sample_ps_into(
                    cur,
                    seed,
                    threads,
                    &mask,
                    &mut dets[..cur * det_bytes],
                    &mut obs[..cur * obs_bytes],
                    &mut cspace[..cur],
                    fb,
                    fired_buf.as_mut(),
                )
                .unwrap_or_else(|e| {
                    eprintln!("sample_ps error: {e}");
                    process::exit(1);
                });
            total_passed += counts.passed;
            total_early += counts.early;
            done += cur;
        }
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "ps-all: passed={}/{} ({:.4}%), early={}, init={:.1} ms, {:.1} ns/shot, {:.3} s, peak_rss={:.1} MB",
            total_passed,
            shots,
            100.0 * total_passed as f64 / shots.max(1) as f64,
            total_early,
            init_ms,
            dt * 1e9 / shots.max(1) as f64,
            dt,
            peak_rss_mb()
        );
    } else {
        #[inline]
        fn fnv(bytes: &[u8], mut h: u64) -> u64 {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(1099511628211);
            }
            h
        }
        const OFF: u64 = 14695981039346656037;
        let mut hd = OFF;
        let mut ho = OFF;
        let mut hc = OFF;
        let mut trivial = 0usize;
        let mut done = 0usize;
        while done < shots {
            let cur = (shots - done).min(CHUNK_SHOTS);
            let fb = (done / 1024) as u64;
            sampler
                .sample_into(
                    cur,
                    seed,
                    threads,
                    &mut dets[..cur * det_bytes],
                    &mut obs[..cur * obs_bytes],
                    &mut cspace[..cur],
                    fb,
                    fired_buf.as_mut(),
                )
                .unwrap_or_else(|e| {
                    eprintln!("sample error: {e}");
                    process::exit(1);
                });
            if show_hash {
                hd = fnv(&dets[..cur * det_bytes], hd);
                ho = fnv(&obs[..cur * obs_bytes], ho);
                let cs_bytes = unsafe {
                    std::slice::from_raw_parts(cspace.as_ptr() as *const u8, cur * 4)
                };
                hc = fnv(cs_bytes, hc);
            }
            for s in 0..cur {
                if dets[s * det_bytes..(s + 1) * det_bytes]
                    .iter()
                    .all(|&b| b == 0)
                {
                    trivial += 1;
                }
            }
            done += cur;
        }
        let dt = t0.elapsed().as_secs_f64();
        if show_hash {
            let mut ht = OFF;
            for id in 0..sampler.num_cspaces() {
                let v = sampler.cspace_slice(id);
                let vb = unsafe {
                    std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8)
                };
                ht = fnv(vb, ht ^ 0xff);
            }
            println!(
                "RS  {in_path}: ncs={} hd={hd:016x} ho={ho:016x} hc={hc:016x} ht={ht:016x}",
                sampler.num_cspaces()
            );
        }
        println!(
            "sample: shots={}, all_zero_det={} ({:.4}%), init={:.1} ms, {:.1} ns/shot, {:.3} s, peak_rss={:.1} MB",
            shots,
            trivial,
            100.0 * trivial as f64 / shots.max(1) as f64,
            init_ms,
            dt * 1e9 / shots.max(1) as f64,
            dt,
            peak_rss_mb()
        );
    }
}

fn cmd_bench(args: &[String]) {
    let mut dir: Option<String> = None;
    let mut shots = 200_000usize;
    let mut threads = 1usize;
    let mut seed = 42u64;
    let mut backend_str: Option<String> = None;
    let mut legacy_v1 = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--shots" => {
                i += 1;
                shots = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--threads" => {
                i += 1;
                threads = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--seed" => {
                i += 1;
                seed = args.get(i).and_then(|s| s.parse().ok()).unwrap_or_else(|| usage());
            }
            "--backend" => {
                i += 1;
                backend_str = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--v1" | "--legacy" => legacy_v1 = true,
            s if s.starts_with('-') => usage(),
            s => {
                if dir.is_some() {
                    usage();
                }
                dir = Some(s.to_string());
            }
        }
        i += 1;
    }
    if threads == 0 {
        eprintln!("--threads must be >= 1");
        process::exit(1);
    }
    if shots == 0 {
        eprintln!("--shots must be >= 1");
        process::exit(1);
    }
    if legacy_v1 && backend_str.is_some() {
        eprintln!("error: --backend is only supported for xdem 3");
        process::exit(2);
    }
    let backend = Backend::parse(backend_str.as_deref().unwrap_or("auto")).unwrap_or_else(|| {
        eprintln!("bad --backend (auto|flat|bitsliced|sparse)");
        process::exit(1);
    });

    let dir_str = dir.as_deref().unwrap_or("examples");
    let entries = fs::read_dir(dir_str).unwrap_or_else(|e| {
        eprintln!("failed to read directory {dir_str}: {e}");
        process::exit(1);
    });
    let mut paths: Vec<_> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("stim"))
        .collect();
    paths.sort_by(|a, b| a.file_name().cmp(&b.file_name()));
    if paths.is_empty() {
        eprintln!("no *.stim files found in {dir_str}");
        process::exit(1);
    }

    println!(
        "{:<30} {:>5} {:>6} {:<9} {:>9} {:>8} {:>9} {:>9} {:>8} {:>7}",
        "circuit", "D", "lines", "backend", "comp_ms", "init_ms", "samp_ns", "ps_ns", "accept%", "rss_MB"
    );
    for path in &paths {
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("<unknown>");
        let text = fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("failed to read {}: {e}", path.display());
            process::exit(1);
        });
        if legacy_v1 {
            let tc0 = Instant::now();
            let file = compile_stim_to_xdem_file(&text, CompileOptions::default()).unwrap_or_else(|e| {
                eprintln!("compile error ({name}): {e}");
                process::exit(1);
            });
            let compile_ms = tc0.elapsed().as_secs_f64() * 1e3;
            drop(text);

            let d = file.d;
            let lines = file.num_lines();
            let ti0 = Instant::now();
            let mut sampler = XdemSampler::new_sampler_only(file, DEFAULT_CACHE_CAP).unwrap_or_else(|e| {
                eprintln!("sampler init error ({name}): {e}");
                process::exit(1);
            });
            let init_ms = ti0.elapsed().as_secs_f64() * 1e3;

            const CHUNK_SHOTS: usize = 65_536;
            let buf_shots = shots.min(CHUNK_SHOTS);
            let db = sampler.det_bytes();
            let ob = sampler.obs_bytes();
            let mut dets = vec![0u8; buf_shots * db];
            let mut obs = vec![0u8; buf_shots * ob];
            let mut cspace = vec![0i32; buf_shots];

            let ts0 = Instant::now();
            let mut done = 0usize;
            while done < shots {
                let cur = (shots - done).min(CHUNK_SHOTS);
                sampler
                    .sample_into(
                        cur,
                        seed,
                        threads,
                        &mut dets[..cur * db],
                        &mut obs[..cur * ob],
                        &mut cspace[..cur],
                        (done / 1024) as u64,
                        None,
                    )
                    .unwrap_or_else(|e| {
                        eprintln!("sample error ({name}): {e}");
                        process::exit(1);
                    });
                done += cur;
            }
            let samp_ns = ts0.elapsed().as_secs_f64() * 1e9 / shots as f64;

            let mask = vec![1u8; d];
            let tp0 = Instant::now();
            let mut passed = 0u64;
            let mut done = 0usize;
            while done < shots {
                let cur = (shots - done).min(CHUNK_SHOTS);
                let counts = sampler
                    .sample_ps_into(
                        cur,
                        seed,
                        threads,
                        &mask,
                        &mut dets[..cur * db],
                        &mut obs[..cur * ob],
                        &mut cspace[..cur],
                        (done / 1024) as u64,
                        None,
                    )
                    .unwrap_or_else(|e| {
                        eprintln!("sample_ps error ({name}): {e}");
                        process::exit(1);
                    });
                passed += counts.passed;
                done += cur;
            }
            let ps_ns = tp0.elapsed().as_secs_f64() * 1e9 / shots as f64;
            let accept = 100.0 * passed as f64 / shots as f64;
            println!(
                "{:<30} {:>5} {:>6} {:<9} {:>9.2} {:>8.2} {:>9.1} {:>9.1} {:>7.2}% {:>7.1}",
                name, d, lines, "v1", compile_ms, init_ms, samp_ns, ps_ns, accept, peak_rss_mb()
            );
            continue;
        }

        let tc0 = Instant::now();
        let compiled = compile_stim_to_xdem3(&text, CompileV3Options::default()).unwrap_or_else(|e| {
            eprintln!("compile error ({name}): {e}");
            process::exit(1);
        });
        let compile_ms = tc0.elapsed().as_secs_f64() * 1e3;
        drop(text);

        let d = compiled.model.d;
        let lines = compiled.model.num_lines();
        let ti0 = Instant::now();
        let mut sampler = SamplerV3::with_shots(&compiled.model, backend, shots as u64).unwrap_or_else(|e| {
            eprintln!("sampler init error ({name}): {e}");
            process::exit(1);
        });
        let init_ms = ti0.elapsed().as_secs_f64() * 1e3;
        drop(compiled);

        let ts0 = Instant::now();
        let _st = sampler.sample_stats(shots, seed, threads).unwrap_or_else(|e| {
            eprintln!("sample error ({name}): {e}");
            process::exit(1);
        });
        let samp_ns = ts0.elapsed().as_secs_f64() * 1e9 / shots as f64;

        let mask = vec![1u8; d];
        let tp0 = Instant::now();
        let ps = sampler.sample_ps(shots, seed, threads, &mask).unwrap_or_else(|e| {
            eprintln!("sample_ps error ({name}): {e}");
            process::exit(1);
        });
        let ps_ns = tp0.elapsed().as_secs_f64() * 1e9 / shots as f64;
        let accept = 100.0 * ps.passed as f64 / shots as f64;
        println!(
            "{:<30} {:>5} {:>6} {:<9} {:>9.2} {:>8.2} {:>9.1} {:>9.1} {:>7.2}% {:>7.1}",
            name,
            d,
            lines,
            sampler.backend_name(),
            compile_ms,
            init_ms,
            samp_ns,
            ps_ns,
            accept,
            peak_rss_mb()
        );
    }
}

fn cmd_dem(args: &[String]) {
    if args.is_empty() {
        usage();
    }
    let in_path = &args[0];
    let mut out_path: Option<String> = None;
    let mut opts = DemOptions::default();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            "--format" => {
                i += 1;
                opts.format = match args.get(i).map(String::as_str) {
                    Some("stim") => DemFormat::Stim,
                    Some("xdem") => DemFormat::Xdem,
                    _ => usage(),
                };
            }
            "--decompose" => opts.decompose_errors = true,
            "--ignore-decomp-failures" => opts.ignore_decomposition_failures = true,
            "--erasure" => opts.erasure = true,
            "--drop-gauge-obs" => opts.drop_gauge_observables = true,
            "--canonical" => opts.require_canonical = true,
            "--clifford-cutoff" => {
                i += 1;
                let v = args.get(i).map(String::as_str).unwrap_or_else(|| usage());
                opts.clifford_cutoff = if v == "inf" || v == "exact" {
                    -1
                } else {
                    v.parse().unwrap_or_else(|_| usage())
                };
            }
            "--approx" => {
                i += 1;
                opts.approximate_disjoint_errors = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            _ => usage(),
        }
        i += 1;
    }
    let text = fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("failed to read {in_path}: {e}");
        process::exit(1);
    });
    let t0 = Instant::now();
    let res = export_dem(&text, &opts).unwrap_or_else(|e| {
        eprintln!("dem export error: {e}");
        process::exit(1);
    });
    drop(text);
    let dt = t0.elapsed();
    if let Some(op) = out_path {
        fs::write(&op, &res.dem).unwrap_or_else(|e| {
            eprintln!("failed to write {op}: {e}");
            process::exit(1);
        });
        eprintln!(
            "exported {in_path} -> {op} in {:.2} ms (extended={}, D={}, O={}, clifford_faults={}, dropped_mass={:.6})",
            dt.as_secs_f64() * 1e3,
            res.extended,
            res.d,
            res.o,
            res.clifford_faults,
            res.clifford_dropped_mass
        );
    } else {
        print!("{}", res.dem);
    }
}

fn cmd_determinism(args: &[String]) {
    if args.len() != 1 {
        usage();
    }
    let in_path = &args[0];
    let text = fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("failed to read {in_path}: {e}");
        process::exit(1);
    });
    let ps = parse_stim_circuit(&text).unwrap_or_else(|e| {
        eprintln!("parse error: {e}");
        process::exit(1);
    });
    drop(text);
    let det = detector_determinism_from_parsed(&ps).unwrap_or_else(|e| {
        eprintln!("determinism error: {e}");
        process::exit(1);
    });
    let can = canonical_report_from_parsed(&ps).unwrap_or_else(|e| {
        eprintln!("canonical_report error: {e}");
        process::exit(1);
    });
    println!(
        "detectors={} (deterministic={}, gauge={:?})",
        det.num_detectors,
        det.deterministic_detectors.len(),
        det.gauge_detectors
    );
    println!(
        "observables={} (deterministic={}, gauge={:?})",
        det.num_observables,
        det.deterministic_observables.len(),
        det.gauge_observables
    );
    println!("detector_parity={:?}", det.detector_parity);
    println!("observable_parity={:?}", det.observable_parity);
    match can {
        None => println!("canonical=true"),
        Some(reason) => println!("canonical=false reason={reason}"),
    }
}

fn cmd_output_state(args: &[String]) {
    if args.is_empty() {
        usage();
    }
    let in_path = &args[0];
    let mut qubits: Option<Vec<usize>> = None;
    let mut check_only = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--qubits" => {
                i += 1;
                let s = args.get(i).map(String::as_str).unwrap_or_else(|| usage());
                qubits = Some(
                    s.split(',')
                        .filter(|t| !t.is_empty())
                        .map(|t| t.parse::<usize>().unwrap_or_else(|_| usage()))
                        .collect(),
                );
            }
            "--check-only" => check_only = true,
            _ => usage(),
        }
        i += 1;
    }
    let text = fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("failed to read {in_path}: {e}");
        process::exit(1);
    });
    let ps = parse_stim_circuit(&text).unwrap_or_else(|e| {
        eprintln!("parse error: {e}");
        process::exit(1);
    });
    drop(text);
    let qs = match qubits {
        Some(v) => v,
        None => output_candidates(&ps),
    };
    let r = analyze_output_from_parsed(&ps, &qs, !check_only).unwrap_or_else(|e| {
        eprintln!("output-state error: {e}");
        process::exit(1);
    });
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let _ = writeln!(out, "qubits={qs:?}");
    let _ = writeln!(out, "verdict={:?}", r.verdict);
    if r.verdict == OutputVerdict::Deterministic && !check_only {
        let _ = writeln!(out, "rotations={}", r.rotations.len());
        for p in &r.rotations {
            let _ = writeln!(
                out,
                "  R ({:+}) {}",
                hermitian_sign(p).unwrap_or(0),
                p.to_label(false)
            );
        }
        let _ = writeln!(out, "pauli_stabilizers={}", r.pauli_stabilizers.len());
        for p in &r.pauli_stabilizers {
            let _ = writeln!(
                out,
                "  S ({:+}) {}",
                hermitian_sign(p).unwrap_or(0),
                p.to_label(false)
            );
        }
        let _ = writeln!(out, "clifford_paulis={}", r.clifford_paulis.len());
        for p in &r.clifford_paulis {
            let _ = writeln!(
                out,
                "  C ({:+}) {}",
                hermitian_sign(p).unwrap_or(0),
                p.to_label(false)
            );
        }
    } else if !r.reject_reason.is_empty() {
        let _ = writeln!(out, "reason={}", r.reject_reason);
    }
    let _ = out.flush();
}

fn cmd_resolve(args: &[String]) {
    if args.is_empty() {
        usage();
    }
    let in_path = &args[0];
    let mut bits: Vec<u8> = Vec::new();
    let mut out_path: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--bits" => {
                i += 1;
                let s = args.get(i).map(String::as_str).unwrap_or_else(|| usage());
                bits = s
                    .split(',')
                    .filter(|t| !t.is_empty())
                    .map(|t| t.parse::<u8>().unwrap_or_else(|_| usage()))
                    .collect();
            }
            "--out" => {
                i += 1;
                out_path = Some(args.get(i).cloned().unwrap_or_else(|| usage()));
            }
            _ => usage(),
        }
        i += 1;
    }
    let text = fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("failed to read {in_path}: {e}");
        process::exit(1);
    });
    let resolved = resolve_branches_text(&text, &bits).unwrap_or_else(|e| {
        eprintln!("resolve error: {e}");
        process::exit(1);
    });
    drop(text);
    if let Some(op) = out_path {
        fs::write(&op, &resolved).unwrap_or_else(|e| {
            eprintln!("failed to write {op}: {e}");
            process::exit(1);
        });
    } else {
        print!("{resolved}");
    }
}
