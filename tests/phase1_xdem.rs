use std::fs;
use std::path::{Path, PathBuf};

use xtim_rs::{
    compose, emit, law, law_summary, parse, score_plain, Correction, XdemSampler,
    DEFAULT_CACHE_CAP,
};

fn xtim_dev_root() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("XTIM_DEV_DIR")?);
    dir.exists().then_some(dir)
}

fn slurp(root: &Path, rel: &str) -> String {
    let p = root.join(rel);
    fs::read_to_string(&p).unwrap_or_else(|e| panic!("failed to read {}: {e}", p.display()))
}

fn fnv_bytes(bytes: &[u8], mut h: u64) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

fn call_hash(s: &mut XdemSampler, n: usize, seed: u64, threads: usize) -> u64 {
    let out = s.sample(n, seed, threads, 0, false).unwrap();
    let mut h = 1469598103934665603u64;
    h = fnv_bytes(&out.dets, h);
    h = fnv_bytes(&out.obs, h);
    for &c in &out.cspace {
        h = fnv_bytes(&c.to_le_bytes(), h);
    }
    for tbl in s.cspaces() {
        for w in tbl {
            h = fnv_bytes(&w.to_le_bytes(), h);
        }
    }
    h
}

fn counter_hash(s: &XdemSampler) -> u64 {
    let k = s.counters();
    let mut h = 1469598103934665603u64;
    for v in [k.shots, k.ext_shots, k.coin_shots, k.num_cspaces] {
        h = fnv_bytes(&v.to_le_bytes(), h);
    }
    h
}

/// Exact golden FNV-1a hashes matching the legacy C++ reference sampler.
#[test]
fn golden_fnv1a_exact_parity_with_cpp() {
    let Some(root) = xtim_dev_root() else {
        eprintln!("skipping golden_fnv1a_exact_parity_with_cpp (set XTIM_DEV_DIR to enable)");
        return;
    };
    let cases: &[(&str, u64, u64)] = &[
        (
            "tests/data/xdem/synth/surface_d5r5.dem",
            0x29eebf71843c3097,
            0x25803b188e1375f7,
        ),
        (
            "tests/data/xdem/ex422_obs.xdem",
            0x5c736342b3e42bed,
            0x5bd01c5ae1bb9097,
        ),
        (
            "tests/data/xdem/cultivation_d3_faithful.xdem",
            0xaf7475ed0f9d72bd,
            0x0a7e167a85a7543d,
        ),
        (
            "tests/data/xdem/synth/boundary_r64.xdem",
            0xabb137fad12e0e64,
            0xd7e11bcaca2db144,
        ),
        (
            "tests/data/xdem/synth/boundary_r65.xdem",
            0x9bfe459f5e21ff0b,
            0xd7e11bcaca2db144,
        ),
    ];

    for &(file, want_h, want_ch) in cases {
        let path = root.join(file);
        let text = slurp(&root, file);
        for threads in [1usize, 8] {
            let parsed = parse(&text).unwrap_or_else(|e| panic!("parse {file}: {e}"));
            let mut s = XdemSampler::new(parsed, DEFAULT_CACHE_CAP).unwrap();
            let h = call_hash(&mut s, 5000, 7, threads);
            let ch = counter_hash(&s);
            assert_eq!(
                h, want_h,
                "sample hash mismatch on {file} (threads={threads}): got 0x{h:016x}, want 0x{want_h:016x}"
            );
            assert_eq!(
                ch, want_ch,
                "counter hash mismatch on {file} (threads={threads}): got 0x{ch:016x}, want 0x{want_ch:016x}"
            );

            // Streaming sampler-only path (including plain .dem fallback) must produce
            // the exact same FNV-1a sample and counter hashes as C++.
            let mut ss = XdemSampler::from_xdem_file_sampler_only(&path, DEFAULT_CACHE_CAP)
                .unwrap_or_else(|e| panic!("stream sampler-only {file}: {e}"));
            assert!(ss.is_sampler_only());
            let hs = call_hash(&mut ss, 5000, 7, threads);
            let chs = counter_hash(&ss);
            assert_eq!(
                hs, want_h,
                "streaming sampler-only hash mismatch on {file} (threads={threads}): got 0x{hs:016x}, want 0x{want_h:016x}"
            );
            assert_eq!(
                chs, want_ch,
                "streaming sampler-only counter hash mismatch on {file} (threads={threads}): got 0x{chs:016x}, want 0x{want_ch:016x}"
            );
        }
    }
}

#[test]
fn parse_emit_fixed_point_all_examples() {
    let Some(root) = xtim_dev_root() else {
        eprintln!("skipping parse_emit_fixed_point_all_examples (set XTIM_DEV_DIR to enable)");
        return;
    };
    let dir = root.join("examples/xdem");
    let mut count = 0;
    for entry in fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().and_then(|s| s.to_str()) != Some("xdem") {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        let f1 = parse(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
        if f1.extended {
            let emitted = emit(&f1);
            let f2 = parse(&emitted)
                .unwrap_or_else(|e| panic!("re-parse emitted {}: {e}", path.display()));
            assert_eq!(emit(&f2), emitted, "emit not a fixed point on {}", path.display());
            assert_eq!(f1.d, f2.d);
            assert_eq!(f1.o, f2.o);
            assert_eq!(f1.r, f2.r);
            assert_eq!(f1.m, f2.m);
            assert_eq!(f1.tc, f2.tc);
            assert_eq!(f1.axes.len(), f2.axes.len());
            assert_eq!(f1.num_lines(), f2.num_lines());
        }
        // Ensure sampler constructs cleanly on every example.
        let mut s = XdemSampler::new(f1, DEFAULT_CACHE_CAP).unwrap();
        let out = s.sample(256, 11, 1, 0, false).unwrap();
        assert_eq!(out.cspace.len(), 256);
        count += 1;
    }
    assert!(count >= 15, "expected >= 15 example xdem files, found {count}");
}

#[test]
fn prefix_first_block_threads_and_fired_invariance() {
    let Some(root) = xtim_dev_root() else {
        eprintln!("skipping prefix_first_block_threads_and_fired_invariance (set XTIM_DEV_DIR to enable)");
        return;
    };
    let files = [
        "examples/xdem/cultivation_d3_faithful.xdem",
        "examples/xdem/cultivation_d5.xdem",
        "examples/xdem/ch_cultivation.xdem",
        "examples/xdem/distillation_15_1_3_gatenoise.xdem",
        "tests/data/xdem/synth/boundary_r65.xdem",
    ];
    for file in files {
        let text = slurp(&root, file);
        let mut s1 = XdemSampler::from_text(&text).unwrap();
        let mut s4 = XdemSampler::from_text(&text).unwrap();
        let mut sf = XdemSampler::from_text(&text).unwrap();
        let o1 = s1.sample(3500, 42, 1, 0, true).unwrap();
        let o4 = s4.sample(3500, 42, 4, 0, true).unwrap();
        let of = sf.sample(3500, 42, 1, 0, false).unwrap();
        assert_eq!(o1.dets, o4.dets, "dets mismatch 1 vs 4 threads on {file}");
        assert_eq!(o1.obs, o4.obs, "obs mismatch 1 vs 4 threads on {file}");
        assert_eq!(o1.cspace, o4.cspace, "cspace mismatch 1 vs 4 threads on {file}");
        assert_eq!(s1.cspaces(), s4.cspaces(), "cspaces table mismatch on {file}");
        let f1 = o1.fired.as_ref().unwrap();
        let f4 = o4.fired.as_ref().unwrap();
        assert_eq!(f1.off, f4.off, "fired.off mismatch on {file}");
        assert_eq!(f1.ids, f4.ids, "fired.ids mismatch on {file}");
        assert_eq!(o1.dets, of.dets, "fired flag changed dets on {file}");
        assert_eq!(o1.obs, of.obs, "fired flag changed obs on {file}");
        assert_eq!(o1.cspace, of.cspace, "fired flag changed cspace on {file}");

        // first_block = 2 matches shots [2048..3500) of full run.
        let mut sb = XdemSampler::from_text(&text).unwrap();
        let ob = sb.sample(3500 - 2048, 42, 2, 2, false).unwrap();
        assert_eq!(ob.dets, o1.dets[2048 * o1.det_bytes..]);
        assert_eq!(ob.obs, o1.obs[2048 * o1.obs_bytes..]);
    }
}

#[test]
fn postselection_cultivation_exactness_and_rates() {
    let Some(root) = xtim_dev_root() else {
        eprintln!("skipping postselection_cultivation_exactness_and_rates (set XTIM_DEV_DIR to enable)");
        return;
    };
    let files = [
        "examples/xdem/cultivation_d3_faithful.xdem",
        "examples/xdem/cultivation_d5.xdem",
        "examples/xdem/ch_cultivation.xdem",
        "examples/xdem/distillation_15_1_3_gatenoise.xdem",
        "tests/data/xdem/synth/boundary_r65.xdem",
    ];
    for file in files {
        let text = slurp(&root, file);
        let mut s1 = XdemSampler::from_text(&text).unwrap();
        let mut s4 = XdemSampler::from_text(&text).unwrap();
        let d = s1.num_detectors();
        let mask = vec![1u8; d];
        let n = 10_000;
        let ps1 = s1.sample_ps(n, 99, 1, &mask, 0, true).unwrap();
        let ps4 = s4.sample_ps(n, 99, 4, &mask, 0, true).unwrap();
        assert_eq!(ps1.counts.passed, ps4.counts.passed, "ps passed 1 vs 4 on {file}");
        assert_eq!(ps1.counts.early, ps4.counts.early, "ps early 1 vs 4 on {file}");
        assert_eq!(ps1.dets, ps4.dets, "ps dets 1 vs 4 on {file}");
        assert_eq!(ps1.obs, ps4.obs, "ps obs 1 vs 4 on {file}");
        assert_eq!(ps1.cspace, ps4.cspace, "ps cspace 1 vs 4 on {file}");
        assert_eq!(
            ps1.fired.as_ref().unwrap().off,
            ps4.fired.as_ref().unwrap().off
        );
        assert_eq!(
            ps1.fired.as_ref().unwrap().ids,
            ps4.fired.as_ref().unwrap().ids
        );
        // Every surviving row must have all masked detectors equal to 0.
        assert!(
            ps1.dets.iter().all(|&b| b == 0),
            "non-zero detector in post-selected output of {file}"
        );
        // Check statistical agreement with filtering `sample()` on the same mask.
        let mut s_full = XdemSampler::from_text(&text).unwrap();
        let full = s_full.sample(n, 99, 2, 0, false).unwrap();
        let full_passed = (0..n)
            .filter(|&i| {
                full.dets[i * full.det_bytes..(i + 1) * full.det_bytes]
                    .iter()
                    .all(|&b| b == 0)
            })
            .count();
        let p_ps = ps1.counts.passed as f64 / n as f64;
        let p_full = full_passed as f64 / n as f64;
        let se = ((p_full * (1.0 - p_full) / n as f64).max(1e-6)).sqrt();
        assert!(
            (p_ps - p_full).abs() <= 5.0 * se + 0.005,
            "acceptance mismatch on {file}: ps={p_ps:.4}, full={p_full:.4}"
        );
    }
}

#[test]
fn scoring_r2b_optimal_and_law_on_cultivation() {
    let Some(root) = xtim_dev_root() else {
        eprintln!("skipping scoring_r2b_optimal_and_law_on_cultivation (set XTIM_DEV_DIR to enable)");
        return;
    };
    // 1. cultivation_d3_faithful: genie gives 1.0 under R2b and Optimal; zero decoder ~0.05278 infidelity.
    {
        let text = slurp(&root, "examples/xdem/cultivation_d3_faithful.xdem");
        let f = parse(&text).unwrap();
        let mut s = XdemSampler::new(f.clone(), DEFAULT_CACHE_CAP).unwrap();
        assert!(s.r2b_available().0);
        let n = 20_000;
        let out = s.sample(n, 7, 2, 0, true).unwrap();
        let fired = out.fired.as_ref().unwrap();

        // Genie R2b & Optimal -> every shot pass == 1.0
        let mut sc_r2b = vec![0.0; n];
        s.score_lines(
            n,
            &out.dets,
            &fired.off,
            &fired.ids,
            &fired.off,
            &fired.ids,
            Correction::R2b,
            &mut sc_r2b,
            None,
            None,
        )
        .unwrap();
        assert!(
            sc_r2b.iter().all(|&v| v == 1.0),
            "genie R2b on cultivation_d3_faithful had < 1.0"
        );

        let mut sc_opt = vec![0.0; n];
        s.score_lines(
            n,
            &out.dets,
            &fired.off,
            &fired.ids,
            &fired.off,
            &fired.ids,
            Correction::Optimal,
            &mut sc_opt,
            None,
            None,
        )
        .unwrap();
        assert!(
            sc_opt.iter().all(|&v| v == 1.0),
            "genie Optimal on cultivation_d3_faithful had < 1.0"
        );

        // Zero decoder -> infidelity ~ 0.05278 (docs/xdem.md)
        let zero_off = vec![0i64; n + 1];
        let mut sc_zero = vec![0.0; n];
        s.score_lines(
            n,
            &out.dets,
            &fired.off,
            &fired.ids,
            &zero_off,
            &[],
            Correction::R2b,
            &mut sc_zero,
            None,
            None,
        )
        .unwrap();
        let infid = 1.0 - sc_zero.iter().sum::<f64>() / n as f64;
        assert!(
            (infid - 0.05278).abs() < 0.008,
            "zero-decoder infidelity {infid:.5} far from ~0.05278"
        );

        // score() with zero flips matches score_lines(None) with empty hypothesis.
        let mut sc_none = vec![0.0; n];
        s.score_lines(
            n,
            &out.dets,
            &fired.off,
            &fired.ids,
            &zero_off,
            &[],
            Correction::None,
            &mut sc_none,
            None,
            None,
        )
        .unwrap();
        let zero_flips = vec![0u8; n * s.num_observables()];
        let mut sc_direct = vec![0.0; n];
        s.score(n, &out.obs, &out.cspace, &zero_flips, &mut sc_direct)
            .unwrap();
        assert_eq!(sc_none, sc_direct);

        // Check law_of / law() vs compose + xdem::law + law_summary on first 50 non-empty shots.
        let mask = vec![1u8; f.d];
        for i in 0..50 {
            let line_ids = fired.shot(i);
            let sum_fast = s.law(line_ids, &mask).unwrap();
            let comp = compose(&f, line_ids).unwrap();
            let ref_law = law(&f, &comp).unwrap();
            let sum_ref = law_summary(f.d, f.o, &ref_law.offset, &ref_law.coins, &mask).unwrap();
            assert_eq!(sum_fast.offset, sum_ref.offset);
            assert_eq!(sum_fast.coins, sum_ref.coins);
            assert_eq!(sum_fast.accept, sum_ref.accept);
        }
    }

    // 2. cultivation_d5: has lossy readouts (docs/xdem.md: ~2.4% lossy, genie optimal infidelity ~0.012)
    {
        let text = slurp(&root, "examples/xdem/cultivation_d5.xdem");
        let mut s = XdemSampler::from_text(&text).unwrap();
        let n = 10_000;
        let out = s.sample(n, 13, 2, 0, true).unwrap();
        let fired = out.fired.as_ref().unwrap();
        let mut sc_opt = vec![0.0; n];
        s.score_lines(
            n,
            &out.dets,
            &fired.off,
            &fired.ids,
            &fired.off,
            &fired.ids,
            Correction::Optimal,
            &mut sc_opt,
            None,
            None,
        )
        .unwrap();
        let infid = 1.0 - sc_opt.iter().sum::<f64>() / n as f64;
        assert!(
            (infid - 0.012).abs() < 0.005,
            "cultivation_d5 genie optimal infidelity {infid:.5} far from ~0.012"
        );
        // Verify multi-threaded score_lines_mt (4 threads) matches 1T bit-for-bit on None, R2b, and Optimal.
        let mut sc_opt_mt = vec![0.0; n];
        s.score_lines_mt(
            n,
            &out.dets,
            &fired.off,
            &fired.ids,
            &fired.off,
            &fired.ids,
            Correction::Optimal,
            4,
            &mut sc_opt_mt,
            None,
            None,
        )
        .unwrap();
        assert_eq!(sc_opt, sc_opt_mt);

        for corr in [Correction::None, Correction::R2b] {
            let mut s1 = vec![0.0; n];
            let mut s4 = vec![0.0; n];
            let mut a1 = vec![xtim_rs::LinesAction::None; n];
            let mut a4 = vec![xtim_rs::LinesAction::None; n];
            let mut c1 = vec![0u8; n * s.num_observables()];
            let mut c4 = vec![0u8; n * s.num_observables()];
            s.score_lines(
                n, &out.dets, &fired.off, &fired.ids, &fired.off, &fired.ids,
                corr, &mut s1, Some(&mut a1), Some(&mut c1),
            )
            .unwrap();
            s.score_lines_mt(
                n, &out.dets, &fired.off, &fired.ids, &fired.off, &fired.ids,
                corr, 4, &mut s4, Some(&mut a4), Some(&mut c4),
            )
            .unwrap();
            assert_eq!(s1, s4);
            assert_eq!(a1, a4);
            assert_eq!(c1, c4);
        }
        // Export correction on first 64 shots for both R2b (if available) and Optimal.
        let cx_opt = s
            .correction(64, &out.dets, &fired.off[..65], &fired.ids[..fired.off[64] as usize], Correction::Optimal)
            .unwrap();
        assert_eq!(cx_opt.lossy.len(), 64 * s.num_observables());
        // Verify k_optimal matches correction() frame/lossy/P/S on first 16 shots.
        let wd = (s.num_detectors() + 63) / 64;
        for sh in 0..16 {
            let mut dw = vec![0u64; wd];
            let nb_d = s.det_bytes();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    out.dets.as_ptr().add(sh * nb_d),
                    dw.as_mut_ptr() as *mut u8,
                    nb_d,
                );
            }
            let ko = s.k_optimal(fired.shot(sh), &dw).unwrap();
            for (k, row) in ko.iter().enumerate() {
                let idx = sh * s.num_observables() + k;
                assert_eq!(u8::from(row.lossy), cx_opt.lossy[idx]);
                assert_eq!(row.frame, cx_opt.frame[idx]);
                assert_eq!(row.y, cx_opt.y[idx]);
            }
        }
    }

    // 3. score_plain sanity on conventional DEM.
    {
        let text = slurp(&root, "tests/data/xdem/synth/surface_d5r5.dem");
        let mut s = XdemSampler::from_text(&text).unwrap();
        let out = s.sample(1000, 7, 1, 0, false).unwrap();
        let flips = vec![0u8; 1000 * s.num_observables()];
        let mut p1 = vec![0.0; 1000];
        let mut p2 = vec![0.0; 1000];
        score_plain(1000, s.num_observables(), &out.obs, &flips, &mut p1).unwrap();
        s.score(1000, &out.obs, &out.cspace, &flips, &mut p2).unwrap();
        assert_eq!(p1, p2);
    }
}

#[test]
fn verify_all_synth_dem_and_xdem_files_load() {
    let Some(root) = xtim_dev_root() else {
        eprintln!("skipping verify_all_synth_dem_and_xdem_files_load (set XTIM_DEV_DIR to enable)");
        return;
    };
    let dir = root.join("tests/data/xdem/synth");
    for entry in fs::read_dir(&dir).unwrap() {
        let path = entry.unwrap().path();
        if !matches!(
            path.extension().and_then(|s| s.to_str()),
            Some("xdem" | "dem")
        ) {
            continue;
        }
        let text = fs::read_to_string(&path).unwrap();
        let f = parse(&text).unwrap_or_else(|e| panic!("parse {}: {e}", path.display()));
        let mut s = XdemSampler::new(f, DEFAULT_CACHE_CAP).unwrap();
        let out = s.sample(128, 3, 2, 0, false).unwrap();
        assert_eq!(out.cspace.len(), 128);
        let _ = Path::new(&path);
    }
}
