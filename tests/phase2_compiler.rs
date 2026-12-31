//! Phase 2 integration tests: algebraic `stim -> xdem` compiler (zero bare state) verified
//! against the reference `examples/xdem` corpus (17 circuits including CH, feedback,
//! cultivation d=3/d=5, color5, code switching, distillation, CCZ, T_DAG) plus TPP, refusals,
//! and end-to-end compile -> post-selected sampling.

use std::fs;
use std::path::PathBuf;

use xtim_rs::{
    compile_stim_to_xdem, parse, CompileOptions, Correction, XdemSampler, XtimError,
    DEFAULT_CACHE_CAP,
};

fn examples_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("XTIM_DEV_DIR")?).join("examples/xdem");
    dir.exists().then_some(dir)
}

#[test]
fn compile_all_17_examples_and_compare_with_cpp_golden() {
    let Some(examples_dir) = examples_dir() else {
        eprintln!("skipping compile_all_17_examples_and_compare_with_cpp_golden (set XTIM_DEV_DIR to enable)");
        return;
    };
    let mut stim_files: Vec<_> = fs::read_dir(&examples_dir)
        .expect("read examples/xdem")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("stim"))
        .collect();
    stim_files.sort();
    assert_eq!(stim_files.len(), 17, "expected 17 .stim examples");

    let mut exact_matches = 0usize;
    let mut diffs = Vec::new();

    for stim_path in &stim_files {
        let name = stim_path.file_stem().unwrap().to_str().unwrap();
        let golden_path = stim_path.with_extension("xdem");
        let stim_text = fs::read_to_string(stim_path).expect("read .stim");
        let golden_text = fs::read_to_string(&golden_path).expect("read .xdem");

        let res = compile_stim_to_xdem(&stim_text, CompileOptions::default())
            .unwrap_or_else(|e| panic!("failed to compile {name}.stim: {e}"));

        // Verify parsed XdemFile round-trips cleanly.
        let reparsed = parse(&res.text)
            .unwrap_or_else(|e| panic!("reparse failed for compiled {name}: {e}"));
        assert_eq!(reparsed.d, res.file.d);
        assert_eq!(reparsed.o, res.file.o);
        assert_eq!(reparsed.r, res.file.r);
        assert_eq!(reparsed.m, res.file.m);
        assert_eq!(reparsed.num_lines(), res.file.num_lines());

        let golden_file = parse(&golden_text).expect("parse golden .xdem");
        assert_eq!(res.file.d, golden_file.d, "{name}: D mismatch");
        assert_eq!(res.file.o, golden_file.o, "{name}: O mismatch");
        assert_eq!(res.file.r, golden_file.r, "{name}: r (gauge) mismatch");
        assert_eq!(res.file.m, golden_file.m, "{name}: m (hidden) mismatch");
        assert_eq!(res.file.axes.len(), golden_file.axes.len(), "{name}: axes count mismatch");

        if res.text == golden_text {
            exact_matches += 1;
            println!("EXACT BYTE-FOR-BYTE: {name} (D={}, O={}, r={}, m={}, lines={})",
                res.file.d, res.file.o, res.file.r, res.file.m, res.file.num_lines());
        } else {
            // Inspect first differing line for diagnostics
            let glines: Vec<&str> = golden_text.lines().collect();
            let rlines: Vec<&str> = res.text.lines().collect();
            let first_diff = glines
                .iter()
                .zip(rlines.iter())
                .enumerate()
                .find(|(_, (a, b))| a != b)
                .map(|(i, (a, b))| format!("line {}: golden=`{a}` vs rust=`{b}`", i + 1))
                .unwrap_or_else(|| format!("len golden={} vs rust={}", glines.len(), rlines.len()));
            println!("DIFF: {name}: {first_diff}");
            diffs.push((name.to_string(), first_diff));
        }
    }

    println!("Exact byte-for-byte matches: {exact_matches}/{}", stim_files.len());
    assert!(
        diffs.is_empty(),
        "mismatches against C++ golden .xdem files:\n{:#?}",
        diffs
    );
}

#[test]
fn compile_tpp_and_tpp_dag_matches_explicit_ladder() {
    let tpp_circuit = "\
        RX 0 1\n\
        DEPOLARIZE1(0.01) 0 1\n\
        TPP X0*Z1\n\
        TPP_DAG !X0*Z1\n\
        TPP X0*Z1\n\
        DEPOLARIZE2(0.01) 0 1\n\
        MX 0\n\
        M 1\n\
        DETECTOR rec[-2]\n\
    ";
    let res = compile_stim_to_xdem(tpp_circuit, CompileOptions::default()).unwrap();
    assert!(res.extended);
    assert_eq!(res.file.d, 1);

    // Explicit expansion of TPP X0*Z1 (pivot=0: H 0; CX 1 0; T 0; CX 1 0; H 0),
    // TPP_DAG !X0*Z1 (dag^invert = false -> T 0!), TPP X0*Z1 -> 3x T on same axis!
    let explicit = "\
        RX 0 1\n\
        DEPOLARIZE1(0.01) 0 1\n\
        H 0\nCX 1 0\nT 0\nCX 1 0\nH 0\n\
        H 0\nCX 1 0\nT 0\nCX 1 0\nH 0\n\
        H 0\nCX 1 0\nT 0\nCX 1 0\nH 0\n\
        DEPOLARIZE2(0.01) 0 1\n\
        MX 0\n\
        M 1\n\
        DETECTOR rec[-2]\n\
    ";
    let res2 = compile_stim_to_xdem(explicit, CompileOptions::default()).unwrap();
    assert_eq!(res.file.r, res2.file.r);
    assert_eq!(res.file.axes, res2.file.axes);
    assert_eq!(res.file.num_lines(), res2.file.num_lines());
}

#[test]
fn compile_refuses_noncommuting_magic_and_unaligned_ch() {
    // Non-commuting: T 0; H 0; T 0
    let nc = "\
        H 0\n\
        T 0\n\
        H 0\n\
        T 0\n\
        MX 0\n\
        DETECTOR rec[-1]\n\
    ";
    let err = compile_stim_to_xdem(nc, CompileOptions::default()).unwrap_err();
    assert!(
        matches!(err, XtimError::Compile { ref message, .. } if message.contains("does not stay diagonal")),
        "unexpected error: {err}"
    );

    // Unaligned T-state fed into CH (no H S H alignment): must refuse algebraically!
    let unaligned_ch = "\
        H 0\n\
        T 0\n\
        H 1\n\
        CH 1 0\n\
        MX 1\n\
        DETECTOR rec[-1]\n\
    ";
    let err2 = compile_stim_to_xdem(unaligned_ch, CompileOptions::default()).unwrap_err();
    assert!(
        matches!(err2, XtimError::Compile { ref message, .. } if message.contains("does not stay diagonal")),
        "unexpected error for unaligned CH: {err2}"
    );
}

#[test]
fn compile_refuses_nondeterministic_detector_algebraically() {
    // Measuring T|+> in X gives <X> = 1/sqrt(2), not +-1!
    let nondet = "\
        H 0\n\
        T 0\n\
        MX 0\n\
        DETECTOR rec[-1]\n\
    ";
    let err = compile_stim_to_xdem(nondet, CompileOptions::default()).unwrap_err();
    match err {
        XtimError::Compile {
            message,
            nondeterministic_targets,
            nondeterministic_expectations,
        } => {
            assert!(message.contains("non-deterministic detector D0"), "msg: {message}");
            assert_eq!(nondeterministic_targets, vec!["D0"]);
            let ev = f64::from_bits(nondeterministic_expectations[0]);
            assert!((ev.abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12, "ev={ev}");
        }
        other => panic!("expected Compile error, got {other:?}"),
    }
}

#[test]
fn compile_refuses_if_blocks_and_handles_plain_clifford_dem() {
    let with_if = "\
        INPUT_BITS dec 1\n\
        H 0\n\
        IF dec[0] == 1 {\n\
            X 0\n\
        }\n\
        MX 0\n\
        DETECTOR rec[-1]\n\
    ";
    let err = compile_stim_to_xdem(with_if, CompileOptions::default()).unwrap_err();
    assert!(matches!(err, XtimError::Compile { .. }), "got {err:?}");

    // Pure Clifford repetition-style circuit -> plain Stim DEM fallback, still works with XdemSampler
    let clifford = "\
        R 0 1 2\n\
        X_ERROR(0.02) 0 1\n\
        CX 0 2 1 2\n\
        M 2\n\
        DETECTOR(1, 2) rec[-1]\n\
        M 0\n\
        OBSERVABLE_INCLUDE(0) rec[-1]\n\
    ";
    let res = compile_stim_to_xdem(clifford, CompileOptions::default()).unwrap();
    assert!(!res.extended);
    assert!(res.text.contains("detector(1, 2) D0"));
    let mut sampler = XdemSampler::new(res.file, DEFAULT_CACHE_CAP).unwrap();
    let out = sampler.sample(4096, 7, 1, 0, false).unwrap();
    assert_eq!(out.dets.len(), 4096 * out.det_bytes);
}

#[test]
fn end_to_end_compile_and_postselect_cultivation_and_ch() {
    let Some(examples_dir) = examples_dir() else {
        eprintln!("skipping end_to_end_compile_and_postselect_cultivation_and_ch (set XTIM_DEV_DIR to enable)");
        return;
    };
    for name in [
        "cultivation_d3_faithful",
        "cultivation_d5",
        "ch_cultivation",
        "distillation_15_1_3_gatenoise",
    ] {
        let stim_path = examples_dir.join(format!("{name}.stim"));
        let stim_text = fs::read_to_string(&stim_path).unwrap();
        let res = compile_stim_to_xdem(&stim_text, CompileOptions::default()).unwrap();
        let d = res.file.d;
        let o = res.file.o;
        let mut sampler = XdemSampler::new(res.file, DEFAULT_CACHE_CAP).unwrap();

        let mask = vec![1u8; d];
        let n_shots = 10_000usize;
        let ps = sampler
            .sample_ps(n_shots, 12345, 4, &mask, 0, true)
            .unwrap();
        let kept = ps.counts.passed as usize;
        assert!(kept > 0 && kept <= n_shots);
        // Every kept shot must have all detectors == 0.
        assert!(ps.dets.iter().all(|&b| b == 0));

        if o > 0 && name == "cultivation_d3_faithful" {
            let fired = ps.fired.as_ref().unwrap();
            let zero_off = vec![0i64; kept + 1];
            let mut sc = vec![0.0f64; kept];
            sampler
                .score_lines(
                    kept,
                    &ps.dets,
                    &fired.off,
                    &fired.ids,
                    &zero_off,
                    &[],
                    Correction::Optimal,
                    &mut sc,
                    None,
                    None,
                )
                .unwrap();
            let infid = 1.0 - sc.iter().sum::<f64>() / (kept as f64);
            println!(
                "e2e {name}: kept={kept}/{n_shots} (accept={:.4}), zero_pred_infid={infid:.5}",
                kept as f64 / n_shots as f64
            );
            assert!(infid < 0.08);
        } else {
            println!(
                "e2e {name}: kept={kept}/{n_shots} (accept={:.4})",
                kept as f64 / n_shots as f64
            );
        }
    }
}
