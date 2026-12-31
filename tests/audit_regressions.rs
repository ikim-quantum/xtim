//! Regression tests covering adversarial audit findings across parsing, validation,
//! sampling, post-selection, scoring, branch resolution, causal rollback, and MWPM.

use std::cell::RefCell;

use xtim_rs::mwpm::{Prep, SparseMwpmGraph, SparseMwpmScratch, BOUNDARY};
use xtim_rs::xdem3::{
    bin, compile_stim_to_xdem3, text, validate, Backend, CausalModelV3, CompileV3Options,
    FactoredXdem, QueryV3, SamplerV3, NONE,
};
use xtim_rs::{
    compile_stim_to_xdem, detector_determinism, export_dem, parse, parse_stim_circuit,
    resolve_branches_text, CompileOptions, Correction, DemFormat, DemOptions, FramedSuperposition,
    XdemSampler, DEFAULT_CACHE_CAP,
};

const T_DET_CIRCUIT: &str = "\
RX 0 1
T 0
DEPOLARIZE1(0.05) 0
CNOT 0 1
DEPOLARIZE2(0.05) 0 1
CNOT 0 1
T_DAG 0
MX 0 1
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
";

const PURE_CCZ_CIRCUIT: &str = "\
H 0 1 2
DEPOLARIZE1(0.03) 0 1 2
CCZ 0 1 2
DEPOLARIZE2(0.03) 0 1
CCZ 0 1 2
H 0 1 2
M 0 1 2
DETECTOR rec[-3]
OBSERVABLE_INCLUDE(0) rec[-2]
OBSERVABLE_INCLUDE(1) rec[-1]
";

#[test]
fn stim_parser_rejects_malicious_and_non_ascii_inputs() {
    // Multi-byte UTF-8 on an unknown gate must return Err, never panic on char boundary.
    assert!(parse_stim_circuit("aé 0\n").is_err());
    assert!(parse_stim_circuit("αβγ 0\n").is_err());
    assert!(parse_stim_circuit("R 0\nIF_é 0\n").is_err());

    // Non-finite SHIFT_COORDS must be rejected.
    assert!(parse_stim_circuit("SHIFT_COORDS(inf)\nR 0\nM 0\nDETECTOR rec[-1]\n").is_err());
    assert!(parse_stim_circuit("SHIFT_COORDS(nan)\nR 0\nM 0\nDETECTOR rec[-1]\n").is_err());

    // Unbounded OBSERVABLE_INCLUDE index and INPUT_BITS width must be rejected.
    assert!(parse_stim_circuit("R 0\nM 0\nOBSERVABLE_INCLUDE(999999999) rec[-1]\n").is_err());
    assert!(parse_stim_circuit("INPUT_BITS huge 99999999\nR 0\nM 0\n").is_err());

    // Huge payload inside REPEAT must hit the unroll cap cleanly.
    let mut big_targets = String::from("REPEAT 200000 {\nX_ERROR(0.01)");
    for q in 0..64 {
        big_targets.push_str(&format!(" {q}"));
    }
    big_targets.push_str("\n}\n");
    assert!(parse_stim_circuit(&big_targets).is_err());
}

#[test]
fn xdem1_parser_bounds_repeats_and_headers() {
    // Huge non-empty repeat must error instead of hanging/OOM.
    assert!(parse("repeat 1000000000 {\n  error(0.1) D0\n}\n").is_err());

    // Deeply nested repeat must error.
    let mut nested = String::new();
    for _ in 0..80 {
        nested.push_str("repeat 2 {\n");
    }
    nested.push_str("error(0.1) D0\n");
    for _ in 0..80 {
        nested.push_str("}\n");
    }
    assert!(parse(&nested).is_err());

    // Empty huge repeat must finish immediately and parse cleanly.
    let f = parse("repeat 1000000000 {\n}\nerror(0.1) D0\n").unwrap();
    assert_eq!(f.num_lines(), 1);

    // Unbounded gauge/hidden header must error cleanly.
    assert!(parse("xdem 1\ngauge 999999999\nerror(0.1) D0\n").is_err());
}

#[test]
fn xdem3_parsers_and_sampler_reject_malformed_and_overflow_inputs() {
    // Huge header dimensions in xdem3 text must fail without large allocation.
    let bad_hdr =
        "xdem 3 detectors 1 observables 0 gauge 0 hidden 0 tc 1 rtc 0 fwd 1000000000 bwd 0\n";
    assert!(text::parse(bad_hdr.as_bytes()).is_err());

    // Out-of-range ext_id (NONE) must fail.
    let bad_ext =
        "xdem 3 detectors 1 observables 0 gauge 0 hidden 0 tc 1 rtc 0 fwd 0 bwd 0\ninput 4294967295 D0\n";
    assert!(text::parse(bad_ext.as_bytes()).is_err());

    // Mutated invalid FactoredXdem must be rejected by SamplerV3::with_shots (no UB).
    let mut model = compile_stim_to_xdem3(T_DET_CIRCUIT, CompileV3Options::default())
        .unwrap()
        .model;
    model.l_flip.idx.push(999_999);
    let last = model.l_flip.off.len() - 1;
    model.l_flip.off[last] += 1;
    assert!(SamplerV3::with_shots(&model, Backend::Auto, 100).is_err());
    assert!(SamplerV3::with_shots(&model, Backend::Sparse, 100).is_err());

    // Binary decode must run full validation (rejecting structural corruption inside valid checksum).
    let bad_blob = bin::encode(&model, bin::CacheMeta::default());
    assert!(bin::decode(&bad_blob).is_err());

    // Overflowing shots * det_bytes must return Err(Capacity), never panic or UB.
    let good = compile_stim_to_xdem3(T_DET_CIRCUIT, CompileV3Options::default())
        .unwrap()
        .model;
    let mut s3 = SamplerV3::new(&good, Backend::Auto).unwrap();
    assert!(s3.sample(usize::MAX, 1, 1).is_err());

    let v1 = compile_stim_to_xdem(T_DET_CIRCUIT, CompileOptions::default())
        .unwrap()
        .file;
    let mut s1 = XdemSampler::new(v1, DEFAULT_CACHE_CAP).unwrap();
    assert!(s1.sample(usize::MAX, 1, 1, 0, false).is_err());

    // Scoring with undersized slices must return Err instead of panicking or OOB.
    let out = s1.sample(4, 1, 1, 0, true).unwrap();
    let fired = out.fired.as_ref().unwrap();
    let mut scores = vec![0.0; 4];
    let mut short_action = vec![xtim_rs::LinesAction::None; 2];
    let mut short_cbits = vec![0u8; 1];
    assert!(s1
        .score_lines(
            4,
            &out.dets[..1],
            &fired.off,
            &fired.ids,
            &fired.off,
            &fired.ids,
            Correction::Optimal,
            &mut scores,
            None,
            None,
        )
        .is_err());
    assert!(s1
        .score_lines_mt(
            4,
            &out.dets,
            &fired.off,
            &fired.ids,
            &fired.off,
            &fired.ids,
            Correction::Optimal,
            2,
            &mut scores,
            Some(&mut short_action),
            None,
        )
        .is_err());
    assert!(s1
        .score_lines_mt(
            4,
            &out.dets,
            &fired.off,
            &fired.ids,
            &fired.off,
            &fired.ids,
            Correction::Optimal,
            2,
            &mut scores,
            None,
            Some(&mut short_cbits),
        )
        .is_err());
    assert!(s1
        .correction(
            4,
            &out.dets[..1],
            &fired.off,
            &fired.ids,
            Correction::Optimal,
        )
        .is_err());
}

#[test]
fn validate_flat_large_non_flat_model_uses_freivalds_without_oom() {
    // Construct a structurally valid xdem 3 model with > 2,000,000 active bilinear pairs
    // (exceeding EXACT_PAIR_CAP = 2_000_000) where earlier lines flip tau(Q) for later rotations,
    // exercising Pass 3's O(1) fail-fast and 64-way Freivalds check without OOM.
    let n_half = 1_500u32;
    let n_lines = 2 * n_half; // 1500 * 1500 = 2.25M pairs per rot
    let mut f = FactoredXdem {
        d: 2,
        o: 0,
        r: 2,
        m: 0,
        tc: n_lines as usize,
        rtc: 2,
        nf: 2,
        nb: 2,
        ..Default::default()
    };
    // Axis Q0: img D0, gauge g0, x B0; Axis Q1: img D1, gauge g1, x B1.
    for a in 0..2u32 {
        f.ax_par.push([NONE, NONE, NONE]);
        f.ax_sign.push(0);
        f.ax_img.push_row(&[a]);
        f.ax_g.push_row(&[a]);
        f.ax_h.push_row(&[]);
        f.ax_xf.push(NONE);
        f.ax_xb.push(a);
    }
    f.f_def = vec![[NONE, NONE]; 2];
    f.b_def = vec![[NONE, NONE]; 2];
    // Two rots on distinct axes so residual.len() == 2 (exercises Freivalds, not single-rot fail-fast).
    f.rot_axis = vec![0, 1];
    f.rot_ctrl = vec![0, 1];
    f.rot_neg = vec![0, 0];
    // Earlier 1,500 lines toggle B0 (and B1 for even lines); later 1,500 lines toggle F0 & F1.
    for i in 0..n_lines {
        f.line_ext.push(NONE);
        f.line_p.push(0.01);
        f.l_flip.push_row(&[]);
        if i < n_half {
            f.l_f.push_row(&[]);
            if i % 2 == 0 {
                f.l_b.push_row(&[0, 1]);
            } else {
                f.l_b.push_row(&[0]);
            }
        } else {
            f.l_f.push_row(&[0, 1]);
            f.l_b.push_row(&[]);
        }
    }
    validate::validate_load(&f).expect("model is structurally & causally valid");
    // Must detect non-flatness quickly via Pass 3 Freivalds without OOM.
    assert!(validate::validate_flat(&f).is_err());
}

#[test]
fn v1_compiler_refuses_input_qubits_and_handles_zero_det_obs_dem() {
    let with_input_qubits = "\
INPUT_QUBITS q 0
T 0
X_ERROR(0.01) 0
T_DAG 0
M 0
DETECTOR rec[-1]
";
    assert!(compile_stim_to_xdem(with_input_qubits, CompileOptions::default()).is_err());
    assert!(detector_determinism(with_input_qubits).is_err());

    // d == 0, o == 0 non-Clifford circuit must not panic in export_dem.
    let zero_do = "\
RX 0
T 0
X_ERROR(0.01) 0
T_DAG 0
MX 0
";
    let mut opts = DemOptions::default();
    opts.format = DemFormat::Stim;
    let res = export_dem(zero_do, &opts).unwrap();
    assert_eq!(res.d, 0);
    assert_eq!(res.o, 0);
}

#[test]
fn resolve_branches_enforces_width_and_if_guarded_observables() {
    let circ = "\
INPUT_BITS mode 1
R 0 1
M 0 1
IF mode[0] {
    OBSERVABLE_INCLUDE(0) rec[-2]
}
IF !mode[0] {
    OBSERVABLE_INCLUDE(0) rec[-1]
}
";
    // Wrong bit vector length must error instead of silently defaulting to 0.
    assert!(resolve_branches_text(circ, &[]).is_err());
    assert!(resolve_branches_text(circ, &[0, 1]).is_err());

    let b0 = resolve_branches_text(circ, &[0]).unwrap();
    let b1 = resolve_branches_text(circ, &[1]).unwrap();
    assert!(b0.contains("OBSERVABLE_INCLUDE(0) rec[-1]"), "got:\n{b0}");
    assert!(!b0.contains("rec[-2]"), "got:\n{b0}");
    assert!(b1.contains("OBSERVABLE_INCLUDE(0) rec[-2]"), "got:\n{b1}");
    assert!(!b1.contains("rec[-1]"), "got:\n{b1}");
}

#[test]
fn framed_superposition_rejects_nan_norm_and_if_blocks() {
    let x0 = xtim_rs::Pauli::single(1, xtim_rs::PauliBasis::X, 0);
    let z0 = xtim_rs::Pauli::single(1, xtim_rs::PauliBasis::Z, 0);
    let nan_amp = xtim_rs::C64::new(f64::NAN, 0.0);
    assert!(FramedSuperposition::from_rows(
        vec![x0.clone()],
        vec![z0.clone()],
        vec![0],
        vec![],
        vec![(0, nan_amp)],
    )
    .is_err());

    let fs = FramedSuperposition::from_rows(
        vec![x0],
        vec![z0],
        vec![0],
        vec![],
        vec![(0, xtim_rs::C64::new(1.0, 0.0))],
    )
    .unwrap();
    assert_eq!(fs.entries.len(), 1);

    let if_circ = "\
INPUT_BITS b 1
R 0
IF b[0] {
    X 0
}
M 0
";
    let ps = parse_stim_circuit(if_circ).unwrap();
    assert!(FramedSuperposition::from_circuit(&ps.circuit, 1).is_err());
}

#[test]
fn causal_shot_and_query_error_safety_and_target_probs() {
    let comp = compile_stim_to_xdem3(PURE_CCZ_CIRCUIT, CompileV3Options::default()).unwrap();
    assert!(comp.pure_ccz);
    let cm = CausalModelV3::with_gates_pure(comp.model.clone(), comp.gates.clone(), comp.pure_ccz);

    // 1. QueryV3::short_legs_into panics cleanly on OOB line ID without poisoning scratch state.
    let q = QueryV3::with_gates_pure(comp.model.clone(), comp.gates.clone(), comp.pure_ccz);
    let mut sc = q.scratch();
    let mut out = Vec::new();
    let caught_q = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        q.short_legs_into(&[0, 999_999], &mut sc, &mut out);
    }));
    assert!(caught_q.is_err());
    q.short_legs_into(&[0], &mut sc, &mut out);
    let legs_after_err = out.clone();
    let mut sc_fresh = q.scratch();
    let mut out_fresh = Vec::new();
    q.short_legs_into(&[0], &mut sc_fresh, &mut out_fresh);
    assert_eq!(legs_after_err, out_fresh);

    // 2. CausalShotV3: OOB line ID panics before mutation, and failed advance_forced rolls back.
    let mut shot = cm.shot(&[], 42);
    let caught_s = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        shot.toggle_lines(&[0, 999_999]);
    }));
    assert!(caught_s.is_err());
    // Shot should still be noiseless: detector 0 MUST be 0, forcing 1 must fail and roll back.
    assert!(shot.advance_forced(1, |_| true).is_err());
    assert_eq!(shot.revealed_len(), 0);
    // Now forcing the valid outcome [false] must succeed and satisfy the exact law.
    shot.advance_forced(1, |_| false).unwrap();
    assert_eq!(shot.revealed_len(), 1);
    let probs = shot
        .observables_target_probabilities(&[
            vec![false, false],
            vec![true, false],
            vec![false, true],
            vec![true, true],
        ])
        .unwrap();
    assert!((probs[0] - 1.0).abs() < 1e-12);
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    shot.finish().unwrap();
    shot.check_against_law().unwrap();

    // 3. Repeated observables_target_probabilities on nontrivial noisy shot sums to 1.0
    //    and agrees across calls (verifying zero-clone truncate_rows rollback).
    let mut pos = xtim_rs::rng::block_pos(77, xtim_rs::rng::TAG_NOISE, 0);
    let mut noise = Vec::new();
    for i in 0..20u64 {
        cm.sample_noise(&mut pos, &mut noise);
        shot.restart(&noise, 77 + i);
        shot.advance(cm.f.d).unwrap();
        let targets = [
            vec![false, false],
            vec![true, false],
            vec![false, true],
            vec![true, true],
        ];
        let p1 = shot.observables_target_probabilities(&targets).unwrap();
        let p2 = shot.observables_target_probabilities(&targets).unwrap();
        assert_eq!(p1, p2);
        assert!((p1.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        // observables_target_probabilities does not spend the shot, so finish + check_against_law works.
        shot.finish().unwrap();
        shot.check_against_law().unwrap();
        // Verify observables_zero_probability matches p1[0] on a fresh restart (same seed -> same detector outcomes).
        shot.restart(&noise, 77 + i);
        shot.advance(cm.f.d).unwrap();
        let p0 = shot.observables_zero_probability().unwrap();
        assert!((p0 - p1[0]).abs() < 1e-12);
        assert!(shot.finish().is_err());
    }
}

#[test]
fn sampler_v3_sample_ps_exact_across_backends_and_threads() {
    let model = compile_stim_to_xdem3(PURE_CCZ_CIRCUIT, CompileV3Options::default())
        .unwrap()
        .model;
    let mask = vec![1u8; model.d];
    let n = 20_000usize;
    let mut rates = Vec::new();
    for backend in [Backend::Flat, Backend::Bitsliced, Backend::Sparse] {
        let mut s = SamplerV3::with_shots(&model, backend, n as u64).unwrap();
        let p1 = s.sample_ps(n, 31415, 1, &mask).unwrap();
        let p4 = s.sample_ps(n, 31415, 4, &mask).unwrap();
        assert_eq!(p1.passed, p4.passed);
        assert_eq!(p1.early, p4.early);
        assert_eq!(p1.dets, p4.dets);
        assert_eq!(p1.obs, p4.obs);
        assert!(p1.dets.iter().all(|&b| b == 0));
        rates.push(p1.passed as f64 / n as f64);
    }
    for r in &rates {
        assert!((r - rates[0]).abs() < 0.02, "rate mismatch: {rates:?}");
    }
}

#[test]
fn mwpm_live_edge_edits_pair_path_and_prep_once() {
    // Chain: B --10-- 0 --10-- 1 --10-- 2 --10-- B
    let g = SparseMwpmGraph::from_edges(
        3,
        &[
            (0, BOUNDARY, 10), // eid 0
            (0, 1, 10),        // eid 1
            (1, 2, 10),        // eid 2
            (2, BOUNDARY, 10), // eid 3
        ],
    )
    .unwrap();
    let mut sc = SparseMwpmScratch::default();
    let mut edges = Vec::new();
    let mut pairs = Vec::new();

    // Initially, dist_to_boundary(1) == 20, decode_edges([0, 2]) has weight 20.
    assert_eq!(g.dist_to_boundary(1), Some(20));
    let w0 = g.decode_edges(&[0, 2], &mut sc, &mut edges).unwrap();
    assert_eq!(w0, 20);

    // Lower interior edges (0-1 and 1-2) to weight 1 each -> matching 0-2 costs 2,
    // and dist_to_boundary(1) drops to 11.
    g.set_edge(1, 1);
    g.set_edge(2, 1);
    assert_eq!(g.dist_to_boundary(1), Some(11));
    let w_live = g.decode_edges(&[0, 2], &mut sc, &mut edges).unwrap();
    assert_eq!(w_live, 2);
    assert_eq!(edges.len(), 2);
    let wp_live = g.decode_pairs(&[0, 2], &mut sc, &mut pairs).unwrap();
    assert_eq!(wp_live, 2);

    // Restoring original weights returns to exact initial distances and solutions.
    g.set_edge(1, 10);
    g.set_edge(2, 10);
    assert_eq!(g.dist_to_boundary(1), Some(20));
    let w_restored = g.decode_edges(&[0, 2], &mut sc, &mut edges).unwrap();
    assert_eq!(w_restored, 20);

    // pair_path rejects out-of-range vertices cleanly instead of panicking.
    let mut path = Vec::new();
    assert!(g.pair_path(99, 0, &mut sc, &mut path).is_err());
    assert!(g.pair_path(0, 99, &mut sc, &mut path).is_err());

    // run_logged must call Prep::prep at most once per vertex even on an odd-cycle blossom.
    let tri = SparseMwpmGraph::from_edges(
        4,
        &[
            (0, 1, 2),
            (1, 2, 2),
            (2, 0, 2),
            (2, 3, 4),
            (3, BOUNDARY, 10),
        ],
    )
    .unwrap();
    struct CountPrep(RefCell<Vec<u32>>);
    impl Prep for CountPrep {
        fn prep(&self, v: u32, _g: &SparseMwpmGraph) {
            self.0.borrow_mut()[v as usize] += 1;
        }
    }
    let prep = CountPrep(RefCell::new(vec![0; 4]));
    let mut tsc = SparseMwpmScratch::default();
    let mut out = Vec::new();
    let _w = tri.run_logged(&[0, 1, 2, 3], &prep, &mut tsc, &mut out).unwrap();
    for (v, &cnt) in prep.0.borrow().iter().enumerate() {
        assert!(cnt <= 1, "vertex {v} had prep called {cnt} times");
    }
}
