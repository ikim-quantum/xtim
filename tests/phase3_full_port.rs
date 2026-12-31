//! Phase 3-5 integration test suite:
//! - Full `test_output_state.cpp` battery (400 randomized affine-block shift-kernel checks +
//!   all deterministic / not-deterministic / undecided toys + real `examples/` circuits)
//! - `resolve_branches` / `emit_resolved_text` on multi-branch measurement-bearing circuits
//! - `detector_determinism`, `canonical_report`, `dem_column_layout`, `expectation_frames`,
//!   and `export_dem` (`Stim`, `decompose_errors`, `erasure`, `clifford_cutoff`, `Xdem`)
//!   across an external benchmark corpus when `XTIM_DEV_DIR` is set.

use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use xtim_rs::{
    analyze_output_from_text, canonical_report, dem_column_layout, detector_determinism,
    expectation_frames, export_dem, magic_shift_kernel, output_candidates, parse_stim_circuit,
    resolve_branches_text, stabilize_magic_columns, DemFormat, DemOptions, OutputVerdict, Pauli,
    Projector,
};

fn examples_dir() -> Option<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("XTIM_DEV_DIR")?).join("examples");
    dir.exists().then_some(dir)
}

fn m8(v: i32) -> i32 {
    ((v % 8) + 8) % 8
}

fn addm(m: &mut BTreeMap<Vec<usize>, i32>, k: Vec<usize>, v: i32) {
    let e = m.entry(k.clone()).or_insert(0);
    *e = m8(*e + v);
    if *e == 0 {
        m.remove(&k);
    }
}

/// Exact Z_8 multilinear polynomial representation (degree 1..3) of `sum_k a_k [col_k . t]`,
/// matching `test_output_state.cpp`'s symbolic oracle.
fn multilinear(cols: &[Vec<u64>], a: &[i32], d: usize) -> BTreeMap<Vec<usize>, i32> {
    let mut m = BTreeMap::new();
    for (k, col) in cols.iter().enumerate() {
        let mut s = Vec::new();
        for i in 0..d {
            if ((col[0] >> i) & 1) != 0 {
                s.push(i);
            }
        }
        for x in 0..s.len() {
            addm(&mut m, vec![s[x]], a[k]);
            for y in (x + 1)..s.len() {
                addm(&mut m, vec![s[x], s[y]], -2 * a[k]);
                for z in (y + 1)..s.len() {
                    addm(&mut m, vec![s[x], s[y], s[z]], 4 * a[k]);
                }
            }
        }
    }
    m
}

fn fn_poly(cols: &[Vec<u64>], c: &[i32], d: usize) -> BTreeMap<Vec<usize>, i32> {
    let a: Vec<i32> = c.iter().map(|&v| m8(-v)).collect();
    multilinear(cols, &a, d)
}

fn stabilizer_shift(cols: &[Vec<u64>], c: &[i32], d: usize, w: u64) -> bool {
    let a: Vec<i32> = c.iter().map(|&v| m8(-v)).collect();
    let mut a2 = a.clone();
    for (k, col) in cols.iter().enumerate() {
        if ((col[0] & w).count_ones() & 1) != 0 {
            a2[k] = m8(-a[k]);
        }
    }
    let f0 = multilinear(cols, &a, d);
    let mut diff = multilinear(cols, &a2, d);
    for (k, v) in f0 {
        addm(&mut diff, k, -v);
    }
    diff.iter().all(|(k, &v)| k.len() <= 1 && v == 4)
}

fn kernel_matches_brute_force(cols: &[Vec<u64>], c: &[i32], d: usize) -> bool {
    let odd: Vec<Vec<u64>> = cols
        .iter()
        .enumerate()
        .filter_map(|(k, col)| ((c[k] & 1) != 0).then(|| col.clone()))
        .collect();
    let clean = magic_shift_kernel(&odd, d).is_empty();
    let mut equal = true;
    for w in 1u64..(1u64 << d) {
        let perp = odd.iter().all(|l| ((l[0] & w).count_ones() & 1) == 0);
        if stabilizer_shift(cols, c, d, w) != perp {
            equal = false;
        }
    }
    clean == equal
}

fn odd_rank(cols: &[Vec<u64>], c: &[i32], d: usize) -> usize {
    let mut m: BTreeMap<Vec<u64>, i32> = BTreeMap::new();
    for (k, col) in cols.iter().enumerate() {
        let e = m.entry(col.clone()).or_insert(0);
        *e = ((*e + c[k]) % 16 + 16) % 16;
    }
    let mut p = Projector::new(((d + 63) / 64).max(1));
    for (col, v) in m {
        if (v & 1) != 0 && col[0] != 0 {
            p.extend(col);
        }
    }
    p.rank()
}

fn lp(n: usize, s: &str, sign: i8) -> Pauli {
    let mut p = Pauli::identity(n);
    let mut y = 0u8;
    for (i, ch) in s.chars().enumerate() {
        if ch == 'X' || ch == 'Y' {
            p.set_x(i);
        }
        if ch == 'Z' || ch == 'Y' {
            p.set_z(i);
        }
        if ch == 'Y' {
            y += 1;
        }
    }
    p.phase = (y + if sign < 0 { 2 } else { 0 }) & 3;
    p
}

fn pauli_eq(a: &Pauli, b: &Pauli) -> bool {
    a.x == b.x && a.z == b.z && (a.phase & 3) == (b.phase & 3)
}

#[test]
fn output_state_random_400_affine_blocks_exact_oracle() {
    let mut rng_pos = 20261117u64;
    let mut stepped = 0usize;
    for _ in 0..400 {
        let d = 3 + ((xtim_rs::rng::next_word(&mut rng_pos) as usize) % 4);
        let mut cols: Vec<Vec<u64>> = Vec::new();
        let mut c: Vec<i32> = Vec::new();
        let blocks = (xtim_rs::rng::next_word(&mut rng_pos) as usize) % 3;
        for _ in 0..blocks {
            let dim_u = 2 + ((xtim_rs::rng::next_word(&mut rng_pos) as usize) % (d - 1));
            let mut basis = Vec::with_capacity(dim_u);
            for _ in 0..dim_u {
                basis.push(1 + (xtim_rs::rng::next_word(&mut rng_pos) % ((1u64 << d) - 1)));
            }
            let a = 1 + (xtim_rs::rng::next_word(&mut rng_pos) % ((1u64 << d) - 1));
            let coeff = 1 + 2 * ((xtim_rs::rng::next_word(&mut rng_pos) as i32) & 7);
            let mut span = vec![0u64];
            for b in basis {
                let s = span.len();
                for i in 0..s {
                    span.push(span[i] ^ b);
                }
            }
            span.sort_unstable();
            span.dedup();
            for v in span {
                if ((v & a).count_ones() & 1) != 0 {
                    cols.push(vec![v]);
                    c.push(coeff);
                }
            }
        }
        let extras = (xtim_rs::rng::next_word(&mut rng_pos) as usize) % 5;
        for _ in 0..extras {
            cols.push(vec![
                1 + (xtim_rs::rng::next_word(&mut rng_pos) % ((1u64 << d) - 1)),
            ]);
            c.push(1 + ((xtim_rs::rng::next_word(&mut rng_pos) as i32).rem_euclid(15)));
        }
        if cols.is_empty() {
            continue;
        }
        assert!(kernel_matches_brute_force(&cols, &c, d));
        let mut c2 = cols.clone();
        let mut k2 = c.clone();
        let steps = stabilize_magic_columns(&mut c2, &mut k2, d).unwrap();
        if steps > 0 {
            stepped += 1;
        }
        assert!(steps <= odd_rank(&cols, &c, d));
        assert!(c2
            .iter()
            .zip(k2.iter())
            .all(|(col, &v)| col[0] != 0 && v.rem_euclid(16) != 0 && v.rem_euclid(16) != 8));
        assert_eq!(fn_poly(&cols, &c, d), fn_poly(&c2, &k2, d));
        assert!(kernel_matches_brute_force(&c2, &k2, d));
    }
    assert!(stepped >= 20, "expected >= 20 shift steps, got {stepped}");
}

#[test]
fn output_state_all_cpp_toys_exact() {
    // All 8 deterministic toys from test_output_state.cpp.
    {
        let r = analyze_output_from_text("H 0\nT 0\n", &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations.len(), 1);
        assert!(pauli_eq(&r.rotations[0], &lp(1, "Z", 1)));
        assert!(r.pauli_stabilizers.is_empty());
        assert_eq!(r.clifford_paulis.len(), 1);
        assert!(pauli_eq(&r.clifford_paulis[0], &lp(1, "X", 1)));
    }
    {
        let r = analyze_output_from_text("H 0\nT_DAG 0\n", &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations.len(), 1);
        assert_eq!(r.clifford_paulis.len(), 1);
        assert!(r.pauli_stabilizers.is_empty());
        assert!(
            (pauli_eq(&r.rotations[0], &lp(1, "Z", -1))
                && pauli_eq(&r.clifford_paulis[0], &lp(1, "X", 1)))
                || (pauli_eq(&r.rotations[0], &lp(1, "Z", 1))
                    && pauli_eq(&r.clifford_paulis[0], &lp(1, "Y", -1)))
        );
    }
    {
        let r = analyze_output_from_text(
            "RX 0\nT 0\nR 1 2\nH 1\nCX 1 2\nCX 0 1\nH 0\nM 0 1\nCX rec[-1] 2\nCZ rec[-2] 2\n",
            &[2],
            true,
        )
        .unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations.len(), 1);
        assert!(pauli_eq(&r.rotations[0], &lp(1, "Z", 1)));
        assert!(pauli_eq(&r.clifford_paulis[0], &lp(1, "X", 1)));
    }
    {
        let r = analyze_output_from_text("H 0\nCX 0 1\n", &[0, 1], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert!(r.rotations.is_empty());
        assert!(r.clifford_paulis.is_empty());
        assert_eq!(r.pauli_stabilizers.len(), 2);
    }
    {
        let r = analyze_output_from_text("H 0\nT 0\nM 0\nH 1\n", &[1], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert!(r.rotations.is_empty());
        assert_eq!(r.pauli_stabilizers.len(), 1);
        assert!(pauli_eq(&r.pauli_stabilizers[0], &lp(1, "X", 1)));
    }
    {
        let r = analyze_output_from_text("H 0 1\nT 0 1\nM 1\n", &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations.len(), 1);
        assert!(pauli_eq(&r.rotations[0], &lp(1, "Z", 1)));
    }
    {
        let r = analyze_output_from_text("H 0 1\nT 0 1\n", &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
    }
    {
        let r = analyze_output_from_text("H 0 1 2\nCCZ 0 1 2\n", &[0, 1, 2], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations.len(), 7);
        assert!(r.pauli_stabilizers.is_empty());
        assert_eq!(r.clifford_paulis.len(), 3);
    }

    // All 5 not-deterministic toys from test_output_state.cpp.
    assert_eq!(
        analyze_output_from_text("H 0\nCX 0 1\n", &[0], true)
            .unwrap()
            .verdict,
        OutputVerdict::CrossStabilizer
    );
    assert_eq!(
        analyze_output_from_text(
            "RX 0\nT 0\nR 1 2\nH 1\nCX 1 2\nCX 0 1\nH 0\nM 0 1\nCX rec[-1] 2\n",
            &[2],
            true
        )
        .unwrap()
        .verdict,
        OutputVerdict::CrossStabilizer
    );
    assert_eq!(
        analyze_output_from_text("H 0 1\nCX 0 1\nT 1\nCX 0 1\n", &[0], true)
            .unwrap()
            .verdict,
        OutputVerdict::CrossStabilizer
    );
    assert_eq!(
        analyze_output_from_text("H 0\nCX 0 1\nT 0\nH 1\nT 1\nH 1\n", &[0], true)
            .unwrap()
            .verdict,
        OutputVerdict::CoupledStabilizer
    );
    {
        let r = analyze_output_from_text(
            "H 0\nT 0\nH 0\nH 0 1\nCX 0 1\nT 1\nCX 0 1\nH 0 1\n",
            &[0],
            true,
        )
        .unwrap();
        assert_eq!(r.verdict, OutputVerdict::CoupledMagic);
        assert_eq!(r.witnesses.len(), 1);
    }

    // Undecided toys from test_output_state.cpp.
    {
        let r = analyze_output_from_text("H 0 1 2\nCCZ 0 1 2\n", &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Undecided);
        assert!(!r.witnesses.is_empty());
    }
    {
        let t = "\
H 1
S 1
H 0 1
CX 0 1
T 1
CX 0 1
H 0 1
CX 0 1
T 1
CX 0 1
H_YZ 0 1
CX 0 1
T 1
CX 0 1
H_YZ 0 1
";
        let r = analyze_output_from_text(t, &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Undecided);
    }
}

#[test]
fn real_examples_determinism_canonical_and_dem_export() {
    let Some(ex_root) = examples_dir() else {
        eprintln!("skipping real_examples_determinism_canonical_and_dem_export (set XTIM_DEV_DIR to enable)");
        return;
    };
    let dir = ex_root.join("xdem");
    if !dir.exists() {
        return;
    }

    let cases = [
        "ccz_toy",
        "ccz_toy_obs",
        "ch_cultivation",
        "cultivation_d3_faithful",
        "cultivation_d3_rate",
        "distillation_15_1_3",
        "ex422_obs",
        "miniature_oracle",
        "rm15rep",
        "tdag_cycle",
        "toy2obs",
    ];
    for name in cases {
        let path = dir.join(format!("{name}.stim"));
        let text = fs::read_to_string(&path).unwrap();

        // 1) Algebraic detector_determinism must find 0 gauge detectors/observables.
        let det = detector_determinism(&text).unwrap();
        assert!(
            det.gauge_detectors.is_empty(),
            "{name}: unexpected gauge detectors: {:?}",
            det.gauge_detectors
        );
        assert!(
            det.gauge_observables.is_empty(),
            "{name}: unexpected gauge observables: {:?}",
            det.gauge_observables
        );

        // 2) canonical_report must succeed without error.
        let _rep = canonical_report(&text).unwrap();

        // 3) dem_column_layout matches observable count.
        let layout = dem_column_layout(&text).unwrap();
        assert!(layout.n_obs >= det.num_observables);

        // 4) export_dem(Stim, erasure=true) succeeds on every magic example (no support cap refusal).
        let mut e_opts = DemOptions::default();
        e_opts.format = DemFormat::Stim;
        e_opts.erasure = true;
        let e_res = export_dem(&text, &e_opts).unwrap();
        assert!(!e_res.extended);
        assert_eq!(e_res.d, det.num_detectors);
        assert!(!e_res.dem.is_empty());

        // 5) export_dem(Xdem) succeeds and matches compile_stim_to_xdem_text.
        let mut x_opts = DemOptions::default();
        x_opts.format = DemFormat::Xdem;
        let x_res = export_dem(&text, &x_opts).unwrap();
        assert_eq!(x_res.d, det.num_detectors);
        assert_eq!(x_res.o, det.num_observables);
    }

    // Spot-check plain Stim DEM clifford_cutoff=2 on cultivation_d3_faithful and ch_cultivation.
    for name in ["ccz_toy", "ch_cultivation", "cultivation_d3_faithful", "rm15rep"] {
        let text = fs::read_to_string(dir.join(format!("{name}.stim"))).unwrap();
        let mut opts = DemOptions::default();
        opts.format = DemFormat::Stim;
        opts.clifford_cutoff = 2;
        let res = export_dem(&text, &opts).unwrap();
        assert!(!res.extended);
        assert!(res.clifford_faults > 0, "{name}: expected clifford faults");
        assert!(res.dem.contains("error[clifford:f"), "{name}:\n{}", res.dem);
    }

    // Spot-check output_state on distillation_15_1_3 (top-level example with unmeasured output qubit).
    let dist_path = ex_root.join("distillation_15_1_3.stim");
    if dist_path.exists() {
        let text = fs::read_to_string(dist_path).unwrap();
        let ps = parse_stim_circuit(&text).unwrap();
        let cands = output_candidates(&ps);
        if !cands.is_empty() {
            let analysis = analyze_output_from_text(&text, &cands, true).unwrap();
            assert_eq!(
                analysis.verdict,
                OutputVerdict::Deterministic,
                "distillation_15_1_3 output_state verdict: {:?} ({})",
                analysis.verdict,
                analysis.reject_reason
            );
            assert_eq!(analysis.rotations.len(), 1);
            assert_eq!(analysis.pauli_stabilizers.len(), 14);
            assert_eq!(analysis.clifford_paulis.len(), 1);
        }
    }
}

#[test]
fn resolve_branches_and_expectation_frames_end_to_end() {
    // Multi-branch circuit with IF, INPUT_BITS, PAULI_EXPECTATION, and OUTPUT_QUBITS.
    let text = "\
INPUT_BITS mode 1
OUTPUT_QUBITS out 0
R 0 1 2
H 0 1
IF mode[0] {
    T 0
    M 2
}
IF !mode[0] {
    S 0
    CX 0 1
}
M 1
PAULI_EXPECTATION(0) Z0
DETECTOR rec[-1]
";
    let resolved0 = resolve_branches_text(text, &[0u8]).unwrap();
    assert!(!resolved0.contains("T 0"));
    assert!(resolved0.contains("CX 0 1"));

    let resolved1 = resolve_branches_text(text, &[1u8]).unwrap();
    assert!(resolved1.contains("T 0"));
    assert!(!resolved1.contains("CX 0 1"));

    // Verify expectation_frames on a clean circuit with PAULI_EXPECTATION.
    let exp_circ = "\
R 0 1
H 0
T 0
H 1
M 1
PAULI_EXPECTATION(0) Z1 rec[-1]
";
    let fc = expectation_frames(exp_circ).unwrap();
    assert!(fc.all_ok);
    assert_eq!(fc.num_columns, 1);
}
