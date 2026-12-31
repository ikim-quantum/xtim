//! Causal sampler vs. an independent dense-statevector oracle on a miniature twisted-check
//! memory with decoder-dependent mid-circuit X corrections.
//!
//! Data: three Bell pairs a=(0,1), b=(2,3), c=(4,5); ancilla 6.
//!   B_x = Z q Z q'                      (plain parity check)
//!   A_a = X0 X1 CZ(2,4) CZ(3,5), and cyclic   (Clifford check, measured as its controlled version)
//! An X error on one pair makes the A check of another pair act as a Pauli-twisted operator, so
//! later outcomes are random unless the error is corrected just in time.

use std::collections::{HashMap, HashSet};

use xtim_rs::{CausalModel, CompileOptions, FaultSite, PauliBasis, HANDLE_P};

#[derive(Clone, Debug)]
enum Op {
    RZ(usize),
    RX(usize),
    CX(usize, usize),
    Ccz(usize, usize, usize),
    /// Noise site: X or Z on each listed qubit.
    Noise { x: bool, qs: Vec<usize>, site: usize },
    /// Z measurement with a classical flip channel; declares a detector on its own record.
    MzDet { q: usize, record: usize },
    /// X measurement, noiseless; declares a detector on its own record.
    MxDet { q: usize },
    /// Handle: decoder-controlled X on `q`.
    Handle { q: usize, id: usize },
}

struct Program {
    ops: Vec<Op>,
    text: String,
    num_det: usize,
    /// For each handle id: how many detectors precede it.
    handle_after: Vec<usize>,
}

fn build(rounds: usize, p: f64, pm: f64) -> Program {
    build_with(rounds, p, pm, false)
}

/// `final_obs`: declare the three final noiseless B checks as observables instead of detectors.
fn build_with(rounds: usize, p: f64, pm: f64, final_obs: bool) -> Program {
    let pairs = [(0usize, 1usize), (2, 3), (4, 5)];
    let anc = 6usize;
    let mut ops = Vec::new();
    let mut t = String::new();
    let (mut site, mut record, mut det, mut hid) = (0usize, 0usize, 0usize, 0usize);
    let mut handle_after = Vec::new();
    for &(a, b) in &pairs {
        ops.push(Op::RX(a));
        ops.push(Op::RZ(b));
        ops.push(Op::CX(a, b));
        t += &format!("RX {a}\nR {b}\nCX {a} {b}\n");
    }
    let b_check = |ops: &mut Vec<Op>, t: &mut String, x: usize, noisy: bool, record: &mut usize, det: &mut usize| {
        let (q, q2) = pairs[x];
        ops.push(Op::RZ(anc));
        ops.push(Op::CX(q, anc));
        ops.push(Op::CX(q2, anc));
        ops.push(Op::MzDet { q: anc, record: if noisy { *record } else { usize::MAX } });
        *t += &format!("R {anc}\nCX {q} {anc} {q2} {anc}\n");
        *t += &if noisy { format!("M({pm}) {anc}\n") } else { format!("M {anc}\n") };
        *t += "DETECTOR rec[-1]\n";
        *record += 1;
        *det += 1;
    };
    for _ in 0..rounds {
        for x in 0..3 {
            let (q, q2) = pairs[x];
            let (u, u2) = pairs[(x + 1) % 3];
            let (v, v2) = pairs[(x + 2) % 3];
            ops.push(Op::Noise { x: true, qs: vec![q, q2], site });
            site += 1;
            ops.push(Op::Noise { x: false, qs: vec![q, q2], site });
            site += 1;
            t += &format!("X_ERROR({p}) {q} {q2}\nZ_ERROR({p}) {q} {q2}\n");
            b_check(&mut ops, &mut t, x, true, &mut record, &mut det);
            // handle
            ops.push(Op::Handle { q, id: hid });
            handle_after.push(det);
            hid += 1;
            site += 1;
            t += &format!("X_ERROR({HANDLE_P}) {q}\n");
            // A check
            ops.push(Op::RX(anc));
            ops.push(Op::CX(anc, q));
            ops.push(Op::CX(anc, q2));
            ops.push(Op::Ccz(anc, u, v));
            ops.push(Op::Ccz(anc, u2, v2));
            ops.push(Op::MxDet { q: anc });
            t += &format!("RX {anc}\nCX {anc} {q} {anc} {q2}\nCCZ {anc} {u} {v}\nCCZ {anc} {u2} {v2}\nMX {anc}\nDETECTOR rec[-1]\n");
            record += 1;
            det += 1;
        }
    }
    let det_before_final = det;
    for x in 0..3 {
        b_check(&mut ops, &mut t, x, false, &mut record, &mut det);
    }
    if final_obs {
        // rewrite the last three DETECTOR lines as observables 0..3
        for k in (0..3).rev() {
            let i = t.rfind("DETECTOR rec[-1]\n").unwrap();
            t.replace_range(i..i + "DETECTOR rec[-1]".len(), &format!("OBSERVABLE_INCLUDE({k}) rec[-1]"));
        }
        det = det_before_final;
    }
    Program { ops, text: t, num_det: det, handle_after }
}

// ---------------------------------------------------------------- dense oracle (real amplitudes)

const NQ: usize = 7;

fn apply_x(s: &mut [f64], q: usize) {
    for i in 0..s.len() {
        if i >> q & 1 == 0 {
            s.swap(i, i | 1 << q);
        }
    }
}
fn apply_z(s: &mut [f64], q: usize) {
    for (i, a) in s.iter_mut().enumerate() {
        if i >> q & 1 == 1 {
            *a = -*a;
        }
    }
}
fn apply_h(s: &mut [f64], q: usize) {
    let r = std::f64::consts::FRAC_1_SQRT_2;
    for i in 0..s.len() {
        if i >> q & 1 == 0 {
            let (a, b) = (s[i], s[i | 1 << q]);
            s[i] = r * (a + b);
            s[i | 1 << q] = r * (a - b);
        }
    }
}
fn apply_cx(s: &mut [f64], c: usize, t: usize) {
    for i in 0..s.len() {
        if i >> c & 1 == 1 && i >> t & 1 == 0 {
            s.swap(i, i | 1 << t);
        }
    }
}
fn apply_ccz(s: &mut [f64], a: usize, b: usize, c: usize) {
    for (i, x) in s.iter_mut().enumerate() {
        if i >> a & 1 == 1 && i >> b & 1 == 1 && i >> c & 1 == 1 {
            *x = -*x;
        }
    }
}
/// Project qubit `q` onto Z outcome `o`; returns the probability (state renormalised if > 0).
fn project_z(s: &mut [f64], q: usize, o: usize) -> f64 {
    let mut pr = 0.0;
    for (i, a) in s.iter_mut().enumerate() {
        if i >> q & 1 == o {
            pr += *a * *a;
        } else {
            *a = 0.0;
        }
    }
    if pr > 1e-12 {
        let n = pr.sqrt();
        for a in s.iter_mut() {
            *a /= n;
        }
    }
    pr
}
/// Reset an unentangled qubit to |0>.
fn reset(s: &mut [f64], q: usize) {
    let mut t = s.to_vec();
    let p0 = project_z(&mut t, q, 0);
    if p0 > 0.5 - 1e-9 {
        s.copy_from_slice(&t);
    } else {
        project_z(s, q, 1);
        apply_x(s, q);
    }
}

type Decoder = fn(&[bool], usize) -> bool;

/// Exact outcome distribution for a fixed physical fault set and a deterministic decoder.
fn oracle(
    prog: &Program,
    faults: &HashSet<(usize, usize)>, // (site, slot)
    flips: &HashSet<usize>,           // records
    dec: Decoder,
    pc: usize,
    mut st: Vec<f64>,
    mut dets: Vec<bool>,
    prob: f64,
    out: &mut HashMap<u64, f64>,
) {
    let mut pc = pc;
    while pc < prog.ops.len() {
        match &prog.ops[pc] {
            Op::RZ(q) => reset(&mut st, *q),
            Op::RX(q) => {
                reset(&mut st, *q);
                apply_h(&mut st, *q);
            }
            Op::CX(c, t) => apply_cx(&mut st, *c, *t),
            Op::Ccz(a, b, c) => apply_ccz(&mut st, *a, *b, *c),
            Op::Noise { x, qs, site } => {
                for (slot, &q) in qs.iter().enumerate() {
                    if faults.contains(&(*site, slot)) {
                        if *x {
                            apply_x(&mut st, q)
                        } else {
                            apply_z(&mut st, q)
                        }
                    }
                }
            }
            Op::Handle { q, id } => {
                if dec(&dets, *id) {
                    apply_x(&mut st, *q);
                }
            }
            Op::MzDet { q, .. } | Op::MxDet { q } => {
                let (is_x, flip) = match &prog.ops[pc] {
                    Op::MxDet { .. } => (true, false),
                    Op::MzDet { record, .. } => (false, flips.contains(record)),
                    _ => unreachable!(),
                };
                if is_x {
                    apply_h(&mut st, *q);
                }
                for o in 0..2 {
                    let mut s2 = st.clone();
                    let pr = project_z(&mut s2, *q, o);
                    if pr > 1e-12 {
                        if is_x {
                            apply_h(&mut s2, *q);
                        }
                        let mut d2 = dets.clone();
                        d2.push((o == 1) ^ flip);
                        oracle(prog, faults, flips, dec, pc + 1, s2, d2, prob * pr, out);
                    }
                }
                return;
            }
        }
        pc += 1;
    }
    let mut key = 0u64;
    for (j, &b) in dets.iter().enumerate() {
        if b {
            key |= 1 << j;
        }
    }
    *out.entry(key).or_insert(0.0) += prob;
    let _ = &mut dets;
}

fn dec_none(_: &[bool], _: usize) -> bool {
    false
}
/// Correct the pair whenever its latest B check fired.
fn dec_local(d: &[bool], _: usize) -> bool {
    *d.last().unwrap()
}
/// A deliberately nonlinear rule over the whole revealed history.
fn dec_nonlinear(d: &[bool], id: usize) -> bool {
    let ones = d.iter().filter(|&&b| b).count();
    let and = d.len() >= 3 && d[d.len() - 2] && d[d.len() - 3];
    *d.last().unwrap() ^ and ^ ((ones + id) % 3 == 0)
}

fn check(dec: Decoder, seed: u64, configs: usize, fault_rate: f64) {
    let prog = build(2, 0.01, 0.02);
    let model = CausalModel::compile(&prog.text, CompileOptions::default()).expect("compile");
    assert_eq!(model.num_detectors(), prog.num_det);
    assert_eq!(model.handles.len(), prog.handle_after.len());
    for h in &model.handles {
        assert_eq!(h.basis, PauliBasis::X);
    }
    let noise: Vec<_> = model.faults.iter().filter(|f| !f.is_handle).collect();
    assert!(noise.len() >= 24 + 6, "expected every noise fault traced, got {}", noise.len());

    let mut pos = seed;
    let mut u = || {
        pos = pos.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = pos;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut rng_pos = seed ^ 0xABCD;
    let mut twisted_seen = 0usize;
    for cfg in 0..configs {
        let mut faults = HashSet::new();
        let mut flips = HashSet::new();
        let mut lines = Vec::new();
        for f in &noise {
            if u() < fault_rate {
                match f.site {
                    FaultSite::Noise { site, slot } => {
                        faults.insert((site, slot));
                    }
                    FaultSite::Readout { record } => {
                        flips.insert(record);
                    }
                }
                if let Some(l) = f.line {
                    lines.push(l as i32);
                }
            }
        }
        let mut st = vec![0.0; 1 << NQ];
        st[0] = 1.0;
        let mut exact = HashMap::new();
        oracle(&prog, &faults, &flips, dec, 0, st, Vec::new(), 1.0, &mut exact);
        let total: f64 = exact.values().sum();
        assert!((total - 1.0).abs() < 1e-9);
        if exact.len() > 1 {
            twisted_seen += 1;
        }

        let shots = 60 * exact.len().max(4);
        let mut seen: HashSet<u64> = HashSet::new();
        for _ in 0..shots {
            let mut shot = model.begin(&lines);
            let mut hist: Vec<bool> = Vec::new();
            for (id, &after) in prog.handle_after.iter().enumerate() {
                shot.advance(after, &mut rng_pos).expect("advance");
                while hist.len() < after {
                    hist.push(shot.bit(hist.len()));
                }
                if dec(&hist, id) {
                    shot.fire(&[id]).expect("fire");
                }
            }
            shot.finish(&mut rng_pos).expect("finish");
            let key = shot.revealed()[0];
            let want = exact.get(&key).copied().unwrap_or_else(|| {
                panic!("config {cfg}: sampled outcome {key:#x} has probability 0 in the oracle")
            });
            let got = 0.5f64.powi(shot.coins() as i32);
            assert!(
                (want - got).abs() < 1e-9,
                "config {cfg}: outcome {key:#x} oracle probability {want}, sampler {got}"
            );
            seen.insert(key);
        }
        assert_eq!(seen.len(), exact.len(), "config {cfg}: support not covered");
    }
    assert!(twisted_seen > configs / 10, "test too weak: only {twisted_seen} random configs");
}

#[test]
fn causal_matches_oracle_no_correction() {
    check(dec_none, 1, 150, 0.12);
}

#[test]
fn causal_matches_oracle_local_jit() {
    check(dec_local, 2, 150, 0.12);
}

#[test]
fn causal_matches_oracle_nonlinear_feedback() {
    check(dec_nonlinear, 3, 150, 0.12);
}

#[test]
fn handle_merged_with_noise_keeps_noise_probability() {
    let text = format!("R 0\nX_ERROR(0.1) 0\nX_ERROR({HANDLE_P}) 0\nM 0\nDETECTOR rec[-1]\n");
    let model = CausalModel::compile(&text, CompileOptions::default()).unwrap();
    assert_eq!(model.handles.len(), 1);
    let l = model.handles[0].line.expect("handle line");
    assert_eq!(model.file.num_lines(), 1);
    assert!((model.file.p[l] - 0.1).abs() < 1e-12, "p = {}", model.file.p[l]);
    let mut pos = 5u64;
    // noise fired, handle fired: they cancel
    let mut shot = model.begin(&[l as i32]);
    shot.fire(&[0]).unwrap();
    shot.finish(&mut pos).unwrap();
    assert!(!shot.bit(0));
    let mut shot = model.begin(&[]);
    shot.fire(&[0]).unwrap();
    shot.finish(&mut pos).unwrap();
    assert!(shot.bit(0));
}

#[test]
fn pure_handle_line_never_fires_as_noise() {
    let text = format!("R 0\nX_ERROR({HANDLE_P}) 0\nM 0\nDETECTOR rec[-1]\n");
    let model = CausalModel::compile(&text, CompileOptions::default()).unwrap();
    let l = model.handles[0].line.unwrap();
    assert_eq!(model.file.p[l], 0.0);
    let mut pos = 9u64;
    let mut noise = Vec::new();
    for _ in 0..1000 {
        model.sample_noise(&mut pos, &mut noise);
        assert!(noise.is_empty());
    }
}

#[test]
fn acausal_handle_is_reported() {
    // The handle sits before the detector; firing it after the detector is revealed must fail.
    let text = format!(
        "R 0 1\nX_ERROR({HANDLE_P}) 0\nM 0\nDETECTOR rec[-1]\nM 1\nDETECTOR rec[-1]\n"
    );
    let model = CausalModel::compile(&text, CompileOptions::default()).unwrap();
    let mut pos = 1u64;
    let mut shot = model.begin(&[]);
    shot.advance(1, &mut pos).unwrap();
    shot.fire(&[0]).unwrap();
    assert!(shot.finish(&mut pos).is_err());
}

/// The exact per-shot probability that all observables read 0 equals the oracle's conditional
/// probability given the sampled detectors.
#[test]
fn observables_zero_probability_matches_oracle() {
    for (dec, seed) in [(dec_none as Decoder, 11u64), (dec_local, 12), (dec_nonlinear, 13)] {
        let prog = build_with(2, 0.01, 0.02, true);
        let model = CausalModel::compile(&prog.text, CompileOptions::default()).expect("compile");
        let d = model.num_detectors();
        assert_eq!(d, prog.num_det);
        assert_eq!(model.num_observables(), 3);
        let noise: Vec<_> = model.faults.iter().filter(|f| !f.is_handle).collect();
        let mut pos = seed;
        let mut u = || {
            pos = pos.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = pos;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut rng_pos = seed ^ 0x55;
        let (mut fractional, mut zero, mut one) = (0, 0, 0);
        for cfg in 0..150 {
            let (mut faults, mut flips, mut lines) = (HashSet::new(), HashSet::new(), Vec::new());
            for f in &noise {
                if u() < 0.12 {
                    match f.site {
                        FaultSite::Noise { site, slot } => {
                            faults.insert((site, slot));
                        }
                        FaultSite::Readout { record } => {
                            flips.insert(record);
                        }
                    }
                    if let Some(l) = f.line {
                        lines.push(l as i32);
                    }
                }
            }
            let mut st = vec![0.0; 1 << NQ];
            st[0] = 1.0;
            let mut exact = HashMap::new();
            oracle(&prog, &faults, &flips, dec, 0, st, Vec::new(), 1.0, &mut exact);
            let mask = (1u64 << d) - 1;
            for _ in 0..40 {
                let mut shot = model.begin(&lines);
                let mut hist: Vec<bool> = Vec::new();
                for (id, &after) in prog.handle_after.iter().enumerate() {
                    shot.advance(after, &mut rng_pos).unwrap();
                    while hist.len() < after {
                        hist.push(shot.bit(hist.len()));
                    }
                    if dec(&hist, id) {
                        shot.fire(&[id]).unwrap();
                    }
                }
                shot.advance(d, &mut rng_pos).unwrap();
                let got = shot.observables_zero_probability(&mut rng_pos).unwrap();
                let dets = shot.revealed()[0] & mask;
                let total: f64 = exact.iter().filter(|(k, _)| *k & mask == dets).map(|(_, v)| v).sum();
                let pass = exact.get(&dets).copied().unwrap_or(0.0);
                assert!(total > 0.0, "config {cfg}: sampled detectors impossible in the oracle");
                assert!(
                    (got - pass / total).abs() < 1e-9,
                    "config {cfg}: pass probability {got}, oracle {}",
                    pass / total
                );
                if got == 0.0 {
                    zero += 1;
                } else if got == 1.0 {
                    one += 1;
                } else {
                    fractional += 1;
                }
            }
        }
        assert!(zero > 0 && one > 0, "test too weak: zero={zero} one={one} fractional={fractional}");
        eprintln!("pass probability: one={one} zero={zero} fractional={fractional}");
    }
}
