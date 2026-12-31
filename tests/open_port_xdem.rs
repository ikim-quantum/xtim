//! Open-port `xdem 2` verification suite: every instrument is checked against an independent dense
//! statevector / Choi oracle (own stim-subset interpreter, exhaustive branching over noise alternatives
//! and measurement outcomes, no use of the library's compiler, gates or instrument code).

use std::collections::BTreeMap;

use xtim_rs::open_port::verify::{
    circuit_matrix, exact_choi, kraus_branches, CMatrix, LogicalBranchInstrument,
};
use xtim_rs::open_port::{
    compile_open_port, compile_open_port_traced, emit_v2, parse_v2, Basis, BitMask, CodeBlock, Contract,
    Correction, Cx, FaultSite, GadgetOutcome, LPauli, LogicalCircuit, LogicalState, OpenPortGadget,
    OpenPortModel, OpenPortSpec, OutcomeKey, Runner, ShotRng, XdemFile2,
};

const TOL: f64 = 1e-12;

// =====================================================================================
// Independent dense oracle
// =====================================================================================

mod dense {
    use super::*;

    #[derive(Clone, Debug)]
    pub enum Op {
        G1(&'static str, usize),
        G2(&'static str, usize, usize),
        Ccz(usize, usize, usize),
        /// Noise: alternatives (prob, Pauli product [(basis, qubit)]).
        Noise(Vec<(f64, Vec<(char, usize)>)>),
        /// Measure a Pauli product (recorded).
        Mpp(Vec<(char, usize)>),
        /// Reset to |0> (unrecorded).
        Reset(usize),
        Detector(Vec<usize>), // record offsets k (rec[-k])
    }

    fn paulis1(p: f64) -> Vec<(f64, Vec<(char, usize)>)> {
        vec![(p, vec![])]
    }

    pub fn parse(text: &str) -> Vec<Op> {
        let mut ops = Vec::new();
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap().trim();
            if line.is_empty() {
                continue;
            }
            let (head, rest) = match line.find(char::is_whitespace) {
                Some(i) => (&line[..i], line[i..].trim()),
                None => (line, ""),
            };
            let (name, arg) = match head.find('(') {
                Some(i) => (&head[..i], head[i + 1..head.len() - 1].parse::<f64>().unwrap()),
                None => (head, 0.0),
            };
            let toks: Vec<&str> = rest.split_whitespace().collect();
            let q = |t: &str| t.parse::<usize>().unwrap();
            match name {
                "TICK" => {}
                "H" | "S" | "S_DAG" | "X" | "Y" | "Z" | "T" | "T_DAG" | "SQRT_X" | "SQRT_X_DAG" => {
                    let nm: &'static str = match name {
                        "H" => "H",
                        "S" => "S",
                        "S_DAG" => "S_DAG",
                        "X" => "X",
                        "Y" => "Y",
                        "Z" => "Z",
                        "T" => "T",
                        "T_DAG" => "T_DAG",
                        "SQRT_X" => "SQRT_X",
                        _ => "SQRT_X_DAG",
                    };
                    for t in toks {
                        ops.push(Op::G1(nm, q(t)));
                    }
                }
                "CX" | "CNOT" | "CZ" | "CS" | "CS_DAG" | "SWAP" => {
                    let nm: &'static str = match name {
                        "CX" | "CNOT" => "CX",
                        "CZ" => "CZ",
                        "CS" => "CS",
                        "CS_DAG" => "CS_DAG",
                        _ => "SWAP",
                    };
                    for p in toks.chunks(2) {
                        ops.push(Op::G2(nm, q(p[0]), q(p[1])));
                    }
                }
                "CCZ" => {
                    for p in toks.chunks(3) {
                        ops.push(Op::Ccz(q(p[0]), q(p[1]), q(p[2])));
                    }
                }
                "M" | "MZ" | "MX" | "MY" => {
                    let b = match name {
                        "MX" => 'X',
                        "MY" => 'Y',
                        _ => 'Z',
                    };
                    for t in toks {
                        ops.push(Op::Mpp(vec![(b, q(t))]));
                    }
                }
                "MPP" => {
                    for prod in toks {
                        let terms = prod
                            .split('*')
                            .map(|s| (s.chars().next().unwrap(), q(&s[1..])))
                            .collect();
                        ops.push(Op::Mpp(terms));
                    }
                }
                "R" => {
                    for t in toks {
                        ops.push(Op::Reset(q(t)));
                    }
                }
                "X_ERROR" | "Y_ERROR" | "Z_ERROR" => {
                    let b = name.chars().next().unwrap();
                    for t in toks {
                        let mut alts = paulis1(1.0 - arg);
                        alts.push((arg, vec![(b, q(t))]));
                        ops.push(Op::Noise(alts));
                    }
                }
                "DEPOLARIZE1" => {
                    for t in toks {
                        let mut alts = paulis1(1.0 - arg);
                        for b in ['X', 'Y', 'Z'] {
                            alts.push((arg / 3.0, vec![(b, q(t))]));
                        }
                        ops.push(Op::Noise(alts));
                    }
                }
                "DEPOLARIZE2" => {
                    for p in toks.chunks(2) {
                        let mut alts = paulis1(1.0 - arg);
                        for b1 in ['I', 'X', 'Y', 'Z'] {
                            for b2 in ['I', 'X', 'Y', 'Z'] {
                                if b1 == 'I' && b2 == 'I' {
                                    continue;
                                }
                                let mut v = Vec::new();
                                if b1 != 'I' {
                                    v.push((b1, q(p[0])));
                                }
                                if b2 != 'I' {
                                    v.push((b2, q(p[1])));
                                }
                                alts.push((arg / 15.0, v));
                            }
                        }
                        ops.push(Op::Noise(alts));
                    }
                }
                "E" | "CORRELATED_ERROR" => {
                    let v = toks
                        .iter()
                        .map(|s| (s.chars().next().unwrap(), q(&s[1..])))
                        .collect();
                    ops.push(Op::Noise(vec![(1.0 - arg, vec![]), (arg, v)]));
                }
                "DETECTOR" => {
                    let ks = toks
                        .iter()
                        .map(|t| t.trim_start_matches("rec[-").trim_end_matches(']').parse().unwrap())
                        .collect();
                    ops.push(Op::Detector(ks));
                }
                other => panic!("dense oracle: unsupported instruction {other}"),
            }
        }
        ops
    }

    fn c(re: f64, im: f64) -> Cx {
        Cx::new(re, im)
    }

    pub fn gate1(st: &mut [Cx], nm: &str, q: usize) {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let (a, b, cc, d) = match nm {
            "H" => (c(h, 0.), c(h, 0.), c(h, 0.), c(-h, 0.)),
            "S" => (c(1., 0.), c(0., 0.), c(0., 0.), c(0., 1.)),
            "S_DAG" => (c(1., 0.), c(0., 0.), c(0., 0.), c(0., -1.)),
            "X" => (c(0., 0.), c(1., 0.), c(1., 0.), c(0., 0.)),
            "Y" => (c(0., 0.), c(0., -1.), c(0., 1.), c(0., 0.)),
            "Z" => (c(1., 0.), c(0., 0.), c(0., 0.), c(-1., 0.)),
            "T" => (c(1., 0.), c(0., 0.), c(0., 0.), c(h, h)),
            "T_DAG" => (c(1., 0.), c(0., 0.), c(0., 0.), c(h, -h)),
            "SQRT_X" => (c(0.5, 0.5), c(0.5, -0.5), c(0.5, -0.5), c(0.5, 0.5)),
            "SQRT_X_DAG" => (c(0.5, -0.5), c(0.5, 0.5), c(0.5, 0.5), c(0.5, -0.5)),
            _ => panic!("gate1 {nm}"),
        };
        let bit = 1usize << q;
        for i in 0..st.len() {
            if i & bit == 0 {
                let (v0, v1) = (st[i], st[i | bit]);
                st[i] = a * v0 + b * v1;
                st[i | bit] = cc * v0 + d * v1;
            }
        }
    }

    pub fn gate2(st: &mut [Cx], nm: &str, p: usize, q: usize) {
        let (bp, bq) = (1usize << p, 1usize << q);
        match nm {
            "CX" => {
                for i in 0..st.len() {
                    if i & bp != 0 && i & bq == 0 {
                        st.swap(i, i | bq);
                    }
                }
            }
            "SWAP" => {
                for i in 0..st.len() {
                    if i & bp != 0 && i & bq == 0 {
                        st.swap(i, (i ^ bp) | bq);
                    }
                }
            }
            _ => {
                let ph = match nm {
                    "CZ" => c(-1., 0.),
                    "CS" => c(0., 1.),
                    "CS_DAG" => c(0., -1.),
                    _ => panic!("gate2 {nm}"),
                };
                for (i, a) in st.iter_mut().enumerate() {
                    if i & bp != 0 && i & bq != 0 {
                        *a = *a * ph;
                    }
                }
            }
        }
    }

    pub fn ccz(st: &mut [Cx], a: usize, b: usize, cq: usize) {
        let m = (1usize << a) | (1usize << b) | (1usize << cq);
        for (i, x) in st.iter_mut().enumerate() {
            if i & m == m {
                *x = -*x;
            }
        }
    }

    pub fn pauli(st: &mut [Cx], terms: &[(char, usize)]) {
        for &(b, q) in terms {
            gate1(st, &b.to_string(), q);
        }
    }

    /// `(ψ ± Pψ)/2` for Hermitian Pauli product `P` (positive, Y = Y).
    pub fn project(st: &[Cx], terms: &[(char, usize)], minus: bool) -> Vec<Cx> {
        let mut pst = st.to_vec();
        pauli(&mut pst, terms);
        st.iter()
            .zip(pst.iter())
            .map(|(&a, &b)| if minus { (a - b) * 0.5 } else { (a + b) * 0.5 })
            .collect()
    }

    pub fn norm2(st: &[Cx]) -> f64 {
        st.iter().map(|a| a.norm_sqr()).sum()
    }

    pub struct Leaf {
        pub state: Vec<Cx>, // unnormalized: norm^2 * weight = branch probability
        pub weight: f64,
        pub dets: Vec<bool>,
    }

    /// Run `ops` from `state`, branching exhaustively; `noisy = false` skips every noise alternative but
    /// the identity.
    pub fn run(ops: &[Op], state: Vec<Cx>, noisy: bool) -> Vec<Leaf> {
        let mut out = Vec::new();
        rec(ops, 0, state, 1.0, Vec::new(), Vec::new(), noisy, &mut out);
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn rec(
        ops: &[Op],
        i: usize,
        mut st: Vec<Cx>,
        w: f64,
        mut recs: Vec<bool>,
        mut dets: Vec<bool>,
        noisy: bool,
        out: &mut Vec<Leaf>,
    ) {
        let mut i = i;
        while i < ops.len() {
            match &ops[i] {
                Op::G1(nm, q) => gate1(&mut st, nm, *q),
                Op::G2(nm, p, q) => gate2(&mut st, nm, *p, *q),
                Op::Ccz(a, b, cq) => ccz(&mut st, *a, *b, *cq),
                Op::Detector(ks) => {
                    let mut v = false;
                    for &k in ks {
                        v ^= recs[recs.len() - k];
                    }
                    dets.push(v);
                }
                Op::Noise(alts) => {
                    for (ai, (p, terms)) in alts.iter().enumerate() {
                        if *p == 0.0 || (!noisy && ai > 0) {
                            continue;
                        }
                        let mut s2 = st.clone();
                        pauli(&mut s2, terms);
                        let wp = if noisy { w * p } else { w };
                        rec(ops, i + 1, s2, wp, recs.clone(), dets.clone(), noisy, out);
                    }
                    return;
                }
                Op::Mpp(terms) => {
                    for minus in [false, true] {
                        let s2 = project(&st, terms, minus);
                        if norm2(&s2) < 1e-24 {
                            continue;
                        }
                        let mut r2 = recs.clone();
                        r2.push(minus);
                        rec(ops, i + 1, s2, w, r2, dets.clone(), noisy, out);
                    }
                    return;
                }
                Op::Reset(q) => {
                    for one in [false, true] {
                        let mut s2 = project(&st, &[('Z', *q)], one);
                        if norm2(&s2) < 1e-24 {
                            continue;
                        }
                        if one {
                            gate1(&mut s2, "X", *q);
                        }
                        rec(ops, i + 1, s2, w, recs.clone(), dets.clone(), noisy, out);
                    }
                    return;
                }
            }
            i += 1;
        }
        let _ = &mut recs;
        out.push(Leaf { state: st, weight: w, dets });
    }

    /// Dense conditional Choi matrices of an open-port gadget.
    pub struct ChoiSpec<'a> {
        pub k: usize,
        pub input_qubits: &'a [usize],
        /// Noiseless circuit applied after the Bell preparation (encoder, input frame Paulis, ...).
        pub prep: &'a str,
        /// Noiseless circuit applied after `prep` in the noisy run only (an incoming physical frame;
        /// detectors stay relative to the frame-free noiseless reference).
        pub frame: &'a str,
        pub body: &'a str,
        /// Output stabilizers measured projectively (syndrome bit = `-1` outcome), with the
        /// destabilizer applied on `-1` (frame removal), then the noiseless `decoder`.
        pub stabilizers: &'a [&'a str],
        pub destabilizers: &'a [&'a str],
        pub decoder: &'a str,
        pub out_qubits: &'a [usize],
    }

    pub type Key = (Vec<bool>, u64);

    fn terms(s: &str) -> Vec<(char, usize)> {
        s.split('*')
            .map(|t| (t.chars().next().unwrap(), t[1..].parse().unwrap()))
            .collect()
    }

    pub fn num_qubits(texts: &[&str]) -> usize {
        let mut m = 0usize;
        for t in texts {
            for op in parse(t) {
                let qs: Vec<usize> = match op {
                    Op::G1(_, a) | Op::Reset(a) => vec![a],
                    Op::G2(_, a, b) => vec![a, b],
                    Op::Ccz(a, b, c) => vec![a, b, c],
                    Op::Noise(alts) => alts.iter().flat_map(|x| x.1.iter().map(|t| t.1)).collect(),
                    Op::Mpp(ts) => ts.iter().map(|t| t.1).collect(),
                    Op::Detector(_) => vec![],
                };
                for q in qs {
                    m = m.max(q + 1);
                }
            }
        }
        m
    }

    pub fn choi(spec: &ChoiSpec) -> BTreeMap<Key, CMatrix> {
        let k = spec.k;
        let mut extra: Vec<&str> = vec![spec.prep, spec.body, spec.decoder];
        let joined: Vec<String> = spec
            .stabilizers
            .iter()
            .chain(spec.destabilizers.iter())
            .map(|s| format!("MPP {s}"))
            .collect();
        for j in &joined {
            extra.push(j);
        }
        let mut nq = num_qubits(&extra);
        for &q in spec.input_qubits.iter().chain(spec.out_qubits.iter()) {
            nq = nq.max(q + 1);
        }
        let n = nq + k;
        let mut st = vec![Cx::ZERO; 1usize << n];
        st[0] = Cx::ONE;
        for j in 0..k {
            gate1(&mut st, "H", spec.input_qubits[j]);
            gate2(&mut st, "CX", spec.input_qubits[j], nq + j);
        }
        let prep = parse(spec.prep);
        let mut leaves0 = run(&prep, st, false);
        assert_eq!(leaves0.len(), 1, "prep must be deterministic and unitary");
        let st = leaves0.pop().unwrap().state;
        let body = parse(spec.body);
        // Noiseless reference detector values.
        let refs = run(&body, st.clone(), false);
        let ref_dets = refs[0].dets.clone();
        for l in &refs {
            assert_eq!(l.dets, ref_dets, "dense oracle: nondeterministic detector");
        }
        let dec = parse(spec.decoder);
        let mut out: BTreeMap<Key, CMatrix> = BTreeMap::new();
        let dim = 1usize << k;
        let mut fl = run(&parse(spec.frame), st, false);
        assert_eq!(fl.len(), 1, "frame must be unitary");
        let st = fl.pop().unwrap().state;
        for leaf in run(&body, st, true) {
            let dets: Vec<bool> = leaf.dets.iter().zip(ref_dets.iter()).map(|(a, b)| a ^ b).collect();
            // syndrome branches
            let mut branches: Vec<(Vec<Cx>, u64)> = vec![(leaf.state.clone(), 0)];
            for (i, s) in spec.stabilizers.iter().enumerate() {
                let t = terms(s);
                let mut nb = Vec::new();
                for (v, syn) in branches {
                    for minus in [false, true] {
                        let mut p = project(&v, &t, minus);
                        if norm2(&p) < 1e-30 {
                            continue;
                        }
                        if minus {
                            pauli(&mut p, &terms(spec.destabilizers[i]));
                        }
                        nb.push((p, syn | ((minus as u64) << i)));
                    }
                }
                branches = nb;
            }
            for (mut v, syn) in branches {
                let mut lv = run(&dec, std::mem::take(&mut v), false);
                assert_eq!(lv.len(), 1, "decoder must be unitary");
                let v = lv.pop().unwrap().state;
                // reduced density matrix on (out logical, refs)
                let mut keep = Vec::new();
                for &q in spec.out_qubits {
                    keep.push(q);
                }
                for j in 0..k {
                    keep.push(nq + j);
                }
                let mut kmask = 0usize;
                for &q in &keep {
                    kmask |= 1usize << q;
                }
                let j = out
                    .entry((dets.clone(), syn))
                    .or_insert_with(|| CMatrix::zeros(dim * dim));
                let mut buf = vec![Cx::ZERO; dim * dim];
                for e in 0..(1usize << n) {
                    if e & kmask != 0 {
                        continue;
                    }
                    let mut any = false;
                    for (idx, b) in buf.iter_mut().enumerate() {
                        let mut full = e;
                        for (t, &q) in keep.iter().enumerate() {
                            if (idx >> t) & 1 == 1 {
                                full |= 1usize << q;
                            }
                        }
                        *b = v[full];
                        any |= v[full] != Cx::ZERO;
                    }
                    if any {
                        j.add_outer(&buf, leaf.weight);
                    }
                }
            }
        }
        out
    }
}

// =====================================================================================
// Helpers
// =====================================================================================

fn key_of(k: &OutcomeKey, d: usize) -> dense::Key {
    ((0..d).map(|i| k.detector(i)).collect(), k.syndrome.low_u64())
}

fn instrument_choi(f: &XdemFile2, frame: u64) -> BTreeMap<dense::Key, CMatrix> {
    let d = f.core.d;
    let model = OpenPortModel::new(f.clone()).unwrap();
    exact_choi(&model, &BitMask::from_u64(frame), 1 << 20)
        .unwrap()
        .into_iter()
        .map(|(k, m)| (key_of(&k, d), m))
        .collect()
}

/// Max abs entry difference between two keyed Choi families (a missing key counts as zero).
fn choi_diff(a: &BTreeMap<dense::Key, CMatrix>, b: &BTreeMap<dense::Key, CMatrix>) -> f64 {
    let mut keys: Vec<&dense::Key> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut worst = 0.0f64;
    for key in keys {
        let diff = match (a.get(key), b.get(key)) {
            (Some(x), Some(y)) => x.max_abs_diff(y),
            (Some(x), None) | (None, Some(x)) => x.data.iter().map(|c| c.abs()).fold(0.0, f64::max),
            (None, None) => 0.0,
        };
        worst = worst.max(diff);
    }
    worst
}

fn total_trace(a: &BTreeMap<dense::Key, CMatrix>) -> f64 {
    a.values().map(|m| m.trace().re).sum()
}

fn check_roundtrip(f: &XdemFile2) {
    let t1 = emit_v2(f);
    let f2 = parse_v2(&t1).unwrap_or_else(|e| panic!("reparse failed: {e:?}\n{t1}"));
    let t2 = emit_v2(&f2);
    assert_eq!(t1, t2, "xdem 2 emit/parse is not a fixed point");
    assert_eq!(f.port, f2.port);
    assert_eq!(f.n_in, f2.n_in);
}

/// Compile a bare-port gadget, compare its exact instrument Choi family with the dense oracle.
fn bare_check(label: &str, body: &str, ideal: &str, qubits: &[usize]) -> f64 {
    let spec = OpenPortSpec::bare(body, ideal, qubits).unwrap();
    let f = compile_open_port(&spec).unwrap_or_else(|e| panic!("{label}: compile failed: {e:?}"));
    check_roundtrip(&f);
    let ji = instrument_choi(&f, 0);
    let jd = dense::choi(&dense::ChoiSpec {
        k: qubits.len(),
        input_qubits: qubits,
        prep: "",
        frame: "",
        body,
        stabilizers: &[],
        destabilizers: &[],
        decoder: "",
        out_qubits: qubits,
    });
    let diff = choi_diff(&ji, &jd);
    let tr = total_trace(&ji);
    println!(
        "[{label}] keys {} (dense {}), directions {}, max |J_inst - J_dense| = {diff:.3e}, trace {tr:.15}",
        ji.len(),
        jd.len(),
        f.port.directions.len()
    );
    assert!((tr - 1.0).abs() < 1e-12, "{label}: instrument not trace preserving ({tr})");
    assert!(diff < TOL, "{label}: Choi mismatch {diff:.3e}");
    diff
}

// =====================================================================================
// Stage 1: physical T, CS, CCZ with all X-fault patterns
// =====================================================================================

#[test]
fn stage1_physical_t_cs_ccz_x_faults() {
    let mut worst = 0.0f64;
    worst = worst.max(bare_check(
        "1/T",
        "X_ERROR(0.1) 0\nT 0\nX_ERROR(0.2) 0",
        "T 0",
        &[0],
    ));
    worst = worst.max(bare_check(
        "1/T_DAG+depol",
        "DEPOLARIZE1(0.12) 0\nT_DAG 0\nX_ERROR(0.07) 0",
        "T_DAG 0",
        &[0],
    ));
    worst = worst.max(bare_check(
        "1/CS",
        "X_ERROR(0.1) 0 1\nCS 0 1\nX_ERROR(0.15) 0 1",
        "CS 0 1",
        &[0, 1],
    ));
    worst = worst.max(bare_check(
        "1/CCZ",
        "X_ERROR(0.1) 0 1 2\nCCZ 0 1 2\nX_ERROR(0.05) 0 1 2",
        "CCZ 0 1 2",
        &[0, 1, 2],
    ));
    worst = worst.max(bare_check(
        "1/T-CS-CCZ chain",
        "X_ERROR(0.11) 0 1 2\nT 0\nCS 1 2\nCCZ 0 1 2\nX_ERROR(0.03) 2",
        "T 0 CS 1 2 CCZ 0 1 2",
        &[0, 1, 2],
    ));
    // Zero rotating faults: the body is a plain DEM (no axes), the port metadata is preserved.
    let plain = "Z_ERROR(0.1) 0\nT 0\nZ_ERROR(0.05) 0 1\nCS 0 1\nX_ERROR(0.02) 0 1\n";
    worst = worst.max(bare_check("1/plain fallback", plain, "T 0 CS 0 1", &[0, 1]));
    let f = compile_open_port(&OpenPortSpec::bare(plain, "T 0 CS 0 1", &[0, 1]).unwrap()).unwrap();
    let text = emit_v2(&f);
    println!("{text}");
    assert!(f.core.axes.is_empty() && f.port.directions.is_empty() && f.core.r == 0);
    assert!(text.starts_with("xdem 2 ") && text.contains("ideal T 0 CS 0 1"));
    println!("STAGE 1 max Choi discrepancy: {worst:.3e}");
}

// =====================================================================================
// Purified sampling: the logical port entangled with live reference qubits (2^{k + k_ref}); the
// sampled conditional states, averaged per key, converge to the exact conditional Choi matrices.
// =====================================================================================

#[test]
fn purified_sampling_matches_exact_choi() {
    let cases = [
        ("purified §8 controlled-SWAP", "CX 0 2\nH 0\nX_ERROR(0.125) 3\nCCZ 3 0 2\nH 0\nCX 0 2\nM 2\nDETECTOR rec[-1]\n".to_string(), "I", vec![0usize]),
        ("purified §3 CCZ parity |0>", "H 2\nX_ERROR(0.125) 3\nCCZ 0 2 3\nMX 2\nDETECTOR rec[-1]\n".to_string(), "I", vec![0]),
        ("purified shared gauge", format!("H 0\n{}{}", parity_block(Some(0), 3, &[1, 2], 'X', 0.3, true), parity_block(Some(0), 4, &[1, 2], 'Z', 0.35, false)), "I", vec![1, 2]),
    ];
    for (lbl, body, ideal, qs) in cases {
        let f = compile_open_port(&OpenPortSpec::bare(&body, ideal, &qs).unwrap()).unwrap();
        let k = qs.len();
        let dim = 1usize << k;
        let exact = instrument_choi(&f, 0);
        let mut g = OpenPortGadget::new(f.clone(), 4242).unwrap();
        let mut rng = ShotRng::new(99);
        let shots = 60000;
        let mut acc: BTreeMap<dense::Key, CMatrix> = BTreeMap::new();
        let logical: Vec<usize> = (0..k).collect();
        for _ in 0..shots {
            // Bell pairs: logical j = qubit j, reference j = qubit k + j.
            let mut amps = vec![Cx::ZERO; dim * dim];
            for x in 0..dim {
                amps[x + dim * x] = Cx::real(1.0 / (dim as f64).sqrt());
            }
            let mut st = LogicalState::from_amps(amps).unwrap();
            let out = g.apply(&mut st, &logical, &BitMask::ZERO, &mut rng).unwrap();
            acc.entry(key_of(&out.key, f.core.d))
                .or_insert_with(|| CMatrix::zeros(dim * dim))
                .add_outer(&st.amps, 1.0 / shots as f64);
        }
        let diff = choi_diff(&acc, &exact);
        println!("[{lbl}] 2^(k+k_ref) = {} amplitudes, {shots} shots: max |J_sampled - J_exact| = {diff:.4} (σ ≈ {:.4})", dim * dim, (1.0 / shots as f64).sqrt());
        assert!(diff < 6.0 / (shots as f64).sqrt());
    }
}

// =====================================================================================
// Format: round trip and tamper rejection
// =====================================================================================

#[test]
fn format_roundtrip_and_validation() {
    let body = "H 0\nCX 0 3\nCX 1 3\nT_DAG 3\nX_ERROR(0.1) 3\nT 3\nCX 1 3\nCX 0 3\nM 3\nDETECTOR rec[-1]\nX_ERROR(0.2) 1\nT 1\n";
    let f = compile_open_port(&OpenPortSpec::bare(body, "T 0", &[1]).unwrap()).unwrap();
    check_roundtrip(&f);
    let text = emit_v2(&f);
    println!("{text}");
    // Flip a direction label: its Bell image no longer matches.
    let dir_line = text.lines().find(|l| l.starts_with("direction ")).expect("has a direction").to_string();
    let bad = dir_line.replacen("Z0", "X0", 1);
    let tampered = text.replace(&dir_line, &bad);
    assert!(parse_v2(&tampered).is_err(), "tampered direction label must be rejected");
    // Remove the ideal line.
    let no_ideal: String = text.lines().filter(|l| !l.starts_with("ideal")).map(|l| format!("{l}\n")).collect();
    assert!(parse_v2(&no_ideal).is_err());
    // Observable count inconsistent with 2k + syndromes.
    let wrong_o = text.replacen("observables 2", "observables 3", 1);
    assert!(parse_v2(&wrong_o).is_err());
    // An xdem 1 file is not an xdem 2 file and vice versa.
    assert!(parse_v2("xdem 1 detectors 0 observables 0 gauge 0 hidden 0 tc 0\n").is_err());
    assert!(xtim_rs::xdem::parse(&text).is_err());
}

/// Streaming `parse_v2`: CRLF, missing trailing newline, comments / whitespace-only lines and tabs parse
/// to the same file; forbidden keywords and malformed lines in the bulk-copied tail after the first error
/// line report their exact source line (LF and CRLF); `emit_v2` is a fixed point for `n_in == 0`,
/// `0 < n_in < num_lines`, `n_in == num_lines`, and a target-free `input` line.
#[test]
fn parse_v2_streaming_tail_and_emit_fixed_points() {
    const T: &str = "xdem 2 detectors 2 observables 2 gauge 1 hidden 1 tc 4\nport qubits 1 contract clean_logical\n\
                     bell 0 lx L0 lz L1\nideal T 0\ndirection +Z0 gauge g0\naxis Q0 img L0 gauge g0\n\
                     axis Q1 img L0 gauge g0 hidden h0\ninput 0 D0 D1\ninput 1 D1 L1 x Q0 rot +Q0\n\
                     error(0.070000000000000007) D0 D1 L1 x Q0 rot +Q0\nerror(0.070000000000000007) D1\n";
    let fixed = |t: &str| emit_v2(&parse_v2(t).unwrap_or_else(|e| panic!("{e:?}\n{t:?}")));
    assert_eq!(fixed(T), T);
    let crlf = T.replace('\n', "\r\n");
    for v in [
        crlf.clone(),
        crlf.trim_end().to_string(),
        T.trim_end().to_string(),
        format!("# c\n\n \t \n{T}\n\t\n# end"),
        T.replace("ideal T 0", "ideal\tT \t0 "),
        T.replace("input 0 D0 D1", "input\t0\t\tD0  D1\t"),
    ] {
        assert_eq!(fixed(&v), T, "{v:?}");
    }
    let insert_after = |n: usize, line: &str| -> String {
        T.lines().enumerate().fold(String::new(), |acc, (i, l)| {
            if i + 1 == n { format!("{acc}{l}\n{line}\n") } else { format!("{acc}{l}\n") }
        })
    };
    for (line, msg) in [
        ("port qubits 1 contract clean_logical", "'port' line after the first"),
        ("bell 0 lx L0 lz L1", "'bell' line after the first"),
        ("syndrome 0 L2", "'syndrome' line after the first"),
        ("ideal I", "'ideal' line after the first"),
        ("direction +Z0 gauge g0", "'direction' line after the first"),
        (" \tinput 2 D0", "'input' line after an error line"),
        ("error(0.1) D99", "undeclared detector D99"),
        ("error(abc) D0", "bad error probability"),
        ("axis Q0 img L0 gauge g0", "axis line after the first error line"),
    ] {
        for n in [10, 11] {
            for text in [insert_after(n, line), insert_after(n, line).replace('\n', "\r\n")] {
                match parse_v2(&text) {
                    Err(xtim_rs::XtimError::XdemFile(m)) => {
                        assert!(m.contains(&format!("line {}:", n + 1)) && m.contains(msg), "{line:?} after {n}: {m}")
                    }
                    other => panic!("{line:?} after {n}: {other:?}"),
                }
            }
        }
    }
    let no_err = T.lines().filter(|l| !l.starts_with("error")).map(|l| format!("{l}\n")).collect::<String>().replace("tc 4", "tc 2");
    let f = parse_v2(&no_err).unwrap();
    assert_eq!((f.n_in, f.core.num_lines()), (2, 2));
    assert_eq!(emit_v2(&f), no_err);
    let no_in = T.replace("input 0 D0 D1", "error(0.25) D0 D1").replace("input 1 D1", "error(0.125) D1");
    assert_eq!(parse_v2(&no_in).unwrap().n_in, 0);
    assert_eq!(fixed(&no_in), no_in);
    let bare_input = T.replace("input 0 D0 D1", "input 0");
    assert_eq!(fixed(&bare_input), bare_input);
}

/// `validate_core`'s forward elimination over `(gauge, img)`: a direction reachable only as a combination
/// (`g0 = Q0 ^ Q2`, with `Q1` a gauge-dependent copy of `Q0`) gets the combined image `L0` (= Z0); a wrong
/// label, a gauge outside the span and a file without axes are rejected as `XdemFile` errors.
#[test]
fn validate_directions_through_dependent_axes() {
    const T: &str = "xdem 2 detectors 0 observables 2 gauge 3 hidden 1 tc 1\nport qubits 1 contract clean_logical\n\
                     bell 0 lx L0 lz L1\nideal I\ndirection +Z0 gauge g0\naxis Q0 img L0 L1 gauge g0 g1\n\
                     axis Q1 img L0 L1 gauge g0 g1 hidden h0\naxis Q2 img L1 gauge g1\nerror(0.25) rot +Q0\n";
    let f = parse_v2(T).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(emit_v2(&f), T);
    let refused = |t: String, msg: &str| match parse_v2(&t) {
        Err(xtim_rs::XtimError::XdemFile(m)) => assert!(m.contains(msg), "{m}"),
        other => panic!("expected XdemFile({msg}), got {other:?}"),
    };
    refused(T.replace("direction +Z0", "direction +X0"), "disagrees with its Bell image");
    refused(T.replace("direction +Z0 gauge g0", "direction +Z0 gauge g2"), "not in the span");
    let no_axes: String = T.lines().filter(|l| !l.starts_with("axis")).map(|l| format!("{l}\n")).collect();
    refused(no_axes.replace("error(0.25) rot +Q0", "error(0.25) L0"), "not in the span");
}

// =====================================================================================
// Sampled-path checks: every sampled shot's post-state is exactly one exact Kraus branch with the
// sampled key, and the sampled key frequencies match the exact Born probabilities.
// =====================================================================================

/// `Pr(key | ψ)` from a Choi matrix: `2^k Σ_{y,x,x'} ψ_x^* ψ_{x'} conj(J[(y,x'),(y,x)])`.
fn prob_from_choi(j: &CMatrix, psi: &[Cx]) -> f64 {
    let dim = psi.len();
    let mut p = Cx::ZERO;
    for y in 0..dim {
        for x in 0..dim {
            for x2 in 0..dim {
                p += psi[x].conj() * psi[x2] * j.get(y + dim * x, y + dim * x2).conj();
            }
        }
    }
    p.re * dim as f64
}

fn sampled_vs_exact(label: &str, f: &XdemFile2, psi: &[Cx], shots: usize, seed: u64) -> f64 {
    let k = f.k();
    let qubits: Vec<usize> = (0..k).collect();
    let d = f.core.d;
    let mut g = OpenPortGadget::new(f.clone(), seed).unwrap();
    let model = OpenPortModel::new(f.clone()).unwrap();
    let mut rng = ShotRng::new(seed ^ 0xABCD);
    let mut counts: BTreeMap<dense::Key, usize> = BTreeMap::new();
    let mut worst_state = 0.0f64;
    for _ in 0..shots {
        let mut st = LogicalState::from_amps(psi.to_vec()).unwrap();
        let out = g.apply(&mut st, &qubits, &BitMask::ZERO, &mut rng).unwrap();
        *counts.entry(key_of(&out.key, d)).or_insert(0) += 1;
        let c = model.compose(&out.fired);
        let mut best = 0.0f64;
        for (key, km) in kraus_branches(&model, &c).unwrap() {
            if key != out.key {
                continue;
            }
            let mut v = vec![Cx::ZERO; 1 << k];
            for (y, o) in v.iter_mut().enumerate() {
                for (x, &a) in psi.iter().enumerate() {
                    *o += km.get(y, x) * a;
                }
            }
            let n2: f64 = v.iter().map(|a| a.norm_sqr()).sum();
            if n2 < 1e-30 {
                continue;
            }
            best = best.max(st.fidelity(&v) / n2);
        }
        worst_state = worst_state.max((1.0 - best).abs());
    }
    let mut exact: BTreeMap<dense::Key, f64> = BTreeMap::new();
    for (key, j) in exact_choi(&model, &BitMask::ZERO, 1 << 20).unwrap() {
        exact.insert(key_of(&key, d), prob_from_choi(&j, psi));
    }
    let mut worst_z = 0.0f64;
    for (key, &p) in &exact {
        let n = *counts.get(key).unwrap_or(&0) as f64;
        let sd = (p * (1.0 - p) / shots as f64).sqrt().max(1e-9);
        worst_z = worst_z.max(((n / shots as f64) - p).abs() / sd);
    }
    for key in counts.keys() {
        assert!(exact.get(key).copied().unwrap_or(0.0) > 1e-15, "{label}: sampled an impossible key");
    }
    println!(
        "[{label}] sampled {shots} shots: per-shot branch-state error {worst_state:.3e}, worst key-frequency z {worst_z:.2}"
    );
    assert!(worst_state < 1e-12, "{label}: sampled post-state is not an exact branch");
    assert!(worst_z < 5.0, "{label}: sampled frequencies disagree with exact Born probabilities");
    worst_state
}

fn psi_generic(k: usize) -> Vec<Cx> {
    let dim = 1usize << k;
    let mut v: Vec<Cx> = (0..dim)
        .map(|i| Cx::new(0.3 + 0.17 * i as f64, 0.11 * (i as f64 * 1.7).sin() - 0.05))
        .collect();
    let n: f64 = v.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    for a in &mut v {
        *a = *a * (1.0 / n);
    }
    v
}

// =====================================================================================
// Stage 2: §2.1 ancilla preparations, §3 CCZ detector parity, Hadamard-conjugated §2.1
// =====================================================================================

#[test]
fn stage2_ancilla_preparations_and_ccz_parity() {
    let mut worst = 0.0f64;
    let preps = [("|0>", ""), ("|1>", "X 2\n"), ("|+>", "H 2\n")];
    let mut texts = Vec::new();
    for (nm, prep) in preps {
        let body = format!("{prep}CX 0 2\nT_DAG 2\nX_ERROR(0.125) 2\nT 2\nCX 0 2\n");
        worst = worst.max(bare_check(&format!("2.1 {nm}"), &body, "I", &[0]));
        let f = compile_open_port(&OpenPortSpec::bare(&body, "I", &[0]).unwrap()).unwrap();
        texts.push(emit_v2(&f));
        // The fired fault's channel: S^dag / S / dephasing.
        let model = OpenPortModel::new(f.clone()).unwrap();
        let br = kraus_branches(&model, &model.compose(&[0])).unwrap();
        if nm == "|+>" {
            assert_eq!(br.len(), 2, "|+> ancilla must dephase (two environment branches)");
        } else {
            assert_eq!(br.len(), 1);
            let m = &br[0].1;
            let ratio = m.get(1, 1) * m.get(0, 0).conj();
            let want = if nm == "|0>" { -1.0 } else { 1.0 }; // S^dag: -i ; S: +i
            assert!((ratio.im - want).abs() < 1e-12 && ratio.re.abs() < 1e-12, "{nm}: {ratio:?}");
        }
        let hbody = format!("H 0\n{prep}CX 0 2\nT_DAG 2\nX_ERROR(0.125) 2\nT 2\nCX 0 2\nH 0\n");
        worst = worst.max(bare_check(&format!("2.1 H-conj {nm}"), &hbody, "I", &[0]));
    }
    assert!(
        texts[0] != texts[1] && texts[1] != texts[2] && texts[0] != texts[2],
        "xdem 2 must distinguish the three preparations"
    );
    for (nm, prep) in [("|0>", ""), ("|1>", "X 4\n"), ("|+>", "H 4\n")] {
        let body = format!("H 2\n{prep}CX 4 0\nX_ERROR(0.125) 3\nCCZ 0 2 3\nCX 4 0\nMX 2\nDETECTOR rec[-1]\n");
        worst = worst.max(bare_check(&format!("3 CCZ parity {nm}"), &body, "I", &[0]));
        let f = compile_open_port(&OpenPortSpec::bare(&body, "I", &[0]).unwrap()).unwrap();
        sampled_vs_exact(&format!("3 CCZ parity {nm}"), &f, &psi_generic(1), 20000, 7);
    }
    println!("STAGE 2 max Choi discrepancy: {worst:.3e}");
}

// =====================================================================================
// Stage 3: §8 controlled-SWAP (input-dependent Clifford byproduct)
// =====================================================================================

#[test]
fn stage3_controlled_swap() {
    let body = "CX 0 2\nH 0\nX_ERROR(0.125) 3\nCCZ 3 0 2\nH 0\nCX 0 2\nM 2\nDETECTOR rec[-1]\n";
    let worst = bare_check("8 controlled-SWAP", body, "I", &[0]);
    let f = compile_open_port(&OpenPortSpec::bare(body, "I", &[0]).unwrap()).unwrap();
    // fired-fault Kraus: K_0 = |0><0|, K_1 = |0><1| (no common unitary)
    let model = OpenPortModel::new(f.clone()).unwrap();
    let br = kraus_branches(&model, &model.compose(&[0])).unwrap();
    assert_eq!(br.len(), 2);
    for (key, m) in &br {
        let d = key.detector(0) as usize;
        for y in 0..2 {
            for x in 0..2 {
                let want = (y == 0 && x == d) as u8 as f64;
                assert!((m.get(y, x).abs() - want).abs() < 1e-12, "d={d} K[{y}][{x}] = {:?}", m.get(y, x));
            }
        }
    }
    sampled_vs_exact("8 controlled-SWAP", &f, &psi_generic(1), 20000, 11);
    println!("STAGE 3 max Choi discrepancy: {worst:.3e}");
}

// =====================================================================================
// Stage 4: shared axes / overlapping gauges, exact Pauli product signs
// =====================================================================================

fn parity_block(gauge: Option<usize>, anc: usize, parity: &[usize], basis: char, p: f64, detect: bool) -> String {
    let (pre, post) = match basis {
        'X' => ("H 1 2\n", "H 1 2\n"),
        'Y' => ("S_DAG 1 2\nH 1 2\n", "H 1 2\nS 1 2\n"),
        _ => ("", ""),
    };
    let mut s = pre.to_string();
    if let Some(g) = gauge {
        s.push_str(&format!("CX {g} {anc}\n"));
    }
    for q in parity {
        s.push_str(&format!("CX {q} {anc}\n"));
    }
    s.push_str(&format!("T_DAG {anc}\nX_ERROR({p}) {anc}\nT {anc}\n"));
    for q in parity.iter().rev() {
        s.push_str(&format!("CX {q} {anc}\n"));
    }
    if let Some(g) = gauge {
        s.push_str(&format!("CX {g} {anc}\n"));
    }
    s.push_str(post);
    if detect {
        s.push_str(&format!("M {anc}\nDETECTOR rec[-1]\n"));
    }
    s
}

#[test]
fn stage4_overlapping_gauges_and_signs() {
    let mut worst = 0.0f64;
    // Z_g Z_1, Z_g Z_2, Z_g Z_1 Z_2 sharing one gauge qubit g = 0 (|+>).
    let mut body = "H 0\n".to_string();
    body.push_str(&parity_block(Some(0), 3, &[1], 'Z', 0.1, true));
    body.push_str(&parity_block(Some(0), 4, &[2], 'Z', 0.15, false));
    body.push_str(&parity_block(Some(0), 5, &[1, 2], 'Z', 0.2, true));
    worst = worst.max(bare_check("4 ZgZ1/ZgZ2/ZgZ1Z2", &body, "I", &[1, 2]));
    let f = compile_open_port(&OpenPortSpec::bare(&body, "I", &[1, 2]).unwrap()).unwrap();
    sampled_vs_exact("4 ZgZ1/ZgZ2/ZgZ1Z2", &f, &psi_generic(2), 20000, 5);

    // (X1X2)(Z1Z2) = -Y1Y2: XX, ZZ, YY parity rotations sharing the gauge.
    let mut body = "H 0\n".to_string();
    body.push_str(&parity_block(Some(0), 3, &[1, 2], 'X', 0.2, true));
    body.push_str(&parity_block(Some(0), 4, &[1, 2], 'Z', 0.25, true));
    body.push_str(&parity_block(Some(0), 5, &[1, 2], 'Y', 0.3, false));
    worst = worst.max(bare_check("4 XX/ZZ/YY shared gauge", &body, "I", &[1, 2]));
    let f = compile_open_port(&OpenPortSpec::bare(&body, "I", &[1, 2]).unwrap()).unwrap();
    sampled_vs_exact("4 XX/ZZ/YY shared gauge", &f, &psi_generic(2), 20000, 9);

    // Pure logical XX and ZZ rotations: their product direction is exactly -Y1Y2.
    let mut body2 = String::new();
    body2.push_str(&parity_block(None, 3, &[1, 2], 'X', 0.2, true));
    body2.push_str(&parity_block(None, 4, &[1, 2], 'Z', 0.25, true));
    body2.push_str(&parity_block(None, 5, &[1, 2], 'Y', 0.15, false));
    worst = worst.max(bare_check("4 XX·ZZ·YY logical", &body2, "I", &[1, 2]));
    let f = compile_open_port(&OpenPortSpec::bare(&body2, "I", &[1, 2]).unwrap()).unwrap();
    let dirs: Vec<String> = f.port.directions.iter().map(|d| d.pauli.label()).collect();
    println!("[4 XX·ZZ·YY logical] directions {dirs:?}");
    let xx = LPauli::hermitian(0b11, 0);
    let zz = LPauli::hermitian(0, 0b11);
    assert_eq!(xx.mul(&zz).label(), "-Y0*Y1");
    println!("STAGE 4 max Choi discrepancy: {worst:.3e}");
}

// =====================================================================================
// Stage 5: coherently corrected T injection with a noisy magic ancilla
// =====================================================================================

#[test]
fn stage5_corrected_t_injection() {
    let mut worst = 0.0f64;
    for (lbl, body) in [
        ("5 injection depol", "H 2\nT 2\nDEPOLARIZE1(0.1) 2\nCX 0 2\nCS 2 0\nM 2\n"),
        ("5 injection X+data", "H 2\nT 2\nX_ERROR(0.2) 2\nX_ERROR(0.05) 0\nCX 0 2\nCS 2 0\nM 2\n"),
        ("5 injection mid", "H 2\nX_ERROR(0.1) 2\nT 2\nZ_ERROR(0.07) 2\nCX 0 2\nX_ERROR(0.13) 2\nCS 2 0\nM 2\n"),
    ] {
        worst = worst.max(bare_check(lbl, body, "T 0", &[0]));
        let f = compile_open_port(&OpenPortSpec::bare(body, "T 0", &[0]).unwrap()).unwrap();
        sampled_vs_exact(lbl, &f, &psi_generic(1), 10000, 3);
    }
    println!("STAGE 5 max Choi discrepancy: {worst:.3e}");
}

// =====================================================================================
// Choi-level channel helpers (index y + d x)
// =====================================================================================

/// `E(ρ)` from a Choi matrix: `E(ρ)[y][y'] = d Σ_{x,x'} ρ[x][x'] J[(y,x),(y',x')]`.
fn channel_apply(j: &CMatrix, rho: &CMatrix) -> CMatrix {
    let d = rho.dim;
    let mut out = CMatrix::zeros(d);
    for y in 0..d {
        for y2 in 0..d {
            let mut acc = Cx::ZERO;
            for x in 0..d {
                for x2 in 0..d {
                    acc += rho.get(x, x2) * j.get(y + d * x, y2 + d * x2);
                }
            }
            out.set(y, y2, acc * d as f64);
        }
    }
    out
}

/// Choi of `E_B ∘ E_A`: `J[(y,x),(y',x')] = d Σ_{u,u'} J_A[(u,x),(u',x')] J_B[(y,u),(y',u')]`.
fn compose_choi(ja: &CMatrix, jb: &CMatrix, d: usize) -> CMatrix {
    let mut out = CMatrix::zeros(d * d);
    for x in 0..d {
        for x2 in 0..d {
            for u in 0..d {
                for u2 in 0..d {
                    let a = ja.get(u + d * x, u2 + d * x2);
                    if a == Cx::ZERO {
                        continue;
                    }
                    for y in 0..d {
                        for y2 in 0..d {
                            let v = out.get(y + d * x, y2 + d * x2) + a * jb.get(y + d * u, y2 + d * u2) * d as f64;
                            out.set(y + d * x, y2 + d * x2, v);
                        }
                    }
                }
            }
        }
    }
    out
}

fn merge_syndrome(m: BTreeMap<dense::Key, CMatrix>) -> BTreeMap<dense::Key, CMatrix> {
    let mut out: BTreeMap<dense::Key, CMatrix> = BTreeMap::new();
    for ((d, _), j) in m {
        match out.get_mut(&(d.clone(), 0)) {
            Some(acc) => acc.add_assign(&j),
            None => {
                out.insert((d, 0), j);
            }
        }
    }
    out
}

// =====================================================================================
// Codes: [[8,3,2]] (logical CCZ = T on even vertices, T^dag on odd) and the [[3,1,1]] bit-flip code
// =====================================================================================

const C832_ENC: &str = "H 7\nCX 6 0 6 2 6 4\nCX 5 0 5 1 5 4\nCX 3 0 3 1 3 2\nCX 7 0 7 1 7 2 7 3 7 4 7 5 7 6\n";
const C832_DEC: &str = "CX 7 0 7 1 7 2 7 3 7 4 7 5 7 6\nCX 3 0 3 1 3 2\nCX 5 0 5 1 5 4\nCX 6 0 6 2 6 4\nH 7\n";
const C832_IN: [usize; 3] = [6, 5, 3];
const C832_STABS: [&str; 5] = [
    "X0*X1*X2*X3*X4*X5*X6*X7",
    "Z0*Z1*Z2*Z3",
    "Z0*Z1*Z4*Z5",
    "Z0*Z2*Z4*Z6",
    "Z0*Z1*Z2*Z3*Z4*Z5*Z6*Z7",
];
const C832_DESTABS: [&str; 5] = ["Z7", "X0*X4", "X0*X2", "X0*X1", "X0*X3*X5*X6*X7"];
const C832_T: &str = "T 0 3 5 6\nT_DAG 1 2 4 7\n";
const C832_TDAG: &str = "T_DAG 0 3 5 6\nT 1 2 4 7\n";

fn c832_code(with_stabs: bool) -> CodeBlock {
    let stabs: &[&str] = if with_stabs { &C832_STABS } else { &[] };
    let destabs: &[&str] = if with_stabs { &C832_DESTABS } else { &[] };
    CodeBlock::new(
        &["X0*X2*X4*X6", "X0*X1*X4*X5", "X0*X1*X2*X3"],
        &["Z6*Z7", "Z5*Z7", "Z3*Z7"],
        stabs,
        destabs,
    )
}

fn c832_spec(body: &str, ideal: &str, contract: Contract) -> OpenPortSpec {
    OpenPortSpec {
        k: 3,
        body: body.to_string(),
        ideal: LogicalCircuit::parse(ideal, 3).unwrap(),
        input_qubits: C832_IN.to_vec(),
        input_encoder: C832_ENC.to_string(),
        input_code: None,
        input_frame: false,
        output_code: c832_code(contract == Contract::PauliFrame),
        contract,
    }
}

fn c832_dense(body: &str) -> BTreeMap<dense::Key, CMatrix> {
    dense::choi(&dense::ChoiSpec {
        k: 3,
        input_qubits: &C832_IN,
        prep: C832_ENC,
        frame: "",
        body,
        stabilizers: &C832_STABS,
        destabilizers: &C832_DESTABS,
        decoder: C832_DEC,
        out_qubits: &C832_IN,
    })
}

const REP_ENC: &str = "CX 0 1\nCX 0 2\n";
const REP_STABS: [&str; 2] = ["Z0*Z1", "Z1*Z2"];
const REP_DESTABS: [&str; 2] = ["X1*X2", "X0*X1"];

fn rep_code() -> CodeBlock {
    CodeBlock::new(&["X0*X1*X2"], &["Z0*Z1*Z2"], &REP_STABS, &REP_DESTABS)
}

// =====================================================================================
// Stage 6: encoded transversal non-Clifford gadget with complete syndrome extraction
// =====================================================================================

#[test]
fn stage6_encoded_transversal_ccz_with_syndrome_extraction() {
    let extraction: String = C832_STABS
        .iter()
        .map(|s| format!("MPP {s}\nDETECTOR rec[-1]\n"))
        .collect();
    let mut worst = 0.0f64;
    for (lbl, pre, post) in [
        ("6 X before T (3 sites)", "X_ERROR(0.06) 0 3 5\n", "Z_ERROR(0.05) 2\n"),
        ("6 depol before T", "DEPOLARIZE1(0.04) 1 6\n", "X_ERROR(0.04) 7\n"),
    ] {
        let body = format!("{pre}{C832_T}{post}{extraction}X_ERROR(0.03) 4\n");
        let spec = c832_spec(&body, "CCZ 0 1 2", Contract::PauliFrame);
        let f = compile_open_port(&spec).unwrap_or_else(|e| panic!("{lbl}: {e:?}"));
        check_roundtrip(&f);
        let ji = instrument_choi(&f, 0);
        let jd = c832_dense(&body);
        let diff = choi_diff(&ji, &jd);
        println!(
            "[{lbl}] k=3 [[8,3,2]] pauli_frame: keys {} (dense {}), directions {}, axes {}, max |ΔJ| = {diff:.3e}, trace {:.15}",
            ji.len(),
            jd.len(),
            f.port.directions.len(),
            f.core.axes.len(),
            total_trace(&ji)
        );
        assert!(diff < TOL, "{lbl}: Choi mismatch {diff:.3e}");
        worst = worst.max(diff);
        sampled_vs_exact(lbl, &f, &psi_generic(3), 4000, 21);
    }
    println!("STAGE 6 max Choi discrepancy: {worst:.3e}");
}

/// Single-fault provenance (`compile_open_port_traced`): the traced file is byte-identical to the
/// untraced one; every Pauli alternative of every body noise site (counted after `REPEAT` unrolling) and
/// every noisy readout record is listed exactly once; every error line has physical provenance and no
/// body fault is mapped to an input line.
#[test]
fn stage6b_traced_compile_provenance() {
    let extraction: String = C832_STABS
        .iter()
        .map(|s| format!("MPP(0.01) {s}\nDETECTOR rec[-1]\n"))
        .collect();
    let body = format!(
        "REPEAT 2 {{\nDEPOLARIZE1(0.01) 0 3\nDEPOLARIZE2(0.02) 1 2 4 5\n}}\n{C832_T}X_ERROR(0.03) 6 7\n{extraction}"
    );
    for frame in [false, true] {
        let mut spec = c832_spec(&body, "CCZ 0 1 2", Contract::PauliFrame);
        if frame {
            spec.input_code = Some(c832_code(true));
            spec.input_frame = true;
        }
        let plain = compile_open_port(&spec).unwrap();
        let (traced, map) = compile_open_port_traced(&spec).unwrap();
        assert_eq!(emit_v2(&traced), emit_v2(&plain), "traced compile must not change the file");
        // (site, slots, alternatives per slot) in program order after REPEAT unrolling.
        let sites = [(0usize, 2usize, 3usize), (1, 2, 15), (2, 2, 3), (3, 2, 15), (4, 2, 1)];
        let mut count: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut reads = vec![0usize; C832_STABS.len()];
        for f in &map.faults {
            match f.site {
                FaultSite::Noise { site, slot } => *count.entry((site, slot)).or_insert(0) += 1,
                FaultSite::Readout { record } => reads[record] += 1,
            }
            if let Some(l) = f.line {
                assert!(l >= traced.n_in && l < traced.core.num_lines(), "body fault mapped to line {l}");
            }
        }
        for (site, slots, alts) in sites {
            for slot in 0..slots {
                assert_eq!(count.remove(&(site, slot)), Some(alts), "site {site} slot {slot}");
            }
        }
        assert!(count.is_empty(), "unexpected traced sites {count:?}");
        assert!(reads.iter().all(|&r| r == 1), "one flip per noisy readout record: {reads:?}");
        let hit: std::collections::BTreeSet<usize> = map.faults.iter().filter_map(|f| f.line).collect();
        for l in traced.n_in..traced.core.num_lines() {
            assert!(hit.contains(&l), "error line {l} has no physical provenance");
        }
        let f = map
            .find(FaultSite::Noise { site: 3, slot: 1 }, &[('Z', 5), ('X', 4)])
            .expect("DEPOLARIZE2 alternative X4*Z5 of the second REPEAT iteration");
        assert_eq!(f.pauli.len(), 2);
        println!(
            "[stage 6b frame={frame}] lines={} (input {}), traced alternatives={}, trivial={}",
            traced.core.num_lines(),
            traced.n_in,
            map.faults.len(),
            map.faults.iter().filter(|f| f.line.is_none()).count()
        );
    }
}

// =====================================================================================
// Stage 7a: two gadgets across a Pauli-frame seam vs the monolithic dense circuit
// =====================================================================================

#[test]
fn stage7a_pauli_frame_seam() {
    let body_a = "X_ERROR(0.08) 0 1 2\nT 0\nCX 0 3\nCX 1 3\nCX 1 4\nCX 2 4\nM 3 4\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nX_ERROR(0.05) 1\nX_ERROR(0.03) 2\n";
    let body_b = "X_ERROR(0.07) 0 2\nT 0\nCX 0 1\nCX 0 2\nM 1 2\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n";
    let spec_a = OpenPortSpec {
        k: 1,
        body: body_a.to_string(),
        ideal: LogicalCircuit::parse("T 0", 1).unwrap(),
        input_qubits: vec![0],
        input_encoder: REP_ENC.to_string(),
        input_code: None,
        input_frame: false,
        output_code: rep_code(),
        contract: Contract::PauliFrame,
    };
    let spec_b = OpenPortSpec {
        k: 1,
        body: body_b.to_string(),
        ideal: LogicalCircuit::parse("T 0", 1).unwrap(),
        input_qubits: vec![0],
        input_encoder: REP_ENC.to_string(),
        input_code: Some(rep_code()),
        input_frame: true,
        output_code: CodeBlock::bare(&[0]),
        contract: Contract::CleanLogical,
    };
    let fa = compile_open_port(&spec_a).unwrap();
    let fb = compile_open_port(&spec_b).unwrap();
    check_roundtrip(&fa);
    check_roundtrip(&fb);
    assert_eq!(fb.n_in, 2);
    println!("{}", emit_v2(&fb));
    // Each gadget alone vs dense.
    let ja = instrument_choi(&fa, 0);
    let da = dense::choi(&dense::ChoiSpec {
        k: 1,
        input_qubits: &[0],
        prep: REP_ENC,
        frame: "",
        body: body_a,
        stabilizers: &REP_STABS,
        destabilizers: &REP_DESTABS,
        decoder: "CX 0 1\nCX 0 2\n",
        out_qubits: &[0],
    });
    let diff_a = choi_diff(&ja, &da);
    let mut worst = diff_a;
    for frame in 0..4u64 {
        let jb = instrument_choi(&fb, frame);
        let destab_prep: String = (0..2)
            .filter(|i| (frame >> i) & 1 == 1)
            .flat_map(|i| REP_DESTABS[i].split('*'))
            .map(|t| format!("{} {}\n", &t[..1], &t[1..]))
            .collect();
        let db = dense::choi(&dense::ChoiSpec {
            k: 1,
            input_qubits: &[0],
            prep: REP_ENC,
            frame: &destab_prep,
            body: body_b,
            stabilizers: &[],
            destabilizers: &[],
            decoder: "",
            out_qubits: &[0],
        });
        let dbf = choi_diff(&jb, &db);
        println!("[7a B frame {frame:02b}] max |ΔJ| = {dbf:.3e}");
        worst = worst.max(dbf);
    }
    // Composition across the seam: Σ_{s_A} E_B^{(s_A), d_B} ∘ E_A^{(d_A, s_A)} vs monolithic dense.
    let jb_by_frame: Vec<BTreeMap<dense::Key, CMatrix>> = (0..4).map(|fr| instrument_choi(&fb, fr)).collect();
    let mut comp: BTreeMap<dense::Key, CMatrix> = BTreeMap::new();
    for ((da_bits, sa), ja_m) in &ja {
        for ((db_bits, _), jb_m) in &jb_by_frame[*sa as usize] {
            let mut key: Vec<bool> = da_bits.clone();
            key.extend_from_slice(db_bits);
            let c = compose_choi(ja_m, jb_m, 2);
            match comp.get_mut(&(key.clone(), 0)) {
                Some(acc) => acc.add_assign(&c),
                None => {
                    comp.insert((key, 0), c);
                }
            }
        }
    }
    let mono = dense::choi(&dense::ChoiSpec {
        k: 1,
        input_qubits: &[0],
        prep: REP_ENC,
        frame: "",
        body: &format!("{body_a}{}", body_b.replace(" 3", " 5").replace(" 4", " 6")),
        stabilizers: &[],
        destabilizers: &[],
        decoder: "",
        out_qubits: &[0],
    });
    let dmono = choi_diff(&comp, &mono);
    println!(
        "[7a seam] A vs dense {diff_a:.3e}; composed A∘B over the pauli_frame seam vs monolithic dense: keys {} (dense {}), max |ΔJ| = {dmono:.3e}",
        comp.len(),
        mono.len()
    );
    assert!(diff_a < TOL && worst < TOL && dmono < TOL);

    // Runner: frame carried physically; per-shot statistics vs exact composed channel.
    let mut ga = OpenPortGadget::new(fa.clone(), 101).unwrap();
    let mut gb = OpenPortGadget::new(fb.clone(), 202).unwrap();
    let psi = psi_generic(1);
    let ideal = LogicalCircuit::parse("S 0", 1).unwrap();
    let mut target = psi.clone();
    ideal.apply(&mut target, &[0]);
    let shots = 40000;
    let mut fid_sum = 0.0;
    for s in 0..shots {
        let mut r = Runner::new(LogicalState::from_amps(psi.clone()).unwrap(), 9000 + s as u64);
        r.run(&mut ga, &[0], &mut |_| Correction::default()).unwrap();
        r.run(&mut gb, &[0], &mut |_| Correction::default()).unwrap();
        assert!(r.frame.is_zero());
        fid_sum += r.state.fidelity(&target);
    }
    let fid_mc = fid_sum / shots as f64;
    let mut rho = CMatrix::zeros(2);
    for x in 0..2 {
        for x2 in 0..2 {
            rho.set(x, x2, psi[x] * psi[x2].conj());
        }
    }
    let mut fid_exact = 0.0;
    for j in comp.values() {
        let out = channel_apply(j, &rho);
        for y in 0..2 {
            for y2 in 0..2 {
                fid_exact += (target[y].conj() * out.get(y, y2) * target[y2]).re;
            }
        }
    }
    let sd = (fid_exact * (1.0 - fid_exact) / shots as f64).sqrt().max(1e-4);
    println!("[7a runner] mean fidelity MC {fid_mc:.5} vs exact {fid_exact:.5} (z = {:.2})", (fid_mc - fid_exact) / sd);
    assert!(((fid_mc - fid_exact) / sd).abs() < 5.0);
    println!("STAGE 7a max Choi discrepancy: {:.3e}", worst.max(dmono));
}

// =====================================================================================
// Stage 7b: transversal T with an unmeasured coherent syndrome residual: refused at a pauli_frame
// seam, preserved inside one gadget, and never twirled silently
// =====================================================================================

#[test]
fn stage7b_transversal_t_seam_refusal() {
    // A alone at a pauli_frame seam: the X fault before transversal T leaves a coherent superposition
    // of output syndromes that no detector measured.
    let body_a = format!("X_ERROR(0.1) 0\n{C832_T}");
    let err = compile_open_port(&c832_spec(&body_a, "CCZ 0 1 2", Contract::PauliFrame))
        .expect_err("pauli_frame seam after transversal T must be refused");
    let msg = format!("{err:?}");
    println!("[7b refusal] {msg}");
    assert!(msg.contains("contract pauli_frame refused"), "unexpected error: {msg}");

    // Monolithic T then T^dag (coherence preserved inside one gadget).
    let body_m = format!("X_ERROR(0.1) 0\n{C832_T}X_ERROR(0.07) 3\n{C832_TDAG}");
    let fm = compile_open_port(&c832_spec(&body_m, "I", Contract::CleanLogical)).unwrap();
    check_roundtrip(&fm);
    let jm = instrument_choi(&fm, 0);
    let dm = merge_syndrome(c832_dense(&body_m));
    let diff_m = choi_diff(&jm, &dm);
    println!("[7b monolithic] keys {}, max |ΔJ| = {diff_m:.3e}", jm.len());
    assert!(diff_m < TOL);

    // Forcing the split through a clean_logical seam twirls the residual: visibly different.
    let fa = compile_open_port(&c832_spec(&body_a, "CCZ 0 1 2", Contract::CleanLogical)).unwrap();
    let body_b = format!("X_ERROR(0.07) 3\n{C832_TDAG}");
    let fb = compile_open_port(&c832_spec(&body_b, "CCZ 0 1 2", Contract::CleanLogical)).unwrap();
    let ja = instrument_choi(&fa, 0);
    let jb = instrument_choi(&fb, 0);
    let mut split = CMatrix::zeros(64);
    for a in ja.values() {
        for b in jb.values() {
            split.add_assign(&compose_choi(a, b, 8));
        }
    }
    let mut mono_total = CMatrix::zeros(64);
    for j in dm.values() {
        mono_total.add_assign(j);
    }
    let twirl_gap = split.max_abs_diff(&mono_total);
    println!("[7b twirled split] max |J_split - J_dense| = {twirl_gap:.3e} (must be visibly nonzero)");
    assert!(twirl_gap > 1e-3);
    println!("STAGE 7b max Choi discrepancy (monolithic): {diff_m:.3e}");
}

// =====================================================================================
// Density-matrix helpers (qubit j = bit j)
// =====================================================================================

fn dm_of(v: &[Cx]) -> CMatrix {
    let mut m = CMatrix::zeros(v.len());
    m.add_outer(v, 1.0);
    m
}

fn conj_by(u: &CMatrix, rho: &CMatrix) -> CMatrix {
    u.mul(rho).mul(&u.adjoint())
}

fn circ(text: &str, n: usize) -> CMatrix {
    circuit_matrix(&LogicalCircuit::parse(text, n).unwrap(), n)
}

/// Projector onto `bit q = one` (Z basis) on `n` qubits.
fn proj_z(n: usize, q: usize, one: bool) -> CMatrix {
    let mut m = CMatrix::zeros(1 << n);
    for i in 0..(1usize << n) {
        if ((i >> q) & 1 == 1) == one {
            m.set(i, i, Cx::ONE);
        }
    }
    m
}

/// `ρ_low ⊗ |0..0><0..0|` on the high qubits.
fn embed_low(rho: &CMatrix, n: usize) -> CMatrix {
    let mut m = CMatrix::zeros(1 << n);
    for a in 0..rho.dim {
        for b in 0..rho.dim {
            m.set(a, b, rho.get(a, b));
        }
    }
    m
}

/// Partial trace keeping the lowest `m` qubits.
fn keep_low(rho: &CMatrix, m: usize) -> CMatrix {
    let lo = 1usize << m;
    let hi = rho.dim / lo;
    let mut out = CMatrix::zeros(lo);
    for a in 0..lo {
        for b in 0..lo {
            let mut acc = Cx::ZERO;
            for h in 0..hi {
                acc += rho.get(a + lo * h, b + lo * h);
            }
            out.set(a, b, acc);
        }
    }
    out
}

fn decoded_channel(
    choi: &BTreeMap<dense::Key, CMatrix>,
    rho: &CMatrix,
    corr: &dyn Fn(&dense::Key) -> Option<CMatrix>,
) -> CMatrix {
    let mut out = CMatrix::zeros(rho.dim);
    for (key, j) in choi {
        let mut r = channel_apply(j, rho);
        if let Some(c) = corr(key) {
            r = conj_by(&c, &r);
        }
        out.add_assign(&r);
    }
    out
}

fn bare_dense(body: &str, qubits: &[usize]) -> BTreeMap<dense::Key, CMatrix> {
    dense::choi(&dense::ChoiSpec {
        k: qubits.len(),
        input_qubits: qubits,
        prep: "",
        frame: "",
        body,
        stabilizers: &[],
        destabilizers: &[],
        decoder: "",
        out_qubits: qubits,
    })
}

// =====================================================================================
// Stage 8: alternating H/S/T synthesis (teleported T with adaptive S), depth 30..200
// =====================================================================================

struct SynthGadgets {
    h: XdemFile2,
    s: XdemFile2,
    t: XdemFile2,
}

fn synth_gadgets(p: f64, q: f64) -> (SynthGadgets, [String; 3]) {
    let bh = format!("H 0\nE({p}) X0 X2\nZ_ERROR({q}) 0\nM 2\nDETECTOR rec[-1]\n");
    let bs = format!("S 0\nE({p}) X0 X2\nZ_ERROR({q}) 0\nM 2\nDETECTOR rec[-1]\n");
    let bt = format!("H 1\nDEPOLARIZE1({q}) 1\nT 1\nCX 0 1\nE({p}) X0 X2\nM 2\nDETECTOR rec[-1]\n");
    let h = compile_open_port(&OpenPortSpec::bare(&bh, "H 0", &[0]).unwrap()).unwrap();
    let s = compile_open_port(&OpenPortSpec::bare(&bs, "S 0", &[0]).unwrap()).unwrap();
    let t = compile_open_port(&OpenPortSpec::bare(&bt, "H 1 T 1 CX 0 1", &[0, 1]).unwrap()).unwrap();
    (SynthGadgets { h, s, t }, [bh, bs, bt])
}

fn synth_gate(i: usize) -> char {
    ['H', 'T', 'S', 'T'][i % 4]
}

fn flag_x(nq: usize) -> impl Fn(&GadgetOutcome) -> Correction {
    move |o: &GadgetOutcome| Correction {
        logical: if o.key.detector(0) {
            LogicalCircuit::parse("X 0", nq).unwrap()
        } else {
            LogicalCircuit::identity()
        },
        frame_flip: BitMask::ZERO,
    }
}

/// One shot of depth-L synthesis; returns the fidelity with the ideal state.
fn synth_shot(
    gh: &mut OpenPortGadget,
    gs: &mut OpenPortGadget,
    gt: &mut OpenPortGadget,
    psi: &[Cx],
    target: &[Cx],
    depth: usize,
    seed: u64,
) -> f64 {
    let mut amps = vec![Cx::ZERO; 4];
    amps[0] = psi[0];
    amps[1] = psi[1];
    let mut r = Runner::new(LogicalState::from_amps(amps).unwrap(), seed);
    let mut dec1 = flag_x(1);
    let mut dec2 = flag_x(2);
    let sgate = LogicalCircuit::parse("S 0", 1).unwrap();
    for i in 0..depth {
        match synth_gate(i) {
            'H' => {
                r.run(gh, &[0], &mut dec1).unwrap();
            }
            'S' => {
                r.run(gs, &[0], &mut dec1).unwrap();
            }
            _ => {
                r.run(gt, &[0, 1], &mut dec2).unwrap();
                if r.measure(1, Basis::Z) {
                    r.apply(&sgate, &[0]);
                }
                r.reset(1);
            }
        }
        assert_eq!(r.state.amps.len(), 4, "live state must stay 2^k");
    }
    let mut t4 = vec![Cx::ZERO; 4];
    t4[0] = target[0];
    t4[1] = target[1];
    r.state.fidelity(&t4)
}

fn synth_target(psi: &[Cx], depth: usize) -> Vec<Cx> {
    let mut v = psi.to_vec();
    for i in 0..depth {
        let g = match synth_gate(i) {
            'H' => "H 0",
            'S' => "S 0",
            _ => "T 0",
        };
        LogicalCircuit::parse(g, 1).unwrap().apply(&mut v, &[0]);
    }
    v
}

#[test]
fn stage8_synthesis_depth_and_timing() {
    let psi = psi_generic(1);
    // Per-gadget exactness against the dense oracle (noisy gadgets).
    let (gads, bodies) = synth_gadgets(0.01, 0.006);
    let mut worst = 0.0f64;
    for (lbl, f, body, qs) in [
        ("8 H gadget", &gads.h, &bodies[0], vec![0usize]),
        ("8 S gadget", &gads.s, &bodies[1], vec![0]),
        ("8 T gadget", &gads.t, &bodies[2], vec![0, 1]),
    ] {
        let diff = choi_diff(&instrument_choi(f, 0), &bare_dense(body, &qs));
        println!("[{lbl}] max |ΔJ| = {diff:.3e}");
        assert!(diff < TOL);
        worst = worst.max(diff);
    }

    // Exact noiseless fidelity (per shot, every depth).
    let (clean, _) = synth_gadgets(0.0, 0.0);
    let mut gh = OpenPortGadget::new(clean.h.clone(), 1).unwrap();
    let mut gs = OpenPortGadget::new(clean.s.clone(), 2).unwrap();
    let mut gt = OpenPortGadget::new(clean.t.clone(), 3).unwrap();
    let mut worst_clean = 0.0f64;
    for &depth in &[30usize, 100, 200] {
        let target = synth_target(&psi, depth);
        for s in 0..50 {
            let f = synth_shot(&mut gh, &mut gs, &mut gt, &psi, &target, depth, 77 + s);
            worst_clean = worst_clean.max((1.0 - f).abs());
        }
    }
    println!("[8 noiseless] worst |1 - F| over depths 30/100/200 = {worst_clean:.3e}");
    assert!(worst_clean < 1e-12);

    // Noisy fidelity with per-gadget decoding: Monte Carlo vs exact density-matrix composition of the
    // (dense-verified) exact instruments.
    let ch = instrument_choi(&gads.h, 0);
    let cs = instrument_choi(&gads.s, 0);
    let ct = instrument_choi(&gads.t, 0);
    let x1 = circ("X 0", 1);
    let x2 = circ("X 0", 2);
    let s2 = circ("S 0", 2);
    let corr1 = |k: &dense::Key| if k.0[0] { Some(x1.clone()) } else { None };
    let corr2 = |k: &dense::Key| if k.0[0] { Some(x2.clone()) } else { None };
    let mut gh = OpenPortGadget::new(gads.h.clone(), 11).unwrap();
    let mut gs = OpenPortGadget::new(gads.s.clone(), 12).unwrap();
    let mut gt = OpenPortGadget::new(gads.t.clone(), 13).unwrap();
    let mut timing = Vec::new();
    for &depth in &[30usize, 100, 200] {
        let target = synth_target(&psi, depth);
        // exact
        let mut rho = dm_of(&psi);
        for i in 0..depth {
            rho = match synth_gate(i) {
                'H' => decoded_channel(&ch, &rho, &corr1),
                'S' => decoded_channel(&cs, &rho, &corr1),
                _ => {
                    let r4 = decoded_channel(&ct, &embed_low(&rho, 2), &corr2);
                    let r0 = conj_by(&proj_z(2, 1, false), &r4);
                    let r1 = conj_by(&s2, &conj_by(&proj_z(2, 1, true), &r4));
                    let mut acc = keep_low(&r0, 1);
                    acc.add_assign(&keep_low(&r1, 1));
                    acc
                }
            };
        }
        let mut f_exact = 0.0;
        for a in 0..2 {
            for b in 0..2 {
                f_exact += (target[a].conj() * rho.get(a, b) * target[b]).re;
            }
        }
        // Monte Carlo (timed)
        let shots = 600_000 / depth;
        let t0 = std::time::Instant::now();
        let mut fsum = 0.0;
        for s in 0..shots {
            fsum += synth_shot(&mut gh, &mut gs, &mut gt, &psi, &target, depth, 1000 + s as u64);
        }
        let el = t0.elapsed().as_secs_f64();
        let ns_per_gadget = el * 1e9 / (shots * depth) as f64;
        timing.push((depth, ns_per_gadget, el));
        let f_mc = fsum / shots as f64;
        let sd = (0.25 / shots as f64).sqrt();
        println!(
            "[8 noisy depth {depth}] F_exact = {f_exact:.6}, F_MC = {f_mc:.6} ({shots} shots, z = {:.2}); {ns_per_gadget:.0} ns/gadget, {el:.3} s total, live state 4 amplitudes",
            (f_mc - f_exact) / sd
        );
        assert!(((f_mc - f_exact) / sd).abs() < 5.0);
    }
    let mx = timing.iter().map(|t| t.1).fold(0.0, f64::max);
    let mn = timing.iter().map(|t| t.1).fold(f64::INFINITY, f64::min);
    println!("[8 timing] per-gadget ns across depths 30/100/200: max/min = {:.2}", mx / mn);
    assert!(mx / mn < 4.0, "per-gadget time must be depth-independent");
    println!("STAGE 8 max Choi discrepancy: {worst:.3e}");
}

// =====================================================================================
// Stage 9: adaptive repeat-until-success (§10.2 non-Clifford branch Kraus, V3 RUS)
// =====================================================================================

/// Kraus on the low `m` qubits from an `n`-qubit matrix with high qubits prepared in `|0..0>` and
/// measured with outcome projector `proj` (n-qubit, diagonal in the measured basis after `basis_u`).
fn branch_kraus(u: &CMatrix, m: usize, high_out: usize, basis_u: &CMatrix) -> CMatrix {
    let lo = 1usize << m;
    let w = basis_u.mul(u); // rotate measured basis to Z
    let mut k = CMatrix::zeros(lo);
    for y in 0..lo {
        for x in 0..lo {
            k.set(y, x, w.get(y + lo * high_out, x));
        }
    }
    k
}

fn kraus_choi(k: &CMatrix) -> CMatrix {
    let d = k.dim;
    let mut v = vec![Cx::ZERO; d * d];
    for x in 0..d {
        for y in 0..d {
            v[y + d * x] = k.get(y, x);
        }
    }
    let mut j = CMatrix::zeros(d * d);
    j.add_outer(&v, 1.0 / d as f64);
    j
}

#[test]
fn stage9_adaptive_rus() {
    let psi = psi_generic(1);
    let w = Cx::omega_pow(1);
    let half = |a: Cx| a * 0.5;
    let kp = {
        let mut m = CMatrix::zeros(2);
        m.set(0, 0, half(Cx::ONE + w));
        m.set(1, 1, half(Cx::ONE - w));
        m
    };
    let km = {
        let mut m = CMatrix::zeros(2);
        m.set(0, 0, half(Cx::ONE - w));
        m.set(1, 1, half(Cx::ONE + w));
        m
    };
    let explicit = LogicalBranchInstrument::from_kraus(vec![vec![kp.clone()], vec![km.clone()]]).unwrap();

    // ---- (a) §10.2: ancilla T|+>, CZ, MX on the ancilla, as an open-port gadget with a slot port.
    let body = "H 1\nT 1\nCZ 0 1\n";
    let f = compile_open_port(&OpenPortSpec::bare(body, "H 1 T 1 CZ 0 1", &[0, 1]).unwrap()).unwrap();
    let model = OpenPortModel::new(f.clone()).unwrap();
    let br = kraus_branches(&model, &model.identity_composite()).unwrap();
    assert_eq!(br.len(), 1);
    let hs = circ("H 1", 2);
    let kp_g = branch_kraus(&br[0].1, 1, 0, &hs);
    let km_g = branch_kraus(&br[0].1, 1, 1, &hs);
    let dk = kraus_choi(&kp_g)
        .max_abs_diff(&kraus_choi(&kp))
        .max(kraus_choi(&km_g).max_abs_diff(&kraus_choi(&km)));
    let effect = kp.adjoint().mul(&kp);
    println!(
        "[9 §10.2] gadget branch Kraus vs K_± = ½diag(1±e^(iπ/4), 1∓e^(iπ/4)): max Choi diff {dk:.3e}; K_+^†K_+ eigenvalues {:.6}, {:.6}",
        effect.get(0, 0).re,
        effect.get(1, 1).re
    );
    assert!(dk < TOL);
    assert!((effect.get(0, 0).re - (1.0 + 0.5f64.sqrt()) / 2.0).abs() < 1e-12);

    // RUS: repeat until '+': exact per-shot state, exact stopping-time law, both via the gadget path
    // (live state, slot measured in X) and via the explicit branch instrument.
    let mut g = OpenPortGadget::new(f.clone(), 5).unwrap();
    let max_n = 40;
    let exact_pn: Vec<f64> = (1..=max_n)
        .map(|n| {
            let mut v = psi.clone();
            for _ in 0..n - 1 {
                v = km.mul_vec(&v);
            }
            v = kp.mul_vec(&v);
            v.iter().map(|a| a.norm_sqr()).sum()
        })
        .collect();
    let shots = 40000;
    let mut hist_gadget = vec![0usize; max_n + 1];
    let mut hist_explicit = vec![0usize; max_n + 1];
    let mut worst_state = 0.0f64;
    for s in 0..shots {
        // gadget path
        let mut amps = vec![Cx::ZERO; 4];
        amps[0] = psi[0];
        amps[1] = psi[1];
        let mut r = Runner::new(LogicalState::from_amps(amps).unwrap(), 50_000 + s as u64);
        let mut n = 0usize;
        let mut exact_v = psi.clone();
        loop {
            n += 1;
            r.reset(1);
            r.run(&mut g, &[0, 1], &mut |_| Correction::default()).unwrap();
            let minus = r.measure(1, Basis::X);
            exact_v = if minus { km.mul_vec(&exact_v) } else { kp.mul_vec(&exact_v) };
            if !minus || n >= max_n {
                break;
            }
        }
        r.reset(1);
        let nrm: f64 = exact_v.iter().map(|a| a.norm_sqr()).sum::<f64>();
        let ev: Vec<Cx> = vec![exact_v[0] * (1.0 / nrm.sqrt()), exact_v[1] * (1.0 / nrm.sqrt()), Cx::ZERO, Cx::ZERO];
        worst_state = worst_state.max((1.0 - r.state.fidelity(&ev)).abs());
        hist_gadget[n.min(max_n)] += 1;
        // explicit instrument path
        let mut st = LogicalState::from_amps(psi.clone()).unwrap();
        let mut rng = ShotRng::new(90_000 + s as u64);
        let mut n2 = 0usize;
        loop {
            n2 += 1;
            if explicit.apply(&mut st, &[0], &mut rng) == 0 || n2 >= max_n {
                break;
            }
        }
        hist_explicit[n2.min(max_n)] += 1;
    }
    let mut worst_z = 0.0f64;
    for n in 1..=8 {
        let p = exact_pn[n - 1];
        let sd = (p * (1.0 - p) / shots as f64).sqrt();
        for h in [&hist_gadget, &hist_explicit] {
            worst_z = worst_z.max(((h[n] as f64 / shots as f64) - p).abs() / sd);
        }
    }
    println!(
        "[9 §10.2 RUS] P(N=1..4) exact {:.5} {:.5} {:.5} {:.5} | gadget {:.5} {:.5} {:.5} {:.5}; worst z {worst_z:.2}; per-shot state error {worst_state:.3e}",
        exact_pn[0], exact_pn[1], exact_pn[2], exact_pn[3],
        hist_gadget[1] as f64 / shots as f64,
        hist_gadget[2] as f64 / shots as f64,
        hist_gadget[3] as f64 / shots as f64,
        hist_gadget[4] as f64 / shots as f64
    );
    assert!(worst_state < 1e-12);
    assert!(worst_z < 5.0);

    // Noisy §10.2 gadget: dense-verified instrument; stopping-time law vs exact density iteration.
    let nbody = "H 1\nX_ERROR(0.05) 1\nT 1\nDEPOLARIZE1(0.04) 1\nCZ 0 1\nZ_ERROR(0.03) 0\n";
    let nf = compile_open_port(&OpenPortSpec::bare(nbody, "H 1 T 1 CZ 0 1", &[0, 1]).unwrap()).unwrap();
    let nchoi = instrument_choi(&nf, 0);
    let ndiff = choi_diff(&nchoi, &bare_dense(nbody, &[0, 1]));
    println!("[9 noisy §10.2 gadget] max |ΔJ| = {ndiff:.3e}");
    assert!(ndiff < TOL);
    let hp = hs.mul(&proj_z(2, 1, false)).mul(&hs);
    let hm = hs.mul(&proj_z(2, 1, true)).mul(&hs);
    let mut rho = dm_of(&psi);
    let mut exact_noisy = Vec::new();
    let mut rho_stop = CMatrix::zeros(2);
    for _ in 0..max_n {
        let r4 = decoded_channel(&nchoi, &embed_low(&rho, 2), &|_| None);
        let plus = keep_low(&conj_by(&hp, &r4), 1);
        exact_noisy.push(plus.trace().re);
        rho_stop.add_assign(&plus);
        rho = keep_low(&conj_by(&hm, &r4), 1);
    }
    let mut gn = OpenPortGadget::new(nf.clone(), 6).unwrap();
    let mut hist = vec![0usize; max_n + 1];
    let mut rho_mc = CMatrix::zeros(2);
    for s in 0..shots {
        let mut amps = vec![Cx::ZERO; 4];
        amps[0] = psi[0];
        amps[1] = psi[1];
        let mut r = Runner::new(LogicalState::from_amps(amps).unwrap(), 70_000 + s as u64);
        let mut n = 0usize;
        loop {
            n += 1;
            r.reset(1);
            r.run(&mut gn, &[0, 1], &mut |_| Correction::default()).unwrap();
            if !r.measure(1, Basis::X) || n >= max_n {
                break;
            }
        }
        r.reset(1);
        hist[n.min(max_n)] += 1;
        let v = vec![r.state.amps[0], r.state.amps[1]];
        rho_mc.add_outer(&v, 1.0 / shots as f64);
    }
    let mut worst_zn = 0.0f64;
    for n in 1..=8 {
        let p = exact_noisy[n - 1];
        let sd = (p * (1.0 - p) / shots as f64).sqrt();
        worst_zn = worst_zn.max(((hist[n] as f64 / shots as f64) - p).abs() / sd);
    }
    let ptot: f64 = rho_stop.trace().re;
    let mut rho_ex = rho_stop.clone();
    rho_ex.scale(Cx::real(1.0 / ptot));
    let state_gap = rho_ex.max_abs_diff(&rho_mc);
    println!(
        "[9 noisy §10.2 RUS] stopping-time worst z {worst_zn:.2}; conditional final state |ρ_MC - ρ_exact|_max = {state_gap:.4} (σ ≈ {:.4})",
        (1.0 / shots as f64).sqrt()
    );
    assert!(worst_zn < 5.0);
    assert!(state_gap < 6.0 / (shots as f64).sqrt());

    // ---- (b) V3 = (I + 2iZ)/√5 by RUS with two ancilla slots, composed of two gadgets.
    let b1 = "H 1 2\nX_ERROR(0.02) 1\nH 0\nCCZ 1 2 0\nH 0\n";
    let b2 = "S 0\nH 0\nZ_ERROR(0.02) 2\nCCZ 1 2 0\nH 0\nH 1 2\n";
    let i1 = "H 1 H 2 H 0 CCZ 1 2 0 H 0";
    let i2 = "S 0 H 0 CCZ 1 2 0 H 0 H 1 H 2";
    let mut worst_v3 = 0.0f64;
    for (lbl, body, ideal) in [("9 V3 gadget 1", b1, i1), ("9 V3 gadget 2", b2, i2)] {
        let fv = compile_open_port(&OpenPortSpec::bare(body, ideal, &[0, 1, 2]).unwrap()).unwrap();
        check_roundtrip(&fv);
        let d = choi_diff(&instrument_choi(&fv, 0), &bare_dense(body, &[0, 1, 2]));
        println!("[{lbl}] k=3 max |ΔJ| = {d:.3e}");
        assert!(d < TOL);
        worst_v3 = worst_v3.max(d);
    }
    // Noiseless V3 RUS: exact per-shot state and the state-independent success probability 5/8.
    let u = circ(i2, 3).mul(&circ(i1, 3));
    let kraus: Vec<CMatrix> = (0..4)
        .map(|m| branch_kraus(&u, 1, m, &CMatrix::identity(8)))
        .collect();
    let k00 = &kraus[0];
    let ratio = k00.get(1, 1) * k00.get(0, 0).conj() * (1.0 / k00.get(0, 0).norm_sqr());
    let psucc = k00.adjoint().mul(k00);
    println!(
        "[9 V3] success effect diag {:.6} {:.6} (5/8); K_00 diagonal phase ratio {:.6}{:+.6}i = (3+4i)/5, i.e. K_00 ∝ Z·V3 with V3 = (I+2iZ)/√5",
        psucc.get(0, 0).re,
        psucc.get(1, 1).re,
        ratio.re,
        ratio.im
    );
    assert!((psucc.get(0, 0).re - 0.625).abs() < 1e-12 && (psucc.get(1, 1).re - 0.625).abs() < 1e-12);
    assert!(k00.get(0, 1).abs() < 1e-12 && k00.get(1, 0).abs() < 1e-12);
    assert!((ratio.re - 0.6).abs() < 1e-12 && (ratio.im - 0.8).abs() < 1e-12);
    let fv1 = compile_open_port(&OpenPortSpec::bare("H 1 2\nH 0\nCCZ 1 2 0\nH 0\n", i1, &[0, 1, 2]).unwrap()).unwrap();
    let fv2 = compile_open_port(&OpenPortSpec::bare("S 0\nH 0\nCCZ 1 2 0\nH 0\nH 1 2\n", i2, &[0, 1, 2]).unwrap()).unwrap();
    let mut g1 = OpenPortGadget::new(fv1, 7).unwrap();
    let mut g2 = OpenPortGadget::new(fv2, 8).unwrap();
    let v3_shots = 20000;
    let mut hist_v3 = vec![0usize; 41];
    let mut worst_v3_state = 0.0f64;
    for s in 0..v3_shots {
        let mut amps = vec![Cx::ZERO; 8];
        amps[0] = psi[0];
        amps[1] = psi[1];
        let mut r = Runner::new(LogicalState::from_amps(amps).unwrap(), 300_000 + s as u64);
        let mut ev = psi.clone();
        let mut n = 0;
        loop {
            n += 1;
            r.reset(1);
            r.reset(2);
            r.run(&mut g1, &[0, 1, 2], &mut |_| Correction::default()).unwrap();
            r.run(&mut g2, &[0, 1, 2], &mut |_| Correction::default()).unwrap();
            let m1 = r.measure(1, Basis::Z) as usize;
            let m2 = r.measure(2, Basis::Z) as usize;
            let m = m1 | (m2 << 1);
            ev = kraus[m].mul_vec(&ev);
            if m == 0 || n >= 40 {
                break;
            }
        }
        r.reset(1);
        r.reset(2);
        let nrm = ev.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
        let mut e8 = vec![Cx::ZERO; 8];
        e8[0] = ev[0] * (1.0 / nrm);
        e8[1] = ev[1] * (1.0 / nrm);
        worst_v3_state = worst_v3_state.max((1.0 - r.state.fidelity(&e8)).abs());
        hist_v3[n.min(40)] += 1;
    }
    let mut worst_zv = 0.0f64;
    for n in 1..=6 {
        let p = 0.625 * 0.375f64.powi(n as i32 - 1);
        let sd = (p * (1.0 - p) / v3_shots as f64).sqrt();
        worst_zv = worst_zv.max(((hist_v3[n] as f64 / v3_shots as f64) - p).abs() / sd);
    }
    println!(
        "[9 V3 RUS] P(N=1,2,3) MC {:.4} {:.4} {:.4} vs exact 0.6250 0.2344 0.0879 (worst z {worst_zv:.2}); per-shot state error {worst_v3_state:.3e}",
        hist_v3[1] as f64 / v3_shots as f64,
        hist_v3[2] as f64 / v3_shots as f64,
        hist_v3[3] as f64 / v3_shots as f64
    );
    assert!(worst_v3_state < 1e-12);
    assert!(worst_zv < 5.0);
    println!("STAGE 9 max Choi discrepancy: {:.3e} (branch-Kraus {dk:.3e})", ndiff.max(worst_v3));
}
