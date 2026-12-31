//! Comprehensive correctness stress-test suite for consolidated `xdem 3`:
//! 1. Independent 2^n complex statevector oracle (first-principles quantum mechanics,
//!    zero dependence on legacy xdem 1).
//! 2. 150-circuit randomized differential fuzzer against legacy xdem 1 covering
//!    every gate (H, S, S_DAG, CX, CZ, T, T_DAG, CS, CS_DAG, CCZ, CCX, TOFFOLI, CH),
//!    every noise channel (X/Y/Z_ERROR, DEPOLARIZE1/2, PAULI_CHANNEL_1/2, CORRELATED_ERROR,
//!    readout flips, mid-circuit feedback), exact law equality, text/bin roundtrip,
//!    single-pass lowering, bitsliced==sparse parity, scoring, and causal checks.
//! 3. Non-determinism accept/reject agreement fuzzer vs. legacy compiler.
//! 4. Large-corpus exact outcome-law equivalence vs. legacy xdem 1 (route2_T, bt27,
//!    d4_n3, bt81, surgery_d5, surgery_d7, tqd5, detect5).
//! 5. Large-r SparseElim bit-exact cross-backend & hub-tail tuning stress tests
//!    up to surgery_d13 and surgery_d7_circ.

use std::collections::HashMap;

use xtim_rs::sampler::{XdemSampler, DEFAULT_CACHE_CAP};
use xtim_rs::xdem3::causal::CausalModelV3;
use xtim_rs::xdem3::elim::{with_tuning, Tuning};
use xtim_rs::xdem3::sampler::{Backend, SamplerV3};
use xtim_rs::xdem3::scoring::ScorerV3;
use xtim_rs::xdem3::{bin, compile_stim_to_xdem3, law, lower, text, validate, xor_reduce, CompileV3Options, FactoredXdem};
use xtim_rs::{compose, law as legacy_law, CausalModel, CompileOptions, Correction, FaultSite, Law, PauliBasis};

fn read_corpus_file(env_var: &str, name: &str) -> Option<String> {
    let dir = std::path::PathBuf::from(std::env::var_os(env_var)?);
    std::fs::read_to_string(dir.join(format!("{name}.stim"))).ok()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn coin(&mut self) -> bool {
        self.next() & 1 != 0
    }
}

fn bit(w: &[u64], j: usize) -> bool {
    (w[j >> 6] >> (j & 63)) & 1 != 0
}

fn highest(w: &[u64]) -> Option<usize> {
    (0..w.len()).rev().find(|&i| w[i] != 0).map(|i| i * 64 + 63 - w[i].leading_zeros() as usize)
}

fn in_law(l: &Law, row: &[u64]) -> bool {
    let nw = l.offset.w.len();
    let mut t: Vec<u64> = (0..nw).map(|w| row.get(w).copied().unwrap_or(0) ^ l.offset.w[w]).collect();
    for c in &l.coins {
        if let Some(p) = highest(&c.w) {
            if bit(&t, p) {
                for w in 0..nw {
                    t[w] ^= c.w[w];
                }
            }
        }
    }
    t.iter().all(|&x| x == 0)
}

type FaultKey = (u8, usize, usize, Vec<(usize, u8)>);
fn key_of(site: FaultSite, pauli: &[(usize, PauliBasis)]) -> FaultKey {
    match site {
        FaultSite::Noise { site, slot } => (0, site, slot, pauli.iter().map(|&(q, b)| (q, b as u8)).collect()),
        FaultSite::Readout { record } => (1, record, 0, Vec::new()),
    }
}

fn check_pair_exact_laws(name: &str, stim: &str, n_singles: usize, n_multi: usize, max_k: usize, seed: u64) -> (FactoredXdem, xtim_rs::XdemFile) {
    let c = compile_stim_to_xdem3(stim, CompileV3Options { trace: true, ..Default::default() })
        .unwrap_or_else(|e| panic!("{name}: xdem3 compile failed: {e}"));
    let lm = CausalModel::compile(stim, CompileOptions::default())
        .unwrap_or_else(|e| panic!("{name}: legacy compile failed: {e}"));
    let mut mine: HashMap<FaultKey, Option<u32>> = HashMap::new();
    for t in &c.trace {
        mine.insert(key_of(t.site, &t.pauli), t.line);
    }
    let mut faults = Vec::with_capacity(lm.faults.len());
    for fl in &lm.faults {
        let k = key_of(fl.site, &fl.pauli);
        let m = mine.get(&k).unwrap_or_else(|| panic!("{name}: fault {k:?} missing in xdem3 trace"));
        faults.push((fl.line, *m));
    }
    assert_eq!(c.trace.len(), lm.faults.len(), "{name}: trace length mismatch");

    let ax = c.model.resolve_axes();
    let dense = law::dense_axes(&c.model, &ax);
    let mut r = Rng(seed);
    let nf = faults.len();
    let check_subset = |sub: &[usize]| {
        let mut li: Vec<i32> = Vec::new();
        let mut mi: Vec<u32> = Vec::new();
        for &f in sub {
            if let Some(l) = faults[f].0 {
                li.push(l as i32);
            }
            if let Some(l) = faults[f].1 {
                mi.push(l);
            }
        }
        let lc = compose(&lm.file, &li).unwrap();
        let ll = legacy_law(&lm.file, &lc).unwrap();
        let mc = c.model.compose_ref(&mi).unwrap();
        let ml = law::law_of(&c.model, &dense, &law::composed_dense(&c.model, &mc)).unwrap();
        assert_eq!(ll, ml, "{name}: EXACT LAW MISMATCH on physical fault subset {sub:?}");
    };
    if nf > 0 {
        // Singletons (sampled evenly across all faults)
        let step = (nf / n_singles.max(1)).max(1);
        for f in (0..nf).step_by(step).take(n_singles) {
            check_subset(&[f]);
        }
        // Multi-fault subsets
        for _ in 0..n_multi {
            let k = 1 + r.below(max_k);
            let sub: Vec<usize> = (0..k).map(|_| r.below(nf)).collect();
            check_subset(&sub);
        }
    }
    (c.model, lm.file)
}

// =================================================================================================
// 1. Independent 2^n Complex Statevector / Density-Matrix Oracle
// =================================================================================================

#[derive(Clone, Copy)]
struct C64(f64, f64);
impl C64 {
    const ZERO: C64 = C64(0.0, 0.0);
    const ONE: C64 = C64(1.0, 0.0);
    fn add(self, o: C64) -> C64 { C64(self.0 + o.0, self.1 + o.1) }
    fn sub(self, o: C64) -> C64 { C64(self.0 - o.0, self.1 - o.1) }
    fn mul(self, o: C64) -> C64 { C64(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0) }
    fn scale(self, s: f64) -> C64 { C64(self.0 * s, self.1 * s) }
    fn norm2(self) -> f64 { self.0 * self.0 + self.1 * self.1 }
}

#[allow(dead_code)]
#[derive(Clone)]
enum SvOp {
    H(usize),
    S(usize),
    Sdg(usize),
    X(usize),
    Y(usize),
    Z(usize),
    Cx(usize, usize),
    Cz(usize, usize),
    T(usize),
    Tdg(usize),
    Cs(usize, usize),
    Csdg(usize, usize),
    Ccz(usize, usize, usize),
    Ccx(usize, usize, usize),
    Ch(usize, usize),
    /// Kraus channel: list of (probability, Vec<(qubit, pauli 1=X, 2=Y, 3=Z)>), identity gets remaining mass.
    Noise(Vec<(f64, Vec<(usize, u8)>)>),
}

fn apply_pauli(sv: &mut [C64], q: usize, p: u8) {
    let bit = 1usize << q;
    match p {
        1 => {
            for s in 0..sv.len() {
                if s & bit == 0 {
                    sv.swap(s, s | bit);
                }
            }
        }
        2 => {
            for s in 0..sv.len() {
                if s & bit == 0 {
                    let a = sv[s];
                    let b = sv[s | bit];
                    // Y|0> = i|1>, Y|1> = -i|0>
                    sv[s] = C64(b.1, -b.0);
                    sv[s | bit] = C64(-a.1, a.0);
                }
            }
        }
        3 => {
            for s in 0..sv.len() {
                if s & bit != 0 {
                    sv[s] = sv[s].scale(-1.0);
                }
            }
        }
        _ => {}
    }
}

fn apply_unitary(sv: &mut [C64], op: &SvOp) {
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    match *op {
        SvOp::H(q) => {
            let b = 1usize << q;
            for s in 0..sv.len() {
                if s & b == 0 {
                    let (u, v) = (sv[s], sv[s | b]);
                    sv[s] = u.add(v).scale(inv_s2);
                    sv[s | b] = u.sub(v).scale(inv_s2);
                }
            }
        }
        SvOp::S(q) => {
            let b = 1usize << q;
            for s in 0..sv.len() {
                if s & b != 0 {
                    sv[s] = C64(-sv[s].1, sv[s].0);
                }
            }
        }
        SvOp::Sdg(q) => {
            let b = 1usize << q;
            for s in 0..sv.len() {
                if s & b != 0 {
                    sv[s] = C64(sv[s].1, -sv[s].0);
                }
            }
        }
        SvOp::X(q) => apply_pauli(sv, q, 1),
        SvOp::Y(q) => apply_pauli(sv, q, 2),
        SvOp::Z(q) => apply_pauli(sv, q, 3),
        SvOp::Cx(c, t) => {
            let (bc, bt) = (1usize << c, 1usize << t);
            for s in 0..sv.len() {
                if (s & bc != 0) && (s & bt == 0) {
                    sv.swap(s, s | bt);
                }
            }
        }
        SvOp::Cz(a, b) => {
            let m = (1usize << a) | (1usize << b);
            for s in 0..sv.len() {
                if (s & m) == m {
                    sv[s] = sv[s].scale(-1.0);
                }
            }
        }
        SvOp::T(q) => {
            let b = 1usize << q;
            let ph = C64(inv_s2, inv_s2);
            for s in 0..sv.len() {
                if s & b != 0 {
                    sv[s] = sv[s].mul(ph);
                }
            }
        }
        SvOp::Tdg(q) => {
            let b = 1usize << q;
            let ph = C64(inv_s2, -inv_s2);
            for s in 0..sv.len() {
                if s & b != 0 {
                    sv[s] = sv[s].mul(ph);
                }
            }
        }
        SvOp::Cs(a, b) => {
            let m = (1usize << a) | (1usize << b);
            for s in 0..sv.len() {
                if (s & m) == m {
                    sv[s] = C64(-sv[s].1, sv[s].0);
                }
            }
        }
        SvOp::Csdg(a, b) => {
            let m = (1usize << a) | (1usize << b);
            for s in 0..sv.len() {
                if (s & m) == m {
                    sv[s] = C64(sv[s].1, -sv[s].0);
                }
            }
        }
        SvOp::Ccz(a, b, c) => {
            let m = (1usize << a) | (1usize << b) | (1usize << c);
            for s in 0..sv.len() {
                if (s & m) == m {
                    sv[s] = sv[s].scale(-1.0);
                }
            }
        }
        SvOp::Ccx(a, b, c) => {
            let mc = (1usize << a) | (1usize << b);
            let bt = 1usize << c;
            for s in 0..sv.len() {
                if (s & mc) == mc && (s & bt == 0) {
                    sv.swap(s, s | bt);
                }
            }
        }
        SvOp::Ch(c, t) => {
            let (bc, bt) = (1usize << c, 1usize << t);
            for s in 0..sv.len() {
                if (s & bc != 0) && (s & bt == 0) {
                    let (u, v) = (sv[s], sv[s | bt]);
                    sv[s] = u.add(v).scale(inv_s2);
                    sv[s | bt] = u.sub(v).scale(inv_s2);
                }
            }
        }
        SvOp::Noise(_) => unreachable!(),
    }
}

/// Exact Z-basis measurement distribution from pure statevector density-matrix mixture over all Kraus branches.
fn exact_statevector_dist(nq: usize, ops: &[SvOp], det_masks: &[usize], obs_masks: &[usize]) -> HashMap<u64, f64> {
    let mut branches: Vec<(f64, Vec<C64>)> = vec![(1.0, {
        let mut v = vec![C64::ZERO; 1 << nq];
        v[0] = C64::ONE;
        v
    })];
    for op in ops {
        match op {
            SvOp::Noise(alts) => {
                let mut next = Vec::new();
                let sum_p: f64 = alts.iter().map(|a| a.0).sum();
                let p0 = 1.0 - sum_p;
                for (w, sv) in &branches {
                    if p0 > 0.0 {
                        next.push((w * p0, sv.clone()));
                    }
                    for (p, ps) in alts {
                        let mut sv2 = sv.clone();
                        for &(q, code) in ps {
                            apply_pauli(&mut sv2, q, code);
                        }
                        next.push((w * *p, sv2));
                    }
                }
                branches = next;
            }
            u => {
                for (_, sv) in &mut branches {
                    apply_unitary(sv, u);
                }
            }
        }
    }
    let d = det_masks.len();
    let mut dist: HashMap<u64, f64> = HashMap::new();
    for (w, sv) in &branches {
        for (s, amp) in sv.iter().enumerate() {
            let pr = w * amp.norm2();
            if pr <= 1e-15 {
                continue;
            }
            let mut key = 0u64;
            for (j, &dm) in det_masks.iter().enumerate() {
                if (s & dm).count_ones() & 1 != 0 {
                    key |= 1u64 << j;
                }
            }
            for (k, &om) in obs_masks.iter().enumerate() {
                if (s & om).count_ones() & 1 != 0 {
                    key |= 1u64 << (d + k);
                }
            }
            *dist.entry(key).or_insert(0.0) += pr;
        }
    }
    dist
}

fn exact_xdem3_dist(v3: &FactoredXdem) -> HashMap<u64, f64> {
    let live: Vec<u32> = (0..v3.num_lines() as u32).filter(|&i| v3.line_p[i as usize] > 0.0).collect();
    assert!(live.len() <= 14);
    let mut dist: HashMap<u64, f64> = HashMap::new();
    for mask in 0u32..(1u32 << live.len()) {
        let mut pr = 1.0f64;
        let mut ids = Vec::new();
        for (b, &l) in live.iter().enumerate() {
            let p = v3.line_p[l as usize];
            if (mask >> b) & 1 != 0 {
                pr *= p;
                ids.push(l);
            } else {
                pr *= 1.0 - p;
            }
        }
        if pr == 0.0 {
            continue;
        }
        let l = v3.law_ref(&ids).unwrap();
        let k = l.coins.len();
        let w = pr / (1u64 << k) as f64;
        for c in 0u32..(1u32 << k) {
            let mut x = l.offset.w.first().copied().unwrap_or(0);
            for (b, coin) in l.coins.iter().enumerate() {
                if (c >> b) & 1 != 0 {
                    x ^= coin.w[0];
                }
            }
            *dist.entry(x).or_insert(0.0) += w;
        }
    }
    dist
}

#[test]
fn stress_statevector_quantum_oracle_independent_of_legacy() {
    // 4 independent quantum circuits covering CCZ, CCX/TOFFOLI, CS, T, CH, overlapping CCZs,
    // correlated noise, and depolarizing channels — verified directly against exact 2^n
    // complex statevector evolution to 1e-11 total variation distance!
    struct Case {
        name: &'static str,
        nq: usize,
        stim: &'static str,
        ops: Vec<SvOp>,
        det_masks: Vec<usize>,
        obs_masks: Vec<usize>,
    }
    let cases = vec![
        Case {
            name: "sv_ccx_pair_with_mixed_noise",
            nq: 4,
            stim: "\
                R 0 1 2 3
                H 0 1
                X_ERROR(0.08) 0
                Z_ERROR(0.07) 1
                Y_ERROR(0.05) 2
                CCX 0 1 2
                CX 2 3
                X_ERROR(0.06) 0
                Z_ERROR(0.09) 2
                CX 2 3
                TOFFOLI 0 1 2
                H 0 1
                M 0 1 2 3
                DETECTOR rec[-4]
                DETECTOR rec[-3]
                DETECTOR rec[-2]
                OBSERVABLE_INCLUDE(0) rec[-1]
            ",
            ops: vec![
                SvOp::H(0), SvOp::H(1),
                SvOp::Noise(vec![(0.08, vec![(0, 1)])]),
                SvOp::Noise(vec![(0.07, vec![(1, 3)])]),
                SvOp::Noise(vec![(0.05, vec![(2, 2)])]),
                SvOp::Ccx(0, 1, 2),
                SvOp::Cx(2, 3),
                SvOp::Noise(vec![(0.06, vec![(0, 1)])]),
                SvOp::Noise(vec![(0.09, vec![(2, 3)])]),
                SvOp::Cx(2, 3),
                SvOp::Ccx(0, 1, 2),
                SvOp::H(0), SvOp::H(1),
            ],
            det_masks: vec![1, 2, 4],
            obs_masks: vec![8],
        },
        Case {
            name: "sv_overlapping_ccz_and_t_with_depolarize",
            nq: 4,
            stim: "\
                R 0 1 2 3
                H 0 1 2 3
                DEPOLARIZE1(0.09) 0
                X_ERROR(0.07) 1
                CCZ 0 1 2
                T 0
                X_ERROR(0.06) 2
                CORRELATED_ERROR(0.08) X1 X3
                CCZ 1 2 3
                T_DAG 0
                CCZ 0 1 2
                CCZ 1 2 3
                H 0 1 2 3
                M 0 1 2 3
                DETECTOR rec[-4] rec[-3]
                DETECTOR rec[-2]
                OBSERVABLE_INCLUDE(0) rec[-1]
            ",
            ops: vec![
                SvOp::H(0), SvOp::H(1), SvOp::H(2), SvOp::H(3),
                SvOp::Noise(vec![(0.03, vec![(0, 1)]), (0.03, vec![(0, 2)]), (0.03, vec![(0, 3)])]),
                SvOp::Noise(vec![(0.07, vec![(1, 1)])]),
                SvOp::Ccz(0, 1, 2),
                SvOp::T(0),
                SvOp::Noise(vec![(0.06, vec![(2, 1)])]),
                SvOp::Noise(vec![(0.08, vec![(1, 1), (3, 1)])]),
                SvOp::Ccz(1, 2, 3),
                SvOp::Tdg(0),
                SvOp::Ccz(0, 1, 2),
                SvOp::Ccz(1, 2, 3),
                SvOp::H(0), SvOp::H(1), SvOp::H(2), SvOp::H(3),
            ],
            det_masks: vec![3, 4],
            obs_masks: vec![8],
        },
        Case {
            name: "sv_cs_and_ch_pair_non_css",
            nq: 3,
            stim: "\
                R 0 1 2
                H 0 1
                S 0
                X_ERROR(0.09) 0
                Y_ERROR(0.07) 1
                CS 0 1
                CX 1 2
                Z_ERROR(0.08) 0
                X_ERROR(0.06) 2
                CX 1 2
                CS_DAG 0 1
                S_DAG 0
                H 0 1
                M 0 1 2
                DETECTOR rec[-3]
                DETECTOR rec[-2]
                OBSERVABLE_INCLUDE(0) rec[-1]
            ",
            ops: vec![
                SvOp::H(0), SvOp::H(1), SvOp::S(0),
                SvOp::Noise(vec![(0.09, vec![(0, 1)])]),
                SvOp::Noise(vec![(0.07, vec![(1, 2)])]),
                SvOp::Cs(0, 1),
                SvOp::Cx(1, 2),
                SvOp::Noise(vec![(0.08, vec![(0, 3)])]),
                SvOp::Noise(vec![(0.06, vec![(2, 1)])]),
                SvOp::Cx(1, 2),
                SvOp::Csdg(0, 1),
                SvOp::Sdg(0), SvOp::H(0), SvOp::H(1),
            ],
            det_masks: vec![1, 2],
            obs_masks: vec![4],
        },
        Case {
            name: "sv_ch_cultivation_style",
            nq: 3,
            stim: "\
                R 0 1 2
                H 0
                X_ERROR(0.06) 0
                Z_ERROR(0.08) 1
                CH 0 1
                X_ERROR(0.07) 1
                CX 1 2
                Z_ERROR(0.05) 2
                CX 1 2
                CH 0 1
                H 0
                M 0 1 2
                DETECTOR rec[-3]
                DETECTOR rec[-2]
                OBSERVABLE_INCLUDE(0) rec[-1]
            ",
            ops: vec![
                SvOp::H(0),
                SvOp::Noise(vec![(0.06, vec![(0, 1)])]),
                SvOp::Noise(vec![(0.08, vec![(1, 3)])]),
                SvOp::Ch(0, 1),
                SvOp::Noise(vec![(0.07, vec![(1, 1)])]),
                SvOp::Cx(1, 2),
                SvOp::Noise(vec![(0.05, vec![(2, 3)])]),
                SvOp::Cx(1, 2),
                SvOp::Ch(0, 1),
                SvOp::H(0),
            ],
            det_masks: vec![1, 2],
            obs_masks: vec![4],
        },
        Case {
            // Exact sparse 3-generator product PAULI_CHANNEL_2 = (IX, 0.05) * (XI, 0.04) * (ZZ, 0.03):
            // 7 non-zero Kraus outcomes generated by 3 independent mechanisms.
            // Tests both exact 2^n statevector equivalence (without trace) and trace rejection parity!
            name: "sv_sparse_product_pauli_channel_2",
            nq: 3,
            stim: "\
                R 0 1 2
                H 0 1 2
                PAULI_CHANNEL_2(0.04656000,0.00000000,0.00000000,0.03686000,0.00194000,0.00000000,0.00000000,0.00000000,0.00000000,0.00006000,0.00114000,0.00000000,0.00000000,0.00144000,0.02736000) 0 1
                CCZ 0 1 2
                X_ERROR(0.06) 2
                CCZ 0 1 2
                H 0 1 2
                M 0 1 2
                DETECTOR rec[-3]
                DETECTOR rec[-2]
                OBSERVABLE_INCLUDE(0) rec[-1]
            ",
            ops: vec![
                SvOp::H(0), SvOp::H(1), SvOp::H(2),
                SvOp::Noise(vec![
                    (0.04656, vec![(1, 1)]),             // IX
                    (0.03686, vec![(0, 1)]),             // XI
                    (0.00194, vec![(0, 1), (1, 1)]),     // XX
                    (0.00006, vec![(0, 2), (1, 2)]),     // YY
                    (0.00114, vec![(0, 2), (1, 3)]),     // YZ
                    (0.00144, vec![(0, 3), (1, 2)]),     // ZY
                    (0.02736, vec![(0, 3), (1, 3)]),     // ZZ
                ]),
                SvOp::Ccz(0, 1, 2),
                SvOp::Noise(vec![(0.06, vec![(2, 1)])]),
                SvOp::Ccz(0, 1, 2),
                SvOp::H(0), SvOp::H(1), SvOp::H(2),
            ],
            det_masks: vec![1, 2],
            obs_masks: vec![4],
        },
    ];

    // Also verify trace-mode fault-provenance rejection parity on the sparse product PAULI_CHANNEL_2:
    {
        let pc2_stim = cases.last().unwrap().stim;
        let r_leg = CausalModel::compile(pc2_stim, CompileOptions::default());
        let r_v3 = compile_stim_to_xdem3(pc2_stim, CompileV3Options { trace: true, ..Default::default() });
        assert!(r_leg.is_err() && r_v3.is_err(), "both Legacy and xdem3 must reject trace:true on sparse product PAULI_CHANNEL_2: leg={:?} v3={:?}", r_leg.err(), r_v3.err());
    }

    for c in &cases {
        let sv_dist = exact_statevector_dist(c.nq, &c.ops, &c.det_masks, &c.obs_masks);
        let v3 = compile_stim_to_xdem3(c.stim, CompileV3Options::default())
            .unwrap_or_else(|e| panic!("{}: compile failed: {e}", c.name))
            .model;
        validate::validate(&v3, true, v3.r2b_available().0).unwrap();
        let v3_dist = exact_xdem3_dist(&v3);

        // Compare exact analytical distributions to 1e-11!
        let mut tvd = 0.0f64;
        for (&k, &p) in &sv_dist {
            let q = v3_dist.get(&k).copied().unwrap_or(0.0);
            tvd += (p - q).abs();
        }
        for (&k, &q) in &v3_dist {
            if !sv_dist.contains_key(&k) {
                tvd += q.abs();
            }
        }
        tvd *= 0.5;
        assert!(tvd < 1e-11, "{}: exact TVD vs 2^n statevector = {tvd:.3e}", c.name);

        // Also check forced SparseElim + Bitsliced + Flat sampling against statevector!
        let shots = 80_000usize;
        with_tuning(Tuning { hub_max_bits: 0, force_elim: true }, || {
            for bk in [Backend::Flat, Backend::Bitsliced, Backend::Sparse] {
                let mut s = SamplerV3::new(&v3, bk).unwrap();
                let out = s.sample(shots, 42, 2).unwrap();
                let mut counts: HashMap<u64, u64> = HashMap::new();
                for sh in 0..shots {
                    let mut x = 0u64;
                    for j in 0..v3.d {
                        if (out.dets[sh * out.det_bytes + (j >> 3)] >> (j & 7)) & 1 != 0 {
                            x |= 1u64 << j;
                        }
                    }
                    for k in 0..v3.o {
                        if (out.obs[sh * out.obs_bytes + (k >> 3)] >> (k & 7)) & 1 != 0 {
                            x |= 1u64 << (v3.d + k);
                        }
                    }
                    *counts.entry(x).or_insert(0) += 1;
                }
                for (&x, &cnt) in &counts {
                    assert!(
                        sv_dist.get(&x).copied().unwrap_or(0.0) > 1e-12,
                        "{} ({bk:?}): sampled impossible outcome {x:#b} ({cnt}x)",
                        c.name
                    );
                }
                for (&x, &p) in &sv_dist {
                    let emp = counts.get(&x).copied().unwrap_or(0) as f64 / shots as f64;
                    let tol = 6.0 * (p * (1.0 - p) / shots as f64).sqrt() + 10.0 / shots as f64;
                    assert!((emp - p).abs() <= tol, "{} ({bk:?}): outcome {x:#b} emp={emp} exact={p}", c.name);
                }
            }
        });
        eprintln!("{}: exact statevector TVD = {tvd:.3e} + Flat/Bitsliced/Sparse(SparseElim) OK", c.name);
    }
}

// =================================================================================================
// 2. 150-Circuit Randomized Differential Fuzzer vs. Legacy xdem 1
// =================================================================================================

fn gen_random_deterministic_circuit(r: &mut Rng, idx: usize) -> String {
    let nq = 4 + r.below(6); // 4..9 qubits
    let mut s = String::new();
    s.push_str(&format!("R {}\n", (0..nq).map(|q| q.to_string()).collect::<Vec<_>>().join(" ")));

    // Build a random initial Clifford prefix U (recorded so we can invert it at the end or leave
    // diagonal stabilizers intact!).
    let mut prefix: Vec<(u8, usize, usize)> = Vec::new();
    let n_pref = 2 + r.below(8);
    for _ in 0..n_pref {
        let kind = r.below(5) as u8;
        let a = r.below(nq);
        let mut b = r.below(nq - 1);
        if b >= a { b += 1; }
        match kind {
            0 => s.push_str(&format!("H {a}\n")),
            1 => s.push_str(&format!("S {a}\n")),
            2 => s.push_str(&format!("S_DAG {a}\n")),
            3 => s.push_str(&format!("CX {a} {b}\n")),
            _ => s.push_str(&format!("CZ {a} {b}\n")),
        }
        prefix.push((kind, a, b));
    }

    let emit_noise = |r: &mut Rng, s: &mut String, nq: usize| {
        let n_ops = 1 + r.below(4);
        for _ in 0..n_ops {
            let a = r.below(nq);
            let mut b = r.below(nq - 1);
            if b >= a { b += 1; }
            let p = 0.005 + 0.015 * (r.below(5) as f64);
            match r.below(9) {
                0 => s.push_str(&format!("X_ERROR({p:.4}) {a}\n")),
                1 => s.push_str(&format!("Y_ERROR({p:.4}) {a}\n")),
                2 => s.push_str(&format!("Z_ERROR({p:.4}) {a}\n")),
                3 => s.push_str(&format!("DEPOLARIZE1({:.4}) {a}\n", p * 2.0)),
                4 => s.push_str(&format!("DEPOLARIZE2({:.4}) {a} {b}\n", p * 2.0)),
                5 => s.push_str(&format!("PAULI_CHANNEL_1({:.4},{:.4},{:.4}) {a}\n", p, p * 0.5, p * 0.8)),
                6 => {
                    // Correlated 2-qubit Pauli
                    let p1 = ["X", "Y", "Z"][r.below(3)];
                    let p2 = ["X", "Y", "Z"][r.below(3)];
                    s.push_str(&format!("CORRELATED_ERROR({p:.4}) {p1}{a} {p2}{b}\n"));
                }
                7 => {
                    // Back-to-back same-wire noise (hammers FrameNet::inject!)
                    s.push_str(&format!("X_ERROR({p:.4}) {a}\nZ_ERROR({:.4}) {a}\nX_ERROR({:.4}) {a}\n", p * 0.7, p * 1.1));
                }
                _ => {
                    // Full-support asymmetric product PAULI_CHANNEL_2 over F_2^4: all 15 independent
                    // generators active with distinct small probabilities (so both trace:false and
                    // trace:true compile cleanly on Legacy and xdem3).
                    let mut dist = [0.0f64; 16];
                    dist[0] = 1.0;
                    for mask in 1..16usize {
                        let prob = (p * 0.12) * (0.7 + 0.05 * (mask as f64));
                        let mut next = [0.0f64; 16];
                        for k in 0..16 {
                            next[k] += dist[k] * (1.0 - prob);
                            next[k ^ mask] += dist[k] * prob;
                        }
                        dist = next;
                    }
                    // Stim PAULI_CHANNEL_2 order matches binary (p0<<2 | p1) for 1..15 (I=0,X=1,Y=2,Z=3).
                    let list = dist[1..16].iter().map(|v| format!("{v:.8}")).collect::<Vec<_>>().join(",");
                    s.push_str(&format!("PAULI_CHANNEL_2({list}) {a} {b}\n"));
                }
            }
        }
    };

    emit_noise(r, &mut s, nq);

    // Emit a block of mutually commuting non-Clifford gates (plus paired inverse so noiseless
    // unitary is deterministic on any basis state):
    // - On qubits 0..z_nq: Z-diagonal gates (T, T_DAG, CS, CS_DAG, CCZ, CZ, S)
    // - On dedicated target qubit t = nq - 1:
    //   - idx % 2 == 0: bare unwrapped CCX / TOFFOLI + CX (diagonal in X_t, commutes with Z on 0..z_nq!)
    //   - idx % 2 == 1: bare CH (diagonal in H_t, commutes with Z on 0..z_nq!)
    let z_nq = nq - 1;
    let target = nq - 1;
    let use_ch = idx % 2 == 1;
    let mut nc_gates: Vec<(u8, usize, usize, usize)> = Vec::new();
    let n_nc = 2 + r.below(6);
    for _ in 0..n_nc {
        let kind = r.below(7) as u8;
        let a = r.below(z_nq);
        let mut b = r.below(z_nq - 1);
        if b >= a { b += 1; }
        let mut c = r.below(z_nq - 2);
        let (lo, hi) = (a.min(b), a.max(b));
        if c >= lo { c += 1; }
        if c >= hi { c += 1; }
        match kind {
            0 => { s.push_str(&format!("T {a}\n")); nc_gates.push((0, a, 0, 0)); }
            1 => { s.push_str(&format!("T_DAG {a}\n")); nc_gates.push((1, a, 0, 0)); }
            2 => { s.push_str(&format!("CS {a} {b}\n")); nc_gates.push((2, a, b, 0)); }
            3 => { s.push_str(&format!("CS_DAG {a} {b}\n")); nc_gates.push((3, a, b, 0)); }
            4 => { s.push_str(&format!("CCZ {a} {b} {c}\n")); nc_gates.push((4, a, b, c)); }
            5 if !use_ch => {
                if r.coin() {
                    s.push_str(&format!("CCX {a} {b} {target}\n"));
                } else {
                    s.push_str(&format!("TOFFOLI {a} {b} {target}\n"));
                }
                nc_gates.push((5, a, b, target));
            }
            _ if use_ch => {
                s.push_str(&format!("CH {a} {target}\n"));
                nc_gates.push((6, a, target, 0));
            }
            _ => {
                // Wrapped CCX / TOFFOLI on Z qubits
                s.push_str(&format!("H {c}\nCCX {a} {b} {c}\nH {c}\n"));
                nc_gates.push((7, a, b, c));
            }
        }
        // Interleave commuting Cliffords (CZ, S on Z qubits; CX a target when target is X-diagonal)
        if r.coin() {
            let qa = r.below(z_nq);
            let mut qb = r.below(z_nq - 1);
            if qb >= qa { qb += 1; }
            match r.below(if use_ch { 2 } else { 3 }) {
                0 => { s.push_str(&format!("CZ {qa} {qb}\n")); nc_gates.push((10, qa, qb, 0)); }
                1 => { s.push_str(&format!("S {qa}\n")); nc_gates.push((11, qa, 0, 0)); }
                _ => { s.push_str(&format!("CX {qa} {target}\n")); nc_gates.push((12, qa, target, 0)); }
            }
        }
        emit_noise(r, &mut s, nq);
    }

    // Invert the non-Clifford + commuting Clifford block in reverse so the noiseless circuit is
    // strictly deterministic while every mid-circuit noise fault hits nontrivial non-Clifford rotations!
    for &(kind, a, b, c) in nc_gates.iter().rev() {
        match kind {
            0 => s.push_str(&format!("T_DAG {a}\n")),
            1 => s.push_str(&format!("T {a}\n")),
            2 => s.push_str(&format!("CS_DAG {a} {b}\n")),
            3 => s.push_str(&format!("CS {a} {b}\n")),
            4 => s.push_str(&format!("CCZ {a} {b} {c}\n")),
            5 => s.push_str(&format!("CCX {a} {b} {c}\n")),
            6 => s.push_str(&format!("CH {a} {b}\n")),
            7 => s.push_str(&format!("H {c}\nTOFFOLI {a} {b} {c}\nH {c}\n")),
            10 => s.push_str(&format!("CZ {a} {b}\n")),
            11 => s.push_str(&format!("S_DAG {a}\n")),
            12 => s.push_str(&format!("CX {a} {b}\n")),
            _ => {}
        }
        if r.below(3) == 0 {
            emit_noise(r, &mut s, nq);
        }
    }

    // Invert the Clifford prefix U^\dagger so noiseless state returns to |0...0>!
    for &(kind, a, b) in prefix.iter().rev() {
        match kind {
            0 => s.push_str(&format!("H {a}\n")),
            1 => s.push_str(&format!("S_DAG {a}\n")),
            2 => s.push_str(&format!("S {a}\n")),
            3 => s.push_str(&format!("CX {a} {b}\n")),
            _ => s.push_str(&format!("CZ {a} {b}\n")),
        }
    }
    emit_noise(r, &mut s, nq);

    // Optional mid-circuit noisy measurement + classical feedback on qubit 0 -> qubit 1
    let mut n_meas = 0usize;
    if idx % 3 == 0 {
        s.push_str("M(0.02) 0\nCX rec[-1] 1\nR 0\n");
        n_meas += 1;
        emit_noise(r, &mut s, nq);
        // Flip qubit 1 back conditionally? No, M 0 is deterministically 0 noiselessly, so CX rec[-1] 1 is noiselessly I!
    }

    // Final measurements (with occasional readout flip probability)
    if r.coin() {
        s.push_str(&format!("M(0.01) {}\n", (0..nq).map(|q| q.to_string()).collect::<Vec<_>>().join(" ")));
    } else {
        s.push_str(&format!("M {}\n", (0..nq).map(|q| q.to_string()).collect::<Vec<_>>().join(" ")));
    }
    n_meas += nq;

    // Emit detectors & observables
    let n_det = (nq - 1).max(1);
    for d in 0..n_det {
        let rec = -(nq as isize) + d as isize;
        if d == 0 && n_meas > nq {
            s.push_str(&format!("DETECTOR rec[{rec}] rec[{}]\n", -(n_meas as isize)));
        } else {
            s.push_str(&format!("DETECTOR rec[{rec}]\n"));
        }
    }
    s.push_str("OBSERVABLE_INCLUDE(0) rec[-1]\n");
    if nq >= 5 && r.coin() {
        s.push_str("OBSERVABLE_INCLUDE(1) rec[-2] rec[-1]\n");
    }
    s
}

#[test]
fn stress_150_random_circuits_differential_fuzzer() {
    let mut r = Rng(0xF022_2026_1222);
    let mut tested = 0usize;
    let mut total_rots = 0usize;
    let mut total_axes = 0usize;

    for idx in 0..150 {
        let stim = gen_random_deterministic_circuit(&mut r, idx);
        let name = format!("fuzz_{idx:03}");
        let (v3, _leg) = check_pair_exact_laws(&name, &stim, 40, 48, 6, 0x1000 + idx as u64);

        // 1. Validate §5.1, §5.2, and §5.3 (when R2b available)
        let r2b = v3.r2b_available().0;
        validate::validate(&v3, true, r2b).unwrap_or_else(|e| panic!("{name}: validate failed: {e}"));

        // 2. Canonical text & compact varint binary cache roundtrip
        let txt = text::emit(&v3);
        let p_txt = text::parse(&txt).unwrap_or_else(|e| panic!("{name}: text parse failed: {e}"));
        assert_eq!(p_txt, v3, "{name}: text roundtrip mismatch");
        assert_eq!(text::emit(&p_txt), txt, "{name}: text emit not fixed point");
        let blob = bin::encode(&v3, bin::CacheMeta { flags: bin::FLAG_VALIDATED, src_hash: idx as u64, opts: 0, compiler: 0 });
        let (p_bin, _) = bin::decode(&blob).unwrap_or_else(|e| panic!("{name}: bin decode failed: {e}"));
        assert_eq!(p_bin, v3, "{name}: bin roundtrip mismatch");

        // 3. Single-pass reverse validate_and_lower_v1 == lower_to_v1_unchecked
        let low1 = validate::validate_and_lower_v1(&v3).unwrap();
        let low2 = lower::lower_to_v1_unchecked(&v3).unwrap();
        assert_eq!(xtim_rs::xdem::emit(&low1.file), xtim_rs::xdem::emit(&low2.file), "{name}: single-pass lower mismatch");

        // 4. Bit-exact Bitsliced == Sparse + Flat 1T == 4T
        let mut sb = SamplerV3::new(&v3, Backend::Bitsliced).unwrap();
        let mut ss = SamplerV3::new(&v3, Backend::Sparse).unwrap();
        let hb = sb.sample_stats(512, 77 + idx as u64, 1).unwrap();
        let hs = ss.sample_stats(512, 77 + idx as u64, 1).unwrap();
        assert_eq!(hb, hs, "{name}: Bitsliced vs Sparse hash mismatch");
        let hb2 = sb.sample_stats(512, 77 + idx as u64, 3).unwrap();
        assert_eq!(hb, hb2, "{name}: Bitsliced 1T vs 3T mismatch");
        let mut sf1 = SamplerV3::new(&v3, Backend::Flat).unwrap();
        let mut sf4 = SamplerV3::new(&v3, Backend::Flat).unwrap();
        assert_eq!(sf1.sample_stats(1024, 99 + idx as u64, 1).unwrap(), sf4.sample_stats(1024, 99 + idx as u64, 4).unwrap(), "{name}: Flat 1T vs 4T mismatch");

        // 5. QueryV3 sparse decoder helpers: compose_sparse, law_sparse == law_ref, fwd_cone_axes
        if v3.num_lines() > 0 {
            let qv3 = xtim_rs::QueryV3::new(v3.clone());
            let mut qsc = qv3.scratch();
            for t in 0..8 {
                let ids: Vec<u32> = (0..1 + r.below(5)).map(|_| r.below(v3.num_lines()) as u32).collect();
                let sc = qv3.compose_sparse(&ids, &mut qsc).unwrap();
                let rc = v3.compose_ref(&ids).unwrap();
                assert_eq!(sc.flips, rc.flips, "{name}: QueryV3 compose_sparse flips mismatch (t={t})");
                let expected_eta: Vec<(u32, u8)> = rc
                    .eta
                    .iter()
                    .enumerate()
                    .filter(|&(_, &e)| e != 0)
                    .map(|(a, &e)| (a as u32, e))
                    .collect();
                assert_eq!(sc.eta, expected_eta, "{name}: QueryV3 compose_sparse eta mismatch (t={t})");
                let sl = qv3.law_sparse(&ids, &mut qsc).unwrap();
                let rl = v3.law_ref(&ids).unwrap();
                assert_eq!(sl.to_dense_law(), rl, "{name}: QueryV3 law_sparse != law_ref (t={t})");
                assert!(sl.contains(&sl.offset), "{name}: SparseLaw does not contain its own offset");
            }
            if v3.nf > 0 {
                let mut cone = Vec::new();
                let mut cols = Vec::new();
                for k in 0..v3.nf.min(8) {
                    qv3.fwd_cone_axes(k as u32, &mut qsc, &mut cone).unwrap();
                    qv3.fwd_cone_odd_cols(k as u32, &mut qsc, &mut cols).unwrap();
                    let mut exp_cols = Vec::new();
                    for &(a, e) in &cone {
                        if e & 1 != 0 {
                            exp_cols.extend_from_slice(qv3.axis_image(a as usize));
                        }
                    }
                    exp_cols.sort_unstable();
                    exp_cols.dedup();
                    assert_eq!(cols, exp_cols, "{name}: fwd_cone_odd_cols mismatch at F{k}");
                }
            }
        }

        // 6. Scoring vs legacy on lowered v1 (every 3rd circuit to keep runtime crisp)
        if idx % 3 == 0 && v3.num_lines() > 0 {
            let mut ls = XdemSampler::new(low1.file.clone(), DEFAULT_CACHE_CAP).unwrap();
            let mut sc = ScorerV3::new(&v3);
            let nb = (v3.d + 7) / 8;
            let wd = ((v3.d + 63) / 64).max(1);
            for sh in 0..16 {
                let mut truth: Vec<u32> = (0..1 + r.below(4)).map(|_| r.below(v3.num_lines()) as u32).collect();
                let mut hyp = truth.clone();
                if sh % 2 == 1 {
                    hyp.push(r.below(v3.num_lines()) as u32);
                }
                xor_reduce(&mut truth);
                xor_reduce(&mut hyp);
                let row = ss.sample_fired(&truth, 1000 + sh as u64).unwrap();
                let mut dw = vec![0u64; wd];
                let mut d8 = vec![0u8; nb];
                for j in 0..v3.d {
                    if bit(&row, j) {
                        dw[j >> 6] |= 1u64 << (j & 63);
                        d8[j >> 3] |= 1u8 << (j & 7);
                    }
                }
                let t_i32: Vec<i32> = truth.iter().map(|&x| x as i32).collect();
                let h_i32: Vec<i32> = hyp.iter().map(|&x| x as i32).collect();
                for mode in [Correction::None, Correction::R2b, Correction::Optimal] {
                    if mode == Correction::R2b && !r2b { continue; }
                    let mut y = [0.0f64];
                    let mut c_leg = vec![0u8; v3.o];
                    ls.score_lines(1, &d8, &[0, t_i32.len() as i64], &t_i32, &[0, h_i32.len() as i64], &h_i32, mode, &mut y, None, Some(&mut c_leg)).unwrap();
                    let out_v3 = sc.score(&truth, &hyp, &dw, mode).unwrap();
                    assert!((y[0] - out_v3.score).abs() < 1e-12, "{name} ({mode:?}): score diff {} vs {}", y[0], out_v3.score);
                    if mode != Correction::Optimal {
                        assert_eq!(c_leg, out_v3.c, "{name} ({mode:?}): c mismatch");
                    }
                }
            }
            // Causal check_against_law
            let cm = CausalModelV3::new(v3.clone());
            let mut noise = Vec::new();
            let mut pos = xtim_rs::rng::block_pos(idx as u64, xtim_rs::rng::TAG_NOISE, 0);
            cm.sample_noise(&mut pos, &mut noise);
            let mut shot = cm.shot(&noise, idx as u64);
            shot.finish().unwrap();
            shot.check_against_law().unwrap();
        }

        total_rots += v3.num_rots();
        total_axes += v3.num_axes();
        tested += 1;
    }
    eprintln!("FUZZER OK: {tested}/150 random circuits passed all checks (total axes={total_axes}, total rots={total_rots})");
}

// =================================================================================================
// 3. Non-Determinism Accept/Reject Parity Fuzzer vs. Legacy Compiler
// =================================================================================================

#[test]
fn stress_nondeterminism_accept_reject_parity_vs_legacy() {
    let mut r = Rng(0xDEAD_BEEF_42);
    let (mut both_ok, mut both_err) = (0usize, 0usize);
    for idx in 0..80 {
        let nq = 3 + r.below(4);
        let mut s = format!("R {}\n", (0..nq).map(|q| q.to_string()).collect::<Vec<_>>().join(" "));
        let n_ops = 4 + r.below(10);
        for _ in 0..n_ops {
            let a = r.below(nq);
            let mut b = r.below(nq - 1);
            if b >= a { b += 1; }
            let mut c = r.below(nq - 2);
            let (lo, hi) = (a.min(b), a.max(b));
            if c >= lo { c += 1; }
            if c >= hi { c += 1; }
            match r.below(8) {
                0 => s.push_str(&format!("H {a}\n")),
                1 => s.push_str(&format!("S {a}\n")),
                2 => s.push_str(&format!("CX {a} {b}\n")),
                3 => s.push_str(&format!("CZ {a} {b}\n")),
                4 => s.push_str(&format!("T {a}\n")),
                5 => s.push_str(&format!("CS {a} {b}\n")),
                6 => s.push_str(&format!("CCZ {a} {b} {c}\n")),
                _ => s.push_str(&format!("X_ERROR(0.05) {a}\n")),
            }
        }
        s.push_str(&format!("M {}\n", (0..nq).map(|q| q.to_string()).collect::<Vec<_>>().join(" ")));
        s.push_str("DETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]\n");

        let r_leg = CausalModel::compile(&s, CompileOptions::default());
        let r_v3 = compile_stim_to_xdem3(&s, CompileV3Options::default());
        assert_eq!(
            r_leg.is_ok(),
            r_v3.is_ok(),
            "accept/reject mismatch on random circuit #{idx}: leg={:?} v3={:?}\n{s}",
            r_leg.as_ref().err(),
            r_v3.as_ref().err()
        );
        if r_leg.is_ok() {
            both_ok += 1;
            check_pair_exact_laws(&format!("nd_ok_{idx}"), &s, 10, 16, 4, idx as u64);
        } else {
            both_err += 1;
        }
    }
    assert!(both_err > 10, "expected plenty of non-deterministic rejections, got {both_err}");
    eprintln!("ACCEPT/REJECT PARITY OK: both_ok={both_ok}, both_err={both_err} (0 mismatches across 80 circuits)");
}

// =================================================================================================
// 4. Large-Corpus Exact Outcome-Law Equivalence vs. Legacy xdem 1
// =================================================================================================

#[test]
fn stress_large_corpus_exact_laws_vs_legacy() {
    let circuits = [
        ("route2_T", 60, 80, 6),
        ("bt27", 60, 80, 6),
        ("d4_n3", 60, 80, 6),
        ("bt81", 40, 50, 5),
        ("surgery_d5", 40, 40, 5),
        ("tqd5", 30, 30, 5),
        ("detect5", 30, 30, 5),
        ("surgery_d7", 20, 20, 4),
    ];
    for (name, n_singles, n_multi, max_k) in circuits {
        let Some(stim) = read_corpus_file("XTIM_CORPUS_DIR", name) else {
            eprintln!("corpus circuit {name} not available; skipping");
            continue;
        };
        let (v3, _) = check_pair_exact_laws(name, &stim, n_singles, n_multi, max_k, 0x9999 ^ name.len() as u64);
        eprintln!("LARGE CORPUS EXACT LAWS OK: {name} (r={}, m={}, A={}, lines={})", v3.r, v3.m, v3.num_axes(), v3.num_lines());
    }
}

// =================================================================================================
// 5. Large-r SparseElim Bit-Exact Parity, Hub-Tail Equivalence, & Causal Law Checks
// =================================================================================================

#[test]
fn stress_large_r_sparse_elim_and_hub_parity() {
    let cases = [
        ("bt81", "XTIM_CORPUS_DIR", false, 128),
        ("tqd5", "XTIM_CORPUS_DIR", true, 64),
        ("detect5", "XTIM_CORPUS_DIR", true, 64),
        ("surgery_d5", "XTIM_CORPUS_DIR", true, 128),
        ("surgery_d7", "XTIM_CORPUS_DIR", true, 64),
        ("surgery_d9", "XTIM_CORPUS_DIR", true, 32),
        ("surgery_d13", "XTIM_CORPUS_DIR", true, 16),
        ("surgery_d5_circ", "XTIM_CORPUS_EXTRA_DIR", true, 64),
        ("surgery_d7_circ", "XTIM_CORPUS_EXTRA_DIR", true, 32),
    ];
    for (name, env_var, handles, shots) in cases {
        let Some(stim) = read_corpus_file(env_var, name) else {
            eprintln!("corpus circuit {name} not available; skipping");
            continue;
        };
        let v3 = compile_stim_to_xdem3(&stim, CompileV3Options { handles, ..Default::default() })
            .unwrap()
            .model;

        // 1. Bitsliced == Sparse bit-exact hash parity on large r!
        let mut sb = SamplerV3::new(&v3, Backend::Bitsliced).unwrap();
        let mut ss = SamplerV3::new(&v3, Backend::Sparse).unwrap();
        let hb1 = sb.sample_stats(shots, 2026, 1).unwrap();
        let hs1 = ss.sample_stats(shots, 2026, 1).unwrap();
        assert_eq!(hb1, hs1, "{name}: Bitsliced vs Sparse hash mismatch at r={}", v3.r);
        let hb4 = sb.sample_stats(shots, 2026, 4).unwrap();
        let hs4 = ss.sample_stats(shots, 2026, 4).unwrap();
        assert_eq!(hb1, hb4, "{name}: Bitsliced 1T vs 4T mismatch");
        assert_eq!(hs1, hs4, "{name}: Sparse 1T vs 4T mismatch");

        // 2. Compact binary cache round-trip exact equality on large circuits
        let blob = bin::encode(&v3, bin::CacheMeta { flags: bin::FLAG_VALIDATED, src_hash: 1, opts: handles as u64, compiler: 0 });
        let (dec, _) = bin::decode(&blob).unwrap();
        assert_eq!(dec, v3, "{name}: large-circuit binary cache roundtrip mismatch");

        // 3. Hub-tail tuning (hub_max_bits=0 vs default 4096) exact law membership + causal check
        if v3.r <= 2000 {
            let mut r = Rng(0x5A5A ^ name.len() as u64);
            let s_nohub = with_tuning(Tuning { hub_max_bits: 0, force_elim: true }, || {
                SamplerV3::new(&v3, Backend::Sparse).unwrap()
            });
            for t in 0..8 {
                let ids: Vec<u32> = (0..1 + r.below(6)).map(|_| r.below(v3.num_lines()) as u32).collect();
                let mut red = ids.clone();
                xor_reduce(&mut red);
                let l = v3.law_ref(&red).unwrap();
                let row1 = ss.sample_fired(&ids, 500 + t as u64).unwrap();
                let row2 = s_nohub.sample_fired(&ids, 500 + t as u64).unwrap();
                assert!(in_law(&l, &row1), "{name}: default SparseElim sampled outside exact law");
                assert!(in_law(&l, &row2), "{name}: hub=0 SparseElim sampled outside exact law");
            }
            // QueryV3 sparse law parity on large-r circuits too!
            let qv3 = xtim_rs::QueryV3::new(v3.clone());
            let mut qsc = qv3.scratch();
            for t in 0..4 {
                let ids: Vec<u32> = (0..1 + r.below(6)).map(|_| r.below(v3.num_lines()) as u32).collect();
                let sl = qv3.law_sparse(&ids, &mut qsc).unwrap();
                let row1 = ss.sample_fired(&ids, 700 + t as u64).unwrap();
                let row_cols: Vec<u32> = (0..v3.d + v3.o)
                    .filter(|&j| bit(&row1, j))
                    .map(|j| j as u32)
                    .collect();
                assert!(sl.contains(&row_cols), "{name}: QueryV3 SparseLaw rejected valid sampled shot");
            }
            if handles && v3.num_inputs() > 0 {
                let cm = CausalModelV3::new(v3.clone());
                let early = cm.earliest_cols(&cm.handles);
                let mut noise = Vec::new();
                let mut pos = xtim_rs::rng::block_pos(77, xtim_rs::rng::TAG_NOISE, 0);
                cm.sample_noise(&mut pos, &mut noise);
                let mut shot = cm.shot(&noise, 77);
                let n = v3.d + v3.o;
                for b in 0..4 {
                    let cur = b * v3.d / 4;
                    let hs: Vec<u32> = (0..8)
                        .map(|_| r.below(cm.handles.len()) as u32)
                        .filter(|&h| early[h as usize] != xtim_rs::xdem3::NONE && early[h as usize] as usize >= cur)
                        .collect();
                    shot.fire(&hs).unwrap();
                    shot.advance((b + 1) * v3.d / 4).unwrap();
                }
                shot.finish().unwrap();
                assert_eq!(shot.rebuilds(), 0, "{name}: in-order causal handles caused rebuild");
                assert_eq!(shot.revealed_len(), n);
                shot.check_against_law().unwrap();
            }
        }
        eprintln!("LARGE-R STRESS OK: {name} (r={}, shots={shots}, hash={:016x}, bin={:.1}KB)", v3.r, hb1.hash, blob.len() as f64 / 1024.0);
    }
}
