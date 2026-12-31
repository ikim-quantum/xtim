//! Shared infrastructure for the adversarial open-port (`xdem 2`) studies:
//!
//! * a tiny circuit IR that emits stim text and is executed, op by op, by an independent physical
//!   oracle (`FramedSuperposition`) with exact single-fault injection (via `compile_open_port_traced`);
//! * CSS code / encoder / destabilizer / flagged-extraction builders;
//! * a lockstep per-history comparison of the open-port model against the oracle (exact outcome keys,
//!   conditional probabilities and logical states incl. phases, via a Choi reference qubit);
//! * a generic multi-hypothesis decoder driven only by `xdem 2` line data (no physics shortcuts);
//! * subset (importance) sampling helpers.
#![allow(dead_code)]

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use xtim_rs::open_port::verify::{apply_matrix, circuit_matrix, kraus_branches, lpauli_matrix, pauli_decompose, CMatrix};
use xtim_rs::open_port::{
    compile_open_port_traced, emit_v2, parse_v2, BitMask, BodyFault, CodeBlock, Contract,
    Cx, FaultMap, FaultSite, LPauli, LogicalCircuit, LogicalState, OpenPortModel, OpenPortSpec, OutcomeKey,
    XdemFile2,
};
use xtim_rs::{FramedSuperposition, GateKind, Pauli, PauliBasis};

pub const MAX_CHI: usize = 1 << 17;
const P_EPS: f64 = 1e-12;

pub fn words(n: usize) -> usize {
    n.div_ceil(64)
}

pub fn wbit(w: &[u64], i: usize) -> bool {
    (w[i >> 6] >> (i & 63)) & 1 == 1
}

pub fn wxor(a: &mut [u64], b: &[u64]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x ^= *y;
    }
}

// ============================================================================
// Circuit IR
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum G1 {
    H,
    S,
    Sdg,
    X,
    Y,
    Z,
    T,
    Tdg,
}

impl G1 {
    fn name(self) -> &'static str {
        match self {
            G1::H => "H",
            G1::S => "S",
            G1::Sdg => "S_DAG",
            G1::X => "X",
            G1::Y => "Y",
            G1::Z => "Z",
            G1::T => "T",
            G1::Tdg => "T_DAG",
        }
    }
}

#[derive(Clone, Debug)]
pub enum Noise {
    Dep1(Vec<usize>),
    Dep2(Vec<(usize, usize)>),
    XErr(Vec<usize>),
    ZErr(Vec<usize>),
}

#[derive(Clone, Debug)]
pub enum Op {
    G1(G1, Vec<usize>),
    CX(Vec<(usize, usize)>),
    R(Vec<usize>),
    /// Z measurement with classical readout-flip probability.
    M(f64, Vec<usize>),
    /// Detector over absolute (circuit-local) record indices.
    Det(Vec<usize>),
    /// Noise instruction (one site), with a region label for fault classification.
    Noise(f64, Noise, u8),
}

/// Region labels for fault classification.
pub const REGION_FT: u8 = 0;
pub const REGION_INJECTION: u8 = 1;

#[derive(Clone, Debug, Default)]
pub struct Circ {
    pub ops: Vec<Op>,
    pub n_rec: usize,
    pub n_det: usize,
    pub n_sites: usize,
    /// Region label stamped on subsequently added noise.
    pub region: u8,
    /// Region of every record's readout noise.
    pub rec_region: Vec<u8>,
}

impl Circ {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn g1(&mut self, g: G1, qs: &[usize]) {
        if !qs.is_empty() {
            self.ops.push(Op::G1(g, qs.to_vec()));
        }
    }

    pub fn cx(&mut self, ps: &[(usize, usize)]) {
        if !ps.is_empty() {
            self.ops.push(Op::CX(ps.to_vec()));
        }
    }

    pub fn r(&mut self, qs: &[usize]) {
        if !qs.is_empty() {
            self.ops.push(Op::R(qs.to_vec()));
        }
    }

    pub fn m(&mut self, p: f64, qs: &[usize]) -> Vec<usize> {
        let r0 = self.n_rec;
        self.n_rec += qs.len();
        for _ in qs {
            self.rec_region.push(self.region);
        }
        self.ops.push(Op::M(p, qs.to_vec()));
        (r0..self.n_rec).collect()
    }

    pub fn det(&mut self, recs: &[usize]) {
        self.n_det += 1;
        self.ops.push(Op::Det(recs.to_vec()));
    }

    fn noise(&mut self, p: f64, n: Noise) {
        if p > 0.0 {
            self.n_sites += 1;
            self.ops.push(Op::Noise(p, n, self.region));
        }
    }

    pub fn dep1(&mut self, p: f64, qs: &[usize]) {
        if !qs.is_empty() {
            self.noise(p, Noise::Dep1(qs.to_vec()));
        }
    }

    pub fn dep2(&mut self, p: f64, ps: &[(usize, usize)]) {
        if !ps.is_empty() {
            self.noise(p, Noise::Dep2(ps.to_vec()));
        }
    }

    pub fn xerr(&mut self, p: f64, qs: &[usize]) {
        if !qs.is_empty() {
            self.noise(p, Noise::XErr(qs.to_vec()));
        }
    }

    pub fn zerr(&mut self, p: f64, qs: &[usize]) {
        if !qs.is_empty() {
            self.noise(p, Noise::ZErr(qs.to_vec()));
        }
    }

    /// Noisy single-qubit gate layer.
    pub fn g1n(&mut self, g: G1, qs: &[usize], p: f64) {
        self.g1(g, qs);
        self.dep1(p, qs);
    }

    /// Noisy CX layer.
    pub fn cxn(&mut self, ps: &[(usize, usize)], p: f64) {
        self.cx(ps);
        self.dep2(p, ps);
    }

    pub fn append(&mut self, o: &Circ) {
        let off = self.n_rec;
        for op in &o.ops {
            self.ops.push(match op {
                Op::Det(r) => Op::Det(r.iter().map(|x| x + off).collect()),
                other => other.clone(),
            });
        }
        self.n_rec += o.n_rec;
        self.n_det += o.n_det;
        self.n_sites += o.n_sites;
        self.rec_region.extend_from_slice(&o.rec_region);
    }

    pub fn to_stim(&self) -> String {
        let mut s = String::new();
        let mut rec = 0usize;
        let join = |v: &[usize]| v.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let joinp = |v: &[(usize, usize)]| v.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>().join(" ");
        for op in &self.ops {
            match op {
                Op::G1(g, qs) => s.push_str(&format!("{} {}\n", g.name(), join(qs))),
                Op::CX(ps) => s.push_str(&format!("CX {}\n", joinp(ps))),
                Op::R(qs) => s.push_str(&format!("R {}\n", join(qs))),
                Op::M(p, qs) => {
                    if *p > 0.0 {
                        s.push_str(&format!("M({p}) {}\n", join(qs)));
                    } else {
                        s.push_str(&format!("M {}\n", join(qs)));
                    }
                    rec += qs.len();
                }
                Op::Det(rs) => {
                    let t: Vec<String> = rs.iter().map(|&r| format!("rec[-{}]", rec - r)).collect();
                    s.push_str(&format!("DETECTOR {}\n", t.join(" ")));
                }
                Op::Noise(p, n, _) => match n {
                    Noise::Dep1(qs) => s.push_str(&format!("DEPOLARIZE1({p}) {}\n", join(qs))),
                    Noise::Dep2(ps) => s.push_str(&format!("DEPOLARIZE2({p}) {}\n", joinp(ps))),
                    Noise::XErr(qs) => s.push_str(&format!("X_ERROR({p}) {}\n", join(qs))),
                    Noise::ZErr(qs) => s.push_str(&format!("Z_ERROR({p}) {}\n", join(qs))),
                },
            }
        }
        s
    }

    /// Noise sites in program order: `(probability, kind, region, #slots)`.
    pub fn sites(&self) -> Vec<(f64, &Noise, u8)> {
        self.ops
            .iter()
            .filter_map(|op| match op {
                Op::Noise(p, n, r) => Some((*p, n, *r)),
                _ => None,
            })
            .collect()
    }

    pub fn readout_probs(&self) -> Vec<f64> {
        let mut v = Vec::new();
        for op in &self.ops {
            if let Op::M(p, qs) = op {
                for _ in qs {
                    v.push(*p);
                }
            }
        }
        v
    }

    pub fn detectors(&self) -> Vec<Vec<usize>> {
        self.ops
            .iter()
            .filter_map(|op| match op {
                Op::Det(r) => Some(r.clone()),
                _ => None,
            })
            .collect()
    }
}

/// Physical probability of one traced fault alternative.
pub fn fault_prob(c: &Circ, f: &BodyFault) -> f64 {
    match f.site {
        FaultSite::Noise { site, .. } => {
            let (p, n, _) = c.sites()[site];
            match n {
                Noise::Dep1(_) => p / 3.0,
                Noise::Dep2(_) => p / 15.0,
                Noise::XErr(_) | Noise::ZErr(_) => p,
            }
        }
        FaultSite::Readout { record } => c.readout_probs()[record],
    }
}

pub fn fault_region(c: &Circ, f: &BodyFault) -> u8 {
    match f.site {
        FaultSite::Noise { site, .. } => c.sites()[site].2,
        FaultSite::Readout { record } => c.rec_region[record],
    }
}

// ============================================================================
// GF(2) helpers and CSS codes
// ============================================================================

/// Rank of a set of bit rows.
pub fn gf2_rank(rows: &[u128]) -> usize {
    let mut basis: Vec<u128> = Vec::new();
    for &r in rows {
        let mut v = r;
        for &b in &basis {
            v = v.min(v ^ b);
        }
        if v != 0 {
            basis.push(v);
            basis.sort_unstable_by(|a, b| b.cmp(a));
        }
    }
    basis.len()
}

pub fn mask(sup: &[usize]) -> u128 {
    sup.iter().fold(0u128, |m, &q| m | (1u128 << q))
}

pub fn sup_of(m: u128) -> Vec<usize> {
    (0..128).filter(|&q| (m >> q) & 1 == 1).collect()
}

/// A CSS code on qubits `0..n` (block-local), one logical qubit.
#[derive(Clone, Debug)]
pub struct CssCode {
    pub n: usize,
    pub xs: Vec<u128>,
    pub zs: Vec<u128>,
    pub lx: u128,
    pub lz: u128,
}

/// A CSS block placed on physical qubits `qubits[local]`.
#[derive(Clone, Debug)]
pub struct Block {
    pub code: CssCode,
    pub qubits: Vec<usize>,
}

fn pstr(b: char, m: u128, qubits: &[usize]) -> String {
    sup_of(m).iter().map(|&j| format!("{b}{}", qubits[j])).collect::<Vec<_>>().join("*")
}

impl CssCode {
    pub fn check(&self) {
        let odd = |a: u128, b: u128| (a & b).count_ones() & 1 == 1;
        for &x in &self.xs {
            for &z in &self.zs {
                assert!(!odd(x, z), "CSS: X and Z stabilizers must commute");
            }
            assert!(!odd(x, self.lz), "CSS: X stabilizer vs logical Z");
        }
        for &z in &self.zs {
            assert!(!odd(z, self.lx), "CSS: Z stabilizer vs logical X");
        }
        assert!(odd(self.lx, self.lz), "CSS: logical X and Z must anticommute");
        assert_eq!(gf2_rank(&self.xs), self.xs.len(), "dependent X stabilizers");
        assert_eq!(gf2_rank(&self.zs), self.zs.len(), "dependent Z stabilizers");
        assert_eq!(self.xs.len() + self.zs.len() + 1, self.n, "not an [[n,1]] code");
    }

    /// Minimal-weight destabilizers: Z-type for each X stabilizer, X-type for each Z stabilizer, each
    /// anticommuting with exactly its stabilizer and commuting with the logical representatives.
    /// Exact GF(2) solve, then minimized over the coset of the same-type stabilizer group.
    pub fn destabilizers(&self) -> (Vec<u128>, Vec<u128>) {
        let n = self.n;
        // Solve  <s_j, v> = [j == i]  for all j,  <logical, v> = 0.
        let solve = |stabs: &[u128], i: usize, logical: u128, coset: &[u128]| -> u128 {
            let mut rows: Vec<(u128, u8)> = stabs
                .iter()
                .enumerate()
                .map(|(j, &s)| (s, u8::from(j == i)))
                .collect();
            rows.push((logical, 0));
            // Gaussian elimination over columns 0..n.
            let mut piv: Vec<(usize, u128, u8)> = Vec::new();
            for (r, b) in rows {
                let (mut r, mut b) = (r, b);
                for &(c, pr, pb) in &piv {
                    if (r >> c) & 1 == 1 {
                        r ^= pr;
                        b ^= pb;
                    }
                }
                if r == 0 {
                    assert_eq!(b, 0, "inconsistent destabilizer system");
                    continue;
                }
                let c = r.trailing_zeros() as usize;
                for e in piv.iter_mut() {
                    if (e.1 >> c) & 1 == 1 {
                        e.1 ^= r;
                        e.2 ^= b;
                    }
                }
                piv.push((c, r, b));
            }
            let mut v = 0u128;
            for &(c, _, b) in &piv {
                if b == 1 {
                    v |= 1 << c;
                }
            }
            assert!(v >> n == 0);
            // Minimize weight over the coset v + <coset>.
            let mut best = v;
            for sel in 0u64..(1u64 << coset.len()) {
                let mut w = v;
                for (k, &g) in coset.iter().enumerate() {
                    if (sel >> k) & 1 == 1 {
                        w ^= g;
                    }
                }
                if w.count_ones() < best.count_ones() || (w.count_ones() == best.count_ones() && w < best) {
                    best = w;
                }
            }
            best
        };
        let dz = (0..self.xs.len()).map(|i| solve(&self.xs, i, self.lx, &self.zs)).collect();
        let dx = (0..self.zs.len()).map(|i| solve(&self.zs, i, self.lz, &self.xs)).collect();
        (dz, dx)
    }
}

impl Block {
    pub fn new(code: CssCode, qubits: Vec<usize>) -> Self {
        assert_eq!(code.n, qubits.len());
        Self { code, qubits }
    }

    pub fn q(&self, local: usize) -> usize {
        self.qubits[local]
    }

    pub fn lx_str(&self) -> String {
        pstr('X', self.code.lx, &self.qubits)
    }

    pub fn lz_str(&self) -> String {
        pstr('Z', self.code.lz, &self.qubits)
    }

    /// Stabilizer strings: X stabilizers first, then Z stabilizers.
    pub fn stab_strs(&self) -> Vec<String> {
        let mut v: Vec<String> = self.code.xs.iter().map(|&m| pstr('X', m, &self.qubits)).collect();
        v.extend(self.code.zs.iter().map(|&m| pstr('Z', m, &self.qubits)));
        v
    }

    pub fn destab_strs(&self) -> Vec<String> {
        let (dz, dx) = self.code.destabilizers();
        let mut v: Vec<String> = dz.iter().map(|&m| pstr('Z', m, &self.qubits)).collect();
        v.extend(dx.iter().map(|&m| pstr('X', m, &self.qubits)));
        v
    }

    pub fn n_stabs(&self) -> usize {
        self.code.xs.len() + self.code.zs.len()
    }

    /// Physical logical representatives on `n` qubits.
    pub fn host(&self, n: usize) -> Host {
        Host {
            x: pauli_of(&self.lx_str(), n),
            z: pauli_of(&self.lz_str(), n),
        }
    }

    pub fn stab_paulis(&self, n: usize) -> Vec<Pauli> {
        self.stab_strs().iter().map(|s| pauli_of(s, n)).collect()
    }

    /// Input qubit of the standard CSS encoder (see [`css_encoder`]).
    pub fn encoder_input(&self) -> usize {
        self.qubits[css_encoder_plan(&self.code).2]
    }
}

pub fn pauli_of(s: &str, n: usize) -> Pauli {
    xtim_rs::open_port::PauliStr::parse(s).unwrap().to_pauli(n)
}

/// RREF pivots of the X stabilizers, their reduced rows, the reduced logical X and the input qubit.
fn css_encoder_plan(c: &CssCode) -> (Vec<(usize, u128)>, u128, usize) {
    let mut rows: Vec<u128> = c.xs.clone();
    let mut piv: Vec<(usize, u128)> = Vec::new();
    for i in 0..rows.len() {
        // choose pivot = lowest set bit of the (reduced) row
        let mut r = rows[i];
        for &(p, pr) in &piv {
            if (r >> p) & 1 == 1 {
                r ^= pr;
            }
        }
        assert!(r != 0, "dependent X stabilizers");
        let p = r.trailing_zeros() as usize;
        for e in piv.iter_mut() {
            if (e.1 >> p) & 1 == 1 {
                e.1 ^= r;
            }
        }
        piv.push((p, r));
        rows[i] = r;
    }
    let mut lx = c.lx;
    for &(p, pr) in &piv {
        if (lx >> p) & 1 == 1 {
            lx ^= pr;
        }
    }
    let input = lx.trailing_zeros() as usize;
    (piv, lx, input)
}

/// Standard CSS encoder of `b` (input on [`Block::encoder_input`], every other qubit in `|0>`).
/// Noise `p` after every gate (0 = noiseless).
pub fn css_encoder(c: &mut Circ, b: &Block, p: f64) {
    let (piv, lx, input) = css_encoder_plan(&b.code);
    let fan: Vec<(usize, usize)> = sup_of(lx)
        .into_iter()
        .filter(|&j| j != input)
        .map(|j| (b.q(input), b.q(j)))
        .collect();
    for &pr in &fan {
        c.cxn(&[pr], p);
    }
    let pivots: Vec<usize> = piv.iter().map(|e| b.q(e.0)).collect();
    c.g1n(G1::H, &pivots, p);
    for &(pv, row) in &piv {
        for j in sup_of(row) {
            if j != pv {
                c.cxn(&[(b.q(pv), b.q(j))], p);
            }
        }
    }
}

/// Flagged (Chao–Reichardt) measurement of one CSS stabilizer: returns `(ancilla record, flag record)`.
/// `order` lists the data qubits (physical) in CNOT order; the flag is coupled after the first and before
/// the last data CNOT.
pub fn flagged_measure(c: &mut Circ, ty: char, order: &[usize], a: usize, f: usize, p: f64) -> (usize, usize) {
    let w = order.len();
    assert!(w >= 2);
    c.r(&[a, f]);
    c.xerr(p, &[a, f]);
    if ty == 'X' {
        c.g1n(G1::H, &[a], p);
        c.cxn(&[(a, order[0])], p);
        c.cxn(&[(a, f)], p);
        for &d in &order[1..w - 1] {
            c.cxn(&[(a, d)], p);
        }
        c.cxn(&[(a, f)], p);
        c.cxn(&[(a, order[w - 1])], p);
        c.g1n(G1::H, &[a], p);
    } else {
        c.g1n(G1::H, &[f], p);
        c.cxn(&[(order[0], a)], p);
        c.cxn(&[(f, a)], p);
        for &d in &order[1..w - 1] {
            c.cxn(&[(d, a)], p);
        }
        c.cxn(&[(f, a)], p);
        c.cxn(&[(order[w - 1], a)], p);
        c.g1n(G1::H, &[f], p);
    }
    let r = c.m(p, &[a, f]);
    (r[0], r[1])
}

/// Unflagged measurement of one stabilizer with a dedicated ancilla in the given CNOT order.
pub fn plain_measure(c: &mut Circ, ty: char, order: &[usize], a: usize, p: f64) -> usize {
    c.r(&[a]);
    c.xerr(p, &[a]);
    if ty == 'X' {
        c.g1n(G1::H, &[a], p);
        for &d in order {
            c.cxn(&[(a, d)], p);
        }
        c.g1n(G1::H, &[a], p);
    } else {
        for &d in order {
            c.cxn(&[(d, a)], p);
        }
    }
    c.m(p, &[a])[0]
}

/// One flagged round over every stabilizer of `b` (X then Z), raw detectors on every ancilla and flag.
pub fn flagged_round(c: &mut Circ, b: &Block, a: usize, f: usize, p: f64) {
    for (ty, list) in [('X', &b.code.xs), ('Z', &b.code.zs)] {
        for &m in list.iter() {
            let order: Vec<usize> = sup_of(m).iter().map(|&j| b.q(j)).collect();
            let (ra, rf) = flagged_measure(c, ty, &order, a, f, p);
            c.det(&[ra]);
            c.det(&[rf]);
        }
    }
}

// ============================================================================
// Gadgets
// ============================================================================

/// A compiled open-port gadget with everything the oracle, the decoder and the metrics need.
pub struct Gadget {
    pub name: String,
    pub body: Circ,
    pub spec: OpenPortSpec,
    pub file: XdemFile2,
    pub map: FaultMap,
    pub model: OpenPortModel,
    /// Output stabilizers as physical Paulis on `n` oracle qubits (syndrome bit order).
    pub out_stabs: Vec<Pauli>,
    /// Output logical hosts (one per port).
    pub out_hosts: Vec<Host>,
    /// Noiseless raw detector values.
    pub ref_det: Vec<bool>,
    pub compile_time: Duration,
    pub text_bytes: usize,
}

/// Input-side description of a gadget.
pub struct InputSide {
    /// Physical encoder input qubit per logical port.
    pub qubits: Vec<usize>,
    /// Noiseless encoder (stim IR) taking the port qubits to the input code.
    pub encoder: Circ,
    /// Input code (with destabilizers when `frame`).
    pub code: CodeBlock,
    pub frame: bool,
}

pub struct OutputSide {
    pub code: CodeBlock,
    pub hosts: Vec<Host>,
    pub stabs: Vec<Pauli>,
    pub contract: Contract,
}

pub fn code_block(blocks: &[&Block], bare: &[usize], destabs: bool) -> CodeBlock {
    let mut cb = CodeBlock::default();
    for b in blocks {
        cb.logical_x.push(b.lx_str());
        cb.logical_z.push(b.lz_str());
        cb.stabilizers.extend(b.stab_strs());
        if destabs {
            cb.destabilizers.extend(b.destab_strs());
        }
    }
    for &q in bare {
        cb.logical_x.push(format!("X{q}"));
        cb.logical_z.push(format!("Z{q}"));
    }
    cb
}

/// Compile a gadget (traced) and precompute the oracle data. `n` = oracle qubit count.
pub fn build_gadget(
    name: &str,
    body: Circ,
    ideal: &str,
    input: InputSide,
    output: OutputSide,
    n: usize,
) -> Gadget {
    let k = input.qubits.len();
    let spec = OpenPortSpec {
        k,
        body: body.to_stim(),
        ideal: LogicalCircuit::parse(ideal, k).unwrap(),
        input_qubits: input.qubits.clone(),
        input_encoder: input.encoder.to_stim(),
        input_code: Some(input.code.clone()),
        input_frame: input.frame,
        output_code: output.code.clone(),
        contract: output.contract,
    };
    let t0 = Instant::now();
    let (file, map) = compile_open_port_traced(&spec).unwrap_or_else(|e| panic!("{name}: compile failed: {e:?}"));
    let compile_time = t0.elapsed();
    // The traced compile must be byte-identical to the untraced one, and round-trip through the format.
    let text = emit_v2(&file);
    let plain = xtim_rs::open_port::compile_open_port(&spec).unwrap();
    assert_eq!(emit_v2(&plain), text, "{name}: traced compile differs from untraced compile");
    let back = parse_v2(&text).unwrap_or_else(|e| panic!("{name}: parse_v2 failed: {e:?}"));
    assert_eq!(emit_v2(&back), text, "{name}: emit/parse round trip is not the identity");
    // Every traced alternative of the body must be present.
    check_fault_map_complete(name, &body, &map);
    let model = OpenPortModel::new(file.clone()).unwrap();
    // Noiseless reference detectors (zero input frame; any logical input).
    let mut st = FramedSuperposition::computational_zero(n);
    run_ideal(&mut st, &input.encoder);
    let br = run_body(vec![PBranch::new(st)], &body, &[]);
    let dets = body.detectors();
    let ref_det: Vec<bool> = dets.iter().map(|d| d.iter().fold(false, |a, &r| a ^ br[0].rec[r])).collect();
    for b in &br[1..] {
        let v: Vec<bool> = dets.iter().map(|d| d.iter().fold(false, |a, &r| a ^ b.rec[r])).collect();
        assert_eq!(v, ref_det, "{name}: a noiseless detector is not deterministic in the oracle");
    }
    Gadget {
        name: name.to_string(),
        text_bytes: text.len(),
        body,
        spec,
        file,
        map,
        model,
        out_stabs: output.stabs,
        out_hosts: output.hosts,
        ref_det,
        compile_time,
    }
}

/// The traced map must list every physical alternative of every body noise site and readout flip.
fn check_fault_map_complete(name: &str, body: &Circ, map: &FaultMap) {
    let mut count: HashMap<FaultSite, usize> = HashMap::new();
    for f in &map.faults {
        *count.entry(f.site).or_insert(0) += 1;
    }
    for (s, (_, n, _)) in body.sites().iter().enumerate() {
        let (slots, alts) = match n {
            Noise::Dep1(q) => (q.len(), 3),
            Noise::Dep2(q) => (q.len(), 15),
            Noise::XErr(q) | Noise::ZErr(q) => (q.len(), 1),
        };
        for slot in 0..slots {
            let c = count.get(&FaultSite::Noise { site: s, slot }).copied().unwrap_or(0);
            assert_eq!(c, alts, "{name}: site {s} slot {slot}: {c} traced alternatives, expected {alts}");
        }
    }
    for (r, &p) in body.readout_probs().iter().enumerate() {
        let c = count.get(&FaultSite::Readout { record: r }).copied().unwrap_or(0);
        assert_eq!(c, usize::from(p > 0.0), "{name}: readout record {r}: {c} traced flips");
    }
}

impl Gadget {
    pub fn k(&self) -> usize {
        self.file.port.k
    }

    pub fn n_in(&self) -> usize {
        self.file.n_in
    }

    /// Core line ids fired by a set of physical faults.
    pub fn lines_of(&self, faults: &[&BodyFault]) -> Vec<usize> {
        faults.iter().filter_map(|f| f.line).collect()
    }

    pub fn metrics(&self) -> String {
        let core = &self.file.core;
        let rot = self.file.rotatable_axes().iter().filter(|&&b| b).count();
        let nonpauli = (self.n_in()..core.num_lines())
            .filter(|&i| {
                core.tau_off[i] != core.tau_off[i + 1]
                    || core.rot_off[i] != core.rot_off[i + 1]
                    || core.late_off[i] != core.late_off[i + 1]
            })
            .count();
        format!(
            "{}: compile={:.3}ms d={} o={} r(gauge)={} m(hidden)={} axes={} rotatable={} directions={} \
             lines={} (input={} error={} non-Pauli={}) traced_alternatives={} trivial={} bytes={}",
            self.name,
            self.compile_time.as_secs_f64() * 1e3,
            core.d,
            core.o,
            core.r,
            core.m,
            core.axes.len(),
            rot,
            self.file.port.directions.len(),
            core.num_lines(),
            self.n_in(),
            self.file.num_errors(),
            nonpauli,
            self.map.faults.len(),
            self.map.faults.iter().filter(|f| f.line.is_none()).count(),
            self.text_bytes
        )
    }
}

// ============================================================================
// Physical oracle
// ============================================================================

#[derive(Clone)]
pub struct PBranch {
    pub w: f64,
    pub st: FramedSuperposition,
    pub rec: Vec<bool>,
}

impl PBranch {
    pub fn new(st: FramedSuperposition) -> Self {
        Self { w: 1.0, st, rec: Vec::new() }
    }
}

fn apply_g1(st: &mut FramedSuperposition, g: G1, q: usize) {
    match g {
        G1::H => st.apply_clifford(GateKind::H, q, 0),
        G1::S => st.apply_clifford(GateKind::S, q, 0),
        G1::Sdg => st.apply_clifford(GateKind::Sdg, q, 0),
        G1::X => st.apply_clifford(GateKind::X, q, 0),
        G1::Y => st.apply_clifford(GateKind::Y, q, 0),
        G1::Z => st.apply_clifford(GateKind::Z, q, 0),
        G1::T => st.apply_t(q, MAX_CHI),
        G1::Tdg => st.apply_tdg(q, MAX_CHI),
    }
    .unwrap();
}

pub fn apply_terms(st: &mut FramedSuperposition, terms: &[(char, usize)]) {
    for &(b, q) in terms {
        let g = match b {
            'X' => GateKind::X,
            'Y' => GateKind::Y,
            _ => GateKind::Z,
        };
        st.apply_clifford(g, q, 0).unwrap();
    }
}

/// Measure `p` (Hermitian), branching when the outcome is random. Returns `(branch, outcome bit)`.
pub fn measure_branches(b: PBranch, p: &Pauli) -> Vec<(PBranch, bool)> {
    let (pp, pm) = b.st.born_probabilities(p);
    if pm <= P_EPS {
        let mut b = b;
        assert_eq!(b.st.measure_pauli(p, 0.0), 1);
        b.w *= pp;
        vec![(b, false)]
    } else if pp <= P_EPS {
        let mut b = b;
        assert_eq!(b.st.measure_pauli(p, 1.0), -1);
        b.w *= pm;
        vec![(b, true)]
    } else {
        let mut b0 = b.clone();
        let mut b1 = b;
        assert_eq!(b0.st.measure_pauli(p, 0.0), 1);
        assert_eq!(b1.st.measure_pauli(p, 1.0), -1);
        b0.w *= pp;
        b1.w *= pm;
        vec![(b0, false), (b1, true)]
    }
}

/// Run a noiseless circuit with no measurements/branching (encoders).
pub fn run_ideal(st: &mut FramedSuperposition, c: &Circ) {
    for op in &c.ops {
        match op {
            Op::G1(g, qs) => {
                for &q in qs {
                    apply_g1(st, *g, q);
                }
            }
            Op::CX(ps) => {
                for &(a, b) in ps {
                    st.apply_clifford(GateKind::CX, a, b).unwrap();
                }
            }
            Op::Noise(..) => {}
            _ => panic!("run_ideal: only unitary ops"),
        }
    }
}

/// Execute `body` on every branch with the given traced faults injected (exactly where the compiler
/// places them). Random measurement/reset outcomes branch with exact weights.
pub fn run_body(branches: Vec<PBranch>, body: &Circ, faults: &[&BodyFault]) -> Vec<PBranch> {
    let mut cur = branches;
    for b in cur.iter_mut() {
        b.rec.clear();
    }
    let n = cur[0].st.n();
    let mut site = 0usize;
    let mut rec = 0usize;
    for op in &body.ops {
        match op {
            Op::G1(g, qs) => {
                for b in cur.iter_mut() {
                    for &q in qs {
                        apply_g1(&mut b.st, *g, q);
                    }
                }
            }
            Op::CX(ps) => {
                for b in cur.iter_mut() {
                    for &(c, t) in ps {
                        b.st.apply_clifford(GateKind::CX, c, t).unwrap();
                    }
                }
            }
            Op::R(qs) => {
                for &q in qs {
                    let z = Pauli::single(n, PauliBasis::Z, q);
                    let mut next = Vec::with_capacity(cur.len());
                    for b in cur {
                        for (mut nb, one) in measure_branches(b, &z) {
                            if one {
                                nb.st.apply_clifford(GateKind::X, q, 0).unwrap();
                            }
                            next.push(nb);
                        }
                    }
                    cur = next;
                }
            }
            Op::M(_, qs) => {
                for &q in qs {
                    let z = Pauli::single(n, PauliBasis::Z, q);
                    let flip = faults.iter().any(|f| f.site == FaultSite::Readout { record: rec });
                    let mut next = Vec::with_capacity(cur.len());
                    for b in cur {
                        for (mut nb, one) in measure_branches(b, &z) {
                            nb.rec.push(one ^ flip);
                            next.push(nb);
                        }
                    }
                    cur = next;
                    rec += 1;
                }
            }
            Op::Det(_) => {}
            Op::Noise(..) => {
                for f in faults {
                    if let FaultSite::Noise { site: s, .. } = f.site {
                        if s == site {
                            for b in cur.iter_mut() {
                                apply_terms(&mut b.st, &f.pauli);
                            }
                        }
                    }
                }
                site += 1;
            }
        }
    }
    cur
}

/// Measure a set of qubits and reset them to `|0>`, keeping the most likely branch only (used to
/// discard a block that is provably disentangled from everything else).
pub fn discard_reset(st: &mut FramedSuperposition, qubits: &[usize]) {
    let n = st.n();
    for &q in qubits {
        let z = Pauli::single(n, PauliBasis::Z, q);
        let (pp, _) = st.born_probabilities(&z);
        if pp >= 0.5 {
            st.measure_pauli(&z, 0.0);
        } else {
            st.measure_pauli(&z, 1.0);
            st.apply_clifford(GateKind::X, q, 0).unwrap();
        }
    }
}

// ============================================================================
// Logical tomography
// ============================================================================

/// Physical representatives of one logical qubit.
#[derive(Clone, Debug)]
pub struct Host {
    pub x: Pauli,
    pub z: Pauli,
}

impl Host {
    pub fn bare(n: usize, q: usize) -> Self {
        Self {
            x: Pauli::single(n, PauliBasis::X, q),
            z: Pauli::single(n, PauliBasis::Z, q),
        }
    }
}

/// Hermitian physical Pauli representing the logical `i^{#Y} X^x Z^z`.
pub fn logical_pauli(hosts: &[Host], x: u64, z: u64) -> Pauli {
    let mut p = Pauli::identity(hosts[0].x.n);
    let mut ny = 0u8;
    for (j, h) in hosts.iter().enumerate() {
        let (xb, zb) = ((x >> j) & 1 == 1, (z >> j) & 1 == 1);
        if xb {
            p = p.multiply(&h.x);
        }
        if zb {
            p = p.multiply(&h.z);
        }
        if xb && zb {
            ny += 1;
        }
    }
    p.phase = (p.phase + ny) & 3;
    p
}

/// `<P>` for every logical Pauli (index `x * 2^n + z`).
pub fn phys_pauli_vec(st: &FramedSuperposition, hosts: &[Host]) -> Vec<f64> {
    let n = hosts.len();
    let dim = 1u64 << n;
    let mut v = Vec::with_capacity((dim * dim) as usize);
    for x in 0..dim {
        for z in 0..dim {
            let p = logical_pauli(hosts, x, z);
            assert!(p.signed_hermitian().is_some(), "logical Pauli representative is not Hermitian");
            v.push(st.expectation(&p));
        }
    }
    v
}

pub fn open_pauli_vec(st: &LogicalState) -> Vec<f64> {
    let n = st.n;
    let dim = 1u64 << n;
    let qubits: Vec<usize> = (0..n).collect();
    let nrm = st.norm_sqr();
    let mut v = Vec::with_capacity((dim * dim) as usize);
    for x in 0..dim {
        for z in 0..dim {
            let mut a = st.amps.clone();
            LPauli::hermitian(x, z).apply(&mut a, &qubits);
            let mut e = 0.0;
            for (s, t) in st.amps.iter().zip(a.iter()) {
                e += (s.conj() * *t).re;
            }
            v.push(e / nrm);
        }
    }
    v
}

/// Fidelity `tr(ρσ)` from Pauli vectors (exact `|<a|b>|^2` for pure states).
pub fn pauli_overlap(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() / (a.len() as f64).sqrt()
}

// ============================================================================
// Lockstep per-history comparison
// ============================================================================

#[derive(Clone)]
pub struct OBranch {
    pub w: f64,
    pub st: LogicalState,
}

/// One gadget application inside a chain.
#[derive(Clone)]
pub struct RunStep<'a> {
    pub g: &'a Gadget,
    /// Logical qubits (indices into the live state) the gadget acts on.
    pub lq: Vec<usize>,
    pub faults: Vec<&'a BodyFault>,
}

#[derive(Clone)]
pub enum Step<'a> {
    Run(RunStep<'a>),
    /// Ideal logical Z measurement of `lq` (destructive): the outcome selects the next `Adaptive`
    /// step; `clear_frame` bits are dropped from the carried frame and `reset_phys` are reset to |0>,
    /// after which the logical qubit is hosted by `reset_host` (in |0>).
    MeasureZ {
        lq: usize,
        clear_frame: u64,
        reset_phys: Vec<usize>,
        reset_host: Host,
    },
    /// Run `on0` / `on1` according to the last `MeasureZ` outcome (`None` = nothing to run).
    Adaptive {
        on0: Option<RunStep<'a>>,
        on1: Option<RunStep<'a>>,
    },
}

#[derive(Default, Debug, Clone)]
pub struct CmpStats {
    pub histories: usize,
    pub keys: usize,
    pub seams: usize,
    pub max_dp: f64,
    pub max_dvec: f64,
    pub max_infid: f64,
    pub nonpauli_steps: usize,
    pub multi_branch_keys: usize,
    pub nontrivial_frames: usize,
    pub fast_path_checks: usize,
}

impl CmpStats {
    pub fn merge(&mut self, o: &CmpStats) {
        self.histories += o.histories;
        self.keys += o.keys;
        self.seams += o.seams;
        self.max_dp = self.max_dp.max(o.max_dp);
        self.max_dvec = self.max_dvec.max(o.max_dvec);
        self.max_infid = self.max_infid.max(o.max_infid);
        self.nonpauli_steps += o.nonpauli_steps;
        self.multi_branch_keys += o.multi_branch_keys;
        self.nontrivial_frames += o.nontrivial_frames;
        self.fast_path_checks += o.fast_path_checks;
    }
}

pub struct Chain<'a> {
    pub n_phys: usize,
    pub steps: Vec<Step<'a>>,
    /// Initial logical hosts (incl. the Choi reference) and states.
    pub hosts: Vec<Host>,
    pub open0: LogicalState,
    pub phys0: FramedSuperposition,
}

fn ens_vec_open(ens: &[OBranch]) -> (f64, Vec<f64>) {
    let w: f64 = ens.iter().map(|b| b.w).sum();
    let mut acc: Vec<f64> = Vec::new();
    for b in ens {
        let v = open_pauli_vec(&b.st);
        if acc.is_empty() {
            acc = vec![0.0; v.len()];
        }
        for (a, x) in acc.iter_mut().zip(v) {
            *a += b.w * x;
        }
    }
    (w, acc)
}

fn ens_vec_phys(ens: &[PBranch], hosts: &[Host]) -> (f64, Vec<f64>) {
    let w: f64 = ens.iter().map(|b| b.w).sum();
    let mut acc: Vec<f64> = Vec::new();
    for b in ens {
        let v = phys_pauli_vec(&b.st, hosts);
        if acc.is_empty() {
            acc = vec![0.0; v.len()];
        }
        for (a, x) in acc.iter_mut().zip(v) {
            *a += b.w * x;
        }
    }
    (w, acc)
}

/// Compare two conditional ensembles (probability and normalized logical state).
fn compare_ens(what: &str, open: &[OBranch], phys: &[PBranch], hosts: &[Host], stats: &mut CmpStats) {
    let (wo, vo) = ens_vec_open(open);
    let (wp, vp) = ens_vec_phys(phys, hosts);
    let dp = (wo - wp).abs();
    assert!(dp < 1e-10, "{what}: conditional probability mismatch open={wo} phys={wp}");
    stats.max_dp = stats.max_dp.max(dp);
    if wo < 1e-14 {
        return;
    }
    let no: Vec<f64> = vo.iter().map(|x| x / wo).collect();
    let np: Vec<f64> = vp.iter().map(|x| x / wp).collect();
    let dv = no.iter().zip(&np).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(dv < 1e-9, "{what}: logical state mismatch (max |d<P>| = {dv:e})");
    stats.max_dvec = stats.max_dvec.max(dv);
    let purity_o = pauli_overlap(&no, &no);
    let purity_p = pauli_overlap(&np, &np);
    if (purity_o - 1.0).abs() < 1e-9 && (purity_p - 1.0).abs() < 1e-9 {
        let inf = 1.0 - pauli_overlap(&no, &np);
        assert!(inf < 1e-12, "{what}: infidelity {inf:e}");
        stats.max_infid = stats.max_infid.max(inf);
    }
    stats.seams += 1;
}

fn phys_key(g: &Gadget, b: &PBranch, dets: &[Vec<usize>]) -> OutcomeKey {
    let d = dets.len();
    let mut dv = vec![0u64; words(d)];
    for (i, det) in dets.iter().enumerate() {
        let v = det.iter().fold(false, |a, &r| a ^ b.rec[r]) ^ g.ref_det[i];
        if v {
            dv[i >> 6] |= 1u64 << (i & 63);
        }
    }
    let mut s = 0u64;
    for (i, p) in g.out_stabs.iter().enumerate() {
        let e = b.st.expectation(p);
        assert!(
            (e.abs() - 1.0).abs() < 1e-9,
            "{}: output stabilizer {i} has expectation {e} (seam syndrome is not definite)",
            g.name
        );
        if e < 0.0 {
            s |= 1u64 << i;
        }
    }
    OutcomeKey { detectors: BitMask::from_words(&dv), syndrome: BitMask::from_u64(s) }
}

/// Exact open-port ensemble update by every Kraus branch, grouped by outcome key.
pub fn open_apply(g: &Gadget, ids: &[usize], lq: &[usize], ens: &[OBranch]) -> BTreeMap<OutcomeKey, Vec<OBranch>> {
    let c = g.model.compose(ids);
    let kb = kraus_branches(&g.model, &c).unwrap();
    let mut out: BTreeMap<OutcomeKey, Vec<OBranch>> = BTreeMap::new();
    for e in ens {
        for (key, km) in &kb {
            let mut s = e.st.clone();
            apply_matrix(&mut s.amps, km, lq);
            let nrm = s.norm_sqr();
            if nrm * e.w <= 1e-16 {
                continue;
            }
            let inv = 1.0 / nrm.sqrt();
            for a in s.amps.iter_mut() {
                *a = *a * inv;
            }
            out.entry(key.clone()).or_default().push(OBranch { w: e.w * nrm, st: s });
        }
    }
    out
}

struct DfsCtx<'a> {
    chain: &'a Chain<'a>,
    stats: CmpStats,
    label: String,
}

/// Compare the open-port chain against the physical oracle on every history (keys and logical
/// measurement outcomes), with the given faults injected.
pub fn compare_chain(chain: &Chain, label: &str) -> CmpStats {
    let mut ctx = DfsCtx {
        chain,
        stats: CmpStats::default(),
        label: label.to_string(),
    };
    let open = vec![OBranch {
        w: 1.0,
        st: chain.open0.clone(),
    }];
    let phys = vec![PBranch::new(chain.phys0.clone())];
    dfs(&mut ctx, 0, open, phys, chain.hosts.clone(), 0, false, String::new());
    ctx.stats
}

#[allow(clippy::too_many_arguments)]
fn dfs(
    ctx: &mut DfsCtx,
    i: usize,
    open: Vec<OBranch>,
    phys: Vec<PBranch>,
    hosts: Vec<Host>,
    frame: u64,
    last_m: bool,
    hist: String,
) {
    if i == ctx.chain.steps.len() {
        ctx.stats.histories += 1;
        return;
    }
    let step = ctx.chain.steps[i].clone();
    let run = match step {
        Step::Run(r) => r,
        Step::Adaptive { on0, on1 } => {
            match if last_m { on1 } else { on0 } {
                Some(r) => r,
                None => {
                    dfs(ctx, i + 1, open, phys, hosts, frame, last_m, hist);
                    return;
                }
            }
        }
        Step::MeasureZ {
            lq,
            clear_frame,
            reset_phys,
            reset_host,
        } => {
            for m in [false, true] {
                let mut o2 = Vec::new();
                for b in &open {
                    let mut s = b.st.clone();
                    let pr = s.project(lq, xtim_rs::open_port::Basis::Z, m);
                    if pr * b.w > 1e-16 {
                        if m {
                            LPauli::hermitian(1, 0).apply(&mut s.amps, &[lq]);
                        }
                        o2.push(OBranch { w: b.w * pr, st: s });
                    }
                }
                let mut p2 = Vec::new();
                for b in &phys {
                    for (mut nb, one) in measure_branches(b.clone(), &hosts[lq].z) {
                        if one == m {
                            discard_reset(&mut nb.st, &reset_phys);
                            p2.push(nb);
                        }
                    }
                }
                let mut h2 = hosts.clone();
                h2[lq] = reset_host.clone();
                let what = format!("{} | {hist} M{}={}", ctx.label, lq, u8::from(m));
                compare_ens(&what, &o2, &p2, &h2, &mut ctx.stats);
                if o2.is_empty() {
                    continue;
                }
                dfs(ctx, i + 1, o2, p2, h2, frame & !clear_frame, m, format!("{hist} m={}", u8::from(m)));
            }
            return;
        }
    };
    let g = run.g;
    let mut ids = g.model.input_ids(&BitMask::from_u64(frame)).unwrap();
    if frame != 0 {
        ctx.stats.nontrivial_frames += 1;
    }
    ids.extend(g.lines_of(&run.faults));
    let comp = g.model.compose(&ids);
    let pauli_only = comp.eta.iter().all(|&e| e == 0);
    if !pauli_only {
        ctx.stats.nonpauli_steps += 1;
    }
    let omap = open_apply(g, &ids, &run.lq, &open);
    // Production fast path must agree with the exact Kraus branch for Pauli composites.
    if pauli_only && open.len() == 1 && omap.len() == 1 {
        let gad = xtim_rs::open_port::OpenPortGadget::new(g.file.clone(), 1).unwrap();
        let mut s = open[0].st.clone();
        let mut rng = xtim_rs::open_port::ShotRng::new(7);
        let out = gad.apply_lines(&mut s, &run.lq, &ids, &mut rng).unwrap();
        let (k, v) = omap.iter().next().unwrap();
        assert_eq!(&out.key, k, "{}: apply_lines key differs from kraus_branches", g.name);
        let f = s.fidelity(&v[0].st.amps);
        assert!((1.0 - f).abs() < 1e-12, "{}: apply_lines state differs (F={f})", g.name);
        ctx.stats.fast_path_checks += 1;
    }
    let dets = g.body.detectors();
    let mut pmap: BTreeMap<OutcomeKey, Vec<PBranch>> = BTreeMap::new();
    for b in phys {
        for nb in run_body(vec![b], &g.body, &run.faults) {
            if nb.w <= 1e-16 {
                continue;
            }
            let key = phys_key(g, &nb, &dets);
            pmap.entry(key).or_default().push(nb);
        }
    }
    let mut keys: Vec<&OutcomeKey> = omap.keys().chain(pmap.keys()).collect();
    keys.sort();
    keys.dedup();
    let mut h2 = hosts.clone();
    for (j, &q) in run.lq.iter().enumerate() {
        h2[q] = g.out_hosts[j].clone();
    }
    let keys: Vec<OutcomeKey> = keys.into_iter().cloned().collect();
    for key in keys {
        let o2 = omap.get(&key).cloned().unwrap_or_default();
        let p2 = pmap.get(&key).cloned().unwrap_or_default();
        let wo: f64 = o2.iter().map(|b| b.w).sum();
        let wp: f64 = p2.iter().map(|b| b.w).sum();
        let what = format!(
            "{} | {hist} {}[{}] key(d={:?},s={})",
            ctx.label, g.name, i, key.detectors, key.syndrome
        );
        assert!(
            (wo - wp).abs() < 1e-10,
            "{what}: outcome probability mismatch open={wo} phys={wp}"
        );
        if wo < 1e-14 {
            continue;
        }
        if o2.len() > 1 || p2.len() > 1 {
            ctx.stats.multi_branch_keys += 1;
        }
        ctx.stats.keys += 1;
        compare_ens(&what, &o2, &p2, &h2, &mut ctx.stats);
        dfs(ctx, i + 1, o2, p2, h2.clone(), key.syndrome.low_u64(), last_m, format!("{hist} {}:{}", g.name, ctx.stats.keys));
    }
}

/// Bell state between logical qubit `a` and `b` on an `n`-qubit logical state.
pub fn bell_logical(n: usize, a: usize, b: usize) -> LogicalState {
    let mut s = LogicalState::zero(n);
    let c = LogicalCircuit::parse(&format!("H {a} CX {a} {b}"), n).unwrap();
    s.apply_circuit(&c, &(0..n).collect::<Vec<_>>());
    s
}

// ============================================================================
// Decoder: multi-hypothesis single-fault tracker over xdem 2 line data
// ============================================================================

/// Per-line linear data of a Pauli line.
#[derive(Clone, Debug)]
pub struct LineData {
    pub det: Vec<u64>,
    pub s: u64,
    /// Bell-flip logical Pauli (gadget-local).
    pub l: LPauli,
    pub pauli: bool,
}

/// One single-fault explanation: output frame flips and logical effect (gadget-local).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ent {
    pub s: u64,
    pub l: LPauli,
}

pub struct DecGadget {
    pub name: String,
    pub k: usize,
    pub n_in: usize,
    pub v: CMatrix,
    pub lines: Vec<LineData>,
    /// Detector pattern -> single-fault explanations (Pauli lines, and every Kraus branch of a
    /// rotating line whose branch acts as a logical Pauli after V).
    pub table: BTreeMap<Vec<u64>, Vec<Ent>>,
    /// Single-fault explanations with an empty detector pattern but a nontrivial frame/logical effect.
    pub tails: Vec<Ent>,
    pub d_words: usize,
    /// Rotating (non-Pauli) error lines expanded into their exact Kraus branches.
    pub kraus_expanded: usize,
    /// Kraus branches of rotating lines that are not a logical Pauli after V (not Pauli-correctable).
    pub non_pauli_residual: usize,
}

impl DecGadget {
    pub fn new(g: &Gadget) -> Self {
        let m = &g.model;
        let nl = g.file.core.num_lines();
        let k = g.k();
        let v = circuit_matrix(&g.file.port.ideal, k);
        let vd = v.adjoint();
        let d_words = words(g.file.core.d);
        let mut lines = Vec::with_capacity(nl);
        for i in 0..nl {
            let c = m.compose(&[i]);
            let pauli = c.eta.iter().all(|&e| e == 0);
            lines.push(LineData {
                det: c.d.to_padded_words(d_words),
                s: c.s.low_u64(),
                l: LPauli::from_bell_flips(c.lx, c.lz),
                pauli,
            });
        }
        let mut table: BTreeMap<Vec<u64>, Vec<Ent>> = BTreeMap::new();
        let mut tails: Vec<Ent> = Vec::new();
        let push = |det: Vec<u64>, e: Ent, table: &mut BTreeMap<Vec<u64>, Vec<Ent>>, tails: &mut Vec<Ent>| {
            if det.iter().all(|&w| w == 0) {
                if (e.s != 0 || !e.l.is_identity_xz()) && !tails.contains(&e) {
                    tails.push(e);
                }
            } else {
                let v = table.entry(det).or_default();
                if !v.contains(&e) {
                    v.push(e);
                }
            }
        };
        let mut kraus_expanded = 0;
        let mut non_pauli_residual = 0;
        for i in g.n_in()..nl {
            let ld = &lines[i];
            if ld.pauli {
                // Cross-check the Bell-flip reading against the exact instrument (single branch).
                let kb = kraus_branches(m, &m.compose(&[i])).unwrap();
                assert_eq!(kb.len(), 1, "{}: Pauli line {i} has {} branches", g.name, kb.len());
                let (_, p) = pauli_decompose(&kb[0].1.mul(&vd), k, 1e-9).expect("Pauli line branch is not K V");
                let lp = LPauli::hermitian(p.x, p.z);
                assert!(
                    lp.x == ld.l.x
                        && lp.z == ld.l.z
                        && kb[0].0.syndrome.low_u64() == ld.s
                        && kb[0].0.detectors.to_padded_words(d_words) == ld.det,
                    "{}: Pauli line {i} Bell-flip reading disagrees with kraus_branches",
                    g.name
                );
                push(ld.det.clone(), Ent { s: ld.s, l: ld.l }, &mut table, &mut tails);
                continue;
            }
            kraus_expanded += 1;
            for (key, km) in kraus_branches(m, &m.compose(&[i])).unwrap() {
                match pauli_decompose(&km.mul(&vd), k, 1e-9) {
                    Some((_, p)) => push(
                        key.detectors.to_padded_words(d_words),
                        Ent {
                            s: key.syndrome.low_u64(),
                            l: LPauli::hermitian(p.x, p.z),
                        },
                        &mut table,
                        &mut tails,
                    ),
                    None => non_pauli_residual += 1,
                }
            }
        }
        Self {
            name: g.name.clone(),
            k,
            n_in: g.n_in(),
            v,
            lines,
            table,
            tails,
            d_words,
            kraus_expanded,
            non_pauli_residual,
        }
    }

    /// `V P V^†` for a gadget-local Pauli (phase dropped).
    pub fn conj(&self, p: LPauli) -> LPauli {
        if p.is_identity_xz() {
            return LPauli::IDENTITY;
        }
        let m = self.v.mul(&lpauli_matrix(&p, self.k)).mul(&self.v.adjoint());
        let (_, w) = pauli_decompose(&m, self.k, 1e-9).expect("V P V^dag is not a Pauli");
        LPauli::hermitian(w.x, w.z)
    }

    fn frame_sum(&self, f: u64) -> (Vec<u64>, u64, LPauli) {
        let mut d = vec![0u64; self.d_words];
        let mut s = 0u64;
        let mut l = LPauli::IDENTITY;
        for i in 0..self.n_in {
            if (f >> i) & 1 == 1 {
                wxor(&mut d, &self.lines[i].det);
                s ^= self.lines[i].s;
                l = l.mul(&self.lines[i].l);
            }
        }
        (d, s, l)
    }
}

pub fn to_global(p: LPauli, lq: &[usize]) -> LPauli {
    let mut x = 0u64;
    let mut z = 0u64;
    for (j, &q) in lq.iter().enumerate() {
        if (p.x >> j) & 1 == 1 {
            x |= 1 << q;
        }
        if (p.z >> j) & 1 == 1 {
            z |= 1 << q;
        }
    }
    LPauli::hermitian(x, z)
}

pub fn to_local(p: LPauli, lq: &[usize]) -> LPauli {
    let mut x = 0u64;
    let mut z = 0u64;
    for (j, &q) in lq.iter().enumerate() {
        if (p.x >> q) & 1 == 1 {
            x |= 1 << j;
        }
        if (p.z >> q) & 1 == 1 {
            z |= 1 << j;
        }
    }
    LPauli::hermitian(x, z)
}

fn strip(p: LPauli, lq: &[usize]) -> LPauli {
    let mut m = 0u64;
    for &q in lq {
        m |= 1 << q;
    }
    LPauli::hermitian(p.x & !m, p.z & !m)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hyp {
    pub f: u64,
    /// Pending logical Pauli error (global logical indices), phase dropped.
    pub l: LPauli,
    pub w: u32,
}

/// Syndrome -> minimal-weight physical correction (logical part) for one code block.
pub struct SynTable {
    pub map: HashMap<u64, (u32, LPauli)>,
}

impl SynTable {
    /// `stab` bit order as in `Block::stab_strs`; only errors over `kinds` (subset of "XYZ").
    /// Logical part bits refer to logical qubit 0.
    pub fn new(code: &CssCode, kinds: &str, stab_mask: u64) -> Self {
        let n = code.n;
        let nx = code.xs.len();
        // A single-qubit Pauli e on qubit q: (xbit, zbit).
        let syn = |ex: u128, ez: u128| -> u64 {
            let mut s = 0u64;
            for (i, &m) in code.xs.iter().enumerate() {
                if (m & ez).count_ones() & 1 == 1 {
                    s |= 1 << i;
                }
            }
            for (i, &m) in code.zs.iter().enumerate() {
                if (m & ex).count_ones() & 1 == 1 {
                    s |= 1 << (nx + i);
                }
            }
            s & stab_mask
        };
        let lpart = |ex: u128, ez: u128| -> LPauli {
            let x = u64::from((ex & code.lz).count_ones() & 1 == 1);
            let z = u64::from((ez & code.lx).count_ones() & 1 == 1);
            LPauli::hermitian(x, z)
        };
        let mut singles: Vec<(u128, u128)> = Vec::new();
        for q in 0..n {
            for k in kinds.chars() {
                let (x, z) = match k {
                    'X' => (1u128 << q, 0),
                    'Z' => (0, 1u128 << q),
                    _ => (1u128 << q, 1u128 << q),
                };
                singles.push((x, z));
            }
        }
        let mut map: HashMap<u64, (u32, LPauli)> = HashMap::new();
        map.insert(0, (0, LPauli::IDENTITY));
        let mut frontier: Vec<(u128, u128)> = vec![(0, 0)];
        for w in 1..=4u32 {
            let mut next = Vec::new();
            for &(fx, fz) in &frontier {
                for &(sx, sz) in &singles {
                    let (ex, ez) = (fx ^ sx, fz ^ sz);
                    let s = syn(ex, ez);
                    if let std::collections::hash_map::Entry::Vacant(v) = map.entry(s) {
                        v.insert((w, lpart(ex, ez)));
                        next.push((ex, ez));
                    }
                }
            }
            frontier = next;
            if frontier.is_empty() {
                break;
            }
        }
        Self { map }
    }
}

#[derive(Clone)]
pub struct Decoder {
    pub hyps: Vec<Hyp>,
    /// Tail candidates of the previous gadget: (frame bits, global logical effect).
    prev_tails: Vec<(u64, LPauli)>,
    pub ambiguous_steps: usize,
    pub unexplained: usize,
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Decoder {
    pub fn new() -> Self {
        Self {
            hyps: vec![Hyp {
                f: 0,
                l: LPauli::IDENTITY,
                w: 0,
            }],
            prev_tails: Vec::new(),
            ambiguous_steps: 0,
            unexplained: 0,
        }
    }

    fn prune(&mut self) {
        let wmin = self.hyps.iter().map(|h| h.w).min().unwrap_or(0);
        self.hyps.retain(|h| h.w == wmin);
        self.hyps.sort_by_key(|h| (h.f, h.l.x, h.l.z));
        self.hyps.dedup_by_key(|h| (h.f, h.l.x, h.l.z));
        if self.hyps.len() > 64 {
            self.hyps.truncate(64);
        }
    }

    /// Consensus correction on `scope` logical qubits: if every hypothesis agrees on its pending
    /// logical error there, return it and clear it from every hypothesis.
    pub fn consensus(&mut self, scope: &[usize]) -> LPauli {
        let first = to_local(self.hyps[0].l, scope);
        if self.hyps.iter().all(|h| {
            let p = to_local(h.l, scope);
            p.x == first.x && p.z == first.z
        }) {
            for h in self.hyps.iter_mut() {
                h.l = strip(h.l, scope);
            }
            to_global(first, scope)
        } else {
            self.ambiguous_steps += 1;
            LPauli::IDENTITY
        }
    }

    /// Process one gadget outcome (detectors only). Returns the consensus correction (global).
    pub fn step(&mut self, dg: &DecGadget, lq: &[usize], det: &BitMask) -> LPauli {
        let det_words = det.to_padded_words(dg.d_words);
        let tails: Vec<(u64, LPauli)> = self
            .prev_tails
            .iter()
            .filter(|(s, _)| dg.n_in >= 64 || s >> dg.n_in == 0)
            .cloned()
            .collect();
        let mut next: Vec<Hyp> = Vec::new();
        for h in &self.hyps {
            let (fd, fs, fl) = dg.frame_sum(h.f);
            let mut r = det_words.clone();
            wxor(&mut r, &fd);
            let pend_local = dg.conj(to_local(h.l, lq));
            let base_l = strip(h.l, lq).mul(&to_global(pend_local.mul(&fl), lq));
            let mut push = |w: u32, s: u64, l: LPauli| {
                next.push(Hyp {
                    f: fs ^ s,
                    l: LPauli::hermitian(base_l.mul(&l).x, base_l.mul(&l).z),
                    w: h.w + w,
                });
            };
            let zero = r.iter().all(|&x| x == 0);
            let mut found = false;
            if zero {
                push(0, 0, LPauli::IDENTITY);
                found = true;
            }
            if let Some(es) = dg.table.get(&r) {
                for e in es {
                    push(1, e.s, to_global(e.l, lq));
                }
                found = true;
            }
            for &(ts, tl) in &tails {
                let (td, tsum, tlin) = dg.frame_sum(ts);
                let tl2 = to_global(dg.conj(to_local(tl, lq)).mul(&tlin), lq).mul(&strip(tl, lq));
                let mut r2 = r.clone();
                wxor(&mut r2, &td);
                if r2.iter().all(|&x| x == 0) {
                    push(1, tsum, tl2);
                    found = true;
                } else if let Some(es) = dg.table.get(&r2) {
                    for e in es {
                        push(2, tsum ^ e.s, tl2.mul(&to_global(e.l, lq)));
                    }
                    found = true;
                }
            }
            if !found {
                // Weight-2 within the gadget.
                for (pat, es1) in dg.table.iter() {
                    let mut r2 = r.clone();
                    wxor(&mut r2, pat);
                    if let Some(es2) = dg.table.get(&r2) {
                        let (a, b) = (&es1[0], &es2[0]);
                        push(2, a.s ^ b.s, to_global(a.l.mul(&b.l), lq));
                        found = true;
                        break;
                    }
                }
            }
            if !found {
                self.unexplained += 1;
                push(10, 0, LPauli::IDENTITY);
            }
        }
        self.hyps = next;
        self.prune();
        self.prev_tails = dg.tails.iter().map(|e| (e.s, to_global(e.l, lq))).collect();
        self.consensus(lq)
    }

    /// Commit the X-type part of the tracked error (frame bits `xmask`, logical X on `lq`) before a gate
    /// that cannot carry an X-type frame (a transversal non-Clifford gate). Succeeds iff every hypothesis
    /// agrees on that part (or `force`, which keeps the first hypothesis' choice) and returns
    /// `(frame flip, logical X correction)`. X-type tails of the previous gadget are dropped: a silent X
    /// fault that was not committed is a weight-1 physical error entering the next gadget, which that
    /// gadget's own single-fault table explains.
    pub fn commit_x(&mut self, xmask: u64, lq: usize, force: bool) -> Option<(u64, LPauli)> {
        let f0 = self.hyps[0].f & xmask;
        let x0 = (self.hyps[0].l.x >> lq) & 1;
        let same = |h: &Hyp| h.f & xmask == f0 && (h.l.x >> lq) & 1 == x0;
        if !self.hyps.iter().all(same) {
            if !force {
                return None;
            }
            self.ambiguous_steps += 1;
            self.hyps.retain(same);
        }
        for h in self.hyps.iter_mut() {
            h.f &= !xmask;
            h.l = LPauli::hermitian(h.l.x & !(1 << lq), h.l.z);
        }
        self.prev_tails.retain(|(s, l)| s & xmask == 0 && (l.x >> lq) & 1 == 0);
        self.prune();
        Some((f0, LPauli::hermitian(x0 << lq, 0)))
    }

    /// Destructive Z readout of a block whose frame bits are `nbits` bits at `shift` and whose logical
    /// qubit is `lq`: `observed` are the readout-visible syndrome bits (block-local, `vis_mask`). Only the
    /// X component of the pending logical error matters for a Z readout, so consensus is required on it
    /// alone. Returns the logical correction on `lq` (applied before the measurement); afterwards the
    /// block's frame bits and pending logical are dropped.
    pub fn readout(&mut self, table: &SynTable, shift: usize, nbits: usize, vis_mask: u64, lq: usize, observed: u64) -> LPauli {
        self.decode_block(table, shift, nbits, vis_mask, lq, observed, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &mut self,
        table: &SynTable,
        shift: usize,
        nbits: usize,
        vis_mask: u64,
        lq: usize,
        observed: u64,
        z_readout: bool,
    ) -> LPauli {
        let bmask = ((1u64 << nbits) - 1) << shift;
        let mut next = Vec::new();
        for h in &self.hyps {
            let pred = (h.f >> shift) & vis_mask;
            let delta = (observed & vis_mask) ^ pred;
            let (w, lp) = table.map.get(&delta).copied().unwrap_or((10, LPauli::IDENTITY));
            let l = h.l.mul(&to_global(lp, &[lq]));
            next.push(Hyp {
                f: h.f,
                l: LPauli::hermitian(l.x, l.z),
                w: h.w + w,
            });
        }
        self.hyps = next;
        self.prune();
        let corr = if z_readout {
            let xb = (self.hyps[0].l.x >> lq) & 1;
            if self.hyps.iter().all(|h| (h.l.x >> lq) & 1 == xb) {
                LPauli::hermitian(xb << lq, 0)
            } else {
                self.ambiguous_steps += 1;
                LPauli::IDENTITY
            }
        } else {
            self.consensus(&[lq])
        };
        for h in self.hyps.iter_mut() {
            h.f &= !bmask;
            h.l = strip(h.l, &[lq]);
        }
        self.prev_tails.retain(|(s, _)| s & bmask == 0);
        self.prune();
        corr
    }

    /// Final ideal syndrome round of one block (all bits visible). Returns the correction to apply.
    ///
    /// The final round is a noiseless extraction seam like any other: exactly as in [`Self::step`], a
    /// silent fault of the previous gadget (a tail) explains a syndrome change with weight 1 and its exact
    /// circuit-level logical effect. Only syndromes that no tail explains fall back to the min-weight
    /// perfect-syndrome table (which, e.g., cannot tell a correlated X_a Z_b hook from a Y_c X_d of the same
    /// weight differing by a logical).
    pub fn finish(&mut self, table: &SynTable, shift: usize, nbits: usize, lq: usize, observed: u64) -> LPauli {
        let m = (1u64 << nbits) - 1;
        let bmask = m << shift;
        let tails = std::mem::take(&mut self.prev_tails);
        let mut extra = Vec::new();
        for h in &self.hyps {
            for &(ts, tl) in &tails {
                if ts != 0 && ts & !bmask == 0 && ((h.f ^ ts) >> shift) & m == observed & m {
                    let l = h.l.mul(&tl);
                    extra.push(Hyp {
                        f: h.f ^ ts,
                        l: LPauli::hermitian(l.x, l.z),
                        w: h.w + 1,
                    });
                }
            }
        }
        self.hyps.extend(extra);
        let c = self.decode_block(table, shift, nbits, m, lq, observed, false);
        // Any remaining pending logical (other qubits) is applied as well.
        let rest = self.hyps[0].l;
        c.mul(&rest)
    }
}

pub fn pauli_circuit(p: LPauli, lq: &[usize]) -> LogicalCircuit {
    let local = to_local(p, lq);
    let mut s = String::new();
    for j in 0..lq.len() {
        let x = (local.x >> j) & 1 == 1;
        let z = (local.z >> j) & 1 == 1;
        if x {
            s.push_str(&format!("X {j} "));
        }
        if z {
            s.push_str(&format!("Z {j} "));
        }
    }
    if s.is_empty() {
        LogicalCircuit::identity()
    } else {
        LogicalCircuit::parse(s.trim(), lq.len()).unwrap()
    }
}

pub fn apply_global_pauli(st: &mut LogicalState, p: LPauli) {
    let q: Vec<usize> = (0..st.n).collect();
    LPauli::hermitian(p.x, p.z).apply(&mut st.amps, &q);
}

// ============================================================================
// Sampling helpers
// ============================================================================

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Exact distribution of the number of faulty sites (Poisson-binomial), truncated at `wmax`.
pub fn weight_distribution(ps: &[f64], wmax: usize) -> Vec<f64> {
    let mut d = vec![0.0; wmax + 2];
    d[0] = 1.0;
    for &p in ps {
        for w in (0..=wmax + 1).rev() {
            let stay = d[w] * (1.0 - p);
            let from = if w > 0 { d[w - 1] * p } else { 0.0 };
            d[w] = stay + from;
        }
    }
    // d[wmax + 1] accumulates "exactly wmax+1"; replace by the tail mass.
    let head: f64 = d[..=wmax].iter().sum();
    d[wmax + 1] = (1.0 - head).max(0.0);
    d
}

/// Sample `w` distinct sites with probability ∝ Π p_i/(1-p_i) (exact conditional Bernoulli via
/// rejection of independent draws from the alias of r_i).
pub fn sample_sites(cum: &[f64], w: usize, rng: &mut Rng) -> Vec<usize> {
    let total = *cum.last().unwrap();
    loop {
        let mut v: Vec<usize> = (0..w)
            .map(|_| {
                let u = rng.f64() * total;
                cum.partition_point(|&c| c <= u).min(cum.len() - 1)
            })
            .collect();
        v.sort_unstable();
        let before = v.len();
        v.dedup();
        if v.len() == before {
            return v;
        }
    }
}

pub fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let t0 = Instant::now();
    let r = f();
    (r, t0.elapsed())
}

/// Scale a workload down in debug builds (full coverage in release).
pub fn scale(release: usize, debug: usize) -> usize {
    if cfg!(debug_assertions) {
        debug
    } else {
        release
    }
}

pub fn cx_identity() -> Cx {
    Cx::ONE
}
