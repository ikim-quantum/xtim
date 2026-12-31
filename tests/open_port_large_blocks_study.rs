//! Adversarial end-to-end study of `xdem 2` open logical ports on large blocks.
//!
//! **2A: rotated surface code [[9,1,3]]** (9 data + 8 ancillas, hook-safe CNOT orders, 8
//! destabilizers). Two layouts L0 / L1 are related by transversal H (stabilizer types and logical
//! directions swap). Gadgets: multi-round noisy QEC (encoded I, 3 rounds), transversal H (L0 <-> L1),
//! logical Z, and teleported S / T (noisy non-FT injection into a second surface-code block,
//! transversal CX, two extraction rounds on both blocks, readout noise). The S correction of a T
//! teleport is itself an S teleport, whose correction is a compiled logical-Z gadget. First-round
//! detectors are raw (time-boundary detectors against the carried `pauli_frame`); later rounds compare
//! consecutive rounds.
//!
//! **2B: [[15,1,3]] quantum Reed-Muller code** with transversal T (T^⊗15 = logical T^dag),
//! DEPOLARIZE1 before and after T^⊗15 and flagged extraction of all 14 stabilizers. X/Y faults before
//! T^⊗15 are rotating (non-Pauli) lines that the extraction collapses into random Pauli branches.
//!
//! Every gadget is compiled with `compile_open_port_traced` and checked trajectory by trajectory
//! against an independent `FramedSuperposition` oracle (outcome keys, conditional probabilities,
//! logical states incl. phases via Choi references). A decoder driven only by `xdem 2` line data then
//! checks exhaustive weight-1 fault tolerance and O(p^2) logical error scaling.

mod study_common;

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use study_common::*;
use xtim_rs::open_port::verify::{apply_matrix, kraus_branches};
use xtim_rs::open_port::{
    compile_open_port, Basis, BitMask, BodyFault, Contract, Correction, FaultSite, LogicalCircuit,
    LogicalState, OpenPortGadget, OpenPortSpec, OutcomeKey, Runner, ShotRng,
};
use xtim_rs::FramedSuperposition;

// ============================================================================
// Shared helpers
// ============================================================================

/// A compiled gadget with its production runner and decoder tables.
struct Gd {
    g: Gadget,
    run: OpenPortGadget,
    dg: DecGadget,
}

fn gd(g: Gadget) -> Gd {
    let run = OpenPortGadget::new(g.file.clone(), 1).unwrap();
    let dg = DecGadget::new(&g);
    Gd { g, run, dg }
}

/// Faults of the (non-FT) injection region of a gadget.
fn injection_faults(g: &Gadget) -> Vec<&BodyFault> {
    g.map.faults.iter().filter(|f| fault_region(&g.body, f) == REGION_INJECTION).collect()
}

/// Exact `(d_X, d_Z)` of a CSS code by brute force over all supports.
fn css_distances(c: &CssCode) -> (usize, usize) {
    let comm = |v: u128, s: &[u128]| s.iter().all(|&m| (m & v).count_ones() % 2 == 0);
    let rx = gf2_rank(&c.xs);
    let rz = gf2_rank(&c.zs);
    let in_span = |v: u128, s: &[u128], r: usize| {
        let mut t = s.to_vec();
        t.push(v);
        gf2_rank(&t) == r
    };
    let (mut dx, mut dz) = (usize::MAX, usize::MAX);
    for v in 1u128..(1u128 << c.n) {
        let w = v.count_ones() as usize;
        if w < dx && comm(v, &c.zs) && !in_span(v, &c.xs, rx) {
            dx = w;
        }
        if w < dz && comm(v, &c.xs) && !in_span(v, &c.zs, rz) {
            dz = w;
        }
    }
    (dx, dz)
}

/// Lines fired by at least one physical single fault, with the number of such faults.
fn per_line(g: &Gadget) -> BTreeMap<usize, usize> {
    let mut m = BTreeMap::new();
    for f in &g.map.faults {
        if let Some(l) = f.line {
            *m.entry(l).or_insert(0) += 1;
        }
    }
    m
}

/// Faults of `g` in the last / first `w` noise sites (and last / first two readout records).
fn edge_faults(g: &Gadget, tail: bool, w: usize) -> Vec<&BodyFault> {
    let ns = g.body.n_sites;
    let nr = g.body.n_rec;
    g.map
        .faults
        .iter()
        .filter(|f| match f.site {
            FaultSite::Noise { site, .. } => {
                if tail {
                    site + w >= ns
                } else {
                    site < w
                }
            }
            FaultSite::Readout { record } => {
                if tail {
                    record + 2 >= nr
                } else {
                    record < 2
                }
            }
        })
        .collect()
}

fn print_stats(label: &str, st: &CmpStats, n: usize, el: Duration) {
    println!(
        "METRIC {label}: chains={n} histories={} keys={} seams={} nontrivial_frames={} nonpauli_steps={} \
         multi_branch_keys={} fast_path_checks={} max|dp|={:.2e} max|d<P>|={:.2e} max(1-F)={:.2e} time={:.2}s",
        st.histories,
        st.keys,
        st.seams,
        st.nontrivial_frames,
        st.nonpauli_steps,
        st.multi_branch_keys,
        st.fast_path_checks,
        st.max_dp,
        st.max_dvec,
        st.max_infid,
        el.as_secs_f64()
    );
}

/// Per-site universe of a gadget instance: `(instance, site, total fault probability)`, plus the
/// alternative -> line table of every site.
type AltTable = HashMap<FaultSite, Vec<Option<usize>>>;

fn alt_table(g: &Gadget) -> AltTable {
    let mut t: AltTable = HashMap::new();
    for f in &g.map.faults {
        t.entry(f.site).or_default().push(f.line);
    }
    t
}

fn site_universe(g: &Gadget, idx: usize, alts: &AltTable, uni: &mut Vec<(usize, FaultSite, f64)>) {
    let mut seen = std::collections::HashSet::new();
    for f in &g.map.faults {
        if seen.insert(f.site) {
            uni.push((idx, f.site, fault_prob(&g.body, f) * alts[&f.site].len() as f64));
        }
    }
}

#[derive(Clone)]
struct Snap {
    state: LogicalState,
    frame: u64,
    dec: Decoder,
    rng: ShotRng,
    last_m: bool,
}

impl Snap {
    fn new(state: LogicalState, seed: u64) -> Self {
        Self {
            state,
            frame: 0,
            dec: Decoder::new(),
            rng: ShotRng::new(seed),
            last_m: false,
        }
    }

    /// No carried frame and a single hypothesis without pending logical error: the continuation is
    /// exactly the noiseless one.
    fn clean(&self) -> bool {
        self.frame == 0
            && self.dec.hyps.len() == 1
            && self.dec.hyps[0].f == 0
            && self.dec.hyps[0].l.is_identity_xz()
    }
}

#[derive(Default, Clone, Copy)]
struct Plan<'x> {
    /// `(instance, line)` faults.
    lines: &'x [(usize, usize)],
    /// Exact Kraus branch taken at the faulty instance (`None`: sampled by the production fast path).
    branch: Option<usize>,
    /// Forced destructive-measurement outcomes `(instance, outcome)`.
    force: &'x [(usize, bool)],
    /// Stop at the first gate boundary after the last fault where the run provably coincides with the
    /// noiseless continuation (clean decoder, zero frame, exact ideal state).
    early: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum RunRes {
    Done { infid: f64, early: bool },
    NoBranch,
    Impossible,
}

/// Apply one gadget: production fast path (sampled), or an exact enumerated Kraus branch when the
/// instance carries injected lines and `branch` is given.
fn apply_gadget(d: &Gd, lq: &[usize], s: &mut Snap, extra: &[usize], branch: Option<usize>) -> Result<OutcomeKey, RunRes> {
    let g = &d.g;
    let mut ids = g.model.input_ids(&BitMask::from_u64(s.frame)).unwrap();
    ids.extend_from_slice(extra);
    if let (Some(b), false) = (branch, extra.is_empty()) {
        let kb = kraus_branches(&g.model, &g.model.compose(&ids)).unwrap();
        let Some((key, km)) = kb.get(b) else {
            return Err(RunRes::NoBranch);
        };
        let mut st = s.state.clone();
        apply_matrix(&mut st.amps, km, lq);
        let nrm = st.norm_sqr();
        if nrm < 1e-14 {
            return Err(RunRes::Impossible);
        }
        let inv = 1.0 / nrm.sqrt();
        for a in st.amps.iter_mut() {
            *a = *a * inv;
        }
        s.state = st;
        return Ok(key.clone());
    }
    Ok(d.run.apply_lines(&mut s.state, lq, &ids, &mut s.rng).unwrap().key)
}

fn infid_of(r: RunRes) -> f64 {
    match r {
        RunRes::Done { infid, .. } => infid,
        other => panic!("unexpected run result {other:?}"),
    }
}

// ============================================================================
// 2A: rotated surface code
// ============================================================================

const SN: usize = 27; // data 0..9, resource 9..18, ancillas 18..26, Choi reference 26
const SA: usize = 18;
const SREF: usize = 26;
const RES_BITS: u64 = 0xff00;
/// Readout-visible (Z-stabilizer) bits of a block (X stabilizers first in both layouts).
const Z_VIS: u64 = 0xf0;

/// Layout 0: X plaquettes {1,2,4,5}, {3,4,6,7}, X boundaries {0,1}, {7,8}; Z plaquettes {0,1,3,4},
/// {4,5,7,8}, Z boundaries {2,5}, {3,6}; X_L = X{0,3,6} (vertical), Z_L = Z{0,1,2} (horizontal).
/// Layout 1 = transversal H image (types and logical directions swapped).
fn sc_code(layout: usize) -> CssCode {
    let xs = vec![mask(&[1, 2, 4, 5]), mask(&[3, 4, 6, 7]), mask(&[0, 1]), mask(&[7, 8])];
    let zs = vec![mask(&[0, 1, 3, 4]), mask(&[4, 5, 7, 8]), mask(&[2, 5]), mask(&[3, 6])];
    let (lx, lz) = (mask(&[0, 3, 6]), mask(&[0, 1, 2]));
    let c = if layout == 0 {
        CssCode { n: 9, xs, zs, lx, lz }
    } else {
        CssCode {
            n: 9,
            xs: zs,
            zs: xs,
            lx: lz,
            lz: lx,
        }
    };
    c.check();
    c
}

/// Hook-safe CNOT order of a plaquette: {1,2,4,5} and {3,4,6,7} leave horizontal hooks ({4,5}, {6,7}),
/// {0,1,3,4} and {4,5,7,8} vertical hooks ({1,4}, {5,8}). In L0 the X plaquettes are the former
/// (X_L vertical) and the Z plaquettes the latter (Z_L horizontal); in L1 both types and both logical
/// directions swap, so the same orders stay perpendicular to the logical of the hook's type.
fn plaquette_order(m: u128) -> Vec<usize> {
    let s = sup_of(m);
    match s.as_slice() {
        [0, 1, 3, 4] => vec![0, 3, 1, 4],
        [4, 5, 7, 8] => vec![4, 7, 5, 8],
        _ => s,
    }
}

fn sc_data(l: usize) -> Block {
    Block::new(sc_code(l), (0..9).collect())
}

fn sc_res(l: usize) -> Block {
    Block::new(sc_code(l), (9..18).collect())
}

fn sc_encoder(l: usize) -> Circ {
    let mut c = Circ::new();
    css_encoder(&mut c, &sc_data(l), 0.0);
    c
}

/// One extraction round of `b` (ancilla i measures stabilizer i, X stabilizers first). First round:
/// raw detectors (time boundary against the carried frame); later rounds: consecutive-round detectors.
fn sc_round(c: &mut Circ, b: &Block, p: f64, prev: Option<&[usize]>) -> Vec<usize> {
    let anc: Vec<usize> = (SA..SA + 8).collect();
    let nx = b.code.xs.len();
    c.dep1(p, &b.qubits);
    c.r(&anc);
    c.xerr(p, &anc);
    c.g1n(G1::H, &anc[..nx], p);
    for (i, &m) in b.code.xs.iter().enumerate() {
        for j in plaquette_order(m) {
            c.cxn(&[(anc[i], b.q(j))], p);
        }
    }
    for (i, &m) in b.code.zs.iter().enumerate() {
        for j in plaquette_order(m) {
            c.cxn(&[(b.q(j), anc[nx + i])], p);
        }
    }
    c.g1n(G1::H, &anc[..nx], p);
    let rec = c.m(p, &anc);
    for i in 0..8 {
        match prev {
            None => c.det(&[rec[i]]),
            Some(pr) => c.det(&[pr[i], rec[i]]),
        }
    }
    rec
}

fn sc_rounds(c: &mut Circ, b: &Block, p: f64, rounds: usize) {
    let mut prev: Option<Vec<usize>> = None;
    for _ in 0..rounds {
        let r = sc_round(c, b, p, prev.as_deref());
        prev = Some(r);
    }
}

fn sc_io1(lin: usize, lout: usize) -> (InputSide, OutputSide) {
    let (di, dout) = (sc_data(lin), sc_data(lout));
    (
        InputSide {
            qubits: vec![di.encoder_input()],
            encoder: sc_encoder(lin),
            code: code_block(&[&di], &[], true),
            frame: true,
        },
        OutputSide {
            code: code_block(&[&dout], &[], false),
            hosts: vec![dout.host(SN)],
            stabs: dout.stab_paulis(SN),
            contract: Contract::PauliFrame,
        },
    )
}

fn sc_qec_body(l: usize, p: f64) -> Circ {
    let mut b = Circ::new();
    sc_rounds(&mut b, &sc_data(l), p, 3);
    b
}

fn sc_h_body(l: usize, p: f64) -> Circ {
    let mut b = Circ::new();
    b.g1n(G1::H, &sc_data(l).qubits, p);
    sc_rounds(&mut b, &sc_data(1 - l), p, 2);
    b
}

fn sc_z_body(l: usize, p: f64) -> Circ {
    let d = sc_data(l);
    let mut b = Circ::new();
    let zq: Vec<usize> = sup_of(d.code.lz).iter().map(|&j| d.q(j)).collect();
    b.g1(G1::Z, &zq);
    b.dep1(p, &d.qubits);
    sc_rounds(&mut b, &d, p, 2);
    b
}

/// Teleported `gate` (S or T): injection on the resource input qubit (H, gate; noise `p_inj`), noisy
/// non-FT encoding of the resource block, transversal CX data -> resource, two rounds on both blocks,
/// readout noise on the resource block.
fn sc_tele_body(l: usize, gate: G1, p: f64, p_inj: f64) -> Circ {
    let (d, r) = (sc_data(l), sc_res(l));
    let q = r.encoder_input();
    let mut b = Circ::new();
    b.region = REGION_INJECTION;
    b.g1n(G1::H, &[q], p_inj);
    b.g1n(gate, &[q], p_inj);
    css_encoder(&mut b, &r, p_inj);
    b.region = REGION_FT;
    let pairs: Vec<(usize, usize)> = (0..9).map(|j| (d.q(j), r.q(j))).collect();
    b.cxn(&pairs, p);
    sc_rounds(&mut b, &d, p, 2);
    sc_rounds(&mut b, &r, p, 2);
    b.xerr(p, &r.qubits);
    b
}

fn sc_tele_io(l: usize) -> (InputSide, OutputSide) {
    let (d, r) = (sc_data(l), sc_res(l));
    let q = r.encoder_input();
    let mut stabs = d.stab_paulis(SN);
    stabs.extend(r.stab_paulis(SN));
    (
        InputSide {
            qubits: vec![d.encoder_input(), q],
            encoder: sc_encoder(l),
            code: code_block(&[&d], &[q], true),
            frame: true,
        },
        OutputSide {
            code: code_block(&[&d, &r], &[], false),
            hosts: vec![d.host(SN), r.host(SN)],
            stabs,
            contract: Contract::PauliFrame,
        },
    )
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
enum GK {
    Qec(usize),
    H(usize),
    Z(usize),
    S(usize),
    T(usize),
}

impl GK {
    fn two(self) -> bool {
        matches!(self, GK::S(_) | GK::T(_))
    }

    fn lq(self) -> Vec<usize> {
        if self.two() {
            vec![0, 1]
        } else {
            vec![0]
        }
    }

    fn layout(self) -> usize {
        match self {
            GK::Qec(l) | GK::H(l) | GK::Z(l) | GK::S(l) | GK::T(l) => l,
        }
    }
}

fn sc_gadget(k: GK, p: f64, p_inj: f64) -> Gadget {
    match k {
        GK::Qec(l) => {
            let (i, o) = sc_io1(l, l);
            build_gadget(&format!("QEC{l}"), sc_qec_body(l, p), "I", i, o, SN)
        }
        GK::H(l) => {
            let (i, o) = sc_io1(l, 1 - l);
            build_gadget(&format!("H{l}"), sc_h_body(l, p), "H 0", i, o, SN)
        }
        GK::Z(l) => {
            let (i, o) = sc_io1(l, l);
            build_gadget(&format!("Z{l}"), sc_z_body(l, p), "Z 0", i, o, SN)
        }
        GK::S(l) => {
            let (i, o) = sc_tele_io(l);
            build_gadget(&format!("Stele{l}"), sc_tele_body(l, G1::S, p, p_inj), "H 1 S 1 CX 0 1", i, o, SN)
        }
        GK::T(l) => {
            let (i, o) = sc_tele_io(l);
            build_gadget(&format!("Ttele{l}"), sc_tele_body(l, G1::T, p, p_inj), "H 1 T 1 CX 0 1", i, o, SN)
        }
    }
}

struct SSet {
    g: BTreeMap<GK, Gd>,
    readout: Vec<SynTable>,
    full: Vec<SynTable>,
}

impl SSet {
    fn get(&self, k: GK) -> &Gadget {
        &self.g[&k].g
    }
}

fn all_gk() -> Vec<GK> {
    let mut v = Vec::new();
    for l in 0..2 {
        v.extend([GK::Qec(l), GK::H(l), GK::Z(l), GK::S(l), GK::T(l)]);
    }
    v
}

fn sc_set(p: f64, p_inj: f64) -> SSet {
    let g = all_gk().into_iter().map(|k| (k, gd(sc_gadget(k, p, p_inj)))).collect();
    SSet {
        g,
        readout: (0..2).map(|l| SynTable::new(&sc_code(l), "X", Z_VIS)).collect(),
        full: (0..2).map(|l| SynTable::new(&sc_code(l), "XYZ", 0xff)).collect(),
    }
}

// ----------------------------------------------------------------------------
// 2A oracle chains
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum TS {
    Run(GK),
    /// Destructive logical M_Z of the resource block (layout).
    Meas(usize),
    /// Run iff the last measurement gave 1.
    Cond(GK),
}

/// QEC(L0) -> H(L0->L1) -> T(L1) -> M -> [S(L1) -> M -> [Z(L1)]] -> H(L1->L0) -> S(L0) -> M -> [Z(L0)]
/// -> QEC(L0).
fn sc_template() -> Vec<TS> {
    use GK::*;
    vec![
        TS::Run(Qec(0)),
        TS::Run(H(0)),
        TS::Run(T(1)),
        TS::Meas(1),
        TS::Cond(S(1)),
        TS::Meas(1),
        TS::Cond(Z(1)),
        TS::Run(H(1)),
        TS::Run(S(0)),
        TS::Meas(0),
        TS::Cond(Z(0)),
        TS::Run(Qec(0)),
    ]
}

fn sc_phys0() -> FramedSuperposition {
    let d = sc_data(0);
    let mut st = FramedSuperposition::computational_zero(SN);
    let mut c = Circ::new();
    c.g1(G1::H, &[d.encoder_input()]);
    c.cx(&[(d.encoder_input(), SREF)]);
    c.append(&sc_encoder(0));
    run_ideal(&mut st, &c);
    st
}

fn sc_chain<'a>(set: &'a SSet, faults: &[(usize, &'a BodyFault)]) -> Chain<'a> {
    let fl = |pos: usize| -> Vec<&'a BodyFault> { faults.iter().filter(|f| f.0 == pos).map(|f| f.1).collect() };
    let mut steps = Vec::new();
    for (pos, t) in sc_template().into_iter().enumerate() {
        steps.push(match t {
            TS::Run(k) => Step::Run(RunStep {
                g: set.get(k),
                lq: k.lq(),
                faults: fl(pos),
            }),
            TS::Meas(l) => Step::MeasureZ {
                lq: 1,
                clear_frame: RES_BITS,
                reset_phys: sc_res(l).qubits.clone(),
                reset_host: Host::bare(SN, sc_res(l).encoder_input()),
            },
            TS::Cond(k) => Step::Adaptive {
                on0: None,
                on1: Some(RunStep {
                    g: set.get(k),
                    lq: k.lq(),
                    faults: fl(pos),
                }),
            },
        });
    }
    Chain {
        n_phys: SN,
        steps,
        hosts: vec![sc_data(0).host(SN), Host::bare(SN, sc_res(0).encoder_input()), Host::bare(SN, SREF)],
        open0: bell_logical(3, 0, 2),
        phys0: sc_phys0(),
    }
}

/// Runnable template positions and their gadgets.
fn sc_slots() -> Vec<(usize, GK)> {
    sc_template()
        .into_iter()
        .enumerate()
        .filter_map(|(i, t)| match t {
            TS::Run(k) | TS::Cond(k) => Some((i, k)),
            TS::Meas(_) => None,
        })
        .collect()
}

// ----------------------------------------------------------------------------
// 2A decoder-driven programs
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum LG {
    I,
    H,
    S,
    T,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ins {
    G(GK),
    Meas,
    Cond(GK),
}

fn lg_ideal(seq: &[LG]) -> Vec<LogicalState> {
    let mut v = vec![bell_logical(3, 0, 2)];
    for g in seq {
        let mut s = v.last().unwrap().clone();
        let c = match g {
            LG::I => None,
            LG::H => Some("H 0"),
            LG::S => Some("S 0"),
            LG::T => Some("T 0"),
        };
        if let Some(c) = c {
            s.apply_circuit(&LogicalCircuit::parse(c, 3).unwrap(), &[0, 1, 2]);
        }
        v.push(s);
    }
    v
}

struct SProg<'a> {
    set: &'a SSet,
    ins: Vec<Ins>,
    /// Instance index where each logical gate starts (+ the total).
    starts: Vec<usize>,
    /// Ideal state before each gate (+ the final one).
    ideal: Vec<LogicalState>,
    /// Final layout.
    lf: usize,
}

impl<'a> SProg<'a> {
    fn new(set: &'a SSet, seq: &[LG]) -> Self {
        let mut ins = Vec::new();
        let mut starts = Vec::new();
        let mut l = 0;
        for g in seq {
            starts.push(ins.len());
            match g {
                LG::I => ins.push(Ins::G(GK::Qec(l))),
                LG::H => {
                    ins.push(Ins::G(GK::H(l)));
                    l ^= 1;
                }
                LG::S => ins.extend([Ins::G(GK::S(l)), Ins::Meas, Ins::Cond(GK::Z(l))]),
                LG::T => ins.extend([
                    Ins::G(GK::T(l)),
                    Ins::Meas,
                    Ins::Cond(GK::S(l)),
                    Ins::Meas,
                    Ins::Cond(GK::Z(l)),
                ]),
            }
        }
        starts.push(ins.len());
        Self {
            set,
            ins,
            starts,
            ideal: lg_ideal(seq),
            lf: l,
        }
    }

    fn gadget_of(&self, idx: usize) -> Option<GK> {
        match self.ins[idx] {
            Ins::G(k) | Ins::Cond(k) => Some(k),
            Ins::Meas => None,
        }
    }

    fn step(&self, k: GK, s: &mut Snap, extra: &[usize], branch: Option<usize>) -> Result<(), RunRes> {
        let d = &self.set.g[&k];
        let lq = k.lq();
        let key = apply_gadget(d, &lq, s, extra, branch)?;
        let mut corr = s.dec.step(&d.dg, &lq, &key.detectors);
        s.frame = key.syndrome.low_u64();
        if k.two() {
            let ro = s.dec.readout(&self.set.readout[k.layout()], 8, 8, Z_VIS, 1, s.frame >> 8);
            corr = corr.mul(&ro);
            s.frame &= !RES_BITS;
        }
        apply_global_pauli(&mut s.state, corr);
        Ok(())
    }

    fn run(&self, mut s: Snap, from: usize, plan: Plan, mut snaps: Option<&mut Vec<Snap>>) -> RunRes {
        let last = plan.lines.iter().map(|x| x.0).max();
        for idx in from..self.ins.len() {
            if let Ok(g) = self.starts.binary_search(&idx) {
                if let Some(v) = snaps.as_deref_mut() {
                    if v.len() == g {
                        v.push(s.clone());
                    }
                }
                if plan.early
                    && last.is_some_and(|l| idx > l)
                    && s.clean()
                    && (1.0 - s.state.fidelity(&self.ideal[g].amps)).abs() < 1e-12
                {
                    return RunRes::Done { infid: 0.0, early: true };
                }
            }
            let extra: Vec<usize> = plan.lines.iter().filter(|x| x.0 == idx).map(|x| x.1).collect();
            match self.ins[idx] {
                Ins::G(k) => {
                    if let Err(e) = self.step(k, &mut s, &extra, plan.branch) {
                        return e;
                    }
                }
                Ins::Cond(k) => {
                    if s.last_m {
                        if let Err(e) = self.step(k, &mut s, &extra, plan.branch) {
                            return e;
                        }
                    }
                }
                Ins::Meas => {
                    let m = match plan.force.iter().find(|f| f.0 == idx) {
                        Some(f) => f.1,
                        None => s.rng.next_f64() < s.state.prob_one(1, Basis::Z),
                    };
                    if s.state.project(1, Basis::Z, m) < 1e-12 {
                        return RunRes::Impossible;
                    }
                    if m {
                        xtim_rs::open_port::LPauli::hermitian(1, 0).apply(&mut s.state.amps, &[1]);
                    }
                    s.last_m = m;
                }
            }
        }
        let fin = s.dec.finish(&self.set.full[self.lf], 0, 8, 0, s.frame);
        apply_global_pauli(&mut s.state, fin);
        RunRes::Done {
            infid: 1.0 - s.state.fidelity(&self.ideal.last().unwrap().amps),
            early: false,
        }
    }
}

/// Logical gate sequence visiting both layouts with S and T in each.
fn sc_sequence(reps: usize) -> Vec<LG> {
    use LG::*;
    let cyc = [H, S, T, H, T, S, I];
    (0..reps).flat_map(|_| cyc).collect()
}

/// Direct Monte Carlo through the production `Runner::run` + `XdemSampler` path.
fn sc_mc(set: &SSet, seq: &[LG], shots: usize, seed: u64) -> (f64, f64) {
    let prog = SProg::new(set, seq);
    let ideal = prog.ideal.last().unwrap().clone();
    let mut gads: BTreeMap<GK, OpenPortGadget> = set
        .g
        .iter()
        .enumerate()
        .map(|(i, (k, d))| (*k, OpenPortGadget::new(d.g.file.clone(), seed ^ ((i as u64 + 1) * 0x9e37_79b9)).unwrap()))
        .collect();
    let (mut sum, mut sum2) = (0.0, 0.0);
    for shot in 0..shots {
        let mut runner = Runner::new(bell_logical(3, 0, 2), seed.wrapping_mul(31).wrapping_add(shot as u64));
        let mut dec = Decoder::new();
        let mut last_m = false;
        for ins in &prog.ins {
            let k = match *ins {
                Ins::Meas => {
                    last_m = runner.measure(1, Basis::Z);
                    runner.reset(1);
                    continue;
                }
                Ins::Cond(_) if !last_m => continue,
                Ins::G(k) | Ins::Cond(k) => k,
            };
            let dg = &set.g[&k].dg;
            let ro = &set.readout[k.layout()];
            let lq = k.lq();
            runner
                .run(gads.get_mut(&k).unwrap(), &lq, &mut |out| {
                    let mut c = dec.step(dg, &lq, &out.key.detectors);
                    let mut flip = 0u64;
                    if k.two() {
                        let syn = out.key.syndrome.low_u64();
                        c = c.mul(&dec.readout(ro, 8, 8, Z_VIS, 1, syn >> 8));
                        flip = syn & RES_BITS;
                    }
                    Correction {
                        logical: pauli_circuit(c, &lq),
                        frame_flip: BitMask::from_u64(flip),
                    }
                })
                .unwrap();
        }
        let fin = dec.finish(&set.full[prog.lf], 0, 8, 0, runner.frame.low_u64());
        apply_global_pauli(&mut runner.state, fin);
        let e = 1.0 - runner.state.fidelity(&ideal.amps);
        sum += e;
        sum2 += e * e;
    }
    let mean = sum / shots as f64;
    let var = (sum2 / shots as f64 - mean * mean).max(0.0);
    (mean, (var / shots as f64).sqrt())
}

// ----------------------------------------------------------------------------
// 2A tests
// ----------------------------------------------------------------------------

#[test]
fn surface_codes_and_gadgets_compile_certify_and_refuse() {
    for l in 0..2 {
        let c = sc_code(l);
        assert_eq!(css_distances(&c), (3, 3), "layout {l} must have distance 3");
        let b = sc_data(l);
        println!(
            "METRIC surface L{l}: stabilizers={:?} destabilizers={:?} X_L={} Z_L={}",
            b.stab_strs(),
            b.destab_strs(),
            b.lx_str(),
            b.lz_str()
        );
        assert_eq!(b.destab_strs().len(), 8);
    }
    let set = sc_set(1e-3, 1e-3);
    for k in all_gk() {
        let d = &set.g[&k];
        println!(
            "METRIC surface gadget {} kraus_expanded={} table_patterns={} tails={}",
            d.g.metrics(),
            d.dg.kraus_expanded,
            d.dg.table.len(),
            d.dg.tails.len()
        );
        assert_eq!(d.g.file.port.contract, Contract::PauliFrame);
        assert_eq!(d.g.n_in(), 8);
    }
    for l in 0..2 {
        assert_eq!(set.get(GK::T(l)).file.port.directions.len(), 1, "one rotation direction (the injected T)");
        assert!(set.get(GK::S(l)).file.port.directions.len() <= 1);
    }

    // Adversarial refusals.
    let refuse = |what: &str, spec: OpenPortSpec| {
        let err = compile_open_port(&spec).expect_err(what);
        println!("METRIC surface refusal ({what}): {err}");
    };
    // Transversal H without the layout switch: the output is not in the L0 code with that logical.
    let mut s = set.get(GK::H(0)).spec.clone();
    s.output_code = code_block(&[&sc_data(0)], &[], false);
    refuse("transversal H claimed to stay in layout L0", s);
    // Wrong promises.
    let mut s = set.get(GK::H(0)).spec.clone();
    s.ideal = LogicalCircuit::parse("S 0", 1).unwrap();
    refuse("transversal H promised as S", s);
    let mut s = set.get(GK::Z(0)).spec.clone();
    s.ideal = LogicalCircuit::parse("X 0", 1).unwrap();
    refuse("logical Z promised as X", s);
    let mut s = set.get(GK::T(1)).spec.clone();
    s.ideal = LogicalCircuit::parse("H 1 T_DAG 1 CX 0 1", 2).unwrap();
    refuse("T teleport promised with T_DAG", s);
    let mut s = set.get(GK::S(0)).spec.clone();
    s.ideal = LogicalCircuit::parse("H 1 S 1 CX 1 0", 2).unwrap();
    refuse("S teleport promised with reversed CX", s);
    let mut s = set.get(GK::Qec(1)).spec.clone();
    s.input_code.as_mut().unwrap().destabilizers.clear();
    refuse("frame input without destabilizers", s);
    // A hook-unsafe order is still a valid (non-FT) gadget: compile must accept it.
    let mut b = Circ::new();
    let d = sc_data(0);
    let anc = SA;
    c_round_reversed(&mut b, &d, anc, 1e-3);
    let (i, o) = sc_io1(0, 0);
    let spec = OpenPortSpec {
        k: 1,
        body: b.to_stim(),
        ideal: LogicalCircuit::parse("I", 1).unwrap(),
        input_qubits: i.qubits.clone(),
        input_encoder: i.encoder.to_stim(),
        input_code: Some(i.code.clone()),
        input_frame: true,
        output_code: o.code.clone(),
        contract: Contract::PauliFrame,
    };
    compile_open_port(&spec).expect("a hook-unsafe extraction is a valid (non-FT) gadget");
}

/// One round with every plaquette CNOT order reversed (hooks parallel to the logicals).
fn c_round_reversed(c: &mut Circ, b: &Block, a0: usize, p: f64) {
    let anc: Vec<usize> = (a0..a0 + 8).collect();
    c.r(&anc);
    c.g1(G1::H, &anc[..4]);
    for (i, &m) in b.code.xs.iter().enumerate() {
        for j in plaquette_order(m).into_iter().rev() {
            c.cxn(&[(anc[i], b.q(j))], p);
        }
    }
    for (i, &m) in b.code.zs.iter().enumerate() {
        for j in plaquette_order(m).into_iter().rev() {
            c.cxn(&[(b.q(j), anc[4 + i])], p);
        }
    }
    c.g1(G1::H, &anc[..4]);
    let rec = c.m(p, &anc);
    for r in rec {
        c.det(&[r]);
    }
}

#[test]
fn surface_oracle_noiseless_and_single_faults() {
    let set = sc_set(1e-3, 1e-3);
    let (st, el) = timed(|| compare_chain(&sc_chain(&set, &[]), "surface noiseless"));
    print_stats("surface oracle noiseless", &st, 1, el);
    assert_eq!(st.histories, 6, "T: 3 histories (S teleport only on m=1), S: 2");

    let stride = scale(1, 211);
    let mut total = CmpStats::default();
    let mut n = 0usize;
    let t0 = std::time::Instant::now();
    for (pos, k) in sc_slots() {
        let g = set.get(k);
        for (idx, f) in g.map.faults.iter().enumerate() {
            if (idx + pos) % stride != 0 {
                continue;
            }
            total.merge(&compare_chain(&sc_chain(&set, &[(pos, f)]), &format!("surface single {pos}:{k:?}:{f:?}")));
            n += 1;
        }
    }
    print_stats("surface oracle single faults", &total, n, t0.elapsed());
    assert!(total.nontrivial_frames > 0);

    // Every injection-region fault of both teleports (all non-Pauli candidates), exhaustively.
    let mut tinj = CmpStats::default();
    let mut ni = 0usize;
    let t1 = std::time::Instant::now();
    for (pos, k) in [(2usize, GK::T(1)), (4, GK::S(1)), (8, GK::S(0))] {
        for f in injection_faults(set.get(k)) {
            if ni % scale(1, 17) == 0 {
                tinj.merge(&compare_chain(&sc_chain(&set, &[(pos, f)]), &format!("surface injection {pos}:{f:?}")));
            }
            ni += 1;
        }
    }
    print_stats("surface oracle injection-region faults", &tinj, ni, t1.elapsed());
    assert!(tinj.nonpauli_steps > 0, "injection faults must exercise non-Pauli composites");
}

#[test]
fn surface_oracle_cross_seam_pairs_and_multi_faults() {
    let set = sc_set(1e-3, 1e-3);
    let mut rng = Rng(0x5c_0001);
    // Adjacent runnable positions (seams), incl. T(1) -> H(1) when the S teleport does not run.
    let seams = [(0usize, 1usize), (1, 2), (2, 4), (4, 6), (2, 7), (6, 7), (7, 8), (8, 10), (8, 11), (10, 11)];
    let slots: BTreeMap<usize, GK> = sc_slots().into_iter().collect();
    let mut total = CmpStats::default();
    let t0 = std::time::Instant::now();
    let n_cross = scale(500, 10);
    for it in 0..n_cross {
        let (pa, pb) = seams[it % seams.len()];
        let ta = edge_faults(set.get(slots[&pa]), true, 60);
        let hb = edge_faults(set.get(slots[&pb]), false, 60);
        let fa = ta[rng.below(ta.len())];
        let fb = hb[rng.below(hb.len())];
        total.merge(&compare_chain(&sc_chain(&set, &[(pa, fa), (pb, fb)]), &format!("surface cross-seam {it}")));
    }
    print_stats("surface oracle cross-seam pairs", &total, n_cross, t0.elapsed());

    // Two non-Clifford injections (T(1) and the S teleport it triggers, or the later S(0)).
    let (it1, is1, is0) = (
        injection_faults(set.get(GK::T(1))),
        injection_faults(set.get(GK::S(1))),
        injection_faults(set.get(GK::S(0))),
    );
    // Injection faults whose lone line flips the injected T rotation (odd eta).
    let rot: Vec<&BodyFault> = it1
        .iter()
        .copied()
        .filter(|f| f.line.is_some_and(|l| !set.g[&GK::T(1)].dg.lines[l].pauli))
        .collect();
    assert!(!rot.is_empty());
    println!("METRIC surface T rotation-flipping injection faults: {} of {}", rot.len(), it1.len());
    let mut tot2 = CmpStats::default();
    let t1 = std::time::Instant::now();
    let n2 = scale(300, 6);
    for it in 0..n2 {
        let fa = if it % 3 == 0 {
            rot[rng.below(rot.len())]
        } else {
            it1[rng.below(it1.len())]
        };
        let (pb, fb) = if it % 2 == 0 {
            (4, is1[rng.below(is1.len())])
        } else {
            (8, is0[rng.below(is0.len())])
        };
        tot2.merge(&compare_chain(&sc_chain(&set, &[(2, fa), (pb, fb)]), &format!("surface two-injection {it}")));
    }
    print_stats("surface oracle two non-Clifford injections", &tot2, n2, t1.elapsed());
    assert!(tot2.nonpauli_steps > 0);

    // Random multi-faults (2..=6) anywhere.
    let all = sc_slots();
    let mut tot3 = CmpStats::default();
    let t2 = std::time::Instant::now();
    let n3 = scale(400, 8);
    for it in 0..n3 {
        let k = 2 + rng.below(5);
        let mut fs: Vec<(usize, &BodyFault)> = Vec::new();
        while fs.len() < k {
            let (pos, gk) = all[rng.below(all.len())];
            let g = set.get(gk);
            let f = &g.map.faults[rng.below(g.map.faults.len())];
            if fs.iter().any(|e| e.0 == pos && e.1.site == f.site) {
                continue;
            }
            fs.push((pos, f));
        }
        tot3.merge(&compare_chain(&sc_chain(&set, &fs), &format!("surface multi {it} {fs:?}")));
    }
    print_stats("surface oracle random multi-faults", &tot3, n3, t2.elapsed());
}

#[test]
fn surface_ft_exhaustive_weight1() {
    // Distilled resources (p_inj = 0): every remaining weight-1 fault is in the FT part.
    let set = sc_set(1e-3, 0.0);
    for (k, d) in &set.g {
        assert_eq!(d.dg.non_pauli_residual, 0, "{k:?}: non-Pauli single-fault branch in the FT part");
    }
    let seq = sc_sequence(2);
    let pr = SProg::new(&set, &seq);
    // Noiseless: exact for several measurement-outcome histories.
    let mut snaps = Vec::new();
    for seed in 0..scale(16, 2) as u64 {
        let r = pr.run(Snap::new(bell_logical(3, 0, 2), seed), 0, Plan::default(), if seed == 0 { Some(&mut snaps) } else { None });
        let e = infid_of(r);
        assert!(e.abs() < 1e-12, "noiseless surface chain must be exact (seed {seed}: 1-F={e:e})");
    }
    assert_eq!(snaps.len(), seq.len());
    let stride = scale(1, 37);
    let (mut runs, mut phys, mut early, mut impossible) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f64;
    let t0 = std::time::Instant::now();
    for g in 0..seq.len() {
        let (a, b) = (pr.starts[g], pr.starts[g + 1]);
        let meas: Vec<usize> = (a..b).filter(|&i| pr.ins[i] == Ins::Meas).collect();
        for idx in a..b {
            let Some(k) = pr.gadget_of(idx) else { continue };
            let lines = per_line(set.get(k));
            for combo in 0..(1usize << meas.len()) {
                let force: Vec<(usize, bool)> =
                    meas.iter().enumerate().map(|(j, &mi)| (mi, (combo >> j) & 1 == 1)).collect();
                if matches!(pr.ins[idx], Ins::Cond(_)) && !force.contains(&(idx - 1, true)) {
                    continue; // the conditional gadget does not run
                }
                // Skip outcome combinations impossible even without faults.
                if pr.run(snaps[g].clone(), a, Plan { force: &force, ..Plan::default() }, None) == RunRes::Impossible {
                    continue;
                }
                for (li, (&line, &cnt)) in lines.iter().enumerate() {
                    if li % stride != 0 {
                        continue;
                    }
                    for branch in 0.. {
                        let mut s = snaps[g].clone();
                        s.rng = ShotRng::new(0x5a00 + (idx as u64) * 7919 + line as u64);
                        let plan = Plan {
                            lines: &[(idx, line)],
                            branch: Some(branch),
                            force: &force,
                            early: true,
                        };
                        match pr.run(s, a, plan, None) {
                            RunRes::NoBranch => break,
                            RunRes::Impossible => impossible += 1,
                            RunRes::Done { infid, early: e } => {
                                worst = worst.max(infid);
                                assert!(
                                    infid < 1e-12,
                                    "surface weight-1 FT violated: gate {g} instance {idx} ({k:?}) forced {force:?} \
                                     line {line} branch {branch} ({cnt} physical faults): 1-F = {infid:e}"
                                );
                                runs += 1;
                                phys += cnt;
                                early += usize::from(e);
                            }
                        }
                    }
                }
            }
        }
    }
    println!(
        "METRIC surface weight-1 FT: gates={} instances={} line-injections={runs} physical-faults={phys} \
         early-exits={early} impossible-branches={impossible} worst(1-F)={worst:.2e} time={:.2}s",
        seq.len(),
        pr.ins.len(),
        t0.elapsed().as_secs_f64()
    );
}

/// Conditional infidelity given exactly `w` faulty physical sites (exact conditional Bernoulli over
/// the site universe of every gadget instance; sites of conditional gadgets that do not run are
/// vacuous, which keeps the decomposition exact).
fn sc_subset(pr: &SProg, w: usize, samples: usize, seed: u64) -> (f64, f64) {
    let tables: BTreeMap<GK, AltTable> = pr.set.g.iter().map(|(k, d)| (*k, alt_table(&d.g))).collect();
    let mut uni = Vec::new();
    for idx in 0..pr.ins.len() {
        if let Some(k) = pr.gadget_of(idx) {
            site_universe(pr.set.get(k), idx, &tables[&k], &mut uni);
        }
    }
    let mut cum = Vec::with_capacity(uni.len());
    let mut acc = 0.0;
    for u in &uni {
        acc += u.2 / (1.0 - u.2);
        cum.push(acc);
    }
    let mut rng = Rng(seed);
    let (mut sum, mut sum2) = (0.0, 0.0);
    for _ in 0..samples {
        let mut lines = Vec::new();
        for u in sample_sites(&cum, w, &mut rng) {
            let (idx, site, _) = uni[u];
            let alts = &tables[&pr.gadget_of(idx).unwrap()][&site];
            if let Some(l) = alts[rng.below(alts.len())] {
                lines.push((idx, l));
            }
        }
        let plan = Plan {
            lines: &lines,
            ..Plan::default()
        };
        let e = infid_of(pr.run(Snap::new(bell_logical(3, 0, 2), rng.next()), 0, plan, None));
        sum += e;
        sum2 += e * e;
    }
    let mean = sum / samples as f64;
    let var = (sum2 / samples as f64 - mean * mean).max(0.0);
    (mean, (var / samples as f64).sqrt())
}

fn sc_site_probs(pr: &SProg) -> Vec<f64> {
    let mut v = Vec::new();
    for idx in 0..pr.ins.len() {
        if let Some(k) = pr.gadget_of(idx) {
            let g = pr.set.get(k);
            let t = alt_table(g);
            let mut uni = Vec::new();
            site_universe(g, idx, &t, &mut uni);
            v.extend(uni.iter().map(|u| u.2));
        }
    }
    v
}

#[test]
fn surface_noise_scaling_p_squared() {
    let seq = [LG::H, LG::S, LG::T];
    let set = sc_set(1e-3, 0.0);
    let pr = SProg::new(&set, &seq);
    let wmax = 4;
    let samples = [0, scale(2000, 30), scale(3000, 40), scale(2000, 30), scale(1500, 20)];
    let mut fw = vec![(0.0, 0.0); wmax + 1];
    for w in 1..=wmax {
        fw[w] = sc_subset(&pr, w, samples[w], 0x5ca1e + w as u64);
        println!("METRIC surface subset: E[1-F | {w} faulty sites] = {:.4e} ± {:.1e}", fw[w].0, fw[w].1);
    }
    assert!(fw[1].0 < 1e-12, "weight-1 faults must never fail");
    let base = sc_site_probs(&pr);
    let ps = [1e-4, 2e-4, 5e-4, 1e-3];
    let mut est = Vec::new();
    let mut est_err = Vec::new();
    let mut tails = Vec::new();
    for &p in &ps {
        let probs: Vec<f64> = base.iter().map(|q| q * p / 1e-3).collect();
        let pw = weight_distribution(&probs, wmax);
        let (mut e, mut err2) = (0.0, 0.0);
        for w in 1..=wmax {
            e += pw[w] * fw[w].0;
            err2 += (pw[w] * fw[w].1).powi(2);
        }
        println!(
            "METRIC surface subset estimate p={p:.0e}: 1-F = {e:.4e} ± {:.1e} (+ <= {:.1e} from >{wmax} faults); \
             lambda = {:.3}; sites = {}",
            err2.sqrt(),
            pw[wmax + 1],
            probs.iter().sum::<f64>(),
            probs.len()
        );
        est.push(e);
        est_err.push(err2.sqrt());
        tails.push(pw[wmax + 1]);
    }
    let slope = |a: usize, b: usize| (est[b] / est[a]).ln() / (ps[b] / ps[a]).ln();
    println!(
        "METRIC surface subset log-log slope: [1e-4,2e-4] = {:.3}, [1e-4,5e-4] = {:.3}, [1e-4,1e-3] = {:.3}",
        slope(0, 1),
        slope(0, 2),
        slope(0, 3)
    );
    if !cfg!(debug_assertions) {
        // Debug builds run a few dozen samples per weight: the slope is only meaningful in release.
        assert!((slope(0, 1) - 2.0).abs() < 0.15, "1-F must scale as p^2 at low p");
    }

    // Direct Monte Carlo through the production path at each p.
    let mut mc = Vec::new();
    for (k, &p) in ps.iter().enumerate() {
        let set_p = sc_set(p, 0.0);
        let shots = scale([40000, 20000, 8000, 4000][k], 20);
        let ((mean, se), el) = timed(|| sc_mc(&set_p, &seq, shots, 0x5c_c0 + k as u64));
        println!(
            "METRIC surface direct MC p={p:.0e}: 1-F = {mean:.4e} ± {se:.1e} ({shots} shots, {:.1} us/shot)",
            el.as_secs_f64() * 1e6 / shots as f64
        );
        mc.push(mean);
        if !cfg!(debug_assertions) {
            let poisson = (est[k] + tails[k]) / shots as f64;
            let tol = 5.0 * (se * se + est_err[k] * est_err[k] + poisson).sqrt() + 1e-9;
            assert!(
                mean > est[k] - tol && mean < est[k] + tails[k] + tol,
                "direct MC {mean} outside subset bracket [{}, {}] at p={p}",
                est[k],
                est[k] + tails[k]
            );
        }
    }
    if mc.iter().all(|&m| m > 0.0) {
        let sl = |a: usize, b: usize| (mc[b] / mc[a]).ln() / (ps[b] / ps[a]).ln();
        println!(
            "METRIC surface direct-MC log-log slope: [1e-4,1e-3] = {:.3}, [2e-4,1e-3] = {:.3}, [5e-4,1e-3] = {:.3}",
            sl(0, 3),
            sl(1, 3),
            sl(2, 3)
        );
    }
    let set0 = sc_set(0.0, 0.0);
    let (m0, _) = sc_mc(&set0, &sc_sequence(1), scale(20, 2), 9);
    println!("METRIC surface noiseless (p=0) mean 1-F = {m0:.3e}");
    assert!(m0.abs() < 1e-12);
}

#[test]
fn surface_sampling_and_instrument_perf() {
    let set = sc_set(1e-3, 1e-3);
    let shots = scale(20000, 300);
    for k in [GK::Qec(0), GK::H(0), GK::T(0)] {
        let g = set.get(k);
        let lq = k.lq();
        let mut gad = OpenPortGadget::new(g.file.clone(), 77).unwrap();
        let mut rng = ShotRng::new(5);
        let mut st = bell_logical(3, 0, 2);
        let mut rot = 0usize;
        let (_, el) = timed(|| {
            for _ in 0..shots {
                let out = gad.apply(&mut st, &lq, &BitMask::ZERO, &mut rng).unwrap();
                rot += usize::from(out.odd_axes > 0);
            }
        });
        let mut nf = 0usize;
        let (_, el2) = timed(|| {
            for _ in 0..shots {
                nf += gad.next_fired().unwrap().len();
            }
        });
        let (_, eb) = timed(|| OpenPortGadget::new(g.file.clone(), 1).unwrap());
        println!(
            "METRIC surface perf {}: apply = {:.0} ns/shot (sampler {:.0} ns/shot, mean fired {:.3}), rotating shots = \
             {rot}/{shots}, gadget build = {:.2} ms",
            g.name,
            el.as_secs_f64() * 1e9 / shots as f64,
            el2.as_secs_f64() * 1e9 / shots as f64,
            nf as f64 / shots as f64,
            eb.as_secs_f64() * 1e3
        );
    }
}

// ============================================================================
// 2B: [[15,1,3]] quantum Reed-Muller code, transversal T
// ============================================================================

const RN: usize = 18; // data 0..15, ancilla 15, flag 16, reference 17
const RANC: usize = 15;
const RFLAG: usize = 16;
const RREF: usize = 17;
/// Z-stabilizer syndrome bits (= X-type destabilizer frame), X stabilizers being bits 0..4.
const RM_XMASK: u64 = 0x3ff0;

/// Qubit j <-> nonzero vector j+1 of F_2^4. X stabilizers: the 4 weight-8 hyperplanes A_i = {v_i = 1};
/// Z stabilizers: the A_i and the 6 weight-4 intersections A_i ∩ A_k; X_L = X^⊗15, Z_L = Z^⊗15.
fn rm15() -> CssCode {
    let a = |i: usize| -> u128 { (0..15usize).filter(|&j| ((j + 1) >> i) & 1 == 1).fold(0u128, |m, j| m | (1u128 << j)) };
    let xs: Vec<u128> = (0..4).map(a).collect();
    let mut zs = xs.clone();
    for i in 0..4 {
        for k in i + 1..4 {
            zs.push(a(i) & a(k));
        }
    }
    let all = (1u128 << 15) - 1;
    let c = CssCode {
        n: 15,
        xs,
        zs,
        lx: all,
        lz: all,
    };
    c.check();
    c
}

fn rm_block() -> Block {
    Block::new(rm15(), (0..15).collect())
}

fn rm_encoder() -> Circ {
    let mut c = Circ::new();
    css_encoder(&mut c, &rm_block(), 0.0);
    c
}

fn rm_io() -> (InputSide, OutputSide) {
    let b = rm_block();
    (
        InputSide {
            qubits: vec![b.encoder_input()],
            encoder: rm_encoder(),
            code: code_block(&[&b], &[], true),
            frame: true,
        },
        OutputSide {
            code: code_block(&[&b], &[], false),
            hosts: vec![b.host(RN)],
            stabs: b.stab_paulis(RN),
            contract: Contract::PauliFrame,
        },
    )
}

/// Noisy transversal T: DEPOLARIZE1 before and after T^⊗15, then (optionally) flagged extraction of all
/// 14 stabilizers.
fn rm_t_body(p: f64, extract: bool) -> Circ {
    let b = rm_block();
    let mut c = Circ::new();
    c.dep1(p, &b.qubits);
    c.g1(G1::T, &b.qubits);
    c.dep1(p, &b.qubits);
    if extract {
        flagged_round(&mut c, &b, RANC, RFLAG, p);
    }
    c
}

fn rm_qec_body(p: f64) -> Circ {
    let b = rm_block();
    let mut c = Circ::new();
    c.dep1(p, &b.qubits);
    flagged_round(&mut c, &b, RANC, RFLAG, p);
    c
}

struct RmSet {
    t: Gd,
    q: Gd,
    full: SynTable,
}

fn rm_set(p: f64) -> RmSet {
    let (i, o) = rm_io();
    let t = build_gadget("T15", rm_t_body(p, true), "T_DAG 0", i, o, RN);
    let (i, o) = rm_io();
    let q = build_gadget("QEC15", rm_qec_body(p), "I", i, o, RN);
    RmSet {
        t: gd(t),
        q: gd(q),
        full: SynTable::new(&rm15(), "XYZ", (1 << 14) - 1),
    }
}

fn rm_spec(body: &Circ, ideal: &str) -> OpenPortSpec {
    let (i, o) = rm_io();
    OpenPortSpec {
        k: 1,
        body: body.to_stim(),
        ideal: LogicalCircuit::parse(ideal, 1).unwrap(),
        input_qubits: i.qubits.clone(),
        input_encoder: i.encoder.to_stim(),
        input_code: Some(i.code.clone()),
        input_frame: true,
        output_code: o.code.clone(),
        contract: Contract::PauliFrame,
    }
}

fn rm_phys0() -> FramedSuperposition {
    let b = rm_block();
    let mut st = FramedSuperposition::computational_zero(RN);
    let mut c = Circ::new();
    c.g1(G1::H, &[b.encoder_input()]);
    c.cx(&[(b.encoder_input(), RREF)]);
    c.append(&rm_encoder());
    run_ideal(&mut st, &c);
    st
}

/// T15 -> T15 -> QEC15 with a Choi reference. The second T15 receives the first one's frame, incl.
/// X-type destabilizers that T^⊗15 rotates (exercises frames through a non-Clifford gadget).
fn rm_chain<'a>(set: &'a RmSet, faults: &[(usize, &'a BodyFault)]) -> Chain<'a> {
    let fl = |pos: usize| -> Vec<&'a BodyFault> { faults.iter().filter(|f| f.0 == pos).map(|f| f.1).collect() };
    let gs: [&'a Gadget; 3] = [&set.t.g, &set.t.g, &set.q.g];
    Chain {
        n_phys: RN,
        steps: gs
            .into_iter()
            .enumerate()
            .map(|(pos, g)| {
                Step::Run(RunStep {
                    g,
                    lq: vec![0],
                    faults: fl(pos),
                })
            })
            .collect(),
        hosts: vec![rm_block().host(RN), Host::bare(RN, RREF)],
        open0: bell_logical(2, 0, 1),
        phys0: rm_phys0(),
    }
}

#[test]
fn rm15_compile_certify_refuse_and_oracle_chi() {
    let c = rm15();
    let (dx, dz) = css_distances(&c);
    println!("METRIC rm15 distances: d_X = {dx}, d_Z = {dz}");
    assert_eq!((dx, dz), (7, 3));
    let b = rm_block();
    let ds = b.destab_strs();
    println!(
        "METRIC rm15 destabilizers (14): weights {:?}",
        ds.iter().map(|s| s.split('*').count()).collect::<Vec<_>>()
    );
    assert_eq!(ds.len(), 14);

    let set = rm_set(1e-3);
    for d in [&set.t, &set.q] {
        println!(
            "METRIC rm15 gadget {} kraus_expanded={} table_patterns={} tails={}",
            d.g.metrics(),
            d.dg.kraus_expanded,
            d.dg.table.len(),
            d.dg.tails.len()
        );
        assert_eq!(d.g.n_in(), 14);
        assert_eq!(d.g.file.port.contract, Contract::PauliFrame);
    }
    assert!(set.t.dg.kraus_expanded > 0, "X/Y faults before T^⊗15 must be rotating lines");
    for d in [&set.t, &set.q] {
        assert_eq!(
            d.dg.non_pauli_residual, 0,
            "{}: every Kraus branch of every single fault must be a logical Pauli after V",
            d.g.name
        );
    }
    println!(
        "METRIC rm15 T15 port: directions={} rotatable axes={}",
        set.t.g.file.port.directions.len(),
        set.t.g.file.rotatable_axes().iter().filter(|&&r| r).count()
    );

    // Sign: T^⊗15 is logical T^dag (X_L = X^⊗15: |1_L> has weights 7, 15 = -1 mod 8).
    let err = compile_open_port(&rm_spec(&rm_t_body(1e-3, true), "T 0")).expect_err("T^⊗15 promised as T");
    println!("METRIC rm15 refusal (T^⊗15 promised as T): {err}");
    // pauli_frame needs the extraction. Without it, an X-type *input frame* (destabilizer) is rotated
    // by T^⊗15 into a coherent superposition of syndrome sectors that nothing measures, so even the
    // noiseless (or Z-noise-only) body is refused under a frame input; without an input frame those are
    // accepted, while X faults before T^⊗15 still leave coherent residuals and are refused.
    let mut zb = Circ::new();
    zb.zerr(1e-3, &b.qubits);
    zb.g1(G1::T, &b.qubits);
    zb.zerr(1e-3, &b.qubits);
    let no_frame = |mut s: OpenPortSpec| {
        s.input_frame = false;
        s.input_code.as_mut().unwrap().destabilizers.clear();
        s
    };
    let cases: [(&str, Circ, bool, bool); 6] = [
        ("noisy, frame input", rm_t_body(1e-3, false), true, false),
        ("noiseless, frame input", rm_t_body(0.0, false), true, false),
        ("Z-noise only, frame input", zb.clone(), true, false),
        ("noisy, no frame input", rm_t_body(1e-3, false), false, false),
        ("noiseless, no frame input", rm_t_body(0.0, false), false, true),
        ("Z-noise only, no frame input", zb, false, true),
    ];
    for (what, body, frame, accept) in cases {
        let spec = rm_spec(&body, "T_DAG 0");
        let spec = if frame { spec } else { no_frame(spec) };
        let (r, el) = timed(|| compile_open_port(&spec));
        match &r {
            Ok(f) => println!(
                "METRIC rm15 T^⊗15 without extraction ({what}): accepted (lines={}, {:.2} ms)",
                f.core.num_lines(),
                el.as_secs_f64() * 1e3
            ),
            Err(e) => println!("METRIC rm15 T^⊗15 without extraction ({what}): refused: {e}"),
        }
        assert_eq!(r.is_ok(), accept, "T^⊗15 without extraction ({what})");
    }

    // Oracle: T^⊗15 on an encoded Bell pair; superposition size and exact logical action.
    let mut st = rm_phys0();
    let chi0 = st.chi();
    let mut tc = Circ::new();
    tc.g1(G1::T, &b.qubits);
    let (_, el) = timed(|| run_ideal(&mut st, &tc));
    let hosts = vec![b.host(RN), Host::bare(RN, RREF)];
    let phys = phys_pauli_vec(&st, &hosts);
    let mut open = bell_logical(2, 0, 1);
    open.apply_circuit(&LogicalCircuit::parse("T_DAG 0", 2).unwrap(), &[0, 1]);
    let ov = open_pauli_vec(&open);
    let dv = phys.iter().zip(&ov).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    println!(
        "METRIC rm15 oracle: chi before T^⊗15 = {chi0}, after = {} ({:.2} ms); max |d<P>| vs logical T_DAG = {dv:.2e}",
        st.chi(),
        el.as_secs_f64() * 1e3
    );
    assert!(dv < 1e-12, "T^⊗15 must act as logical T_DAG");
}

#[test]
fn rm15_oracle_noiseless_and_single_faults() {
    let set = rm_set(1e-3);
    let (st, el) = timed(|| compare_chain(&rm_chain(&set, &[]), "rm15 noiseless"));
    print_stats("rm15 oracle noiseless", &st, 1, el);
    let stride = scale(1, 29);
    let mut total = CmpStats::default();
    let mut n = 0usize;
    let t0 = std::time::Instant::now();
    for pos in 0..3 {
        let g = if pos < 2 { &set.t.g } else { &set.q.g };
        for (i, f) in g.map.faults.iter().enumerate() {
            if (i + pos) % stride != 0 {
                continue;
            }
            total.merge(&compare_chain(&rm_chain(&set, &[(pos, f)]), &format!("rm15 single {pos}:{f:?}")));
            n += 1;
        }
    }
    print_stats("rm15 oracle single faults", &total, n, t0.elapsed());
    assert!(total.nonpauli_steps > 0, "X/Y faults before T^⊗15 must give rotating composites");
}

#[test]
fn rm15_oracle_x_pairs_and_random_multi_faults() {
    let set = rm_set(1e-3);
    let g = &set.t.g;
    // X/Y alternatives of the DEPOLARIZE1 site before T^⊗15 (site 0).
    let pre: Vec<&BodyFault> = g
        .map
        .faults
        .iter()
        .filter(|f| matches!(f.site, FaultSite::Noise { site: 0, .. }) && f.pauli.iter().any(|t| t.0 != 'Z'))
        .collect();
    assert_eq!(pre.len(), 30, "15 qubits x {{X, Y}}");
    let mut rng = Rng(0x2b_0001);
    let mut total = CmpStats::default();
    let t0 = std::time::Instant::now();
    let n_pairs = scale(400, 8);
    for it in 0..n_pairs {
        let a = pre[rng.below(pre.len())];
        let b = pre[rng.below(pre.len())];
        if a.site == b.site {
            continue; // same slot: one alternative per site-slot
        }
        // Both before the first T^⊗15, or one in each T15 (frame + fresh rotation crossing the seam).
        let fs = if it % 2 == 0 { vec![(0, a), (0, b)] } else { vec![(0, a), (1, b)] };
        total.merge(&compare_chain(&rm_chain(&set, &fs), &format!("rm15 X-pair {it} {fs:?}")));
    }
    print_stats("rm15 oracle X-pairs crossing T^⊗15", &total, n_pairs, t0.elapsed());
    assert!(total.nonpauli_steps > 0);

    let mut tot2 = CmpStats::default();
    let t1 = std::time::Instant::now();
    let n_multi = scale(400, 8);
    for it in 0..n_multi {
        let k = 2 + rng.below(5);
        let mut fs: Vec<(usize, &BodyFault)> = Vec::new();
        while fs.len() < k {
            let pos = rng.below(3);
            let g = if pos < 2 { &set.t.g } else { &set.q.g };
            let f = if pos < 2 && rng.below(2) == 0 {
                pre[rng.below(pre.len())]
            } else {
                &g.map.faults[rng.below(g.map.faults.len())]
            };
            if fs.iter().any(|e| e.0 == pos && e.1.site == f.site) {
                continue;
            }
            fs.push((pos, f));
        }
        tot2.merge(&compare_chain(&rm_chain(&set, &fs), &format!("rm15 multi {it} {fs:?}")));
    }
    print_stats("rm15 oracle random multi-faults", &tot2, n_multi, t1.elapsed());
}

// ----------------------------------------------------------------------------
// 2B decoder: commit the X-type frame before every T^⊗15 (repeat QEC rounds until all hypotheses agree)
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RIns {
    Q,
    T,
}

struct RmProg<'a> {
    set: &'a RmSet,
    ins: Vec<RIns>,
    /// Ideal state before each instance (+ final).
    ideal: Vec<LogicalState>,
}

impl<'a> RmProg<'a> {
    fn new(set: &'a RmSet, ins: Vec<RIns>) -> Self {
        let mut ideal = vec![bell_logical(2, 0, 1)];
        for i in &ins {
            let mut s = ideal.last().unwrap().clone();
            if *i == RIns::T {
                s.apply_circuit(&LogicalCircuit::parse("T_DAG 0", 2).unwrap(), &[0, 1]);
            }
            ideal.push(s);
        }
        Self { set, ins, ideal }
    }

    fn step(&self, d: &Gd, s: &mut Snap, extra: &[usize], branch: Option<usize>) -> Result<(), RunRes> {
        let key = apply_gadget(d, &[0], s, extra, branch)?;
        let c = s.dec.step(&d.dg, &[0], &key.detectors);
        s.frame = key.syndrome.low_u64();
        apply_global_pauli(&mut s.state, c);
        Ok(())
    }

    /// Commit the X-type frame and logical X before T^⊗15, inserting QEC rounds while ambiguous
    /// (`force_after`: force the commit after that many extra rounds; `None`: never, panic after 6).
    fn commit(&self, s: &mut Snap, force_after: Option<usize>, extra_rounds: &mut usize) -> Result<(), RunRes> {
        let mut tries = 0usize;
        loop {
            let force = force_after.is_some_and(|f| tries >= f);
            if let Some((flip, xc)) = s.dec.commit_x(RM_XMASK, 0, force) {
                s.frame ^= flip;
                apply_global_pauli(&mut s.state, xc);
                return Ok(());
            }
            tries += 1;
            assert!(tries <= 6, "X-type frame still ambiguous after 6 extra QEC rounds");
            *extra_rounds += 1;
            self.step(&self.set.q, s, &[], None)?;
        }
    }

    fn run(
        &self,
        mut s: Snap,
        from: usize,
        plan: Plan,
        force_after: Option<usize>,
        mut snaps: Option<&mut Vec<Snap>>,
        extra_rounds: &mut usize,
    ) -> RunRes {
        let last = plan.lines.iter().map(|x| x.0).max();
        for idx in from..self.ins.len() {
            if let Some(v) = snaps.as_deref_mut() {
                v.push(s.clone());
            }
            if plan.early
                && last.is_some_and(|l| idx > l)
                && s.clean()
                && (1.0 - s.state.fidelity(&self.ideal[idx].amps)).abs() < 1e-12
            {
                return RunRes::Done { infid: 0.0, early: true };
            }
            let d = match self.ins[idx] {
                RIns::Q => &self.set.q,
                RIns::T => {
                    if let Err(e) = self.commit(&mut s, force_after, extra_rounds) {
                        return e;
                    }
                    &self.set.t
                }
            };
            let extra: Vec<usize> = plan.lines.iter().filter(|x| x.0 == idx).map(|x| x.1).collect();
            if let Err(e) = self.step(d, &mut s, &extra, plan.branch) {
                return e;
            }
        }
        let fin = s.dec.finish(&self.set.full, 0, 14, 0, s.frame);
        apply_global_pauli(&mut s.state, fin);
        RunRes::Done {
            infid: 1.0 - s.state.fidelity(&self.ideal.last().unwrap().amps),
            early: false,
        }
    }
}

fn rm_program() -> Vec<RIns> {
    use RIns::*;
    vec![Q, T, T, Q, T, T, T]
}

#[test]
fn rm15_ft_exhaustive_weight1() {
    let set = rm_set(1e-3);
    let pr = RmProg::new(&set, rm_program());
    let mut snaps = Vec::new();
    let mut extra = 0usize;
    let e0 = infid_of(pr.run(Snap::new(bell_logical(2, 0, 1), 1), 0, Plan::default(), None, Some(&mut snaps), &mut extra));
    assert!(e0.abs() < 1e-12, "noiseless RM15 chain must be exact (1-F = {e0:e})");
    assert_eq!(extra, 0);
    let stride = scale(1, 13);
    let (mut runs, mut phys, mut early, mut rotating) = (0usize, 0usize, 0usize, 0usize);
    let mut extra_hist: BTreeMap<usize, usize> = BTreeMap::new();
    let mut worst = 0.0f64;
    let t0 = std::time::Instant::now();
    for idx in 0..pr.ins.len() {
        let d = if pr.ins[idx] == RIns::T { &set.t } else { &set.q };
        for (li, (&line, &cnt)) in per_line(&d.g).iter().enumerate() {
            if li % stride != 0 {
                continue;
            }
            rotating += usize::from(!d.dg.lines[line].pauli);
            for branch in 0.. {
                let plan = Plan {
                    lines: &[(idx, line)],
                    branch: Some(branch),
                    force: &[],
                    early: true,
                };
                let mut s = snaps[idx].clone();
                s.rng = ShotRng::new(0x2b00 + (idx as u64) * 7919 + line as u64);
                let mut ex = 0usize;
                match pr.run(s, idx, plan, None, None, &mut ex) {
                    RunRes::NoBranch => break,
                    RunRes::Impossible => {}
                    RunRes::Done { infid, early: e } => {
                        worst = worst.max(infid);
                        assert!(
                            infid < 1e-12,
                            "RM15 weight-1 FT violated: instance {idx} ({:?}) line {line} branch {branch} \
                             ({cnt} physical faults): 1-F = {infid:e}",
                            pr.ins[idx]
                        );
                        runs += 1;
                        phys += cnt;
                        early += usize::from(e);
                        *extra_hist.entry(ex).or_insert(0) += 1;
                    }
                }
            }
        }
    }
    println!(
        "METRIC rm15 weight-1 FT: instances={} line-injections(branches)={runs} physical-faults={phys} \
         rotating-lines={rotating} early-exits={early} extra-QEC-rounds histogram={extra_hist:?} \
         worst(1-F)={worst:.2e} time={:.2}s",
        pr.ins.len(),
        t0.elapsed().as_secs_f64()
    );
}

/// Direct Monte Carlo through `Runner::run` with the committing decoder.
fn rm_mc(set: &RmSet, ins: &[RIns], shots: usize, seed: u64) -> (f64, f64, f64) {
    let pr = RmProg::new(set, ins.to_vec());
    let ideal = pr.ideal.last().unwrap().clone();
    let mut gt = OpenPortGadget::new(set.t.g.file.clone(), seed ^ 0x51).unwrap();
    let mut gq = OpenPortGadget::new(set.q.g.file.clone(), seed ^ 0xa3).unwrap();
    let (mut sum, mut sum2) = (0.0, 0.0);
    let mut extra = 0usize;
    for shot in 0..shots {
        let mut runner = Runner::new(bell_logical(2, 0, 1), seed.wrapping_mul(131).wrapping_add(shot as u64));
        let mut dec = Decoder::new();
        for &i in ins {
            if i == RIns::T {
                let mut tries = 0;
                loop {
                    if let Some((flip, xc)) = dec.commit_x(RM_XMASK, 0, tries >= 3) {
                        runner.frame ^= BitMask::from_u64(flip);
                        runner.apply(&pauli_circuit(xc, &[0]), &[0]);
                        break;
                    }
                    tries += 1;
                    extra += 1;
                    runner
                        .run(&mut gq, &[0], &mut |out| Correction {
                            logical: pauli_circuit(dec.step(&set.q.dg, &[0], &out.key.detectors), &[0]),
                            frame_flip: BitMask::ZERO,
                        })
                        .unwrap();
                }
            }
            let (gad, dg) = if i == RIns::T { (&mut gt, &set.t.dg) } else { (&mut gq, &set.q.dg) };
            runner
                .run(gad, &[0], &mut |out| Correction {
                    logical: pauli_circuit(dec.step(dg, &[0], &out.key.detectors), &[0]),
                    frame_flip: BitMask::ZERO,
                })
                .unwrap();
        }
        let fin = dec.finish(&set.full, 0, 14, 0, runner.frame.low_u64());
        apply_global_pauli(&mut runner.state, fin);
        let e = 1.0 - runner.state.fidelity(&ideal.amps);
        sum += e;
        sum2 += e * e;
    }
    let mean = sum / shots as f64;
    let var = (sum2 / shots as f64 - mean * mean).max(0.0);
    (mean, (var / shots as f64).sqrt(), extra as f64 / shots as f64)
}

#[test]
fn rm15_noisy_fidelity_scaling() {
    let ins = rm_program();
    let ps = [1e-4, 3e-4, 1e-3, 3e-3];
    let mut mc = Vec::new();
    for (k, &p) in ps.iter().enumerate() {
        let set = rm_set(p);
        let shots = scale([60000, 30000, 8000, 3000][k], 20);
        let ((mean, se, ex), el) = timed(|| rm_mc(&set, &ins, shots, 0x2bc0 + k as u64));
        println!(
            "METRIC rm15 direct MC p={p:.0e}: 1-F = {mean:.4e} ± {se:.1e} ({shots} shots, {:.1} us/shot, \
             extra QEC rounds/shot = {ex:.4})",
            el.as_secs_f64() * 1e6 / shots as f64
        );
        mc.push(mean);
    }
    if !cfg!(debug_assertions) {
        let sl = |a: usize, b: usize| (mc[b] / mc[a]).ln() / (ps[b] / ps[a]).ln();
        println!(
            "METRIC rm15 direct-MC log-log slope: [1e-4,1e-3] = {:.3}, [3e-4,1e-3] = {:.3}, [1e-3,3e-3] = {:.3}",
            sl(0, 2),
            sl(1, 2),
            sl(2, 3)
        );
        assert!(mc[0] > 0.0 && mc[1] > 0.0, "need failures at low p to measure the slope");
        assert!((sl(0, 2) - 2.0).abs() < 0.3, "RM15 logical infidelity must scale as p^2 (slope {})", sl(0, 2));
    }
    let set0 = rm_set(0.0);
    let (m0, _, ex0) = rm_mc(&set0, &ins, scale(20, 2), 3);
    println!("METRIC rm15 noiseless (p=0) mean 1-F = {m0:.3e}, extra rounds/shot = {ex0}");
    assert!(m0.abs() < 1e-12);
}

#[test]
fn rm15_sampling_and_instrument_perf() {
    let set = rm_set(1e-3);
    let t = &set.t.g;
    let shots = scale(20000, 300);
    for g in [&set.t.g, &set.q.g] {
        let mut gad = OpenPortGadget::new(g.file.clone(), 5).unwrap();
        let mut rng = ShotRng::new(9);
        let mut st = bell_logical(2, 0, 1);
        let mut rot = 0usize;
        let (_, el) = timed(|| {
            for _ in 0..shots {
                let out = gad.apply(&mut st, &[0], &BitMask::ZERO, &mut rng).unwrap();
                rot += usize::from(out.odd_axes > 0);
            }
        });
        println!(
            "METRIC rm15 perf {}: apply = {:.0} ns/shot, rotating shots = {rot}/{shots}",
            g.name,
            el.as_secs_f64() * 1e9 / shots as f64
        );
    }
    let rot_line = (t.n_in()..t.file.core.num_lines())
        .find(|&i| !set.t.dg.lines[i].pauli)
        .expect("a rotating line");
    let pauli_line = (t.n_in()..t.file.core.num_lines()).find(|&i| set.t.dg.lines[i].pauli).unwrap();
    // A rotating input frame (X-type destabilizer through T^⊗15) composed with a rotating fault.
    let x_frame = BitMask::from_u64(1u64 << 4);
    let mut heavy = t.model.input_ids(&x_frame).unwrap();
    heavy.push(rot_line);
    let reps = scale(20000, 200);
    let gad = OpenPortGadget::new(t.file.clone(), 1).unwrap();
    let mut st = bell_logical(2, 0, 1);
    let mut rng = ShotRng::new(1);
    let mut line = |ids: &[usize]| -> (f64, f64, usize) {
        let c = t.model.compose(ids);
        println!(
            "METRIC rm15 perf composite of {} lines: odd axes = {}, even-2 axes = {}",
            ids.len(),
            c.eta.iter().filter(|&&e| e & 1 == 1).count(),
            c.eta.iter().filter(|&&e| e == 2).count()
        );
        let (_, eb) = timed(|| {
            for _ in 0..reps {
                std::hint::black_box(t.model.instrument(&c).unwrap());
            }
        });
        let (_, ea) = timed(|| {
            for _ in 0..reps {
                gad.apply_lines(&mut st, &[0], ids, &mut rng).unwrap();
            }
        });
        let nb = kraus_branches(&t.model, &c).unwrap().len();
        (eb.as_secs_f64() * 1e9 / reps as f64, ea.as_secs_f64() * 1e9 / reps as f64, nb)
    };
    let (b1, a1, n1) = line(&[pauli_line]);
    let (b2, a2, n2) = line(&[rot_line]);
    let (b3, a3, n3) = line(&heavy);
    println!(
        "METRIC rm15 perf T15 instrument build / apply_lines: Pauli {b1:.0} / {a1:.0} ns ({n1} branch), rotating fault \
         {b2:.0} / {a2:.0} ns ({n2} branches), X-frame + rotating fault {b3:.0} / {a3:.0} ns ({n3} branches)"
    );
}
