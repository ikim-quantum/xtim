//! Adversarial end-to-end study of `xdem 2` open logical ports on the [[7,1,3]] Steane code.
//!
//! Gadgets (all `pauli_frame` seams carrying the 6 syndrome bits, flagged d=3 extraction):
//! encoded H (transversal H), encoded S (transversal S_DAG = logical +S), encoded I, and a teleported
//! T gadget (noisy non-Clifford injection on a bare qubit + noisy non-FT CSS encoding of the magic
//! block + transversal CX + flagged extraction on both blocks + readout noise), followed by an ideal
//! destructive logical M_Z of the magic block and an adaptive (noisy, compiled) S / I gadget.
//!
//! Every gadget is compiled with `compile_open_port_traced`, and every chain is checked trajectory by
//! trajectory against an independent `FramedSuperposition` oracle of the physical circuit (with a Choi
//! reference qubit): outcome keys, conditional probabilities and logical states (incl. phases).

mod study_common;

use study_common::*;
use xtim_rs::open_port::{
    compile_open_port, Basis, BitMask, BodyFault, Contract, Correction, LPauli, LogicalCircuit,
    LogicalState, OpenPortGadget, OpenPortSpec, Runner, ShotRng,
};
use xtim_rs::FramedSuperposition;

const N: usize = 18; // data 0..6, ancilla 7, flag 8, magic 9..15, references 16, 17
const ANC: usize = 7;
const FLAG: usize = 8;
const REF: usize = 16;
const REF2: usize = 17;
const MAGIC_BITS: u64 = 0xfc0;

fn steane() -> CssCode {
    let xs = vec![mask(&[3, 4, 5, 6]), mask(&[1, 2, 5, 6]), mask(&[0, 2, 4, 6])];
    let c = CssCode {
        n: 7,
        zs: xs.clone(),
        xs,
        lx: mask(&[2, 4, 5]),
        lz: mask(&[2, 4, 5]),
    };
    c.check();
    c
}

fn data() -> Block {
    Block::new(steane(), (0..7).collect())
}

fn magic() -> Block {
    Block::new(steane(), (9..16).collect())
}

fn data_encoder() -> Circ {
    let mut c = Circ::new();
    css_encoder(&mut c, &data(), 0.0);
    c
}

fn one_block_io(contract: Contract) -> (InputSide, OutputSide) {
    let d = data();
    (
        InputSide {
            qubits: vec![d.encoder_input()],
            encoder: data_encoder(),
            code: code_block(&[&d], &[], true),
            frame: true,
        },
        OutputSide {
            code: code_block(&[&d], &[], false),
            hosts: vec![d.host(N)],
            stabs: d.stab_paulis(N),
            contract,
        },
    )
}

/// Transversal single-qubit layer (or an idle layer with the same noise) + one flagged round.
fn clifford_gadget(name: &str, gate: Option<G1>, ideal: &str, p: f64) -> Gadget {
    let d = data();
    let mut b = Circ::new();
    if let Some(g) = gate {
        b.g1(g, &d.qubits);
    }
    b.dep1(p, &d.qubits);
    flagged_round(&mut b, &d, ANC, FLAG, p);
    let (i, o) = one_block_io(Contract::PauliFrame);
    build_gadget(name, b, ideal, i, o, N)
}

/// Teleported T: injection (H, T on the magic input qubit; noise p_inj), noisy CSS encoding of the
/// magic block (p_inj), transversal CX data->magic, flagged rounds on both blocks, readout noise.
fn t_body(p: f64, p_inj: f64) -> Circ {
    let (d, m) = (data(), magic());
    let q = m.encoder_input();
    let mut b = Circ::new();
    b.region = REGION_INJECTION;
    b.g1n(G1::H, &[q], p_inj);
    b.g1n(G1::T, &[q], p_inj);
    css_encoder(&mut b, &m, p_inj);
    b.region = REGION_FT;
    let pairs: Vec<(usize, usize)> = (0..7).map(|j| (d.q(j), m.q(j))).collect();
    b.cxn(&pairs, p);
    flagged_round(&mut b, &d, ANC, FLAG, p);
    flagged_round(&mut b, &m, ANC, FLAG, p);
    b.xerr(p, &m.qubits);
    b
}

fn t_gadget(p: f64, p_inj: f64) -> Gadget {
    let (d, m) = (data(), magic());
    let q = m.encoder_input();
    let input = InputSide {
        qubits: vec![d.encoder_input(), q],
        encoder: data_encoder(),
        code: code_block(&[&d], &[q], true),
        frame: true,
    };
    let mut stabs = d.stab_paulis(N);
    stabs.extend(m.stab_paulis(N));
    let output = OutputSide {
        code: code_block(&[&d, &m], &[], false),
        hosts: vec![d.host(N), m.host(N)],
        stabs,
        contract: Contract::PauliFrame,
    };
    build_gadget("T", t_body(p, p_inj), "H 1 T 1 CX 0 1", input, output, N)
}

struct Set {
    h: Gadget,
    s: Gadget,
    i: Gadget,
    t: Gadget,
}

fn gadget_set(p: f64, p_inj: f64) -> Set {
    Set {
        h: clifford_gadget("H", Some(G1::H), "H 0", p),
        s: clifford_gadget("S", Some(G1::Sdg), "S 0", p),
        i: clifford_gadget("I", None, "I", p),
        t: t_gadget(p, p_inj),
    }
}

fn initial_phys() -> FramedSuperposition {
    let mut st = FramedSuperposition::computational_zero(N);
    let mut c = Circ::new();
    c.g1(G1::H, &[data().encoder_input()]);
    c.cx(&[(data().encoder_input(), REF)]);
    c.append(&data_encoder());
    run_ideal(&mut st, &c);
    st
}

fn hosts0() -> Vec<Host> {
    vec![data().host(N), Host::bare(N, magic().encoder_input()), Host::bare(N, REF)]
}

/// Template chain H -> T -> M -> {I|S} -> S -> H -> T -> M -> {I|S}.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Slot {
    H,
    S,
    T,
    AdaptI,
    AdaptS,
}

fn template() -> Vec<Vec<Slot>> {
    use Slot::*;
    vec![vec![H], vec![T], vec![AdaptI, AdaptS], vec![S], vec![H], vec![T], vec![AdaptI, AdaptS]]
}

fn gadget_of<'a>(set: &'a Set, s: Slot) -> &'a Gadget {
    match s {
        Slot::H => &set.h,
        Slot::S | Slot::AdaptS => &set.s,
        Slot::T => &set.t,
        Slot::AdaptI => &set.i,
    }
}

/// Build the oracle chain with faults: `faults[(position, slot)]`.
fn oracle_chain<'a>(set: &'a Set, faults: &[(usize, Slot, &'a BodyFault)]) -> Chain<'a> {
    let tmpl = template();
    let fl = |pos: usize, s: Slot| -> Vec<&'a BodyFault> {
        faults.iter().filter(|f| f.0 == pos && f.1 == s).map(|f| f.2).collect()
    };
    let mut steps = Vec::new();
    for (pos, slots) in tmpl.iter().enumerate() {
        if slots.len() == 2 {
            steps.push(Step::MeasureZ {
                lq: 1,
                clear_frame: MAGIC_BITS,
                reset_phys: magic().qubits.clone(),
                reset_host: Host::bare(N, magic().encoder_input()),
            });
            steps.push(Step::Adaptive {
                on0: Some(RunStep {
                    g: &set.i,
                    lq: vec![0],
                    faults: fl(pos, Slot::AdaptI),
                }),
                on1: Some(RunStep {
                    g: &set.s,
                    lq: vec![0],
                    faults: fl(pos, Slot::AdaptS),
                }),
            });
        } else {
            let s = slots[0];
            let lq = if s == Slot::T { vec![0, 1] } else { vec![0] };
            steps.push(Step::Run(RunStep {
                g: gadget_of(set, s),
                lq,
                faults: fl(pos, s),
            }));
        }
    }
    Chain {
        n_phys: N,
        steps,
        hosts: hosts0(),
        open0: bell_logical(3, 0, 2),
        phys0: initial_phys(),
    }
}

fn all_slots() -> Vec<(usize, Slot)> {
    let mut v = Vec::new();
    for (pos, slots) in template().iter().enumerate() {
        for &s in slots {
            v.push((pos, s));
        }
    }
    v
}

fn print_stats(label: &str, st: &CmpStats, n: usize, el: std::time::Duration) {
    println!(
        "METRIC steane oracle {label}: chains={n} histories={} keys={} seams={} nontrivial_frames={} \
         nonpauli_steps={} multi_branch_keys={} fast_path_checks={} max|dp|={:.2e} max|d<P>|={:.2e} \
         max(1-F)={:.2e} time={:.2}s",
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

// ----------------------------------------------------------------------------
// Compile, certification, adversarial refusals, metrics
// ----------------------------------------------------------------------------

#[test]
fn steane_gadgets_compile_certify_and_refuse() {
    let set = gadget_set(1e-3, 1e-3);
    for g in [&set.h, &set.s, &set.i, &set.t] {
        println!("METRIC steane gadget {}", g.metrics());
        assert_eq!(g.file.port.contract, Contract::PauliFrame);
        assert_eq!(g.n_in(), 6);
    }
    assert_eq!(set.t.file.port.directions.len(), 1, "the T gadget has one logical rotation direction");

    // Sign check: transversal S (not S_DAG) is logical S^dag, so promising "S 0" must be refused.
    let d = data();
    let mut b = Circ::new();
    b.g1(G1::S, &d.qubits);
    flagged_round(&mut b, &d, ANC, FLAG, 1e-3);
    let (i, o) = one_block_io(Contract::PauliFrame);
    let spec = OpenPortSpec {
        k: 1,
        body: b.to_stim(),
        ideal: LogicalCircuit::parse("S 0", 1).unwrap(),
        input_qubits: i.qubits.clone(),
        input_encoder: i.encoder.to_stim(),
        input_code: Some(i.code.clone()),
        input_frame: true,
        output_code: o.code.clone(),
        contract: Contract::PauliFrame,
    };
    let err = compile_open_port(&spec).expect_err("transversal S promised as logical S must be refused");
    println!("METRIC steane refusal (S^7 promised as S): {err}");
    let mut spec2 = spec.clone();
    spec2.ideal = LogicalCircuit::parse("S_DAG 0", 1).unwrap();
    compile_open_port(&spec2).expect("transversal S is logical S_DAG");

    // A wrong magic-state promise (T_DAG instead of T) must be refused as well.
    let mut tspec = set.t.spec.clone();
    tspec.ideal = LogicalCircuit::parse("H 1 T_DAG 1 CX 0 1", 2).unwrap();
    assert!(compile_open_port(&tspec).is_err(), "a wrong T-gadget promise must be refused");

    // Destabilizer frame contract: an input frame without destabilizers is refused.
    let mut bad = set.h.spec.clone();
    bad.input_code.as_mut().unwrap().destabilizers.clear();
    assert!(compile_open_port(&bad).is_err());
}

// ----------------------------------------------------------------------------
// Physical oracle: noiseless, every single fault, pairs and random multi-faults
// ----------------------------------------------------------------------------

#[test]
fn steane_oracle_noiseless_and_every_single_fault() {
    let set = gadget_set(1e-3, 1e-3);
    let (st, el) = timed(|| compare_chain(&oracle_chain(&set, &[]), "noiseless"));
    assert_eq!(st.histories, 4, "two destructive logical measurements -> 4 histories");
    print_stats("noiseless", &st, 1, el);

    let stride = scale(1, 23);
    let mut total = CmpStats::default();
    let mut n = 0usize;
    let t0 = std::time::Instant::now();
    for (pos, slot) in all_slots() {
        let g = gadget_of(&set, slot);
        for (idx, f) in g.map.faults.iter().enumerate() {
            if idx % stride != 0 {
                continue;
            }
            let chain = oracle_chain(&set, &[(pos, slot, f)]);
            let st = compare_chain(&chain, &format!("single {pos}:{slot:?}:{f:?}"));
            total.merge(&st);
            n += 1;
        }
    }
    print_stats("single faults", &total, n, t0.elapsed());
    assert!(total.nonpauli_steps > 0, "injection faults must exercise non-Pauli composites");
    assert!(total.nontrivial_frames > 0, "faults must create nonzero cross-seam frames");
}

/// Full Choi of the T gadget: both inputs (data and magic) are Bell-paired with references, so faults
/// that flip the injected rotation (X/Y before T) act on a generic magic input, then the destructive
/// readout and the adaptive gadget follow.
fn t_choi_chain<'a>(set: &'a Set, faults: Vec<&'a BodyFault>) -> Chain<'a> {
    {
        let q = magic().encoder_input();
        let mut st = FramedSuperposition::computational_zero(N);
        let mut c = Circ::new();
        c.g1(G1::H, &[data().encoder_input(), q]);
        c.cx(&[(data().encoder_input(), REF), (q, REF2)]);
        c.append(&data_encoder());
        run_ideal(&mut st, &c);
        let mut open0 = bell_logical(4, 0, 2);
        open0.apply_circuit(&LogicalCircuit::parse("H 1 CX 1 3", 4).unwrap(), &[0, 1, 2, 3]);
        Chain {
            n_phys: N,
            steps: vec![
                Step::Run(RunStep {
                    g: &set.t,
                    lq: vec![0, 1],
                    faults,
                }),
                Step::MeasureZ {
                    lq: 1,
                    clear_frame: MAGIC_BITS,
                    reset_phys: magic().qubits.clone(),
                    reset_host: Host::bare(N, q),
                },
                Step::Adaptive {
                    on0: Some(RunStep {
                        g: &set.i,
                        lq: vec![0],
                        faults: vec![],
                    }),
                    on1: Some(RunStep {
                        g: &set.s,
                        lq: vec![0],
                        faults: vec![],
                    }),
                },
            ],
            hosts: vec![data().host(N), Host::bare(N, q), Host::bare(N, REF), Host::bare(N, REF2)],
            open0,
            phys0: st,
        }
    }
}

#[test]
fn steane_oracle_t_gadget_full_choi() {
    let set = gadget_set(1e-3, 1e-3);
    let t0 = std::time::Instant::now();
    let mut total = compare_chain(&t_choi_chain(&set, vec![]), "full-choi noiseless");
    let stride = scale(1, 17);
    let mut n = 1usize;
    for (i, f) in set.t.map.faults.iter().enumerate() {
        if i % stride == 0 {
            total.merge(&compare_chain(&t_choi_chain(&set, vec![f]), &format!("full-choi single {f:?}")));
            n += 1;
        }
    }
    let mut rng = Rng(0xc401);
    let inj: Vec<&BodyFault> = set
        .t
        .map
        .faults
        .iter()
        .filter(|f| fault_region(&set.t.body, f) == REGION_INJECTION)
        .collect();
    // Faults whose lone line flips the injected rotation (odd eta).
    let rot: Vec<&BodyFault> = set
        .t
        .map
        .faults
        .iter()
        .filter(|f| f.line.is_some_and(|l| set.t.model.compose(&[l]).eta.iter().any(|&e| e & 1 == 1)))
        .collect();
    assert!(!rot.is_empty());
    println!("METRIC steane T rotation-flipping single faults: {}", rot.len());
    for it in 0..scale(600, 20) {
        let anchor = if it % 2 == 0 { &rot } else { &inj };
        let mut fs: Vec<&BodyFault> = vec![anchor[rng.below(anchor.len())]];
        for _ in 0..1 + it % 3 {
            let f = &set.t.map.faults[rng.below(set.t.map.faults.len())];
            if fs.iter().all(|e| e.site != f.site) {
                fs.push(f);
            }
        }
        total.merge(&compare_chain(&t_choi_chain(&set, fs.clone()), &format!("full-choi multi {fs:?}")));
        n += 1;
    }
    print_stats("T full Choi (generic magic input)", &total, n, t0.elapsed());
    assert!(total.nonpauli_steps >= 2, "rotation-flipping faults must be exercised");
}

/// Faults of `g` in the last / first `w` noise sites (and readout records) of the body.
fn edge_faults(g: &Gadget, tail: bool, w: usize) -> Vec<&BodyFault> {
    use xtim_rs::open_port::FaultSite;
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

#[test]
fn steane_oracle_pairs_and_random_multi_faults() {
    let set = gadget_set(1e-3, 1e-3);
    let mut rng = Rng(0x5eed_0001);
    let slots = all_slots();
    let mut total = CmpStats::default();
    let mut n = 0usize;
    let t0 = std::time::Instant::now();

    // Cross-seam pairs: a tail fault of one gadget and a head fault of the next.
    let n_cross = scale(600, 30);
    let seams: Vec<((usize, Slot), (usize, Slot))> = vec![
        ((0, Slot::H), (1, Slot::T)),
        ((1, Slot::T), (2, Slot::AdaptI)),
        ((1, Slot::T), (2, Slot::AdaptS)),
        ((2, Slot::AdaptI), (3, Slot::S)),
        ((2, Slot::AdaptS), (3, Slot::S)),
        ((3, Slot::S), (4, Slot::H)),
        ((4, Slot::H), (5, Slot::T)),
        ((5, Slot::T), (6, Slot::AdaptS)),
    ];
    for it in 0..n_cross {
        let ((pa, sa), (pb, sb)) = seams[it % seams.len()];
        let ta = edge_faults(gadget_of(&set, sa), true, 40);
        let hb = edge_faults(gadget_of(&set, sb), false, 40);
        let fa = ta[rng.below(ta.len())];
        let fb = hb[rng.below(hb.len())];
        let st = compare_chain(&oracle_chain(&set, &[(pa, sa, fa), (pb, sb, fb)]), &format!("cross-seam {it}"));
        total.merge(&st);
        n += 1;
    }
    print_stats("cross-seam pairs", &total, n, t0.elapsed());

    // Two non-Clifford gates: injection-region faults in both T gadgets.
    let inj: Vec<&BodyFault> = set
        .t
        .map
        .faults
        .iter()
        .filter(|f| fault_region(&set.t.body, f) == REGION_INJECTION)
        .collect();
    // Injection faults whose lone line flips the injected rotation (odd eta): anchor every third pair.
    let rot: Vec<&BodyFault> = inj
        .iter()
        .copied()
        .filter(|f| f.line.is_some_and(|l| set.t.model.compose(&[l]).eta.iter().any(|&e| e & 1 == 1)))
        .collect();
    assert!(!rot.is_empty());
    let mut tot2 = CmpStats::default();
    let t1 = std::time::Instant::now();
    let n_inj = scale(400, 20);
    for it in 0..n_inj {
        let fa = if it % 3 == 0 {
            rot[rng.below(rot.len())]
        } else {
            inj[rng.below(inj.len())]
        };
        let fb = if it % 2 == 0 {
            inj[rng.below(inj.len())]
        } else {
            &set.t.map.faults[rng.below(set.t.map.faults.len())]
        };
        let st = compare_chain(&oracle_chain(&set, &[(1, Slot::T, fa), (5, Slot::T, fb)]), &format!("two-T {it}"));
        tot2.merge(&st);
    }
    print_stats("two non-Clifford pairs", &tot2, n_inj, t1.elapsed());
    assert!(tot2.nonpauli_steps > 0);

    // Random multi-faults anywhere (2..=6 faults, distinct site-slots per gadget).
    let mut tot3 = CmpStats::default();
    let t2 = std::time::Instant::now();
    let n_multi = scale(500, 25);
    for it in 0..n_multi {
        let k = 2 + rng.below(5);
        let mut fs: Vec<(usize, Slot, &BodyFault)> = Vec::new();
        while fs.len() < k {
            let (pos, slot) = slots[rng.below(slots.len())];
            let g = gadget_of(&set, slot);
            let f = &g.map.faults[rng.below(g.map.faults.len())];
            if fs.iter().any(|e| e.0 == pos && e.1 == slot && e.2.site == f.site) {
                continue;
            }
            fs.push((pos, slot, f));
        }
        let st = compare_chain(&oracle_chain(&set, &fs), &format!("multi {it} {fs:?}"));
        tot3.merge(&st);
    }
    print_stats("random multi-faults", &tot3, n_multi, t2.elapsed());
}

// ----------------------------------------------------------------------------
// Decoder-driven open-port chains
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Gate {
    H,
    S,
    T,
}

fn sequence(depth: usize) -> Vec<Gate> {
    (0..depth).map(|i| [Gate::H, Gate::S, Gate::T][i % 3]).collect()
}

fn ideal_state(seq: &[Gate]) -> LogicalState {
    let mut s = bell_logical(3, 0, 2);
    let q = [0usize, 1, 2];
    for g in seq {
        let c = match g {
            Gate::H => "H 0",
            Gate::S => "S 0",
            Gate::T => "T 0",
        };
        s.apply_circuit(&LogicalCircuit::parse(c, 3).unwrap(), &q);
    }
    s
}

struct Dec {
    h: DecGadget,
    s: DecGadget,
    i: DecGadget,
    t: DecGadget,
    readout: SynTable,
    full: SynTable,
}

fn dec_set(set: &Set) -> Dec {
    Dec {
        h: DecGadget::new(&set.h),
        s: DecGadget::new(&set.s),
        i: DecGadget::new(&set.i),
        t: DecGadget::new(&set.t),
        readout: SynTable::new(&steane(), "X", 0b111000),
        full: SynTable::new(&steane(), "XYZ", 0b111111),
    }
}

/// A gadget instance of the unrolled chain.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Inst {
    G(Slot),
    /// Destructive M_Z of the magic block followed by the adaptive gadget.
    Adapt,
}

fn instances(seq: &[Gate]) -> Vec<Inst> {
    let mut v = Vec::new();
    for g in seq {
        match g {
            Gate::H => v.push(Inst::G(Slot::H)),
            Gate::S => v.push(Inst::G(Slot::S)),
            Gate::T => {
                v.push(Inst::G(Slot::T));
                v.push(Inst::Adapt);
            }
        }
    }
    v
}

#[derive(Clone)]
struct Snap {
    state: LogicalState,
    frame: u64,
    dec: Decoder,
    rng: ShotRng,
}

/// The open-port chain runner used by the exhaustive tests (same semantics as `Runner::run`, with
/// explicitly injected lines). `inject = (instance, adaptive variant or None, line)`;
/// `force_m = Some(m)` forces the destructive measurement outcome at the injected instance's T.
struct ChainRun<'a> {
    set: &'a Set,
    dec: &'a Dec,
    insts: Vec<Inst>,
}

#[derive(Clone, Copy)]
struct Inject {
    at: usize,
    variant: Option<Slot>,
    line: usize,
    force_m: Option<bool>,
}

impl<'a> ChainRun<'a> {
    fn gadget(&self, s: Slot) -> (&'a Gadget, &'a DecGadget) {
        match s {
            Slot::H => (&self.set.h, &self.dec.h),
            Slot::S | Slot::AdaptS => (&self.set.s, &self.dec.s),
            Slot::AdaptI => (&self.set.i, &self.dec.i),
            Slot::T => (&self.set.t, &self.dec.t),
        }
    }

    /// Run instances `from..` starting at `snap`; returns the final (corrected) state. Records the
    /// snapshot before each instance when `snaps` is given.
    fn run(&self, mut snap: Snap, from: usize, inj: Option<Inject>, mut snaps: Option<&mut Vec<Snap>>) -> LogicalState {
        let mut dec = snap.dec.clone();
        for idx in from..self.insts.len() {
            if let Some(s) = snaps.as_deref_mut() {
                s.push(Snap {
                    state: snap.state.clone(),
                    frame: snap.frame,
                    dec: dec.clone(),
                    rng: snap.rng.clone(),
                });
            }
            match self.insts[idx] {
                Inst::G(slot) => {
                    let lq: Vec<usize> = if slot == Slot::T { vec![0, 1] } else { vec![0] };
                    let (g, dg) = self.gadget(slot);
                    let mut ids = g.model.input_ids(&BitMask::from_u64(snap.frame)).unwrap();
                    if let Some(j) = inj {
                        if j.at == idx {
                            ids.push(j.line);
                        }
                    }
                    let gad = gadget_runner(g);
                    let out = gad.apply_lines(&mut snap.state, &lq, &ids, &mut snap.rng).unwrap();
                    let mut corr = dec.step(dg, &lq, &out.key.detectors);
                    let mut frame = out.key.syndrome.low_u64();
                    if slot == Slot::T {
                        let ro = dec.readout(&self.dec.readout, 6, 6, 0b111000, 1, frame >> 6);
                        corr = corr.mul(&ro);
                        frame &= !MAGIC_BITS;
                    }
                    apply_global_pauli(&mut snap.state, corr);
                    snap.frame = frame;
                }
                Inst::Adapt => {
                    let forced = inj.and_then(|j| if j.at == idx || j.at + 1 == idx { j.force_m } else { None });
                    let variant = inj.and_then(|j| if j.at == idx { j.variant } else { None });
                    let m = match (variant, forced) {
                        (Some(Slot::AdaptS), _) => true,
                        (Some(Slot::AdaptI), _) => false,
                        (_, Some(m)) => m,
                        _ => snap.rng.next_f64() < snap.state.prob_one(1, Basis::Z),
                    };
                    let pr = snap.state.project(1, Basis::Z, m);
                    assert!(pr > 1e-12, "forced an impossible measurement outcome");
                    if m {
                        LPauli::hermitian(1, 0).apply(&mut snap.state.amps, &[1]);
                    }
                    let slot = if m { Slot::AdaptS } else { Slot::AdaptI };
                    let (g, dg) = self.gadget(slot);
                    let mut ids = g.model.input_ids(&BitMask::from_u64(snap.frame)).unwrap();
                    if let Some(j) = inj {
                        if j.at == idx {
                            ids.push(j.line);
                        }
                    }
                    let gad = gadget_runner(g);
                    let out = gad.apply_lines(&mut snap.state, &[0], &ids, &mut snap.rng).unwrap();
                    let corr = dec.step(dg, &[0], &out.key.detectors);
                    apply_global_pauli(&mut snap.state, corr);
                    snap.frame = out.key.syndrome.low_u64();
                }
            }
        }
        let fin = dec.finish(&self.dec.full, 0, 6, 0, snap.frame);
        apply_global_pauli(&mut snap.state, fin);
        snap.state
    }
}

thread_local! {
    static GADGET_CACHE: std::cell::RefCell<std::collections::HashMap<usize, std::rc::Rc<OpenPortGadget>>> =
        std::cell::RefCell::new(std::collections::HashMap::new());
}

/// One `OpenPortGadget` per compiled gadget (apply_lines does not use the sampler).
fn gadget_runner(g: &Gadget) -> std::rc::Rc<OpenPortGadget> {
    let key = g as *const Gadget as usize;
    GADGET_CACHE.with(|c| {
        c.borrow_mut()
            .entry(key)
            .or_insert_with(|| std::rc::Rc::new(OpenPortGadget::new(g.file.clone(), 1).unwrap()))
            .clone()
    })
}

fn root_snap(seed: u64) -> Snap {
    Snap {
        state: bell_logical(3, 0, 2),
        frame: 0,
        dec: Decoder::new(),
        rng: ShotRng::new(seed),
    }
}

#[test]
fn steane_ft_depth50_exhaustive_weight1() {
    // Distilled magic resource (p_inj = 0): every remaining weight-1 fault is in the FT part.
    let p = 1e-3;
    let set = gadget_set(p, 0.0);
    let dec = dec_set(&set);
    let seq = sequence(50);
    let ideal = ideal_state(&seq);
    let cr = ChainRun {
        set: &set,
        dec: &dec,
        insts: instances(&seq),
    };
    // Noiseless chain: exact.
    let mut snaps = Vec::new();
    let fin = cr.run(root_snap(11), 0, None, Some(&mut snaps));
    let f0 = fin.fidelity(&ideal.amps);
    println!("METRIC steane depth-50 noiseless fidelity = {f0:.17}");
    assert!((1.0 - f0).abs() < 1e-12, "noiseless depth-50 chain must be exact (F={f0})");

    let stride = scale(1, 41);
    let mut runs = 0usize;
    let mut phys_faults = 0usize;
    let mut worst = 0.0f64;
    let t0 = std::time::Instant::now();
    for (idx, inst) in cr.insts.iter().enumerate() {
        let variants: Vec<(Slot, Option<bool>)> = match inst {
            Inst::G(Slot::T) => vec![(Slot::T, Some(false)), (Slot::T, Some(true))],
            Inst::G(s) => vec![(*s, None)],
            Inst::Adapt => vec![(Slot::AdaptI, Some(false)), (Slot::AdaptS, Some(true))],
        };
        for (slot, force_m) in variants {
            let (g, _) = cr.gadget(slot);
            // Physical single faults, grouped by the line they fire.
            let mut per_line: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
            for f in &g.map.faults {
                if let Some(l) = f.line {
                    *per_line.entry(l).or_insert(0) += 1;
                }
            }
            for (k, (&line, &cnt)) in per_line.iter().enumerate() {
                if k % stride != 0 {
                    continue;
                }
                let inj = Inject {
                    at: idx,
                    variant: if matches!(inst, Inst::Adapt) { Some(slot) } else { None },
                    line,
                    force_m,
                };
                let mut snap = snaps[idx].clone();
                snap.rng = ShotRng::new(0x9000 + (idx as u64) * 7919 + line as u64);
                let out = cr.run(snap, idx, Some(inj), None);
                let f = out.fidelity(&ideal.amps);
                worst = worst.max(1.0 - f);
                assert!(
                    1.0 - f < 1e-12,
                    "weight-1 FT violated: instance {idx} ({slot:?}, m={force_m:?}) line {line} \
                     ({cnt} physical faults): 1-F = {:e}",
                    1.0 - f
                );
                runs += 1;
                phys_faults += cnt;
            }
        }
    }
    println!(
        "METRIC steane depth-50 weight-1 FT: instances={} line-injections={runs} physical-faults={phys_faults} \
         worst(1-F)={worst:.2e} time={:.2}s",
        cr.insts.len(),
        t0.elapsed().as_secs_f64()
    );
}

#[test]
fn steane_injection_faults_classified() {
    // Raw injection (p_inj = p): faults of the injection region are not fault tolerant at d=3; classify
    // them exactly. Every one must act as a logical Pauli on the magic resource before the CX (or on the
    // data right after the teleport), i.e. as a definite wrong-resource T gadget.
    let p = 1e-3;
    let set = gadget_set(p, p);
    let dec = dec_set(&set);
    let seq = sequence(6); // H S T H S T
    let ideal = ideal_state(&seq);
    let cr = ChainRun {
        set: &set,
        dec: &dec,
        insts: instances(&seq),
    };
    let mut snaps = Vec::new();
    let fin = cr.run(root_snap(3), 0, None, Some(&mut snaps));
    assert!((1.0 - fin.fidelity(&ideal.amps)).abs() < 1e-12);
    let t_idx = cr.insts.iter().position(|&i| i == Inst::G(Slot::T)).unwrap();
    let paulis = ["I", "X", "Y", "Z"];
    let mut counts: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut n = 0usize;
    for f in set.t.map.faults.iter().filter(|f| fault_region(&set.t.body, f) == REGION_INJECTION) {
        for m in [false, true] {
            n += 1;
            let Some(line) = f.line else {
                *counts.entry("trivial".into()).or_insert(0) += 1;
                continue;
            };
            let mut snap = snaps[t_idx].clone();
            snap.rng = ShotRng::new(77);
            let out = cr.run(
                snap,
                t_idx,
                Some(Inject {
                    at: t_idx,
                    variant: None,
                    line,
                    force_m: Some(m),
                }),
                None,
            );
            let f0 = out.fidelity(&ideal.amps);
            if (1.0 - f0).abs() < 1e-12 {
                *counts.entry("corrected".into()).or_insert(0) += 1;
                continue;
            }
            // Candidate explanations: Pauli P on the magic resource after H T (before the CX), with the
            // same measurement outcome, then the rest of the chain ideal.
            let mut hit = None;
            for (pi, pn) in paulis.iter().enumerate() {
                for (qi, qn) in paulis.iter().enumerate() {
                    let cand = ideal_with_resource_error(&seq, pi, qi, m);
                    if let Some(c) = cand {
                        if (1.0 - out.fidelity(&c.amps)).abs() < 1e-10 {
                            hit = Some(format!("resource {pn} / data {qn}"));
                        }
                    }
                }
            }
            let h = hit.unwrap_or_else(|| panic!("injection fault {f:?} (m={m}) is not a resource Pauli error: F={f0}"));
            *counts.entry(h).or_insert(0) += 1;
        }
    }
    println!("METRIC steane injection-region faults (x2 outcomes) = {n}: {counts:?}");
}

/// Ideal chain where the first T teleport uses `P_pi |T>` as resource and a data Pauli `P_qi` follows the
/// teleport, with destructive outcome `m`.
fn ideal_with_resource_error(seq: &[Gate], pi: usize, qi: usize, m: bool) -> Option<LogicalState> {
    let mut s = bell_logical(3, 0, 2);
    let q = [0usize, 1, 2];
    let pc = ["I", "X 1", "Y 1", "Z 1"];
    let qc = ["I", "X 0", "Y 0", "Z 0"];
    let mut first = true;
    for g in seq {
        match g {
            Gate::H => s.apply_circuit(&LogicalCircuit::parse("H 0", 3).unwrap(), &q),
            Gate::S => s.apply_circuit(&LogicalCircuit::parse("S 0", 3).unwrap(), &q),
            Gate::T if first => {
                first = false;
                s.apply_circuit(&LogicalCircuit::parse("H 1 T 1", 3).unwrap(), &q);
                s.apply_circuit(&LogicalCircuit::parse(pc[pi], 3).unwrap(), &q);
                s.apply_circuit(&LogicalCircuit::parse("CX 0 1", 3).unwrap(), &q);
                if s.project(1, Basis::Z, m) < 1e-12 {
                    return None;
                }
                if m {
                    s.apply_circuit(&LogicalCircuit::parse("X 1 S 0", 3).unwrap(), &q);
                }
                s.apply_circuit(&LogicalCircuit::parse(qc[qi], 3).unwrap(), &q);
            }
            Gate::T => s.apply_circuit(&LogicalCircuit::parse("T 0", 3).unwrap(), &q),
        }
    }
    Some(s)
}

// ----------------------------------------------------------------------------
// Noise scaling: direct Monte Carlo through `Runner::run` (production sampler) and exact-weight subset
// sampling over physical fault sites (cross-check), on a depth-12 H/S/T chain.
// ----------------------------------------------------------------------------

fn mc_runner(set: &Set, dec: &Dec, seq: &[Gate], shots: usize, seed: u64) -> (f64, f64) {
    let ideal = ideal_state(seq);
    let mut gh = OpenPortGadget::new(set.h.file.clone(), seed ^ 1).unwrap();
    let mut gs = OpenPortGadget::new(set.s.file.clone(), seed ^ 2).unwrap();
    let mut gi = OpenPortGadget::new(set.i.file.clone(), seed ^ 3).unwrap();
    let mut gt = OpenPortGadget::new(set.t.file.clone(), seed ^ 4).unwrap();
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    for shot in 0..shots {
        let mut runner = Runner::new(bell_logical(3, 0, 2), seed.wrapping_mul(31).wrapping_add(shot as u64));
        let mut decd = Decoder::new();
        for g in seq {
            match g {
                Gate::H | Gate::S => {
                    let (gad, dg) = if *g == Gate::H { (&mut gh, &dec.h) } else { (&mut gs, &dec.s) };
                    runner
                        .run(gad, &[0], &mut |out| Correction {
                            logical: pauli_circuit(decd.step(dg, &[0], &out.key.detectors), &[0]),
                            frame_flip: BitMask::ZERO,
                        })
                        .unwrap();
                }
                Gate::T => {
                    runner
                        .run(&mut gt, &[0, 1], &mut |out| {
                            let c1 = decd.step(&dec.t, &[0, 1], &out.key.detectors);
                            let syn = out.key.syndrome.low_u64();
                            let c2 = decd.readout(&dec.readout, 6, 6, 0b111000, 1, syn >> 6);
                            Correction {
                                logical: pauli_circuit(c1.mul(&c2), &[0, 1]),
                                frame_flip: BitMask::from_u64(syn & MAGIC_BITS),
                            }
                        })
                        .unwrap();
                    let m = runner.measure(1, Basis::Z);
                    runner.reset(1);
                    let (gad, dg) = if m { (&mut gs, &dec.s) } else { (&mut gi, &dec.i) };
                    runner
                        .run(gad, &[0], &mut |out| Correction {
                            logical: pauli_circuit(decd.step(dg, &[0], &out.key.detectors), &[0]),
                            frame_flip: BitMask::ZERO,
                        })
                        .unwrap();
                }
            }
        }
        let fin = decd.finish(&dec.full, 0, 6, 0, runner.frame.low_u64());
        apply_global_pauli(&mut runner.state, fin);
        let e = 1.0 - runner.state.fidelity(&ideal.amps);
        sum += e;
        sum2 += e * e;
    }
    let mean = sum / shots as f64;
    let var = (sum2 / shots as f64 - mean * mean).max(0.0);
    (mean, (var / shots as f64).sqrt())
}

/// Conditional infidelity given exactly `w` faulty physical sites, sampled exactly (conditional
/// Bernoulli over the site universe of the chain; S/I adaptive slots share one noise structure).
fn subset_conditional(cr: &ChainRun, w: usize, samples: usize, seed: u64) -> (f64, f64) {
    use xtim_rs::open_port::FaultSite;
    // Universe: (instance, site key, alternatives).
    let mut uni: Vec<(usize, FaultSite, f64)> = Vec::new();
    for (idx, inst) in cr.insts.iter().enumerate() {
        let slot = match inst {
            Inst::G(s) => *s,
            Inst::Adapt => Slot::AdaptS,
        };
        let (g, _) = cr.gadget(slot);
        let mut seen = std::collections::HashSet::new();
        for f in &g.map.faults {
            if seen.insert(f.site) {
                let alts = g.map.faults.iter().filter(|e| e.site == f.site).count();
                uni.push((idx, f.site, fault_prob(&g.body, f) * alts as f64));
            }
        }
    }
    let ideal = ideal_state(&seq_of(cr));
    let mut cum = Vec::with_capacity(uni.len());
    let mut acc = 0.0;
    for u in &uni {
        acc += u.2 / (1.0 - u.2);
        cum.push(acc);
    }
    let mut rng = Rng(seed);
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    for _ in 0..samples {
        let picks = sample_sites(&cum, w, &mut rng);
        let mut chosen: Vec<(usize, FaultSite, usize)> = Vec::new();
        for &u in &picks {
            let (idx, site, _) = uni[u];
            chosen.push((idx, site, rng.below(1 << 20)));
        }
        let fin = run_with_sites(cr, &chosen, rng.next());
        let e = 1.0 - fin.fidelity(&ideal.amps);
        sum += e;
        sum2 += e * e;
    }
    let mean = sum / samples as f64;
    let var = (sum2 / samples as f64 - mean * mean).max(0.0);
    (mean, (var / samples as f64).sqrt())
}

fn seq_of(cr: &ChainRun) -> Vec<Gate> {
    let mut v = Vec::new();
    for i in &cr.insts {
        match i {
            Inst::G(Slot::H) => v.push(Gate::H),
            Inst::G(Slot::S) => v.push(Gate::S),
            Inst::G(Slot::T) => v.push(Gate::T),
            _ => {}
        }
    }
    v
}

/// Run the chain with physical faults at the given (instance, site, alternative selector), mapped to
/// lines of whichever gadget variant actually runs.
fn run_with_sites(cr: &ChainRun, chosen: &[(usize, xtim_rs::open_port::FaultSite, usize)], seed: u64) -> LogicalState {
    let mut state = bell_logical(3, 0, 2);
    let mut rng = ShotRng::new(seed);
    let mut frame = 0u64;
    let mut dec = Decoder::new();
    let lines_for = |g: &Gadget, idx: usize| -> Vec<usize> {
        let mut v = Vec::new();
        for &(i, site, sel) in chosen {
            if i == idx {
                let alts: Vec<&BodyFault> = g.map.faults.iter().filter(|f| f.site == site).collect();
                if let Some(l) = alts[sel % alts.len()].line {
                    v.push(l);
                }
            }
        }
        v
    };
    for (idx, inst) in cr.insts.iter().enumerate() {
        match inst {
            Inst::G(slot) => {
                let lq: Vec<usize> = if *slot == Slot::T { vec![0, 1] } else { vec![0] };
                let (g, dg) = cr.gadget(*slot);
                let mut ids = g.model.input_ids(&BitMask::from_u64(frame)).unwrap();
                ids.extend(lines_for(g, idx));
                let out = gadget_runner(g).apply_lines(&mut state, &lq, &ids, &mut rng).unwrap();
                let mut corr = dec.step(dg, &lq, &out.key.detectors);
                frame = out.key.syndrome.low_u64();
                if *slot == Slot::T {
                    corr = corr.mul(&dec.readout(&cr.dec.readout, 6, 6, 0b111000, 1, frame >> 6));
                    frame &= !MAGIC_BITS;
                }
                apply_global_pauli(&mut state, corr);
            }
            Inst::Adapt => {
                let m = rng.next_f64() < state.prob_one(1, Basis::Z);
                state.project(1, Basis::Z, m);
                if m {
                    LPauli::hermitian(1, 0).apply(&mut state.amps, &[1]);
                }
                let (g, dg) = cr.gadget(if m { Slot::AdaptS } else { Slot::AdaptI });
                let mut ids = g.model.input_ids(&BitMask::from_u64(frame)).unwrap();
                ids.extend(lines_for(g, idx));
                let out = gadget_runner(g).apply_lines(&mut state, &[0], &ids, &mut rng).unwrap();
                let corr = dec.step(dg, &[0], &out.key.detectors);
                apply_global_pauli(&mut state, corr);
                frame = out.key.syndrome.low_u64();
            }
        }
    }
    let fin = dec.finish(&cr.dec.full, 0, 6, 0, frame);
    apply_global_pauli(&mut state, fin);
    state
}

fn site_probs(cr: &ChainRun) -> Vec<f64> {
    let mut v = Vec::new();
    for inst in &cr.insts {
        let slot = match inst {
            Inst::G(s) => *s,
            Inst::Adapt => Slot::AdaptS,
        };
        let (g, _) = cr.gadget(slot);
        let mut seen = std::collections::HashSet::new();
        for f in &g.map.faults {
            if seen.insert(f.site) {
                let alts = g.map.faults.iter().filter(|e| e.site == f.site).count();
                v.push(fault_prob(&g.body, f) * alts as f64);
            }
        }
    }
    v
}

#[test]
fn steane_noise_scaling_p_squared() {
    let ps = [1e-4, 3e-4, 1e-3, 3e-3];
    let seq = sequence(12);
    // Conditional failure rates per fault weight (structure is p-independent; compiled at p = 1e-3).
    let set = gadget_set(1e-3, 0.0);
    let dec = dec_set(&set);
    let cr = ChainRun {
        set: &set,
        dec: &dec,
        insts: instances(&seq),
    };
    let wmax = 5;
    let samples = [0, scale(3000, 60), scale(3000, 60), scale(2000, 40), scale(1200, 30), scale(800, 20)];
    let mut fw = vec![(0.0, 0.0); wmax + 1];
    for w in 1..=wmax {
        fw[w] = subset_conditional(&cr, w, samples[w], 1000 + w as u64);
        println!("METRIC steane subset: E[1-F | {w} faulty sites] = {:.4e} ± {:.1e}", fw[w].0, fw[w].1);
    }
    assert!(fw[1].0 < 1e-12, "weight-1 faults must never fail (distilled resource)");
    let base_probs = site_probs(&cr); // at p = 1e-3
    let mut est = Vec::new();
    let mut est_err = Vec::new();
    let mut est_tail = Vec::new();
    for &p in &ps {
        let probs: Vec<f64> = base_probs.iter().map(|q| q * p / 1e-3).collect();
        let pw = weight_distribution(&probs, wmax);
        let mut e = 0.0;
        let mut err2 = 0.0;
        for w in 1..=wmax {
            e += pw[w] * fw[w].0;
            err2 += (pw[w] * fw[w].1).powi(2);
        }
        let tail = pw[wmax + 1];
        est.push(e);
        est_err.push(err2.sqrt());
        est_tail.push(tail);
        println!(
            "METRIC steane subset estimate p={p:.0e}: 1-F = {e:.4e} ± {:.1e} (+ <= {tail:.1e} from >{wmax} faults); \
             lambda = {:.3}",
            err2.sqrt(),
            probs.iter().sum::<f64>()
        );
    }
    let slope = |a: usize, b: usize| (est[b] / est[a]).ln() / (ps[b] / ps[a]).ln();
    let (s01, s02, s03) = (slope(0, 1), slope(0, 2), slope(0, 3));
    println!(
        "METRIC steane subset log-log slope: [1e-4,3e-4] = {s01:.3}, [1e-4,1e-3] = {s02:.3}, \
         [1e-4,3e-3] = {s03:.3} (last is a lower-bound estimate at 3e-3)"
    );
    assert!((s01 - 2.0).abs() < 0.1, "1-F must scale as p^2 at low p (slope {s01})");
    assert!((s02 - 2.0).abs() < 0.15, "1-F must scale as p^2 at low p (slope {s02})");

    // Direct Monte Carlo through Runner::run + XdemSampler at each p (production path).
    let mut mc = Vec::new();
    for (k, &p) in ps.iter().enumerate() {
        let set_p = gadget_set(p, 0.0);
        let dec_p = dec_set(&set_p);
        let shots = scale([20000, 10000, 3000, 2000][k], 30);
        let ((mean, se), el) = timed(|| mc_runner(&set_p, &dec_p, &seq, shots, 0xabc0 + k as u64));
        println!(
            "METRIC steane direct MC p={p:.0e}: 1-F = {mean:.4e} ± {se:.1e} ({shots} shots, {:.1} us/shot)",
            el.as_secs_f64() * 1e6 / shots as f64
        );
        mc.push(mean);
        if !cfg!(debug_assertions) {
            // The subset estimate truncated at `wmax` faults is a lower bound up to the exact tail mass
            // P(W > wmax) (each shot's infidelity is <= 1): MC must land in [est, est + tail] up to
            // 5 combined standard errors (with the Poisson floor of the expected failure count, so a
            // shot-limited run with zero failures is judged by its expectation, not by its zero variance).
            let poisson = (est[k] + est_tail[k]) / shots as f64;
            let tol = 5.0 * (se * se + est_err[k] * est_err[k] + poisson).sqrt() + 1e-9;
            assert!(
                mean > est[k] - tol && mean < est[k] + est_tail[k] + tol,
                "direct MC {mean} outside subset bracket [{}, {}] at p={p}",
                est[k],
                est[k] + est_tail[k]
            );
        }
    }

    if mc.iter().all(|&m| m > 0.0) {
        let sl = |a: usize, b: usize| (mc[b] / mc[a]).ln() / (ps[b] / ps[a]).ln();
        println!(
            "METRIC steane direct-MC log-log slope: [1e-4,1e-3] = {:.3}, [3e-4,1e-3] = {:.3}, [1e-3,3e-3] = {:.3}",
            sl(0, 2),
            sl(1, 2),
            sl(2, 3)
        );
    }

    // Exact noiseless fidelity.
    let set0 = gadget_set(0.0, 0.0);
    let dec0 = dec_set(&set0);
    let (m0, _) = mc_runner(&set0, &dec0, &seq, scale(20, 3), 5);
    println!("METRIC steane noiseless (p=0) mean 1-F = {m0:.3e}");
    assert!(m0.abs() < 1e-12);
}

// ----------------------------------------------------------------------------
// Sampling performance
// ----------------------------------------------------------------------------

#[test]
fn steane_sampling_and_instrument_perf() {
    let set = gadget_set(1e-3, 1e-3);
    let shots = scale(20000, 500);
    for g in [&set.h, &set.t] {
        let lq: Vec<usize> = if g.k() == 2 { vec![0, 1] } else { vec![0] };
        let mut gad = OpenPortGadget::new(g.file.clone(), 99).unwrap();
        let mut rng = ShotRng::new(5);
        let mut st = bell_logical(3, 0, 2);
        let t0 = std::time::Instant::now();
        let mut rot = 0usize;
        for _ in 0..shots {
            let out = gad.apply(&mut st, &lq, &BitMask::ZERO, &mut rng).unwrap();
            rot += usize::from(out.odd_axes > 0);
        }
        let per = t0.elapsed().as_secs_f64() * 1e9 / shots as f64;
        // Sampler only.
        let t1 = std::time::Instant::now();
        let mut nf = 0usize;
        for _ in 0..shots {
            nf += gad.next_fired().unwrap().len();
        }
        let per_s = t1.elapsed().as_secs_f64() * 1e9 / shots as f64;
        println!(
            "METRIC steane perf {}: apply = {per:.0} ns/shot (sampler {per_s:.0} ns/shot, mean fired {:.3}), \
             rotating shots = {rot}/{shots}",
            g.name,
            nf as f64 / shots as f64
        );
    }
    // Instrument build cost for a rotating composite vs the Pauli fast path.
    let t = &set.t;
    let rot_line = (t.n_in()..t.file.core.num_lines())
        .find(|&i| t.file.core.rot_off[i] != t.file.core.rot_off[i + 1])
        .expect("a rotation line");
    let c_rot = t.model.compose(&[rot_line]);
    let c_pauli = t.model.compose(&[t.n_in()]);
    let reps = scale(20000, 200);
    let (_, el) = timed(|| {
        for _ in 0..reps {
            std::hint::black_box(t.model.instrument(&c_rot).unwrap());
        }
    });
    let (_, el2) = timed(|| {
        for _ in 0..reps {
            std::hint::black_box(t.model.instrument(&c_pauli).unwrap());
        }
    });
    let gad = OpenPortGadget::new(t.file.clone(), 1).unwrap();
    let mut st = bell_logical(3, 0, 2);
    let mut rng = ShotRng::new(1);
    let (_, el3) = timed(|| {
        for _ in 0..reps {
            gad.apply_lines(&mut st, &[0, 1], &[rot_line], &mut rng).unwrap();
        }
    });
    let (_, el4) = timed(|| {
        for _ in 0..reps {
            gad.apply_lines(&mut st, &[0, 1], &[t.n_in()], &mut rng).unwrap();
        }
    });
    println!(
        "METRIC steane perf T instrument build: rotating {:.0} ns, Pauli {:.0} ns; apply_lines: rotating \
         {:.0} ns, Pauli fast path {:.0} ns",
        el.as_secs_f64() * 1e9 / reps as f64,
        el2.as_secs_f64() * 1e9 / reps as f64,
        el3.as_secs_f64() * 1e9 / reps as f64,
        el4.as_secs_f64() * 1e9 / reps as f64
    );
}
