//! Multi-logical-qubit fault-tolerant composition showcase using the minimal public `xdem 2` +
//! sliding-window Sparse Blossom MWPM API:
//!
//! - [`xtim_rs::open_port::WindowMwpmSet`], [`xtim_rs::open_port::WindowMwpmScratch`],
//!   [`xtim_rs::open_port::SubgraphSpec`]
//! - [`xtim_rs::open_port::FrameRegister`], [`xtim_rs::open_port::SeamSpec::uniform_round_parity`]
//! - [`xtim_rs::open_port::compile_open_port`], [`xtim_rs::open_port::OpenPortGadget`],
//!   [`xtim_rs::open_port::LogicalState`]
//!
//! Demonstrates two canonical FTQC building blocks end-to-end:
//! 1. **3-logical-qubit fault-tolerant `CCZ(0, 1, 2)`** (`6` correlated transversal `CX` across all
//!    three pairs `(1,2)`, `(0,2)`, `(0,1)` + `7` adaptive `T`/`T_DAG` teleportations) on rotated
//!    surface codes `d = 3, 5, 7`, measuring exact 3-qubit Choi entanglement fidelity `F_e(CCZ)` on
//!    a 7-qubit live `LogicalState` (3 data + 1 teleport resource + 3 Choi reference qubits).
//! 2. **Explicit `15-to-1` Reed–Muller `[[15, 1, 3]]` magic-state distillation** (`15` physical `T`
//!    gates), verifying exact weight-1/2 error rejection (`0/15`, `0/105`), exact `35/455` weight-3
//!    logical error enumerator (`A_3 = 35`), and Monte Carlo `35 p^3` suppression.

use std::collections::HashMap;
use std::time::Instant;

use xtim_rs::open_port::{
    compile_open_port, xor_reduce_usize, Basis, BitMask, CodeBlock, Contract, Cx, FrameRegister,
    LPauli, LogicalCircuit, LogicalState, OpenPortGadget, OpenPortModel, OpenPortSpec, SeamSpec,
    ShotRng, ShotScratch, SubgraphSpec, WindowMwpmScratch, WindowMwpmSet, WindowStep,
};

fn is_release() -> bool {
    !cfg!(debug_assertions)
}

// ============================================================================
// Minimal CSS / Rotated Surface Code Builder
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct Bv {
    w: Vec<u64>,
}

impl Bv {
    fn zero(n: usize) -> Self {
        Self { w: vec![0u64; n.div_ceil(64)] }
    }
    fn from_bits(n: usize, bits: &[usize]) -> Self {
        let mut b = Self::zero(n);
        for &i in bits {
            b.set(i);
        }
        b
    }
    fn set(&mut self, i: usize) {
        self.w[i >> 6] |= 1u64 << (i & 63);
    }
    fn get(&self, i: usize) -> bool {
        (self.w[i >> 6] >> (i & 63)) & 1 == 1
    }
    fn xor_with(&mut self, o: &Self) {
        for (a, b) in self.w.iter_mut().zip(&o.w) {
            *a ^= *b;
        }
    }
    fn lowest(&self) -> Option<usize> {
        for (wi, &x) in self.w.iter().enumerate() {
            if x != 0 {
                return Some(wi * 64 + x.trailing_zeros() as usize);
            }
        }
        None
    }
    fn ones(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for (wi, &word) in self.w.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                out.push(wi * 64 + x.trailing_zeros() as usize);
                x &= x - 1;
            }
        }
        out
    }
    fn pauli_str(&self, ty: char, qubits: &[usize]) -> String {
        self.ones()
            .into_iter()
            .map(|i| format!("{ty}{}", qubits[i]))
            .collect::<Vec<_>>()
            .join("*")
    }
}

fn gf2_rref(rows: &[Bv]) -> (Vec<usize>, Vec<Bv>, Vec<Bv>) {
    let m = rows.len();
    let (mut pivs, mut rref, mut trans) = (Vec::new(), Vec::new(), Vec::new());
    for (idx, row) in rows.iter().enumerate() {
        let mut v = row.clone();
        let mut u = Bv::zero(m);
        u.set(idx);
        for ((&p, pr), pu) in pivs.iter().zip(&rref).zip(&trans) {
            if v.get(p) {
                v.xor_with(pr);
                u.xor_with(pu);
            }
        }
        if let Some(p) = v.lowest() {
            for (pr, pu) in rref.iter_mut().zip(&mut trans) {
                if pr.get(p) {
                    pr.xor_with(&v);
                    pu.xor_with(&u);
                }
            }
            pivs.push(p);
            rref.push(v);
            trans.push(u);
        }
    }
    (pivs, rref, trans)
}

struct CssBlock {
    n: usize,
    xs: Vec<Bv>,
    zs: Vec<Bv>,
    lx: Bv,
    lz: Bv,
    dz: Vec<Bv>,
    dx: Vec<Bv>,
    x_pivs: Vec<(usize, Bv)>,
    enc_input: usize,
    enc_lx_row: Bv,
}

impl CssBlock {
    fn new(n: usize, xs: Vec<Bv>, zs: Vec<Bv>, lx: Bv, lz: Bv) -> Self {
        assert_eq!(xs.len() + zs.len() + 1, n);
        let solve_destabs = |stabs: &[Bv], log: &Bv| -> Vec<Bv> {
            let mut mat = stabs.to_vec();
            mat.push(log.clone());
            let (pivs, _, trans) = gf2_rref(&mat);
            assert_eq!(pivs.len(), mat.len());
            (0..stabs.len())
                .map(|i| {
                    let mut v = Bv::zero(n);
                    for (r, &p) in pivs.iter().enumerate() {
                        if trans[r].get(i) {
                            v.set(p);
                        }
                    }
                    v
                })
                .collect()
        };
        let dz = solve_destabs(&xs, &lx);
        let dx = solve_destabs(&zs, &lz);
        let (xp, xr, _) = gf2_rref(&xs);
        let x_pivs: Vec<(usize, Bv)> = xp.into_iter().zip(xr).collect();
        let mut lred = lx.clone();
        for (p, r) in &x_pivs {
            if lred.get(*p) {
                lred.xor_with(r);
            }
        }
        let enc_input = lred.lowest().expect("nonzero reduced logical X");
        Self { n, xs, zs, lx, lz, dz, dx, x_pivs, enc_input, enc_lx_row: lred }
    }

    fn code_block(&self, qubits: &[usize], with_destabs: bool) -> CodeBlock {
        assert_eq!(qubits.len(), self.n);
        let mut stabs: Vec<String> = self.xs.iter().map(|v| v.pauli_str('X', qubits)).collect();
        stabs.extend(self.zs.iter().map(|v| v.pauli_str('Z', qubits)));
        let destabs = if with_destabs {
            let mut d: Vec<String> = self.dz.iter().map(|v| v.pauli_str('Z', qubits)).collect();
            d.extend(self.dx.iter().map(|v| v.pauli_str('X', qubits)));
            d
        } else {
            Vec::new()
        };
        CodeBlock {
            logical_x: vec![self.lx.pauli_str('X', qubits)],
            logical_z: vec![self.lz.pauli_str('Z', qubits)],
            stabilizers: stabs,
            destabilizers: destabs,
        }
    }

    fn input_qubit(&self, qubits: &[usize]) -> usize {
        qubits[self.enc_input]
    }

    fn encoder_stim(&self, qubits: &[usize]) -> String {
        let mut s = String::new();
        for q in self.enc_lx_row.ones() {
            if q != self.enc_input {
                s.push_str(&format!("CX {} {}\n", qubits[self.enc_input], qubits[q]));
            }
        }
        if !self.x_pivs.is_empty() {
            s.push('H');
            for &(p, _) in &self.x_pivs {
                s.push_str(&format!(" {}", qubits[p]));
            }
            s.push('\n');
            for (p, row) in &self.x_pivs {
                for q in row.ones() {
                    if q != *p {
                        s.push_str(&format!("CX {} {}\n", qubits[*p], qubits[q]));
                    }
                }
            }
        }
        s
    }
}

fn merge_blocks(blocks: &[CodeBlock]) -> CodeBlock {
    let mut out = CodeBlock::default();
    for b in blocks {
        out.logical_x.extend(b.logical_x.iter().cloned());
        out.logical_z.extend(b.logical_z.iter().cloned());
        out.stabilizers.extend(b.stabilizers.iter().cloned());
        out.destabilizers.extend(b.destabilizers.iter().cloned());
    }
    out
}

struct SurfaceL0 {
    d: usize,
    code: CssBlock,
    plaquettes: Vec<(bool, [Option<usize>; 4])>,
}

impl SurfaceL0 {
    fn new(d: usize) -> Self {
        let n = d * d;
        let q = |r: isize, c: isize| -> Option<usize> {
            (r >= 0 && r < d as isize && c >= 0 && c < d as isize)
                .then_some((r as usize) * d + (c as usize))
        };
        let (mut x_plaqs, mut z_plaqs) = (Vec::new(), Vec::new());
        for pr in 0..(d as isize - 1) {
            for pc in 0..(d as isize - 1) {
                let (nw, ne, sw, se) = (q(pr, pc), q(pr, pc + 1), q(pr + 1, pc), q(pr + 1, pc + 1));
                if (pr + pc) & 1 == 0 {
                    x_plaqs.push([nw, ne, sw, se]);
                } else {
                    z_plaqs.push([nw, sw, ne, se]);
                }
            }
        }
        for pc in 0..(d as isize - 1) {
            if pc & 1 == 1 {
                x_plaqs.push([None, None, q(0, pc), q(0, pc + 1)]);
            }
            if pc & 1 == 0 {
                x_plaqs.push([q(d as isize - 1, pc), q(d as isize - 1, pc + 1), None, None]);
            }
        }
        for pr in 0..(d as isize - 1) {
            if pr & 1 == 0 {
                z_plaqs.push([None, None, q(pr, 0), q(pr + 1, 0)]);
            }
            if pr & 1 == 1 {
                z_plaqs.push([q(pr, d as isize - 1), q(pr + 1, d as isize - 1), None, None]);
            }
        }
        let to_bv = |ord: &[Option<usize>; 4]| -> Bv {
            let mut b = Bv::zero(n);
            for x in ord.iter().flatten() {
                b.set(*x);
            }
            b
        };
        let xs: Vec<Bv> = x_plaqs.iter().map(to_bv).collect();
        let zs: Vec<Bv> = z_plaqs.iter().map(to_bv).collect();
        let col0: Vec<usize> = (0..d).map(|r| r * d).collect();
        let row0: Vec<usize> = (0..d).collect();
        let code = CssBlock::new(n, xs, zs, Bv::from_bits(n, &col0), Bv::from_bits(n, &row0));
        let mut plaquettes = Vec::with_capacity(n - 1);
        for ord in x_plaqs {
            plaquettes.push((true, ord));
        }
        for ord in z_plaqs {
            plaquettes.push((false, ord));
        }
        Self { d, code, plaquettes }
    }

    fn n_data(&self) -> usize {
        self.d * self.d
    }
    fn n_stabs(&self) -> usize {
        self.d * self.d - 1
    }
    fn n_x(&self) -> usize {
        self.n_stabs() / 2
    }

    fn append_qec_rounds(&self, stim: &mut String, data: &[usize], anc: &[usize], rounds: usize, p: f64) {
        let ns = self.n_stabs();
        let nx = self.n_x();
        let anc_all = anc.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let anc_x = anc[..nx].iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let data_all = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        for r in 0..rounds {
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {data_all}\n"));
            }
            stim.push_str(&format!("R {anc_all}\n"));
            if p > 0.0 {
                stim.push_str(&format!("X_ERROR({p}) {anc_all}\n"));
            }
            stim.push_str(&format!("H {anc_x}\n"));
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {anc_x}\n"));
            }
            for step in 0..4 {
                let mut pairs = Vec::new();
                for (i, &(is_x, ord)) in self.plaquettes.iter().enumerate() {
                    if let Some(lq) = ord[step] {
                        let (c, t) = if is_x { (anc[i], data[lq]) } else { (data[lq], anc[i]) };
                        pairs.push(format!("{c} {t}"));
                    }
                }
                if !pairs.is_empty() {
                    let j = pairs.join(" ");
                    stim.push_str(&format!("CX {j}\n"));
                    if p > 0.0 {
                        stim.push_str(&format!("DEPOLARIZE2({p}) {j}\n"));
                    }
                }
            }
            stim.push_str(&format!("H {anc_x}\n"));
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {anc_x}\nM({p}) {anc_all}\n"));
            } else {
                stim.push_str(&format!("M {anc_all}\n"));
            }
            for i in 0..ns {
                let cur = ns - i;
                if r == 0 {
                    stim.push_str(&format!("DETECTOR rec[-{cur}]\n"));
                } else {
                    stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{}]\n", cur + ns));
                }
            }
        }
    }

    fn append_destructive_z_close(&self, stim: &mut String, data: &[usize], anc: &[usize], p: f64) {
        let nx = self.n_x();
        let data_all = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let anc_z = anc[nx..].iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        if p > 0.0 {
            stim.push_str(&format!("X_ERROR({p}) {data_all}\n"));
        }
        stim.push_str(&format!("R {anc_z}\n"));
        for step in 0..4 {
            let mut pairs = Vec::new();
            for (i, &(is_x, ord)) in self.plaquettes.iter().enumerate() {
                if !is_x {
                    if let Some(lq) = ord[step] {
                        pairs.push(format!("{} {}", data[lq], anc[i]));
                    }
                }
            }
            if !pairs.is_empty() {
                stim.push_str(&format!("CX {}\n", pairs.join(" ")));
            }
        }
        stim.push_str(&format!("M {anc_z}\n"));
        for j in 0..nx {
            let cur = nx - j;
            stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{}]\n", cur + nx));
        }
    }

    fn qec_spec(&self, rounds: usize, p: f64) -> OpenPortSpec {
        let n = self.n_data();
        let ns = self.n_stabs();
        let data: Vec<usize> = (0..n).collect();
        let anc: Vec<usize> = (n..n + ns).collect();
        let mut body = String::new();
        self.append_qec_rounds(&mut body, &data, &anc, rounds, p);
        OpenPortSpec {
            k: 1,
            body,
            ideal: LogicalCircuit::parse("I", 1).unwrap(),
            input_qubits: vec![self.code.input_qubit(&data)],
            input_encoder: self.code.encoder_stim(&data),
            input_code: Some(self.code.code_block(&data, true)),
            input_frame: true,
            output_code: self.code.code_block(&data, false),
            contract: Contract::PauliFrame,
        }
    }

    fn tele_spec(&self, gate: &str, rounds: usize, p: f64) -> OpenPortSpec {
        let n = self.n_data();
        let ns = self.n_stabs();
        let data0: Vec<usize> = (0..n).collect();
        let data1: Vec<usize> = (n..2 * n).collect();
        let anc0: Vec<usize> = (2 * n..2 * n + ns).collect();
        let anc1: Vec<usize> = (2 * n + ns..2 * n + 2 * ns).collect();
        let inp1 = self.code.input_qubit(&data1);
        let data1_all = data1.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let cx_pairs = (0..n).map(|i| format!("{} {}", data0[i], data1[i])).collect::<Vec<_>>().join(" ");
        let mut body = format!("H {inp1}\n{gate} {inp1}\n");
        body.push_str(&self.code.encoder_stim(&data1));
        if p > 0.0 {
            body.push_str(&format!("DEPOLARIZE1({p}) {data1_all}\n"));
        }
        body.push_str(&format!("CX {cx_pairs}\n"));
        if p > 0.0 {
            body.push_str(&format!("DEPOLARIZE2({p}) {cx_pairs}\n"));
        }
        self.append_qec_rounds(&mut body, &data0, &anc0, rounds, p);
        self.append_qec_rounds(&mut body, &data1, &anc1, rounds, p);
        self.append_destructive_z_close(&mut body, &data1, &anc1, p);
        let cb0_in = self.code.code_block(&data0, true);
        let cb0_out = self.code.code_block(&data0, false);
        let cb1_out = self.code.code_block(&data1, false);
        OpenPortSpec {
            k: 2,
            body,
            ideal: LogicalCircuit::parse(&format!("H 1 {gate} 1 CX 0 1"), 2).unwrap(),
            input_qubits: vec![self.code.input_qubit(&data0), inp1],
            input_encoder: self.code.encoder_stim(&data0),
            input_code: Some(CodeBlock {
                logical_x: vec![cb0_in.logical_x[0].clone(), format!("X{inp1}")],
                logical_z: vec![cb0_in.logical_z[0].clone(), format!("Z{inp1}")],
                stabilizers: cb0_in.stabilizers,
                destabilizers: cb0_in.destabilizers,
            }),
            input_frame: true,
            output_code: merge_blocks(&[cb0_out, cb1_out]),
            contract: Contract::PauliFrame,
        }
    }

    fn cx_2blk_spec(&self, rounds: usize, p: f64) -> OpenPortSpec {
        let n = self.n_data();
        let ns = self.n_stabs();
        let data0: Vec<usize> = (0..n).collect();
        let data1: Vec<usize> = (n..2 * n).collect();
        let anc0: Vec<usize> = (2 * n..2 * n + ns).collect();
        let anc1: Vec<usize> = (2 * n + ns..2 * n + 2 * ns).collect();
        let cx_pairs = (0..n).map(|i| format!("{} {}", data0[i], data1[i])).collect::<Vec<_>>().join(" ");
        let mut body = format!("CX {cx_pairs}\n");
        if p > 0.0 {
            body.push_str(&format!("DEPOLARIZE2({p}) {cx_pairs}\n"));
        }
        self.append_qec_rounds(&mut body, &data0, &anc0, rounds, p);
        self.append_qec_rounds(&mut body, &data1, &anc1, rounds, p);
        let cb0_in = self.code.code_block(&data0, true);
        let cb1_in = self.code.code_block(&data1, true);
        let cb0_out = self.code.code_block(&data0, false);
        let cb1_out = self.code.code_block(&data1, false);
        let mut enc2 = self.code.encoder_stim(&data0);
        enc2.push_str(&self.code.encoder_stim(&data1));
        OpenPortSpec {
            k: 2,
            body,
            ideal: LogicalCircuit::parse("CX 0 1", 2).unwrap(),
            input_qubits: vec![self.code.input_qubit(&data0), self.code.input_qubit(&data1)],
            input_encoder: enc2,
            input_code: Some(merge_blocks(&[cb0_in, cb1_in])),
            input_frame: true,
            output_code: merge_blocks(&[cb0_out, cb1_out]),
            contract: Contract::PauliFrame,
        }
    }
}

// ============================================================================
// Multi-Block Sliding-Window Engine built on Public `WindowMwpmSet` + `FrameRegister`
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Seg {
    Qec,
    QecClose,
    Ttele,
    TdagTele,
    Stele,
    CxBlk(usize),
}

#[derive(Clone, Debug)]
struct BlockBuf {
    prev_kind: Seg,
    prev_raw_dets: BitMask,
    prev_prior_frame: BitMask,
    prev_carried: Vec<usize>,
}

struct CxWindowPair {
    win_d: WindowMwpmSet,
    win_a: WindowMwpmSet,
    cx_off_d: usize,
    cx_off_a: usize,
}

struct MultiBlockEngine {
    d: usize,
    ns: usize,
    nx: usize,
    qec: OpenPortGadget,
    qec_close: OpenPortGadget,
    t_tele: OpenPortGadget,
    tdag_tele: OpenPortGadget,
    s_tele: OpenPortGadget,
    cx_2blk: OpenPortGadget,
    single_wins: HashMap<(Seg, Seg), WindowMwpmSet>,
    cx_wins: HashMap<(Seg, Seg), CxWindowPair>,
    sc_d: WindowMwpmScratch,
    sc_a: WindowMwpmScratch,
    carried_d: Vec<usize>,
    carried_a: Vec<usize>,
    comp_d: Vec<usize>,
    comp_a: Vec<usize>,
}

impl MultiBlockEngine {
    fn new(d: usize, p: f64, seed: u64) -> Self {
        let sc = SurfaceL0::new(d);
        let mk = |spec: OpenPortSpec, tag: u64| {
            OpenPortGadget::new(compile_open_port(&spec).unwrap(), seed ^ tag).unwrap()
        };
        Self {
            d,
            ns: sc.n_stabs(),
            nx: sc.n_x(),
            qec: mk(sc.qec_spec(d, p), 0x10),
            qec_close: mk(sc.qec_spec(1, 0.0), 0x20),
            t_tele: mk(sc.tele_spec("T", d, p), 0x30),
            tdag_tele: mk(sc.tele_spec("T_DAG", d, p), 0x40),
            s_tele: mk(sc.tele_spec("S", d, p), 0x50),
            cx_2blk: mk(sc.cx_2blk_spec(d, p), 0x60),
            single_wins: HashMap::new(),
            cx_wins: HashMap::new(),
            sc_d: WindowMwpmScratch::new(),
            sc_a: WindowMwpmScratch::new(),
            carried_d: Vec::new(),
            carried_a: Vec::new(),
            comp_d: Vec::new(),
            comp_a: Vec::new(),
        }
    }

    fn model(&self, s: Seg) -> &OpenPortModel {
        match s {
            Seg::Qec => &self.qec.model,
            Seg::QecClose => &self.qec_close.model,
            Seg::Ttele => &self.t_tele.model,
            Seg::TdagTele => &self.tdag_tele.model,
            Seg::Stele => &self.s_tele.model,
            Seg::CxBlk(_) => &self.cx_2blk.model,
        }
    }

    fn seam(&self, s: Seg) -> SeamSpec {
        let (d, ns) = (self.d, self.ns);
        match s {
            Seg::Qec => SeamSpec::uniform_rounds(ns, d),
            Seg::Ttele | Seg::TdagTele | Seg::Stele => {
                let mut f = (0..ns).map(Some).collect::<Vec<_>>();
                f.resize(2 * ns, None);
                let mut last = SeamSpec::uniform_rounds(ns, d).last_round_detectors;
                last.resize(2 * ns, BitMask::ZERO);
                SeamSpec::custom(f, last)
            }
            Seg::CxBlk(blk) => {
                let mut f = vec![None; 2 * ns];
                let mut last = vec![BitMask::ZERO; 2 * ns];
                let base = blk * d * ns;
                for i in 0..ns {
                    f[blk * ns + i] = Some(i);
                    let mut m = BitMask::ZERO;
                    for r in 0..d {
                        m.set(base + r * ns + i);
                    }
                    last[blk * ns + i] = m;
                }
                SeamSpec::custom(f, last)
            }
            Seg::QecClose => unreachable!(),
        }
    }

    fn prev_qubits(s: Seg, target_q: usize) -> Vec<usize> {
        match s {
            Seg::Ttele | Seg::TdagTele | Seg::Stele | Seg::CxBlk(0) => vec![target_q, 2],
            Seg::CxBlk(1) => vec![2, target_q],
            Seg::Qec => vec![target_q],
            Seg::QecClose | Seg::CxBlk(_) => unreachable!(),
        }
    }

    fn ensure_single_win(&mut self, prev: Seg, cur: Seg) {
        if self.single_wins.contains_key(&(prev, cur)) {
            return;
        }
        let (d, ns, nx) = (self.d, self.ns, self.nx);
        let is_tele = matches!(cur, Seg::Ttele | Seg::TdagTele | Seg::Stele);
        let prev_mod = self.model(prev);
        let cur_mod = self.model(cur);
        let cur_off = prev_mod.d;
        let tot = cur_off + cur_mod.d;
        let prev_base = if prev == Seg::CxBlk(1) { d * ns } else { 0 };

        let mut com = vec![false; tot];
        let mut blk0_z_com = vec![false; tot];
        let (mut x_dets, mut z_dets) = (Vec::new(), Vec::new());
        for r in 0..d {
            for i in 0..nx {
                let gx = prev_base + r * ns + i;
                let gz = prev_base + r * ns + nx + i;
                com[gx] = true;
                com[gz] = true;
                blk0_z_com[gz] = true;
                x_dets.push(gx);
                z_dets.push(gz);
            }
        }
        let cur_rounds = if cur == Seg::QecClose { 1 } else { d };
        for r in 0..cur_rounds {
            for i in 0..nx {
                x_dets.push(cur_off + r * ns + i);
                z_dets.push(cur_off + r * ns + nx + i);
            }
        }
        let mut comp_mask = vec![false; tot];
        let mut b1_dets = Vec::new();
        if is_tele {
            let b1 = cur_off + d * ns;
            for r in 0..d {
                for j in 0..nx {
                    let g = b1 + r * ns + nx + j;
                    b1_dets.push(g);
                    comp_mask[g] = true;
                }
            }
            for j in 0..nx {
                let g = b1 + d * ns + j;
                b1_dets.push(g);
                comp_mask[g] = true;
            }
        }
        let commit_all = cur == Seg::QecClose;
        let all_true = if is_tele { vec![true; tot] } else { Vec::new() };
        let mut specs = vec![
            SubgraphSpec::new(x_dets, &com, cur_off).commit_all(commit_all).bell(1, 0),
            {
                let s = SubgraphSpec::new(z_dets, &com, cur_off)
                    .commit_all(commit_all)
                    .commit_bell(0, if is_tele { 0b11 } else { 0b01 })
                    .buf_bell(0, 0b01);
                if is_tele { s.companions(&comp_mask) } else { s }
            },
        ];
        if is_tele {
            specs.push(
                SubgraphSpec::new(b1_dets, &all_true, cur_off + d * ns)
                    .commit_all(true)
                    .exclude(&blk0_z_com)
                    .bell(0, 0b10),
            );
        }
        let win = WindowMwpmSet::build(
            &[
                WindowStep {
                    model: prev_mod,
                    qubits: Self::prev_qubits(prev, 0),
                    seam: Some(self.seam(prev)),
                },
                WindowStep {
                    model: cur_mod,
                    qubits: if is_tele { vec![0, 1] } else { vec![0] },
                    seam: None,
                },
            ],
            specs,
        )
        .unwrap();
        self.single_wins.insert((prev, cur), win);
    }

    fn ensure_cx_win(&mut self, prev_d: Seg, prev_a: Seg) {
        if self.cx_wins.contains_key(&(prev_d, prev_a)) {
            return;
        }
        let (d, ns, nx) = (self.d, self.ns, self.nx);
        let cx_mod = &self.cx_2blk.model;

        let pd_mod = self.model(prev_d);
        let cx_off_d = pd_mod.d;
        let tot_d = cx_off_d + cx_mod.d;
        let pd_base = if prev_d == Seg::CxBlk(1) { d * ns } else { 0 };
        let mut com_d = vec![false; tot_d];
        let (mut dx_dets, mut dz_dets) = (Vec::new(), Vec::new());
        for r in 0..d {
            for i in 0..nx {
                let gx = pd_base + r * ns + i;
                let gz = pd_base + r * ns + nx + i;
                com_d[gx] = true;
                com_d[gz] = true;
                dx_dets.push(gx);
                dz_dets.push(gz);
            }
        }
        for r in 0..d {
            for i in 0..nx {
                dx_dets.push(cx_off_d + r * ns + i);
                dz_dets.push(cx_off_d + r * ns + nx + i);
            }
        }
        let mut comp_b1z = vec![false; tot_d];
        for r in 0..d {
            for i in 0..nx {
                comp_b1z[cx_off_d + d * ns + r * ns + nx + i] = true;
            }
        }
        let win_d = WindowMwpmSet::build(
            &[
                WindowStep {
                    model: pd_mod,
                    qubits: Self::prev_qubits(prev_d, 0),
                    seam: Some(self.seam(prev_d)),
                },
                WindowStep { model: cx_mod, qubits: vec![0, 1], seam: None },
            ],
            vec![
                SubgraphSpec::new(dz_dets, &com_d, cx_off_d)
                    .companions(&comp_b1z)
                    .commit_bell(0, 0b11)
                    .buf_bell(0, 0b01),
                SubgraphSpec::new(dx_dets, &com_d, cx_off_d).bell(0b01, 0),
            ],
        )
        .unwrap();

        let pa_mod = self.model(prev_a);
        let cx_off_a = pa_mod.d;
        let tot_a = cx_off_a + cx_mod.d;
        let pa_base = if prev_a == Seg::CxBlk(1) { d * ns } else { 0 };
        let mut com_a = vec![false; tot_a];
        let (mut ax_dets, mut az_dets) = (Vec::new(), Vec::new());
        for r in 0..d {
            for i in 0..nx {
                let gx = pa_base + r * ns + i;
                let gz = pa_base + r * ns + nx + i;
                com_a[gx] = true;
                com_a[gz] = true;
                ax_dets.push(gx);
                az_dets.push(gz);
            }
        }
        for r in 0..d {
            for i in 0..nx {
                ax_dets.push(cx_off_a + d * ns + r * ns + i);
                az_dets.push(cx_off_a + d * ns + r * ns + nx + i);
            }
        }
        let mut comp_b0x = vec![false; tot_a];
        for r in 0..d {
            for i in 0..nx {
                comp_b0x[cx_off_a + r * ns + i] = true;
            }
        }
        let mut seam_a = self.seam(prev_a);
        for dst in &mut seam_a.frame_map {
            if let Some(j) = dst {
                *j += ns;
            }
        }
        let win_a = WindowMwpmSet::build(
            &[
                WindowStep {
                    model: pa_mod,
                    qubits: Self::prev_qubits(prev_a, 1),
                    seam: Some(seam_a),
                },
                WindowStep { model: cx_mod, qubits: vec![0, 1], seam: None },
            ],
            vec![
                SubgraphSpec::new(ax_dets, &com_a, cx_off_a + d * ns)
                    .companions(&comp_b0x)
                    .commit_bell(0b11, 0)
                    .buf_bell(0b10, 0),
                SubgraphSpec::new(az_dets, &com_a, cx_off_a + d * ns).bell(0, 0b10),
            ],
        )
        .unwrap();

        self.cx_wins.insert((prev_d, prev_a), CxWindowPair { win_d, win_a, cx_off_d, cx_off_a });
    }
}

#[derive(Default)]
struct Inject {
    fault: Option<(usize, usize)>,
    force_t: Option<bool>,
    force_s: Option<bool>,
}

#[allow(clippy::too_many_arguments)]
fn call_gadget(
    gad: &mut OpenPortGadget,
    state: &mut LogicalState,
    qubits: &[usize],
    frame: &BitMask,
    rng: &mut ShotRng,
    inj: &Inject,
    call_idx: &mut usize,
    mut record_ranges: Option<&mut Vec<(usize, usize)>>,
) -> xtim_rs::open_port::OutcomeKey {
    let idx = *call_idx;
    *call_idx += 1;
    if let Some(ref mut ranges) = record_ranges {
        ranges.push((gad.model.file.n_in, gad.model.file.core.num_lines()));
    }
    if let Some((target_call, fault_line)) = inj.fault {
        let mut ids = Vec::new();
        if !frame.is_zero() {
            gad.model.input_ids_into(frame, &mut ids).unwrap();
        }
        if idx == target_call {
            ids.push(fault_line);
        }
        let mut sc = ShotScratch::for_model(&gad.model);
        gad.apply_lines_with_scratch(state, qubits, &ids, rng, &mut sc).unwrap().0
    } else {
        gad.apply_fast(state, qubits, frame, rng).unwrap().0
    }
}

#[allow(clippy::too_many_arguments)]
fn step_single(
    eng: &mut MultiBlockEngine,
    frames: &mut FrameRegister,
    bufs: &mut [BlockBuf],
    state: &mut LogicalState,
    q: usize,
    q_res: usize,
    cur: Seg,
    rng: &mut ShotRng,
    inj: &Inject,
    call_idx: &mut usize,
    record_ranges: Option<&mut Vec<(usize, usize)>>,
    xdem_ns: &mut u128,
    mwpm_ns: &mut u128,
) -> Option<bool> {
    let is_tele = matches!(cur, Seg::Ttele | Seg::TdagTele | Seg::Stele);
    let q_arr = [q, q_res];
    let qubits = if is_tele { &q_arr[..] } else { &q_arr[..1] };
    let in_frame = frames.gather(&[q]).unwrap();

    let t0 = Instant::now();
    let key = {
        let gad = match cur {
            Seg::Qec => &mut eng.qec,
            Seg::QecClose => &mut eng.qec_close,
            Seg::Ttele => &mut eng.t_tele,
            Seg::TdagTele => &mut eng.tdag_tele,
            Seg::Stele => &mut eng.s_tele,
            Seg::CxBlk(_) => unreachable!(),
        };
        call_gadget(gad, state, qubits, &in_frame, rng, inj, call_idx, record_ranges)
    };
    *xdem_ns += t0.elapsed().as_nanos();
    frames.scatter(&[q], &key.syndrome).unwrap();

    let prev = bufs[q].prev_kind;
    eng.ensure_single_win(prev, cur);
    let t1 = Instant::now();
    let win = &eng.single_wins[&(prev, cur)];
    let prev_blk = usize::from(prev == Seg::CxBlk(1));
    win.extract_defects_into(
        &[&bufs[q].prev_raw_dets, &key.detectors],
        &bufs[q].prev_prior_frame,
        &bufs[q].prev_carried,
        prev_blk * eng.d * eng.ns,
        &mut eng.sc_d,
    )
    .unwrap();

    eng.carried_d.clear();
    eng.comp_d.clear();
    let (ox_lx, _) = win.decode_subgraph(0, &mut eng.sc_d, &mut eng.carried_d, &mut eng.comp_d).unwrap();
    eng.comp_d.clear();
    let (_, oz_lz) = win.decode_subgraph(1, &mut eng.sc_d, &mut eng.carried_d, &mut eng.comp_d).unwrap();
    xor_reduce_usize(&mut eng.carried_d);
    if ((ox_lx & 1) | (oz_lz & 1)) != 0 {
        LPauli::from_bell_flips(ox_lx & 1, oz_lz & 1).apply(&mut state.amps, &[q]);
    }

    let meas = if is_tele {
        win.feed_forward_companions(&mut eng.comp_d, &mut eng.sc_d);
        eng.carried_a.clear();
        eng.comp_d.clear();
        let (_, ob1_lz) = win.decode_subgraph(2, &mut eng.sc_d, &mut eng.carried_a, &mut eng.comp_d).unwrap();
        *mwpm_ns += t1.elapsed().as_nanos();
        if (((oz_lz ^ ob1_lz) >> 1) & 1) != 0 {
            LPauli::hermitian(1, 0).apply(&mut state.amps, &[q_res]);
        }
        let forced_bit = if cur == Seg::Stele { inj.force_s } else { inj.force_t };
        let bit = if let Some(forced) = forced_bit {
            assert!(state.project(q_res, Basis::Z, forced) > 1e-12);
            forced
        } else {
            state.measure(q_res, Basis::Z, rng)
        };
        if bit {
            LPauli::hermitian(1, 0).apply(&mut state.amps, &[q_res]);
        }
        Some(bit)
    } else {
        *mwpm_ns += t1.elapsed().as_nanos();
        None
    };

    bufs[q].prev_prior_frame = SeamSpec::uniform_round_parity(
        &bufs[q].prev_raw_dets,
        prev_blk * eng.d * eng.ns,
        eng.ns,
        eng.d,
    );
    bufs[q].prev_kind = cur;
    bufs[q].prev_raw_dets = key.detectors;
    std::mem::swap(&mut bufs[q].prev_carried, &mut eng.carried_d);
    meas
}

#[allow(clippy::too_many_arguments)]
fn step_cx(
    eng: &mut MultiBlockEngine,
    frames: &mut FrameRegister,
    bufs: &mut [BlockBuf],
    state: &mut LogicalState,
    qc: usize,
    qt: usize,
    rng: &mut ShotRng,
    inj: &Inject,
    call_idx: &mut usize,
    record_ranges: Option<&mut Vec<(usize, usize)>>,
    xdem_ns: &mut u128,
    mwpm_ns: &mut u128,
) {
    let in_frame = frames.gather(&[qc, qt]).unwrap();
    let t0 = Instant::now();
    let key = call_gadget(
        &mut eng.cx_2blk,
        state,
        &[qc, qt],
        &in_frame,
        rng,
        inj,
        call_idx,
        record_ranges,
    );
    *xdem_ns += t0.elapsed().as_nanos();
    frames.scatter(&[qc, qt], &key.syndrome).unwrap();

    let (pd, pa) = (bufs[qc].prev_kind, bufs[qt].prev_kind);
    eng.ensure_cx_win(pd, pa);
    let t1 = Instant::now();
    let wp = &eng.cx_wins[&(pd, pa)];
    let (d, ns, nx) = (eng.d, eng.ns, eng.nx);
    let pd_blk = usize::from(pd == Seg::CxBlk(1));
    let pa_blk = usize::from(pa == Seg::CxBlk(1));
    let m_last_d = SeamSpec::uniform_round_parity(&bufs[qc].prev_raw_dets, pd_blk * d * ns, ns, d);
    let m_last_a = SeamSpec::uniform_round_parity(&bufs[qt].prev_raw_dets, pa_blk * d * ns, ns, d);

    wp.win_d
        .extract_defects_into(
            &[&bufs[qc].prev_raw_dets, &key.detectors],
            &bufs[qc].prev_prior_frame,
            &bufs[qc].prev_carried,
            pd_blk * d * ns,
            &mut eng.sc_d,
        )
        .unwrap();
    for i in m_last_a.iter_ones() {
        if i < nx {
            wp.win_d.toggle_global_detector(wp.cx_off_d + i, &mut eng.sc_d);
        }
    }

    wp.win_a
        .extract_defects_into(
            &[&bufs[qt].prev_raw_dets, &key.detectors],
            &bufs[qt].prev_prior_frame,
            &bufs[qt].prev_carried,
            pa_blk * d * ns,
            &mut eng.sc_a,
        )
        .unwrap();
    for i in m_last_d.iter_ones() {
        if i >= nx && i < ns {
            wp.win_a.toggle_global_detector(wp.cx_off_a + d * ns + i, &mut eng.sc_a);
        }
    }

    eng.carried_d.clear();
    eng.comp_d.clear();
    let (_, dz_lz) = wp.win_d.decode_subgraph(0, &mut eng.sc_d, &mut eng.carried_d, &mut eng.comp_d).unwrap();
    xor_reduce_usize(&mut eng.comp_d);

    eng.carried_a.clear();
    eng.comp_a.clear();
    let (ax_lx, _) = wp.win_a.decode_subgraph(0, &mut eng.sc_a, &mut eng.carried_a, &mut eng.comp_a).unwrap();
    xor_reduce_usize(&mut eng.comp_a);

    for &cg in &eng.comp_d {
        let loc = cg - wp.cx_off_d;
        wp.win_a.toggle_global_detector(wp.cx_off_a + loc, &mut eng.sc_a);
        eng.carried_a.push(loc - d * ns);
    }
    for &cg in &eng.comp_a {
        let loc = cg - wp.cx_off_a;
        wp.win_d.toggle_global_detector(wp.cx_off_d + loc, &mut eng.sc_d);
        eng.carried_d.push(loc);
    }

    eng.comp_d.clear();
    let (_, az_lz) = wp.win_a.decode_subgraph(1, &mut eng.sc_a, &mut eng.carried_a, &mut eng.comp_d).unwrap();
    eng.comp_d.clear();
    let (dx_lx, _) = wp.win_d.decode_subgraph(1, &mut eng.sc_d, &mut eng.carried_d, &mut eng.comp_d).unwrap();
    let (blx, blz) = (dx_lx ^ ax_lx, dz_lz ^ az_lz);
    if (blx | blz) != 0 {
        LPauli::from_bell_flips(blx, blz).apply(&mut state.amps, &[qc, qt]);
    }
    xor_reduce_usize(&mut eng.carried_d);
    xor_reduce_usize(&mut eng.carried_a);
    *mwpm_ns += t1.elapsed().as_nanos();

    let mut prior_next = m_last_d;
    prior_next.xor_shifted(&m_last_a, ns);

    bufs[qc].prev_kind = Seg::CxBlk(0);
    bufs[qc].prev_raw_dets = key.detectors.clone();
    bufs[qc].prev_prior_frame = prior_next.clone();
    std::mem::swap(&mut bufs[qc].prev_carried, &mut eng.carried_d);

    bufs[qt].prev_kind = Seg::CxBlk(1);
    bufs[qt].prev_raw_dets = key.detectors;
    bufs[qt].prev_prior_frame = prior_next;
    std::mem::swap(&mut bufs[qt].prev_carried, &mut eng.carried_a);
}

#[allow(clippy::too_many_arguments)]
fn exec_t_family(
    eng: &mut MultiBlockEngine,
    frames: &mut FrameRegister,
    bufs: &mut [BlockBuf],
    state: &mut LogicalState,
    q: usize,
    q_res: usize,
    is_dag: bool,
    rng: &mut ShotRng,
    inj: &Inject,
    call_idx: &mut usize,
    mut record_ranges: Option<&mut Vec<(usize, usize)>>,
    xdem_ns: &mut u128,
    mwpm_ns: &mut u128,
) {
    let seg = if is_dag { Seg::TdagTele } else { Seg::Ttele };
    let m = step_single(
        eng,
        frames,
        bufs,
        state,
        q,
        q_res,
        seg,
        rng,
        inj,
        call_idx,
        record_ranges.as_deref_mut(),
        xdem_ns,
        mwpm_ns,
    )
    .unwrap();
    if m {
        let ms = step_single(
            eng,
            frames,
            bufs,
            state,
            q,
            q_res,
            Seg::Stele,
            rng,
            inj,
            call_idx,
            record_ranges,
            xdem_ns,
            mwpm_ns,
        )
        .unwrap();
        if ms ^ is_dag {
            // `T` adaptive `S` needs `Z` when `ms == 1`; `T_DAG` needs `S_DAG = Z S`, so `Z` when `ms == 0`.
            LPauli::hermitian(0, 1).apply(&mut state.amps, &[q]);
        }
    }
}

/// Ideal 3-qubit Choi state `(CCZ_{0,1,2} ⊗ I_{4,5,6}) |Phi+>^{\otimes 3} ⊗ |0>_3` on 7 qubits.
fn ideal_ccz_choi_state() -> Vec<Cx> {
    let mut amps = vec![Cx::ZERO; 1usize << 7];
    let scale = (1.0f64 / 8.0).sqrt();
    for x in 0usize..8 {
        let idx = x | (x << 4);
        amps[idx] = Cx::real(if x == 7 { -scale } else { scale });
    }
    amps
}

fn initial_3bell_state() -> LogicalState {
    let mut amps = vec![Cx::ZERO; 1usize << 7];
    let scale = (1.0f64 / 8.0).sqrt();
    for x in 0usize..8 {
        amps[x | (x << 4)] = Cx::real(scale);
    }
    LogicalState::from_amps(amps).unwrap()
}

/// Run one complete encoded 3-logical-qubit `CCZ(0, 1, 2)` shot on qubits `0, 1, 2` (resource `3`,
/// Choi references `4, 5, 6`), returning `(final_state, call_count, xdem_ns, mwpm_ns)`.
fn run_ccz_shot(
    eng: &mut MultiBlockEngine,
    rng: &mut ShotRng,
    inj: &Inject,
    mut record_ranges: Option<&mut Vec<(usize, usize)>>,
) -> (LogicalState, usize, u128, u128) {
    let mut state = initial_3bell_state();
    let mut frames = FrameRegister::uniform(3, eng.ns).unwrap();
    let mut call_idx = 0usize;
    let (mut xdem_ns, mut mwpm_ns) = (0u128, 0u128);

    // Seed each of the 3 logical blocks with an initial `d`-round QEC segment.
    let mut bufs = Vec::with_capacity(3);
    for q in 0..3 {
        let t0 = Instant::now();
        let key = call_gadget(
            &mut eng.qec,
            &mut state,
            &[q],
            &BitMask::ZERO,
            rng,
            inj,
            &mut call_idx,
            record_ranges.as_deref_mut(),
        );
        xdem_ns += t0.elapsed().as_nanos();
        frames.scatter(&[q], &key.syndrome).unwrap();
        bufs.push(BlockBuf {
            prev_kind: Seg::Qec,
            prev_raw_dets: key.detectors,
            prev_prior_frame: BitMask::ZERO,
            prev_carried: Vec::new(),
        });
    }

    // Exact 6-CX + 7-T/T_DAG decomposition of `CCZ(0, 1, 2)`:
    // CX(1,2) T†(2) CX(0,2) T(2) CX(1,2) T†(2) CX(0,2) T(1) T(2) CX(0,1) T(0) T†(1) CX(0,1)
    let q_res = 3;
    step_cx(eng, &mut frames, &mut bufs, &mut state, 1, 2, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    exec_t_family(eng, &mut frames, &mut bufs, &mut state, 2, q_res, true, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    step_cx(eng, &mut frames, &mut bufs, &mut state, 0, 2, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    exec_t_family(eng, &mut frames, &mut bufs, &mut state, 2, q_res, false, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    step_cx(eng, &mut frames, &mut bufs, &mut state, 1, 2, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    exec_t_family(eng, &mut frames, &mut bufs, &mut state, 2, q_res, true, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    step_cx(eng, &mut frames, &mut bufs, &mut state, 0, 2, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    exec_t_family(eng, &mut frames, &mut bufs, &mut state, 1, q_res, false, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    exec_t_family(eng, &mut frames, &mut bufs, &mut state, 2, q_res, false, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    step_cx(eng, &mut frames, &mut bufs, &mut state, 0, 1, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    exec_t_family(eng, &mut frames, &mut bufs, &mut state, 0, q_res, false, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    exec_t_family(eng, &mut frames, &mut bufs, &mut state, 1, q_res, true, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    step_cx(eng, &mut frames, &mut bufs, &mut state, 0, 1, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);

    // Trailing noisy QEC + noiseless closing codespace projection on all 3 blocks.
    for q in 0..3 {
        step_single(eng, &mut frames, &mut bufs, &mut state, q, q_res, Seg::Qec, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
        step_single(eng, &mut frames, &mut bufs, &mut state, q, q_res, Seg::QecClose, rng, inj, &mut call_idx, record_ranges.as_deref_mut(), &mut xdem_ns, &mut mwpm_ns);
    }

    (state, call_idx, xdem_ns, mwpm_ns)
}

#[test]
fn multi_block_ccz_noiseless_and_exhaustive_weight1_ft_d3() {
    let ideal = ideal_ccz_choi_state();
    // 1) Exact noiseless 3-qubit Choi process fidelity at d = 3 and d = 5 across random adaptive branches.
    for d in [3usize, 5] {
        let mut eng = MultiBlockEngine::new(d, 0.0, 0xCC20 + d as u64);
        let mut rng = ShotRng::new(0xCC21 + d as u64);
        for shot in 0..6 {
            let (st, _, _, _) = run_ccz_shot(&mut eng, &mut rng, &Inject::default(), None);
            let err = (1.0 - st.fidelity(&ideal)).abs();
            assert!(err < 1e-12, "d={d} shot={shot}: noiseless 3-qubit CCZ Choi error {err}");
        }
    }

    // 2) Weight-1 circuit-level FT at d = 3 across all 3 blocks, all 6 CX seams, and all adaptive
    //    `T`/`S` branches: exhaustive (`stride = 1`) over `(m_T=0)`, `(m_T=1, m_S=0)`, `(m_T=1, m_S=1)`
    //    in release; strided sample (`stride = 23`) over both `(m_T=1, m_S=0)` and `(m_T=1, m_S=1)` in debug.
    let mut eng = MultiBlockEngine::new(3, 1e-3, 0xCC30);
    let mut rng = ShotRng::new(0xCC31);
    let branches: &[(bool, bool)] = if is_release() {
        &[(false, false), (true, false), (true, true)]
    } else {
        &[(true, false), (true, true)]
    };
    let stride = if is_release() { 1 } else { 23 };
    let mut total_checked = 0usize;
    for &(force_t, force_s) in branches {
        let mut ranges = Vec::new();
        let (st0, n_calls, _, _) = run_ccz_shot(
            &mut eng,
            &mut rng,
            &Inject {
                fault: Some((usize::MAX, 0)),
                force_t: Some(force_t),
                force_s: Some(force_s),
            },
            Some(&mut ranges),
        );
        assert!((1.0 - st0.fidelity(&ideal)).abs() < 1e-12);
        assert_eq!(ranges.len(), n_calls);

        for (cidx, &(lo, hi)) in ranges.iter().enumerate() {
            for line in (lo..hi).step_by(stride) {
                let (st, _, _, _) = run_ccz_shot(
                    &mut eng,
                    &mut rng,
                    &Inject {
                        fault: Some((cidx, line)),
                        force_t: Some(force_t),
                        force_s: Some(force_s),
                    },
                    None,
                );
                let err = (1.0 - st.fidelity(&ideal)).abs();
                assert!(
                    err < 1e-12,
                    "d=3 CCZ weight-1 FT failure (m_T={force_t}, m_S={force_s}, call={cidx}, line={line}): 1-F_e={err}"
                );
                total_checked += 1;
            }
        }
    }
    println!("3-block CCZ d=3 weight-1 FT PASSED: {total_checked}/{total_checked} faults (1-F_e < 1e-12)");
}

#[test]
fn multi_block_ccz_distance_scaling_d3_d5_d7() {
    let ideal = ideal_ccz_choi_state();
    let p = 2e-3;
    let distances: &[usize] = if is_release() { &[3, 5, 7] } else { &[3, 5] };
    let shots = if is_release() { 300 } else { 15 };

    println!("\n=== 3-Logical-Qubit Encoded CCZ(0,1,2) Distance Scaling (p={p:.1e}, {shots} shots/pt) ===");
    println!("   d |  1-F_e(CCZ) | err_shots |  xdem(us) |  mwpm(us)");
    let mut stats = Vec::new();
    for &d in distances {
        let mut eng = MultiBlockEngine::new(d, p, 0xCC40 + d as u64);
        let mut rng = ShotRng::new(0xCC50 + d as u64);
        // Warm up window cache before timing.
        let _ = run_ccz_shot(&mut eng, &mut rng, &Inject::default(), None);

        let (mut sum_inf, mut errs, mut tx, mut tm) = (0.0, 0usize, 0u128, 0u128);
        for _ in 0..shots {
            let (st, _, xn, mn) = run_ccz_shot(&mut eng, &mut rng, &Inject::default(), None);
            let inf = (1.0 - st.fidelity(&ideal)).max(0.0);
            sum_inf += inf;
            if inf > 1e-6 {
                errs += 1;
            }
            tx += xn;
            tm += mn;
        }
        let mean_inf = sum_inf / shots as f64;
        println!(
            "{d:4} | {:11.3e} | {:4}/{shots:<4} | {:9.1} | {:9.1}",
            mean_inf,
            errs,
            tx as f64 / (shots as f64 * 1e3),
            tm as f64 / (shots as f64 * 1e3)
        );
        stats.push((d, mean_inf, errs));
    }
    if is_release() {
        assert!(
            stats[0].2 > stats[1].2
                && stats[1].2 > stats[2].2
                && stats[1].1 + 1e-3 < stats[0].1
                && stats[2].1 + 1e-3 < stats[1].1,
            "3-block CCZ distance scaling failed: {stats:?}"
        );
    }
}

// ============================================================================
// Explicit 15-to-1 Reed-Muller [[15, 1, 3]] Distillation (Exact 35 p^3 Law)
// ============================================================================

fn rm15_css() -> CssBlock {
    let n = 15;
    // 4 weight-8 X-stabilizers: nonzero points of F_2^4 with bit `b` set (`1..=15`).
    let xs: Vec<Bv> = (0..4)
        .map(|b| {
            let bits: Vec<usize> = (1usize..=15).filter(|&v| (v >> b) & 1 == 1).map(|v| v - 1).collect();
            Bv::from_bits(n, &bits)
        })
        .collect();
    // Dual of span(xs, 1^15) = even-weight subcode of [15, 11, 3] Hamming code (10 Z-stabilizers).
    // Basis: 6 weight-4 intersections `v_a & v_b` + 4 weight-4 parity checks `(v_a ^ 1) & v_b & ...`
    // Compute directly as nullspace of [xs; 1^15] via GF(2) RREF.
    let all1 = Bv::from_bits(n, &(0..n).collect::<Vec<_>>());
    let mut rows = xs.clone();
    rows.push(all1.clone());
    let (pivs, rref, _) = gf2_rref(&rows);
    let mut is_piv = vec![false; n];
    for &p in &pivs {
        is_piv[p] = true;
    }
    let mut zs = Vec::new();
    for free in 0..n {
        if !is_piv[free] {
            let mut z = Bv::zero(n);
            z.set(free);
            for (r, &p) in pivs.iter().enumerate() {
                if rref[r].get(free) {
                    z.set(p);
                }
            }
            zs.push(z);
        }
    }
    assert_eq!(zs.len(), 10);
    // Weight-3 Z_L (points 1, 2, 3 = 0001, 0010, 0011 -> XOR=0, odd overlap with all1).
    let lz = Bv::from_bits(n, &[0, 1, 2]);
    CssBlock::new(n, xs, zs, all1, lz)
}

#[test]
fn explicit_rm15_distillation_exact_cubic_suppression() {
    let rm = rm15_css();
    let data: Vec<usize> = (0..15).collect();
    let anc: Vec<usize> = (15..19).collect();
    let p_in = 0.05;

    let build_rm15_distill = |p: f64| -> OpenPortGadget {
        let mut body = String::new();
        if p > 0.0 {
            let qs = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
            body.push_str(&format!("Z_ERROR({p}) {qs}\n"));
        }
        // Transversal T^⊗15 implements logical T_DAG on [[15, 1, 3]].
        let qs = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        body.push_str(&format!("T {qs}\n"));
        // Measure all 4 X-stabilizers into 4 postselection detectors.
        let anc_s = anc.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        body.push_str(&format!("R {anc_s}\nH {anc_s}\n"));
        for (si, xstab) in rm.xs.iter().enumerate() {
            for q in xstab.ones() {
                body.push_str(&format!("CX {} {}\n", anc[si], data[q]));
            }
        }
        body.push_str(&format!("H {anc_s}\nM {anc_s}\n"));
        for si in 0..4 {
            body.push_str(&format!("DETECTOR rec[-{}]\n", 4 - si));
        }
        let spec = OpenPortSpec {
            k: 1,
            body,
            ideal: LogicalCircuit::parse("T_DAG 0", 1).unwrap(),
            input_qubits: vec![rm.input_qubit(&data)],
            input_encoder: rm.encoder_stim(&data),
            input_code: None,
            input_frame: false,
            output_code: rm.code_block(&data, false),
            contract: Contract::CleanLogical,
        };
        OpenPortGadget::new(compile_open_port(&spec).unwrap(), 0x1515).unwrap()
    };

    // Ideal distilled magic state `T_DAG |+> = (|0> + e^{-i pi/4} |1>) / sqrt(2)`.
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let ideal_tdag = [Cx::real(inv_s2), Cx::new(0.5, -0.5)];
    let plus_state = || LogicalState::from_amps(vec![Cx::real(inv_s2), Cx::real(inv_s2)]).unwrap();

    // 1) Exact noiseless distillation fidelity.
    let mut g0 = build_rm15_distill(0.0);
    let mut rng = ShotRng::new(0x1501);
    let mut st = plus_state();
    let (k0, _) = g0.apply_fast(&mut st, &[0], &BitMask::ZERO, &mut rng).unwrap();
    assert!(k0.detectors.is_zero());
    assert!((1.0 - st.fidelity(&ideal_tdag)).abs() < 1e-12);

    // 2) Exact weight-1 (0/15), weight-2 (0/105), and weight-3 (35/455 = A_3) logical enumerator!
    let mut g = build_rm15_distill(p_in);
    let nl = g.model.file.core.num_lines();
    assert_eq!(nl, 15, "exactly 15 independent Z_ERROR lines");
    let mut sc = ShotScratch::for_model(&g.model);

    let mut accept_w = [0usize; 4];
    let mut err_w = [0usize; 4];
    for a in 0..15 {
        let mut s = plus_state();
        let (k, _) = g.apply_lines_with_scratch(&mut s, &[0], &[a], &mut rng, &mut sc).unwrap();
        if k.detectors.is_zero() {
            accept_w[1] += 1;
            if 1.0 - s.fidelity(&ideal_tdag) > 1e-6 { err_w[1] += 1; }
        }
        for b in (a + 1)..15 {
            let mut s = plus_state();
            let (k, _) = g.apply_lines_with_scratch(&mut s, &[0], &[a, b], &mut rng, &mut sc).unwrap();
            if k.detectors.is_zero() {
                accept_w[2] += 1;
                if 1.0 - s.fidelity(&ideal_tdag) > 1e-6 { err_w[2] += 1; }
            }
            for c in (b + 1)..15 {
                let mut s = plus_state();
                let (k, _) = g.apply_lines_with_scratch(&mut s, &[0], &[a, b, c], &mut rng, &mut sc).unwrap();
                if k.detectors.is_zero() {
                    accept_w[3] += 1;
                    if 1.0 - s.fidelity(&ideal_tdag) > 1e-6 { err_w[3] += 1; }
                }
            }
        }
    }
    assert_eq!((accept_w[1], err_w[1]), (0, 0), "all 15 weight-1 Z faults must be rejected");
    assert_eq!((accept_w[2], err_w[2]), (0, 0), "all 105 weight-2 Z faults must be rejected");
    assert_eq!((accept_w[3], err_w[3]), (35, 35), "exactly A_3 = 35 weight-3 Z_L faults pass & flip |T_DAG>");

    // 3) Monte Carlo postselected distillation at p = 0.05 vs exact MacWilliams identity for the
    //    [15, 11, 3] Hamming code (whose leading term is A_3 p^3 = 35 p^3).
    let shots = if is_release() { 200_000 } else { 20_000 };
    let (mut acc, mut log_err) = (0usize, 0usize);
    for _ in 0..shots {
        let mut s = plus_state();
        let (k, _) = g.apply_fast(&mut s, &[0], &BitMask::ZERO, &mut rng).unwrap();
        if k.detectors.is_zero() {
            acc += 1;
            if 1.0 - s.fidelity(&ideal_tdag) > 1e-6 {
                log_err += 1;
            }
        }
    }
    // Exact MacWilliams for [15, 11, 3] Hamming code (dual is [15, 4, 8] simplex: 1 weight-0, 15 weight-8):
    // W_Hamming(x, y) = ((x + y)^15 + 15 (x + y)^7 (x - y)^8) / 16
    // P(acc) = W_Hamming(1 - p, p)
    // P(acc & even) - P(acc & odd) = W_Hamming(1 - p, -p)
    let x = 1.0 - p_in;
    let w_pos = (1.0f64 + 15.0 * (x - p_in).powi(8)) / 16.0;
    let w_neg = ((x - p_in).powi(15) + 15.0 * (x - p_in).powi(7)) / 16.0;
    let exact_p_acc = w_pos;
    let exact_p_err_cond = 0.5 * (w_pos - w_neg) / w_pos;
    let emp_p_acc = acc as f64 / shots as f64;
    let emp_p_err = log_err as f64 / acc as f64;
    let se_acc = (exact_p_acc * (1.0 - exact_p_acc) / shots as f64).sqrt();
    let se_err = (exact_p_err_cond * (1.0 - exact_p_err_cond) / acc as f64).sqrt();
    println!(
        "15-to-1 RM distillation (p_in={p_in}): p_acc={emp_p_acc:.4} (exact {exact_p_acc:.4}), \
         p_out={emp_p_err:.5} (exact {exact_p_err_cond:.5}, 35p^3={:.5})",
        35.0 * p_in.powi(3)
    );
    assert!((emp_p_acc - exact_p_acc).abs() < 4.5 * se_acc, "p_acc mismatch");
    assert!((emp_p_err - exact_p_err_cond).abs() < 4.5 * se_err, "p_out mismatch");
}
