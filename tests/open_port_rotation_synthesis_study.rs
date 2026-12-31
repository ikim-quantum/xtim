//! End-to-end fault-tolerant logical rotation synthesis study on `xdem 2` (`open_port`).
//!
//! Pure Rust (zero external crates). Demonstrates `xdem 2` on real fault-tolerant logical rotation
//! synthesis circuits on rotated surface codes across `d = 3, 5, 7, 9, 11`:
//!
//! 1. **Exact pure-Rust Sparse Blossom MWPM decoder** ([`xtim_rs::mwpm::SparseMwpmGraph`]) built
//!    directly from [`WindowDem::build_with_edges`] with `O(V + E)` memory and zero APSP precomputation:
//!    - Certified by exact LP primal-dual optimality certificates on real `d = 3, 5, 7, 9`
//!      surface-code DEM windows and exact DP cross-checks (`m <= 14`); debug builds additionally
//!      LP-certify every window decode of every study below.
//!    - Correlated 2-stage feed-forward across transversal `CX` seams preserving full code distance
//!      `floor((d - 1) / 2)` on every fault class (including round-`d-1` readout and diagonal hooks).
//! 2. **Exhaustive fault-tolerance verification**:
//!    - Every single weight-1 circuit-level fault at `d = 3` across multi-gate adaptive Clifford+T
//!      and 2-block RUS chains (all 3 adaptive `T/S`/retry branches) achieves `|1 - F_e| < 1e-12`.
//!    - Every weight-1 and random weight-2 circuit-level fault at `d = 5` achieves `|1 - F_e| < 1e-12`.
//!    - Magic-state noise is verified exact (coherent non-Pauli rotating lines, not Pauli-twirled).
//! 3. **Distance scaling (`d = 3 -> 5 -> 7`) & coherent magic-state noise (`p_magic`)**.
//! 4. **Accuracy vs T-count FTQC tradeoff** for Ross–Selinger `R_z(pi / 5)` sequences (`T = 5..50`).
//! 5. **Adaptive 2-block Repeat-Until-Success (RUS)** `R_z(arcsin(1/3))` synthesis at `d = 3, 5, 7`.
//! 6. **End-to-end throughput breakdown (`d = 3, 5, 7`)**: `xdem 2` sampling vs Sparse Blossom MWPM.
//! 7. **High-distance scaling (`d = 9, 11`)**: noiseless exactness, noisy fidelity, compile, setup,
//!    and shot throughput at `V = 720` (`d = 9`) and `V = 1,320` (`d = 11`) per window subgraph.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;
use std::time::Instant;

use xtim_rs::mwpm::{SparseMwpmScratch, BOUNDARY};
use xtim_rs::open_port::{
    compile_open_port, xor_reduce_usize, BitMask, CodeBlock, Contract, Cx, LPauli, LogicalCircuit,
    LogicalState, OpenPortGadget, OpenPortModel, OpenPortSpec, SeamSpec, ShotRng, ShotScratch,
    SubgraphSpec, WindowMwpmScratch, WindowMwpmSet, WindowStep,
};

fn is_release() -> bool {
    !cfg!(debug_assertions)
}

// ============================================================================
// Section 1: Online Sliding-Window Scratch over Public `WindowMwpmSet`
// ============================================================================

/// Reusable zero-allocation scratch for online sliding-window decoding & 2-block `CX` feed-forward.
#[derive(Default)]
struct DecodeScratch {
    win: WindowMwpmScratch,
    win_a: WindowMwpmScratch,
    carried_tmp: Vec<usize>,
    comp_tmp: Vec<usize>,
    ax_comps: Vec<usize>,
    next_carried: Vec<usize>,
}

// ============================================================================
// Section 2: Arbitrary Odd-Distance Rotated Surface Code [[d^2, 1, d]]
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct Bv {
    n: usize,
    w: Vec<u64>,
}

impl Bv {
    fn zero(n: usize) -> Self {
        Self {
            n,
            w: vec![0u64; n.div_ceil(64)],
        }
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
                let b = x.trailing_zeros() as usize;
                x &= x - 1;
                out.push(wi * 64 + b);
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

fn gf2_rref(rows: &[Bv]) -> (Vec<usize>, Vec<Bv>, Vec<Bv>, Vec<usize>) {
    let m = rows.len();
    let mut pivs = Vec::new();
    let mut rref: Vec<Bv> = Vec::new();
    let mut trans: Vec<Bv> = Vec::new();
    let mut kept = Vec::new();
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
            kept.push(idx);
        }
    }
    (pivs, rref, trans, kept)
}

#[derive(Clone, Debug)]
struct WideCss {
    n: usize,
    xs: Vec<Bv>,
    zs: Vec<Bv>,
    lx: Vec<Bv>,
    lz: Vec<Bv>,
    dz: Vec<Bv>,
    dx: Vec<Bv>,
    x_pivs: Vec<(usize, Bv)>,
    enc_input: usize,
    enc_lx_row: Bv,
}

impl WideCss {
    fn single_logical(n: usize, xs: Vec<Bv>, zs: Vec<Bv>, lx: Bv, lz: Bv) -> Self {
        assert_eq!(xs.len() + zs.len() + 1, n);
        let solve_destabs = |stabs: &[Bv], log: &Bv| -> Vec<Bv> {
            let mut mat = stabs.to_vec();
            mat.push(log.clone());
            let (pivs, _rref, trans, kept) = gf2_rref(&mat);
            assert_eq!(kept.len(), mat.len());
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
        let (xp, xr, _, _) = gf2_rref(&xs);
        let x_pivs: Vec<(usize, Bv)> = xp.into_iter().zip(xr).collect();
        let mut lred = lx.clone();
        for (p, r) in &x_pivs {
            if lred.get(*p) {
                lred.xor_with(r);
            }
        }
        let enc_input = lred.lowest().expect("nonzero reduced logical X");
        Self {
            n,
            xs,
            zs,
            lx: vec![lx],
            lz: vec![lz],
            dz,
            dx,
            x_pivs,
            enc_input,
            enc_lx_row: lred,
        }
    }

    fn code_block(&self, qubits: &[usize], with_destabs: bool) -> CodeBlock {
        assert_eq!(qubits.len(), self.n);
        let lx: Vec<String> = self.lx.iter().map(|v| v.pauli_str('X', qubits)).collect();
        let lz: Vec<String> = self.lz.iter().map(|v| v.pauli_str('Z', qubits)).collect();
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
            logical_x: lx,
            logical_z: lz,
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

fn merge_code_blocks(blocks: &[CodeBlock]) -> CodeBlock {
    let mut out = CodeBlock::default();
    for b in blocks {
        out.logical_x.extend(b.logical_x.iter().cloned());
        out.logical_z.extend(b.logical_z.iter().cloned());
        out.stabilizers.extend(b.stabilizers.iter().cloned());
        out.destabilizers.extend(b.destabilizers.iter().cloned());
    }
    out
}

#[derive(Clone, Debug)]
struct RotatedSurface {
    d: usize,
    layout: usize,
    code: WideCss,
    plaquettes: Vec<(bool, [Option<usize>; 4])>,
}

impl RotatedSurface {
    fn new(d: usize, layout: usize) -> Self {
        assert!(d >= 3 && d % 2 == 1);
        let n = d * d;
        let q = |r: isize, c: isize| -> Option<usize> {
            if r >= 0 && r < d as isize && c >= 0 && c < d as isize {
                Some((r as usize) * d + (c as usize))
            } else {
                None
            }
        };
        let mut x_plaqs: Vec<[Option<usize>; 4]> = Vec::new();
        let mut z_plaqs: Vec<[Option<usize>; 4]> = Vec::new();

        for pr in 0..(d as isize - 1) {
            for pc in 0..(d as isize - 1) {
                let is_x = ((pr + pc) & 1 == 0) ^ (layout == 1);
                let nw = q(pr, pc);
                let ne = q(pr, pc + 1);
                let sw = q(pr + 1, pc);
                let se = q(pr + 1, pc + 1);
                if is_x {
                    let ord = if layout == 0 { [nw, ne, sw, se] } else { [nw, sw, ne, se] };
                    x_plaqs.push(ord);
                } else {
                    let ord = if layout == 0 { [nw, sw, ne, se] } else { [nw, ne, sw, se] };
                    z_plaqs.push(ord);
                }
            }
        }
        for pc in 0..(d as isize - 1) {
            if pc & 1 == 1 {
                let ord = [None, None, q(0, pc), q(0, pc + 1)];
                if layout == 0 { x_plaqs.push(ord); } else { z_plaqs.push(ord); }
            }
            if pc & 1 == 0 {
                let ord = [q(d as isize - 1, pc), q(d as isize - 1, pc + 1), None, None];
                if layout == 0 { x_plaqs.push(ord); } else { z_plaqs.push(ord); }
            }
        }
        // Left/right boundaries follow the vertical-first order of their type (`[nw, sw, ne, se]`
        // for `Z` in `L0` and `X` in `L1`), so no data qubit is touched twice in one `CX` layer.
        for pr in 0..(d as isize - 1) {
            if pr & 1 == 0 {
                let ord = [None, None, q(pr, 0), q(pr + 1, 0)];
                if layout == 0 { z_plaqs.push(ord); } else { x_plaqs.push(ord); }
            }
            if pr & 1 == 1 {
                let ord = [q(pr, d as isize - 1), q(pr + 1, d as isize - 1), None, None];
                if layout == 0 { z_plaqs.push(ord); } else { x_plaqs.push(ord); }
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
        let (lx, lz) = if layout == 0 {
            (Bv::from_bits(n, &col0), Bv::from_bits(n, &row0))
        } else {
            (Bv::from_bits(n, &row0), Bv::from_bits(n, &col0))
        };
        let code = WideCss::single_logical(n, xs, zs, lx, lz);
        let mut plaquettes = Vec::with_capacity(n - 1);
        for ord in x_plaqs {
            plaquettes.push((true, ord));
        }
        for ord in z_plaqs {
            plaquettes.push((false, ord));
        }
        Self { d, layout, code, plaquettes }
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
        let anc_all: String = anc.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let anc_x: String = anc[..nx].iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let data_all: String = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");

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
                    let joined = pairs.join(" ");
                    stim.push_str(&format!("CX {joined}\n"));
                    if p > 0.0 {
                        stim.push_str(&format!("DEPOLARIZE2({p}) {joined}\n"));
                    }
                }
            }
            stim.push_str(&format!("H {anc_x}\n"));
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {anc_x}\n"));
            }
            if p > 0.0 {
                stim.push_str(&format!("M({p}) {anc_all}\n"));
            } else {
                stim.push_str(&format!("M {anc_all}\n"));
            }
            for i in 0..ns {
                let cur = ns - i;
                if r == 0 {
                    stim.push_str(&format!("DETECTOR rec[-{cur}]\n"));
                } else {
                    let prev = cur + ns;
                    stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{prev}]\n"));
                }
            }
        }
    }

    /// Append exact destructive noisy `M_Z(p)` closing check on `data` using `anc[nx..ns]`,
    /// emitting `nx` closing `Z`-detectors comparing against the immediately preceding QEC round's
    /// `Z`-ancilla measurements.
    fn append_destructive_z_close(&self, stim: &mut String, data: &[usize], anc: &[usize], p: f64) {
        let nx = self.n_x();
        let data_all: String = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let anc_z: String = anc[nx..].iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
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
        // The last round's Z measurements sit at rec[-(nx + (nx - j))], and the closing Z
        // measurements sit at rec[-(nx - j)].
        for j in 0..nx {
            let cur = nx - j;
            let prev = cur + nx;
            stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{prev}]\n"));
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

    /// Fresh encoded state initialization (`input_frame = false`, `n_in = 0`): ideal encoder +
    /// `DEPOLARIZE1(p)` preparation noise + `d` noisy QEC rounds. Round 0's own leading
    /// `DEPOLARIZE1(p)` follows immediately, so data enter round 0 with `DEPOLARIZE1(2p - 4p^2/3)`
    /// (same prep-noise convention as the `T/S_tele` resource block).
    fn init_spec(&self, rounds: usize, p: f64) -> OpenPortSpec {
        let n = self.n_data();
        let ns = self.n_stabs();
        let data: Vec<usize> = (0..n).collect();
        let anc: Vec<usize> = (n..n + ns).collect();
        let data_all: String = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let mut body = String::new();
        if p > 0.0 {
            body.push_str(&format!("DEPOLARIZE1({p}) {data_all}\n"));
        }
        self.append_qec_rounds(&mut body, &data, &anc, rounds, p);
        OpenPortSpec {
            k: 1,
            body,
            ideal: LogicalCircuit::parse("I", 1).unwrap(),
            input_qubits: vec![self.code.input_qubit(&data)],
            input_encoder: self.code.encoder_stim(&data),
            input_code: None,
            input_frame: false,
            output_code: self.code.code_block(&data, false),
            contract: Contract::PauliFrame,
        }
    }

    /// Destructive `M_Z(p)` readout gadget (`d` noisy QEC rounds + noisy `X_ERROR(p)` + noiseless
    /// closing `Z`-check).
    fn meas_z_spec(&self, rounds: usize, p: f64) -> OpenPortSpec {
        let n = self.n_data();
        let ns = self.n_stabs();
        let data: Vec<usize> = (0..n).collect();
        let anc: Vec<usize> = (n..n + ns).collect();
        let mut body = String::new();
        self.append_qec_rounds(&mut body, &data, &anc, rounds, p);
        self.append_destructive_z_close(&mut body, &data, &anc, p);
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

    fn h_spec(&self, other: &Self, p: f64) -> OpenPortSpec {
        assert_eq!(self.d, other.d);
        assert_ne!(self.layout, other.layout);
        let n = self.n_data();
        let data: Vec<usize> = (0..n).collect();
        let data_all: String = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let mut body = format!("H {data_all}\n");
        if p > 0.0 {
            body.push_str(&format!("DEPOLARIZE1({p}) {data_all}\n"));
        }
        OpenPortSpec {
            k: 1,
            body,
            ideal: LogicalCircuit::parse("H 0", 1).unwrap(),
            input_qubits: vec![self.code.input_qubit(&data)],
            input_encoder: self.code.encoder_stim(&data),
            input_code: Some(self.code.code_block(&data, true)),
            input_frame: true,
            output_code: other.code.code_block(&data, false),
            contract: Contract::PauliFrame,
        }
    }

    /// Teleported `T` or `S` gadget (`k = 2`, `ideal = "H 1 {gate} 1 CX 0 1"`):
    /// - Block 0 enters with carried `pauli_frame` (`n_in = ns`).
    /// - Block 1 prepares a distilled magic/phase state (`H inp1; [DEP1(p_magic)]; {gate} inp1;
    ///   [DEP1(p_magic)]; encoder(data1); [DEP1(p_phys) data1]`).
    /// - Transversal `CX(data0, data1)` + `DEPOLARIZE2(p_phys)`.
    /// - `d` noisy QEC rounds on block 0, `d` noisy QEC rounds on block 1, and destructive noisy
    ///   `M_Z(p_phys)` closing check on block 1 (`2 * d * ns + nx` detectors total).
    fn tele_spec(&self, gate: char, rounds: usize, p_phys: f64, p_magic: f64) -> OpenPortSpec {
        assert!(gate == 'T' || gate == 'S');
        let n = self.n_data();
        let ns = self.n_stabs();
        let data0: Vec<usize> = (0..n).collect();
        let data1: Vec<usize> = (n..2 * n).collect();
        let anc0: Vec<usize> = (2 * n..2 * n + ns).collect();
        let anc1: Vec<usize> = (2 * n + ns..2 * n + 2 * ns).collect();
        let inp1 = self.code.input_qubit(&data1);
        let data1_all: String = data1.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let cx_pairs: String = (0..n)
            .map(|i| format!("{} {}", data0[i], data1[i]))
            .collect::<Vec<_>>()
            .join(" ");

        let mut body = format!("H {inp1}\n");
        if p_magic > 0.0 {
            body.push_str(&format!("DEPOLARIZE1({p_magic}) {inp1}\n"));
        }
        body.push_str(&format!("{gate} {inp1}\n"));
        if p_magic > 0.0 {
            body.push_str(&format!("DEPOLARIZE1({p_magic}) {inp1}\n"));
        }
        body.push_str(&self.code.encoder_stim(&data1));
        if p_phys > 0.0 {
            body.push_str(&format!("DEPOLARIZE1({p_phys}) {data1_all}\n"));
        }
        body.push_str(&format!("CX {cx_pairs}\n"));
        if p_phys > 0.0 {
            body.push_str(&format!("DEPOLARIZE2({p_phys}) {cx_pairs}\n"));
        }
        self.append_qec_rounds(&mut body, &data0, &anc0, rounds, p_phys);
        self.append_qec_rounds(&mut body, &data1, &anc1, rounds, p_phys);
        self.append_destructive_z_close(&mut body, &data1, &anc1, p_phys);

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
            output_code: merge_code_blocks(&[cb0_out, cb1_out]),
            contract: Contract::PauliFrame,
        }
    }

    /// Two-block transversal `CX(data0 -> data1)` + `d` noisy QEC rounds on both blocks (`k = 2`,
    /// `pauli_frame` on both blocks; `n_in = 2 * ns`, `n_s = 2 * ns`, `2 * d * ns` detectors).
    fn cx_2blk_spec(&self, rounds: usize, p_phys: f64) -> OpenPortSpec {
        let n = self.n_data();
        let ns = self.n_stabs();
        let data0: Vec<usize> = (0..n).collect();
        let data1: Vec<usize> = (n..2 * n).collect();
        let anc0: Vec<usize> = (2 * n..2 * n + ns).collect();
        let anc1: Vec<usize> = (2 * n + ns..2 * n + 2 * ns).collect();
        let cx_pairs: String = (0..n)
            .map(|i| format!("{} {}", data0[i], data1[i]))
            .collect::<Vec<_>>()
            .join(" ");
        let mut body = format!("CX {cx_pairs}\n");
        if p_phys > 0.0 {
            body.push_str(&format!("DEPOLARIZE2({p_phys}) {cx_pairs}\n"));
        }
        self.append_qec_rounds(&mut body, &data0, &anc0, rounds, p_phys);
        self.append_qec_rounds(&mut body, &data1, &anc1, rounds, p_phys);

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
            input_code: Some(merge_code_blocks(&[cb0_in, cb1_in])),
            input_frame: true,
            output_code: merge_code_blocks(&[cb0_out, cb1_out]),
            contract: Contract::PauliFrame,
        }
    }
}

// ============================================================================
// Section 3: Surface Code Gadget Library & Sliding-Window MWPM Decoder Cache
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SegKind {
    Qec,
    QecClose,
    Ttele,
    Stele,
    Init0,
    MeasZ,
    /// One block of a 2-block `CX(0, 1)` step (`0` = control block `d`, `1` = target block `a`).
    CxBlk(usize),
}

impl SegKind {
    #[inline(always)]
    fn slot_id(self) -> usize {
        match self {
            SegKind::Qec => 0,
            SegKind::QecClose => 1,
            SegKind::Ttele => 2,
            SegKind::Stele => 3,
            SegKind::Init0 => 4,
            SegKind::MeasZ => 5,
            SegKind::CxBlk(0) => 6,
            SegKind::CxBlk(1) => 7,
            SegKind::CxBlk(_) => panic!("invalid CxBlk index"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct WinKey {
    prev: SegKind,
    prev_layout: usize,
    has_h: bool,
    cur: SegKind,
}

impl WinKey {
    const MAX_SLOTS: usize = 8 * 2 * 2 * 8;
    /// Mixed-radix `(prev: 8, prev_layout: 2, has_h: 2, cur: 8)` index: injective iff `prev_layout < 2`.
    #[inline(always)]
    fn slot(self) -> usize {
        debug_assert!(self.prev_layout < 2, "layout {} aliases another window slot", self.prev_layout);
        (((self.prev.slot_id() * 2 + self.prev_layout) * 2 + usize::from(self.has_h)) * 8)
            + self.cur.slot_id()
    }
}

/// Precomputed stitched `WindowMwpmSet` for one 2-segment (or 3-step with `H`) sliding window on a
/// single logical block: subgraph `0` = `blk0_x`, `1` = `blk0_z`, optional `2` = `blk1_z`.
type SingleBlockWindow = WindowMwpmSet;

/// Precomputed correlated 2-block `CX(d -> a)` sliding window (`[Prev_d, CX(d, a)]` +
/// `[Prev_a, CX(d, a)]`), exploiting the exact unidirectional CSS flow of transversal `CX`:
/// - `win_d`: subgraph `0` = `d_z` (feed-forward to `a_z`), `1` = `d_x`
/// - `win_a`: subgraph `0` = `a_x` (feed-forward to `d_x`), `1` = `a_z`
struct TwoBlockCxWindowPair {
    win_d: WindowMwpmSet,
    win_a: WindowMwpmSet,
    /// Offset of `cx_2blk` detectors inside `win_d` and `win_a`.
    cx_off_d: usize,
    cx_off_a: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CxWinKey {
    prev_d: SegKind,
    prev_a: SegKind,
}

struct SurfaceGadgetLib {
    d: usize,
    ns: usize,
    nx: usize,
    p_phys: f64,
    qec: [OpenPortGadget; 2],
    qec_close: [OpenPortGadget; 2],
    h: [OpenPortGadget; 2],
    t_tele: [OpenPortGadget; 2],
    s_tele: [OpenPortGadget; 2],
    // Optional 2-block RUS gadgets (compiled on demand).
    init0: Option<OpenPortGadget>,
    cx_2blk: Option<OpenPortGadget>,
    meas_z1: Option<OpenPortGadget>,
    // Direct-indexed cache of `WindowDem` + `MwpmGraph` decoders (O(1) array lookup, zero hashing).
    win_slots: Vec<Option<SingleBlockWindow>>,
    // Reusable zero-allocation decode scratch shared across shots.
    scratch: DecodeScratch,
    compile_ms: f64,
    win_setup_ms: f64,
}

impl SurfaceGadgetLib {
    fn new(d: usize, p_phys: f64, p_magic: f64, seed: u64) -> Self {
        let t0 = Instant::now();
        let sc = [RotatedSurface::new(d, 0), RotatedSurface::new(d, 1)];
        let ns = sc[0].n_stabs();
        let nx = sc[0].n_x();
        let mk = |spec: OpenPortSpec, tag: u64| {
            let f = compile_open_port(&spec).unwrap();
            OpenPortGadget::new(f, seed ^ tag).unwrap()
        };
        let qec = [
            mk(sc[0].qec_spec(d, p_phys), 0x100),
            mk(sc[1].qec_spec(d, p_phys), 0x101),
        ];
        let qec_close = [
            mk(sc[0].qec_spec(1, 0.0), 0x200),
            mk(sc[1].qec_spec(1, 0.0), 0x201),
        ];
        let h = [
            mk(sc[0].h_spec(&sc[1], p_phys), 0x300),
            mk(sc[1].h_spec(&sc[0], p_phys), 0x301),
        ];
        let t_tele = [
            mk(sc[0].tele_spec('T', d, p_phys, p_magic), 0x400),
            mk(sc[1].tele_spec('T', d, p_phys, p_magic), 0x401),
        ];
        // `S` resource state carries full circuit-level `p_phys` noise and zero `T`-factory noise.
        let s_tele = [
            mk(sc[0].tele_spec('S', d, p_phys, 0.0), 0x500),
            mk(sc[1].tele_spec('S', d, p_phys, 0.0), 0x501),
        ];
        let compile_ms = t0.elapsed().as_secs_f64() * 1e3;
        Self {
            d,
            ns,
            nx,
            p_phys,
            qec,
            qec_close,
            h,
            t_tele,
            s_tele,
            init0: None,
            cx_2blk: None,
            meas_z1: None,
            win_slots: (0..WinKey::MAX_SLOTS).map(|_| None).collect(),
            scratch: DecodeScratch::default(),
            compile_ms,
            win_setup_ms: 0.0,
        }
    }

    fn enable_rus_gadgets(&mut self, seed: u64) {
        if self.init0.is_some() {
            return;
        }
        let t0 = Instant::now();
        let sc0 = RotatedSurface::new(self.d, 0);
        let sc1 = RotatedSurface::new(self.d, 1);
        let mk = |spec: OpenPortSpec, tag: u64| {
            let f = compile_open_port(&spec).unwrap();
            OpenPortGadget::new(f, seed ^ tag).unwrap()
        };
        self.init0 = Some(mk(sc0.init_spec(self.d, self.p_phys), 0x600));
        self.cx_2blk = Some(mk(sc0.cx_2blk_spec(self.d, self.p_phys), 0x700));
        self.meas_z1 = Some(mk(sc1.meas_z_spec(self.d, self.p_phys), 0x800));
        self.compile_ms += t0.elapsed().as_secs_f64() * 1e3;
    }

    fn seg_model(&self, kind: SegKind, layout: usize) -> &OpenPortModel {
        match kind {
            SegKind::Qec => &self.qec[layout].model,
            SegKind::QecClose => &self.qec_close[layout].model,
            SegKind::Ttele => &self.t_tele[layout].model,
            SegKind::Stele => &self.s_tele[layout].model,
            SegKind::Init0 => {
                assert_eq!(layout, 0);
                &self.init0.as_ref().unwrap().model
            }
            SegKind::MeasZ => {
                assert_eq!(layout, 1);
                &self.meas_z1.as_ref().unwrap().model
            }
            SegKind::CxBlk(_) => {
                assert_eq!(layout, 0);
                &self.cx_2blk.as_ref().unwrap().model
            }
        }
    }

    /// Last-round raw measurement parity `m_last[0..ns]` of block `blk` (`0` or `1`) of a `d`-round
    /// segment (`O(nnz)` over sparse triggered detectors, matching `SeamSpec::uniform_rounds`).
    #[inline]
    fn last_round_parity(&self, raw_dets: &BitMask, blk: usize) -> BitMask {
        SeamSpec::uniform_round_parity(raw_dets, blk * self.d * self.ns, self.ns, self.d)
    }

    /// Swap `X` (`0..nx`) and `Z` (`nx..ns`) stabilizer indices across transversal `H`.
    #[inline]
    fn swap_xz_frame(&self, frame: &BitMask) -> BitMask {
        if frame.is_zero() {
            return BitMask::ZERO;
        }
        if self.ns <= 64 {
            // Rotated surface code: `ns == 2 * nx`, so `Z` stabilizers occupy exactly bits `nx..2 * nx`.
            debug_assert_eq!(self.ns, 2 * self.nx);
            let w0 = frame.as_words()[0];
            let lo_mask = (1u64 << self.nx) - 1;
            let swapped = ((w0 & lo_mask) << self.nx) | ((w0 >> self.nx) & lo_mask);
            if swapped == 0 {
                BitMask::ZERO
            } else {
                BitMask::from_words(&[swapped])
            }
        } else {
            let mut out = BitMask::ZERO;
            for i in frame.iter_ones() {
                if i < self.nx {
                    out.flip(i + self.nx);
                } else if i < self.ns {
                    out.flip(i - self.nx);
                }
            }
            out
        }
    }

    fn seam_from_seg(&self, kind: SegKind) -> SeamSpec {
        let ns = self.ns;
        let d = self.d;
        match kind {
            SegKind::Qec | SegKind::Init0 => SeamSpec::uniform_rounds(ns, d),
            SegKind::Ttele | SegKind::Stele => {
                let mut frame_map: Vec<Option<usize>> = (0..ns).map(Some).collect();
                frame_map.resize(2 * ns, None);
                let mut last = Vec::with_capacity(2 * ns);
                for i in 0..ns {
                    let mut m = BitMask::ZERO;
                    for r in 0..d {
                        m.set(r * ns + i);
                    }
                    last.push(m);
                }
                last.resize(2 * ns, BitMask::ZERO);
                SeamSpec::custom(frame_map, last)
            }
            SegKind::CxBlk(blk) => {
                // Route ONLY block `blk` (`0` or `1`) forward to the next 1-block step!
                let mut frame_map = vec![None; 2 * ns];
                let mut last = vec![BitMask::ZERO; 2 * ns];
                let det_base = blk * d * ns;
                for i in 0..ns {
                    frame_map[blk * ns + i] = Some(i);
                    let mut m = BitMask::ZERO;
                    for r in 0..d {
                        m.set(det_base + r * ns + i);
                    }
                    last[blk * ns + i] = m;
                }
                SeamSpec::custom(frame_map, last)
            }
            SegKind::QecClose | SegKind::MeasZ => panic!("terminal segment has no outgoing seam"),
        }
    }

    #[inline]
    fn ensure_window(&mut self, key: WinKey) -> usize {
        let slot = key.slot();
        if self.win_slots[slot].is_none() {
            let t0 = Instant::now();
            let w = self.build_single_block_window(key);
            self.win_setup_ms += t0.elapsed().as_secs_f64() * 1e3;
            self.win_slots[slot] = Some(w);
        }
        slot
    }

    fn get_or_build_window(&mut self, key: WinKey) -> &SingleBlockWindow {
        let slot = self.ensure_window(key);
        self.win_slots[slot].as_ref().unwrap()
    }

    fn build_single_block_window(&self, key: WinKey) -> SingleBlockWindow {
        let d = self.d;
        let ns = self.ns;
        let nx = self.nx;
        let cur_layout = if key.has_h { 1 - key.prev_layout } else { key.prev_layout };

        // Give any discarded/other block in step 0 a distinct logical qubit index `2` so it never
        // collides with step last's fresh teleported resource qubit `1`!
        let prev_qubits = match key.prev {
            SegKind::Ttele | SegKind::Stele => vec![0, 2],
            SegKind::CxBlk(0) => vec![0, 2],
            SegKind::CxBlk(1) => vec![2, 0],
            _ => vec![0],
        };
        let cur_qubits = match key.cur {
            SegKind::Ttele | SegKind::Stele => vec![0, 1],
            _ => vec![0],
        };

        let mut steps = Vec::new();
        steps.push(WindowStep {
            model: self.seg_model(key.prev, key.prev_layout),
            qubits: prev_qubits,
            seam: Some(self.seam_from_seg(key.prev)),
        });
        if key.has_h {
            steps.push(WindowStep {
                model: &self.h[key.prev_layout].model,
                qubits: vec![0],
                seam: Some(SeamSpec::custom((0..ns).map(Some).collect(), Vec::new())),
            });
        }
        steps.push(WindowStep {
            model: self.seg_model(key.cur, cur_layout),
            qubits: cur_qubits,
            seam: None,
        });

        let cur_step = steps.len() - 1;
        let cur_off: usize = steps[..cur_step].iter().map(|st| st.model.d).sum();
        let total_detectors = cur_off + steps[cur_step].model.d;

        // Identify active block-0 detectors in Step 0 (`prev_blk_base`) and Step `cur_step`.
        let prev_blk_base = match key.prev {
            SegKind::CxBlk(1) => d * ns,
            _ => 0,
        };
        let mut commit_mask = vec![false; total_detectors];
        let mut blk0_z_commit_mask = vec![false; total_detectors];
        let mut blk0_x_dets = Vec::new();
        let mut blk0_z_dets = Vec::new();
        for r in 0..d {
            for i in 0..nx {
                let gx = prev_blk_base + r * ns + i;
                let gz = prev_blk_base + r * ns + nx + i;
                commit_mask[gx] = true;
                commit_mask[gz] = true;
                // Across `H`, `prev`'s X-detectors stitch to `cur`'s Z-detectors and vice versa!
                if key.has_h {
                    blk0_z_dets.push(gx);
                    blk0_z_commit_mask[gx] = true;
                    blk0_x_dets.push(gz);
                } else {
                    blk0_x_dets.push(gx);
                    blk0_z_dets.push(gz);
                    blk0_z_commit_mask[gz] = true;
                }
            }
        }

        let cur_rounds = if key.cur == SegKind::QecClose { 1 } else { d };
        for r in 0..cur_rounds {
            for i in 0..nx {
                blk0_x_dets.push(cur_off + r * ns + i);
                blk0_z_dets.push(cur_off + r * ns + nx + i);
            }
        }
        if key.cur == SegKind::MeasZ {
            // Closing Z-check detectors at `cur_off + d*ns .. cur_off + d*ns + nx`.
            for j in 0..nx {
                blk0_z_dets.push(cur_off + d * ns + j);
            }
        }

        let has_blk1 = matches!(key.cur, SegKind::Ttele | SegKind::Stele);
        let mut comp_mask = vec![false; total_detectors];
        let mut blk1_z_dets = Vec::new();
        if has_blk1 {
            let b1 = cur_off + d * ns;
            for r in 0..d {
                for j in 0..nx {
                    let g = b1 + r * ns + nx + j;
                    blk1_z_dets.push(g);
                    comp_mask[g] = true;
                }
            }
            for j in 0..nx {
                let g = b1 + d * ns + j;
                blk1_z_dets.push(g);
                comp_mask[g] = true;
            }
        }

        let commit_all_blk0 = matches!(key.cur, SegKind::QecClose | SegKind::MeasZ);
        let blk0_z_log_x = if has_blk1 { (1u64 << 0) | (1u64 << 1) } else { 1u64 << 0 };
        let all_true = if has_blk1 { vec![true; total_detectors] } else { Vec::new() };

        let mut specs = Vec::with_capacity(if has_blk1 { 3 } else { 2 });
        specs.push(
            SubgraphSpec::new(blk0_x_dets, &commit_mask, cur_off)
                .commit_all(commit_all_blk0)
                .bell(1u64 << 0, 0),
        );
        let mut z_spec = SubgraphSpec::new(blk0_z_dets, &commit_mask, cur_off)
            .commit_all(commit_all_blk0)
            .commit_bell(0, blk0_z_log_x)
            .buf_bell(0, 1u64 << 0);
        if has_blk1 {
            z_spec = z_spec.companions(&comp_mask);
        }
        specs.push(z_spec);
        if has_blk1 {
            specs.push(
                SubgraphSpec::new(blk1_z_dets, &all_true, cur_off + d * ns)
                    .commit_all(true)
                    .exclude(&blk0_z_commit_mask)
                    .bell(0, 1u64 << 1),
            );
        }
        WindowMwpmSet::build(&steps, specs).unwrap()
    }

    fn build_cx_window_pair(&self, key: CxWinKey) -> TwoBlockCxWindowPair {
        let d = self.d;
        let ns = self.ns;
        let nx = self.nx;
        let cx_mod = &self.cx_2blk.as_ref().unwrap().model;

        let prev_d_qubits = match key.prev_d {
            SegKind::Ttele | SegKind::Stele => vec![0, 2],
            SegKind::CxBlk(0) => vec![0, 2],
            SegKind::CxBlk(1) => vec![2, 0],
            _ => vec![0],
        };
        let prev_d_mod = self.seg_model(key.prev_d, 0);
        let cx_off_d = prev_d_mod.d;
        let tot_d = cx_off_d + cx_mod.d;
        let pd_base = match key.prev_d {
            SegKind::CxBlk(1) => d * ns,
            _ => 0,
        };
        let mut com_d = vec![false; tot_d];
        let mut dz_dets = Vec::new();
        let mut dx_dets = Vec::new();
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
        let mut comp_blk1_z = vec![false; tot_d];
        for r in 0..d {
            for i in 0..nx {
                comp_blk1_z[cx_off_d + d * ns + r * ns + nx + i] = true;
            }
        }
        let win_d = WindowMwpmSet::build(
            &[
                WindowStep {
                    model: prev_d_mod,
                    qubits: prev_d_qubits,
                    seam: Some(self.seam_from_seg(key.prev_d)),
                },
                WindowStep {
                    model: cx_mod,
                    qubits: vec![0, 1],
                    seam: None,
                },
            ],
            vec![
                SubgraphSpec::new(dz_dets, &com_d, cx_off_d)
                    .companions(&comp_blk1_z)
                    .commit_bell(0, (1u64 << 0) | (1u64 << 1))
                    .buf_bell(0, 1u64 << 0),
                SubgraphSpec::new(dx_dets, &com_d, cx_off_d).bell(1u64 << 0, 0),
            ],
        )
        .unwrap();

        let prev_a_qubits = match key.prev_a {
            SegKind::Ttele | SegKind::Stele => vec![1, 2],
            SegKind::CxBlk(0) => vec![1, 2],
            SegKind::CxBlk(1) => vec![2, 1],
            _ => vec![1],
        };
        let mut seam_a = self.seam_from_seg(key.prev_a);
        for dst in &mut seam_a.frame_map {
            if let Some(j) = dst {
                *j += ns;
            }
        }
        let prev_a_mod = self.seg_model(key.prev_a, 0);
        let cx_off_a = prev_a_mod.d;
        let tot_a = cx_off_a + cx_mod.d;
        let pa_base = match key.prev_a {
            SegKind::CxBlk(1) => d * ns,
            _ => 0,
        };
        let mut com_a = vec![false; tot_a];
        let mut ax_dets = Vec::new();
        let mut az_dets = Vec::new();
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
        let mut comp_blk0_x = vec![false; tot_a];
        for r in 0..d {
            for i in 0..nx {
                comp_blk0_x[cx_off_a + r * ns + i] = true;
            }
        }
        let win_a = WindowMwpmSet::build(
            &[
                WindowStep {
                    model: prev_a_mod,
                    qubits: prev_a_qubits,
                    seam: Some(seam_a),
                },
                WindowStep {
                    model: cx_mod,
                    qubits: vec![0, 1],
                    seam: None,
                },
            ],
            vec![
                SubgraphSpec::new(ax_dets, &com_a, cx_off_a + d * ns)
                    .companions(&comp_blk0_x)
                    .commit_bell((1u64 << 0) | (1u64 << 1), 0)
                    .buf_bell(1u64 << 1, 0),
                SubgraphSpec::new(az_dets, &com_a, cx_off_a + d * ns).bell(0, 1u64 << 1),
            ],
        )
        .unwrap();

        TwoBlockCxWindowPair {
            win_d,
            win_a,
            cx_off_d,
            cx_off_a,
        }
    }
}

// ============================================================================
// Section 4: Exact Ross-Selinger R_z(pi / 5) Words & Ideal Unitaries
// ============================================================================

/// Exact Ross-Selinger Clifford+T synthesis sequences for `R_z(pi / 5)` (chronological gate order:
/// `word[0]` is applied first), spanning 7 orders of magnitude of synthesis infidelity.
const RZ_PI_OVER_5_WORDS: &[(&str, usize, &str)] = &[
    ("T=5 ", 5, "ZSHZSTHTHTHSTHST"),
    ("T=10", 10, "THZSTHTHSTHSTHTHSTHSTHSTHST"),
    ("T=14", 14, "THZTHSTHTHSTHSTHTHSTHSTHTHTHSTHTHST"),
    ("T=18", 18, "ZSHTHTHSTHSTHTHTHSTHSTHSTHSTHSTHTHTHSTHTHTHSTHTHS"),
    ("T=28", 28, "ZTHTHTHSTHSTHSTHSTHSTHTHTHTHSTHTHTHTHTHTHSTHTHSTHSTHTHTHTHTHTHTHT"),
    (
        "T=44",
        44,
        "ZSTHTHTHSTHSTHSTHSTHSTHTHTHTHTHSTHTHSTHSTHTHTHTHTHSTHTHTHTHSTHSTHTHTHTHTHTHTHSTHTHTHTHSTHTHTHTHSTHTHSTHT",
    ),
    (
        "T=50",
        50,
        "SHZSTHSTHTHSTHTHSTHTHTHTHSTHSTHSTHTHSTHSTHTHSTHTHTHSTHTHSTHTHTHSTHTHSTHSTHSTHTHTHTHSTHTHSTHSTHTHTHTHSTHTHSTHSTHTHTHTHSTHSTHTHTHS",
    ),
];

/// Evaluate a 1-qubit `{H, S, Z, T}` word as an exact 2x2 unitary matrix `[[u00, u01], [u10, u11]]`.
fn eval_word_unitary(word: &str) -> [[Cx; 2]; 2] {
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let h = [[Cx::new(inv_s2, 0.0), Cx::new(inv_s2, 0.0)], [Cx::new(inv_s2, 0.0), Cx::new(-inv_s2, 0.0)]];
    let s = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::I]];
    let z = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::new(-1.0, 0.0)]];
    let t = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::new(inv_s2, inv_s2)]];
    let mut u = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::ONE]];
    let mm = |a: [[Cx; 2]; 2], b: [[Cx; 2]; 2]| {
        [
            [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
        ]
    };
    for ch in word.chars() {
        let g = match ch {
            'H' => h,
            'S' => s,
            'Z' => z,
            'T' => t,
            other => panic!("unexpected gate char '{other}'"),
        };
        u = mm(g, u);
    }
    u
}

fn rz_unitary(theta: f64) -> [[Cx; 2]; 2] {
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    [[Cx::new(c, -s), Cx::ZERO], [Cx::ZERO, Cx::new(c, s)]]
}

/// Global-phase-invariant operator norm distance `min_phi ||U - e^{i phi} V||_op` and exact
/// entanglement fidelity `F_e(U, V) = |Tr(U^dag V)|^2 / 4`.
fn unitary_distance_and_fe(u: [[Cx; 2]; 2], v: [[Cx; 2]; 2]) -> (f64, f64) {
    let tr = u[0][0].conj() * v[0][0]
        + u[0][1].conj() * v[0][1]
        + u[1][0].conj() * v[1][0]
        + u[1][1].conj() * v[1][1];
    let tr_abs = tr.norm_sqr().sqrt();
    let op_err = (2.0 - tr_abs).max(0.0).sqrt();
    let fe = (tr.norm_sqr() / 4.0).min(1.0);
    (op_err, fe)
}

/// Build the ideal Bell-reference state `(U_{q_data} ⊗ I_{q_ref}) |Phi+>_{q_data, q_ref} ⊗ |0...0>`.
fn ideal_choi_state(n_qubits: usize, q_data: usize, q_ref: usize, u: [[Cx; 2]; 2]) -> Vec<Cx> {
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut amps = vec![Cx::ZERO; 1usize << n_qubits];
    // |Phi+> = (|0>_d |0>_r + |1>_d |1>_r) / sqrt(2)
    // (U x I) |Phi+> = [(u00 |0>_d + u10 |1>_d)|0>_r + (u01 |0>_d + u11 |1>_d)|1>_r] / sqrt(2)
    let bd = 1usize << q_data;
    let br = 1usize << q_ref;
    amps[0] = u[0][0] * inv_s2;
    amps[bd] = u[1][0] * inv_s2;
    amps[br] = u[0][1] * inv_s2;
    amps[bd | br] = u[1][1] * inv_s2;
    amps
}

/// Per-shot `1 - F_e` for Monte Carlo statistics/display, clamped at `0` against `~1e-16` round-off
/// (exact checks assert `|1 - F_e| < 1e-12` instead).
fn shot_infidelity(st: &LogicalState, ideal: &[Cx]) -> f64 {
    (1.0 - st.fidelity(ideal)).max(0.0)
}

fn bell_logical_state(n_qubits: usize, q_data: usize, q_ref: usize) -> LogicalState {
    let mut st = LogicalState::zero(n_qubits);
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    st.amps[0] = Cx::new(inv_s2, 0.0);
    st.amps[(1usize << q_data) | (1usize << q_ref)] = Cx::new(inv_s2, 0.0);
    st
}

// ============================================================================
// Section 5: Online Sliding-Window Execution Engine (Clifford+T & Adaptive RUS)
// ============================================================================

/// Live sliding-window state for one encoded logical block.
#[derive(Clone, Debug)]
struct BlockTrack {
    layout: usize,
    /// Current carried physical Pauli frame (`ns` bits) entering the NEXT gadget on this block.
    frame: BitMask,
    /// Buffered (not-yet-committed) previous segment.
    prev_kind: SegKind,
    prev_layout: usize,
    prev_raw_dets: BitMask,
    /// `m_last` of the segment BEFORE `prev` (in `prev`'s input basis), for
    /// `WindowDem::transform_detectors_with_prior`.
    prev_prior_frame: BitMask,
    /// Local detector flips inside `prev` handed off when committing the segment before `prev`.
    prev_carried_dets: Vec<usize>,
    /// Whether an `H` gadget has been applied since `prev` (not yet flushed into the next segment).
    pending_h: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct ShotTimings {
    xdem_ns: u128,
    mwpm_ns: u128,
    t_gates: usize,
    s_gates: usize,
    h_gates: usize,
    adaptive_s: usize,
}

/// Optional deterministic fault schedule for exhaustive fault-tolerance testing:
/// maps `(gadget_call_index)` -> explicit core line ids (`>= n_in`) to fire instead of sampling.
#[derive(Clone, Debug, Default)]
struct FaultSchedule {
    /// If `Some`, replace random sampling with deterministic fault injection.
    inject: Option<HashMap<usize, Vec<usize>>>,
    /// Optional forced measurement outcomes for adaptive branch coverage (`measure_idx -> bit`).
    force_meas: HashMap<usize, bool>,
}

fn apply_gadget_maybe_injected(
    gad: &mut OpenPortGadget,
    state: &mut LogicalState,
    qubits: &[usize],
    frame: &BitMask,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
    call_idx: &mut usize,
) -> xtim_rs::open_port::OutcomeKey {
    let idx = *call_idx;
    *call_idx += 1;
    if let Some(map) = &sched.inject {
        let mut ids = Vec::new();
        if !frame.is_zero() {
            gad.model.input_ids_into(frame, &mut ids).unwrap();
        }
        if let Some(extra) = map.get(&idx) {
            ids.extend_from_slice(extra);
        }
        ids.sort_unstable();
        let mut scratch = ShotScratch::for_model(&gad.model);
        let (key, _) = gad
            .apply_lines_with_scratch(state, qubits, &ids, rng, &mut scratch)
            .unwrap();
        key
    } else {
        gad.apply_fast(state, qubits, frame, rng).unwrap().0
    }
}

/// Run one single-block segment (`Qec`, `QecClose`, `Ttele`, `Stele`, or `MeasZ`) on logical qubit
/// `q_data` (with optional teleported resource qubit `q_res`), advancing the online overlapping
/// sliding-window MWPM decoder and returning the decoded `M_Z(q_res)` (or `M_Z(q_data)` for `MeasZ`)
/// bit when applicable.
#[allow(clippy::too_many_arguments)]
fn step_single_block_segment(
    lib: &mut SurfaceGadgetLib,
    trk: &mut BlockTrack,
    state: &mut LogicalState,
    q_data: usize,
    q_res: usize,
    cur_kind: SegKind,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
    call_idx: &mut usize,
    meas_idx: &mut usize,
    timings: &mut ShotTimings,
) -> Option<bool> {
    let ns = lib.ns;
    let d = lib.d;
    let cur_layout = trk.layout;
    let is_tele = matches!(cur_kind, SegKind::Ttele | SegKind::Stele);
    let q_arr = [q_data, q_res];
    let qubits: &[usize] = if is_tele { &q_arr[..] } else { &q_arr[..1] };

    // 1) Sample / execute the `xdem 2` gadget.
    let t_x = Instant::now();
    let key = {
        let gad = match cur_kind {
            SegKind::Qec => &mut lib.qec[cur_layout],
            SegKind::QecClose => &mut lib.qec_close[cur_layout],
            SegKind::Ttele => &mut lib.t_tele[cur_layout],
            SegKind::Stele => &mut lib.s_tele[cur_layout],
            SegKind::MeasZ => lib.meas_z1.as_mut().unwrap(),
            _ => unreachable!(),
        };
        apply_gadget_maybe_injected(gad, state, qubits, &trk.frame, rng, sched, call_idx)
    };
    timings.xdem_ns += t_x.elapsed().as_nanos();

    // Carry block 0's output syndrome into the next gadget's input frame.
    trk.frame = key.syndrome.slice_bits(0, ns);

    // 2) Direct-indexed fetch of cached `WindowMwpmSet` and zero-allocation online decode!
    let wkey = WinKey {
        prev: trk.prev_kind,
        prev_layout: trk.prev_layout,
        has_h: trk.pending_h,
        cur: cur_kind,
    };
    let slot = lib.ensure_window(wkey);
    let t_d = Instant::now();
    let win = lib.win_slots[slot].as_ref().unwrap();
    let sc = &mut lib.scratch;

    let prev_blk_off = match trk.prev_kind {
        SegKind::CxBlk(1) => d * ns,
        _ => 0,
    };
    let zero_mask = BitMask::ZERO;
    if trk.pending_h {
        win.extract_defects_into(
            &[&trk.prev_raw_dets, &zero_mask, &key.detectors],
            &trk.prev_prior_frame,
            &trk.prev_carried_dets,
            prev_blk_off,
            &mut sc.win,
        )
        .unwrap();
    } else {
        win.extract_defects_into(
            &[&trk.prev_raw_dets, &key.detectors],
            &trk.prev_prior_frame,
            &trk.prev_carried_dets,
            prev_blk_off,
            &mut sc.win,
        )
        .unwrap();
    }

    sc.next_carried.clear();
    sc.comp_tmp.clear();
    let (ox_lx, _) = win
        .decode_subgraph(0, &mut sc.win, &mut sc.next_carried, &mut sc.comp_tmp)
        .unwrap();
    sc.comp_tmp.clear();
    let (_, oz_lz) = win
        .decode_subgraph(1, &mut sc.win, &mut sc.next_carried, &mut sc.comp_tmp)
        .unwrap();
    xor_reduce_usize(&mut sc.next_carried);

    // Apply committed logical Pauli correction on `q_data`.
    let corr_z0 = (ox_lx & 1) != 0;
    let corr_x0 = (oz_lz & 1) != 0;
    if corr_x0 || corr_z0 {
        let p = LPauli::hermitian(u64::from(corr_x0), u64::from(corr_z0));
        p.apply(&mut state.amps, &[q_data]);
    }

    // If teleportation (`T_tele`/`S_tele`), feed-forward cross-seam companions into `blk1_z` and
    // decode block 1's `Z`-graph completely for `M_Z(q_res)`.
    let meas_bit = if is_tele {
        win.feed_forward_companions(&mut sc.comp_tmp, &mut sc.win);
        sc.carried_tmp.clear();
        sc.comp_tmp.clear();
        let (_, ob1_lz) = win
            .decode_subgraph(2, &mut sc.win, &mut sc.carried_tmp, &mut sc.comp_tmp)
            .unwrap();
        let corr_x1 = (((oz_lz ^ ob1_lz) >> 1) & 1) != 0;
        timings.mwpm_ns += t_d.elapsed().as_nanos();

        if corr_x1 {
            LPauli::hermitian(1, 0).apply(&mut state.amps, &[q_res]);
        }
        let m_idx = *meas_idx;
        *meas_idx += 1;
        let bit = if let Some(&forced) = sched.force_meas.get(&m_idx) {
            let p_res = state.project(q_res, xtim_rs::open_port::Basis::Z, forced);
            assert!(p_res > 1e-12, "forced measurement {forced} at {m_idx} has zero prob");
            forced
        } else {
            state.measure(q_res, xtim_rs::open_port::Basis::Z, rng)
        };
        if bit {
            LPauli::hermitian(1, 0).apply(&mut state.amps, &[q_res]); // reset `q_res` to |0>
        }
        Some(bit)
    } else if cur_kind == SegKind::MeasZ {
        timings.mwpm_ns += t_d.elapsed().as_nanos();
        let m_idx = *meas_idx;
        *meas_idx += 1;
        let bit = if let Some(&forced) = sched.force_meas.get(&m_idx) {
            let p_res = state.project(q_data, xtim_rs::open_port::Basis::Z, forced);
            assert!(p_res > 1e-12, "forced MeasZ {forced} at {m_idx} has zero prob");
            forced
        } else {
            state.measure(q_data, xtim_rs::open_port::Basis::Z, rng)
        };
        if bit {
            LPauli::hermitian(1, 0).apply(&mut state.amps, &[q_data]); // reset to |0>
        }
        Some(bit)
    } else {
        timings.mwpm_ns += t_d.elapsed().as_nanos();
        None
    };

    // Advance sliding-window buffer to `cur_kind` (reusing carried Vec via `swap`, zero alloc!).
    let prev_blk_idx = match trk.prev_kind {
        SegKind::CxBlk(1) => 1,
        _ => 0,
    };
    let m_last_prev = lib.last_round_parity(&trk.prev_raw_dets, prev_blk_idx);
    let next_prior = if trk.pending_h {
        lib.swap_xz_frame(&m_last_prev)
    } else {
        m_last_prev
    };

    trk.prev_kind = cur_kind;
    trk.prev_layout = cur_layout;
    trk.prev_raw_dets = key.detectors;
    trk.prev_prior_frame = next_prior;
    std::mem::swap(&mut trk.prev_carried_dets, &mut lib.scratch.next_carried);
    trk.pending_h = false;

    meas_bit
}

/// Apply transversal `H` on `q_data` (0 detectors, layout flips `0 <-> 1`).
#[allow(clippy::too_many_arguments)]
fn step_single_block_h(
    lib: &mut SurfaceGadgetLib,
    trk: &mut BlockTrack,
    state: &mut LogicalState,
    q_data: usize,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
    call_idx: &mut usize,
    timings: &mut ShotTimings,
) {
    // If two `H`s ever occurred back-to-back without an intervening measuring step, flush a QEC
    // round so `pending_h` stays a single boolean (normal-form words never have `HH`).
    if trk.pending_h {
        step_single_block_segment(
            lib, trk, state, q_data, 0, SegKind::Qec, rng, sched, call_idx, &mut 0, timings,
        );
    }
    let t_x = Instant::now();
    let gad = &mut lib.h[trk.layout];
    let key = apply_gadget_maybe_injected(gad, state, &[q_data], &trk.frame, rng, sched, call_idx);
    timings.xdem_ns += t_x.elapsed().as_nanos();
    timings.h_gates += 1;
    trk.frame = key.syndrome;
    trk.layout = 1 - trk.layout;
    trk.pending_h = true;
}

/// Execute logical `S` on `q_data` via `S_tele -> M_Z(q_res) -> [Z(q_data)]`.
#[allow(clippy::too_many_arguments)]
fn exec_logical_s(
    lib: &mut SurfaceGadgetLib,
    trk: &mut BlockTrack,
    state: &mut LogicalState,
    q_data: usize,
    q_res: usize,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
    call_idx: &mut usize,
    meas_idx: &mut usize,
    timings: &mut ShotTimings,
) {
    timings.s_gates += 1;
    let m = step_single_block_segment(
        lib, trk, state, q_data, q_res, SegKind::Stele, rng, sched, call_idx, meas_idx, timings,
    )
    .unwrap();
    if m {
        // Software Pauli-frame `Z` correction on `q_data`.
        LPauli::hermitian(0, 1).apply(&mut state.amps, &[q_data]);
    }
}

/// Execute logical `T` on `q_data` via `T_tele -> M_Z(q_res) -> [S_tele -> M_Z(q_res) -> [Z]]`.
#[allow(clippy::too_many_arguments)]
fn exec_logical_t(
    lib: &mut SurfaceGadgetLib,
    trk: &mut BlockTrack,
    state: &mut LogicalState,
    q_data: usize,
    q_res: usize,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
    call_idx: &mut usize,
    meas_idx: &mut usize,
    timings: &mut ShotTimings,
) {
    timings.t_gates += 1;
    let m = step_single_block_segment(
        lib, trk, state, q_data, q_res, SegKind::Ttele, rng, sched, call_idx, meas_idx, timings,
    )
    .unwrap();
    if m {
        timings.adaptive_s += 1;
        exec_logical_s(lib, trk, state, q_data, q_res, rng, sched, call_idx, meas_idx, timings);
    }
}

/// Execute one complete shot of a Clifford+T `{H, S, Z, T}` synthesis word on `q_data = 0`
/// (with `q_res = 1`, `q_ref = 2`, starting from `|Phi+>_{0, 2}`), returning `(final_state, timings, call_count)`.
fn run_clifford_t_shot(
    lib: &mut SurfaceGadgetLib,
    word: &str,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
) -> (LogicalState, ShotTimings, usize) {
    let mut state = bell_logical_state(3, 0, 2);
    let mut timings = ShotTimings::default();
    let mut call_idx = 0usize;
    let mut meas_idx = 0usize;

    // Initial QEC segment (`L0`, zero prior frame).
    let t_x = Instant::now();
    let init_key = {
        let gad = &mut lib.qec[0];
        apply_gadget_maybe_injected(gad, &mut state, &[0], &BitMask::ZERO, rng, sched, &mut call_idx)
    };
    timings.xdem_ns += t_x.elapsed().as_nanos();

    let mut trk = BlockTrack {
        layout: 0,
        frame: init_key.syndrome,
        prev_kind: SegKind::Qec,
        prev_layout: 0,
        prev_raw_dets: init_key.detectors,
        prev_prior_frame: BitMask::ZERO,
        prev_carried_dets: Vec::new(),
        pending_h: false,
    };

    for ch in word.chars() {
        match ch {
            'H' => step_single_block_h(lib, &mut trk, &mut state, 0, rng, sched, &mut call_idx, &mut timings),
            'Z' => LPauli::hermitian(0, 1).apply(&mut state.amps, &[0]),
            'S' => exec_logical_s(lib, &mut trk, &mut state, 0, 1, rng, sched, &mut call_idx, &mut meas_idx, &mut timings),
            'T' => exec_logical_t(lib, &mut trk, &mut state, 0, 1, rng, sched, &mut call_idx, &mut meas_idx, &mut timings),
            other => panic!("unexpected gate '{other}'"),
        }
    }

    // Trailing noisy QEC + noiseless closing codespace projection.
    step_single_block_segment(
        lib, &mut trk, &mut state, 0, 1, SegKind::Qec, rng, sched, &mut call_idx, &mut meas_idx, &mut timings,
    );
    step_single_block_segment(
        lib, &mut trk, &mut state, 0, 1, SegKind::QecClose, rng, sched, &mut call_idx, &mut meas_idx, &mut timings,
    );

    (state, timings, call_idx)
}

/// Execute correlated 2-block transversal `CX(q_d -> q_a)` (both in layout `L0`) with exact
/// 2-stage CSS feed-forward MWPM decoding across both blocks.
#[allow(clippy::too_many_arguments)]
fn step_two_block_cx(
    lib: &mut SurfaceGadgetLib,
    cx_cache: &mut HashMap<CxWinKey, TwoBlockCxWindowPair>,
    trk_d: &mut BlockTrack,
    trk_a: &mut BlockTrack,
    state: &mut LogicalState,
    q_d: usize,
    q_a: usize,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
    call_idx: &mut usize,
    timings: &mut ShotTimings,
) {
    assert_eq!(trk_d.layout, 0);
    assert_eq!(trk_a.layout, 0);
    assert!(!trk_d.pending_h && !trk_a.pending_h);
    let ns = lib.ns;
    let nx = lib.nx;
    let d = lib.d;

    // Combine block frames: `0..ns` = data `d`, `ns..2*ns` = ancilla `a`.
    let mut frame2 = trk_d.frame.clone();
    frame2.xor_shifted(&trk_a.frame, ns);

    let t_x = Instant::now();
    let key = {
        let gad = lib.cx_2blk.as_mut().unwrap();
        apply_gadget_maybe_injected(gad, state, &[q_d, q_a], &frame2, rng, sched, call_idx)
    };
    timings.xdem_ns += t_x.elapsed().as_nanos();

    trk_d.frame = key.syndrome.slice_bits(0, ns);
    trk_a.frame = key.syndrome.slice_bits(ns, ns);

    let cx_key = CxWinKey {
        prev_d: trk_d.prev_kind,
        prev_a: trk_a.prev_kind,
    };
    if !cx_cache.contains_key(&cx_key) {
        let ts = Instant::now();
        let wp = lib.build_cx_window_pair(cx_key);
        lib.win_setup_ms += ts.elapsed().as_secs_f64() * 1e3;
        cx_cache.insert(cx_key, wp);
    }

    let t_d = Instant::now();
    let wp = &cx_cache[&cx_key];

    let pd_blk = match trk_d.prev_kind {
        SegKind::CxBlk(1) => 1,
        _ => 0,
    };
    let pa_blk = match trk_a.prev_kind {
        SegKind::CxBlk(1) => 1,
        _ => 0,
    };
    let m_last_d = lib.last_round_parity(&trk_d.prev_raw_dets, pd_blk);
    let m_last_a = lib.last_round_parity(&trk_a.prev_raw_dets, pa_blk);

    let sc = &mut lib.scratch;
    wp.win_d
        .extract_defects_into(
            &[&trk_d.prev_raw_dets, &key.detectors],
            &trk_d.prev_prior_frame,
            &trk_d.prev_carried_dets,
            pd_blk * d * ns,
            &mut sc.win,
        )
        .unwrap();
    // `m_last_a`'s X-stabilizers (`0..nx`) enter `cx_2blk` block 0's round-0 X-detectors (`Z_a -> Z_d Z_a`).
    for i in m_last_a.iter_ones() {
        if i < nx {
            wp.win_d.toggle_global_detector(wp.cx_off_d + i, &mut sc.win);
        }
    }

    wp.win_a
        .extract_defects_into(
            &[&trk_a.prev_raw_dets, &key.detectors],
            &trk_a.prev_prior_frame,
            &trk_a.prev_carried_dets,
            pa_blk * d * ns,
            &mut sc.win_a,
        )
        .unwrap();
    // `m_last_d`'s Z-stabilizers (`nx..ns`) enter `cx_2blk` block 1's round-0 Z-detectors (`X_d -> X_d X_a`).
    for i in m_last_d.iter_ones() {
        if i >= nx && i < ns {
            wp.win_a
                .toggle_global_detector(wp.cx_off_a + d * ns + i, &mut sc.win_a);
        }
    }

    // Stage 1: decode `d_z` (win_d[0]) and `a_x` (win_a[0]).
    sc.next_carried.clear();
    sc.comp_tmp.clear();
    let (_, dz_lz) = wp
        .win_d
        .decode_subgraph(0, &mut sc.win, &mut sc.next_carried, &mut sc.comp_tmp)
        .unwrap();
    xor_reduce_usize(&mut sc.comp_tmp);

    sc.carried_tmp.clear();
    sc.ax_comps.clear();
    let (ax_lx, _) = wp
        .win_a
        .decode_subgraph(0, &mut sc.win_a, &mut sc.carried_tmp, &mut sc.ax_comps)
        .unwrap();
    xor_reduce_usize(&mut sc.ax_comps);

    // Feed-forward cross-seam companion flips across the two windows:
    for &cg in &sc.comp_tmp {
        let local_in_cx = cg - wp.cx_off_d;
        wp.win_a
            .toggle_global_detector(wp.cx_off_a + local_in_cx, &mut sc.win_a);
        sc.carried_tmp.push(local_in_cx - d * ns);
    }
    for &cg in &sc.ax_comps {
        let local_in_cx = cg - wp.cx_off_a;
        wp.win_d
            .toggle_global_detector(wp.cx_off_d + local_in_cx, &mut sc.win);
        sc.next_carried.push(local_in_cx);
    }

    // Stage 2: decode `a_z` (win_a[1]) and `d_x` (win_d[1]) with clean feed-forwarded defects.
    sc.comp_tmp.clear();
    let (_, az_lz) = wp
        .win_a
        .decode_subgraph(1, &mut sc.win_a, &mut sc.carried_tmp, &mut sc.comp_tmp)
        .unwrap();
    sc.comp_tmp.clear();
    let (dx_lx, _) = wp
        .win_d
        .decode_subgraph(1, &mut sc.win, &mut sc.next_carried, &mut sc.comp_tmp)
        .unwrap();

    let blx_tot = dx_lx ^ ax_lx;
    let blz_tot = dz_lz ^ az_lz;
    if (blx_tot | blz_tot) != 0 {
        LPauli::from_bell_flips(blx_tot, blz_tot).apply(&mut state.amps, &[q_d, q_a]);
    }
    xor_reduce_usize(&mut sc.next_carried);
    xor_reduce_usize(&mut sc.carried_tmp);
    timings.mwpm_ns += t_d.elapsed().as_nanos();

    let mut prior_cx_next = m_last_d;
    prior_cx_next.xor_shifted(&m_last_a, ns);

    trk_d.prev_kind = SegKind::CxBlk(0);
    trk_d.prev_layout = 0;
    trk_d.prev_raw_dets = key.detectors.clone();
    trk_d.prev_prior_frame = prior_cx_next.clone();
    std::mem::swap(&mut trk_d.prev_carried_dets, &mut sc.next_carried);
    trk_d.pending_h = false;

    trk_a.prev_kind = SegKind::CxBlk(1);
    trk_a.prev_layout = 0;
    trk_a.prev_raw_dets = key.detectors;
    trk_a.prev_prior_frame = prior_cx_next;
    std::mem::swap(&mut trk_a.prev_carried_dets, &mut sc.carried_tmp);
    trk_a.pending_h = false;
}

/// Exact RUS rotation angle `theta = arcsin(1 / 3)` of the 100% layout-consistent 2-T RUS circuit
/// `H_a -> T_a -> H_a -> S_a -> CX(d, a) -> T_a -> CX(d, a) -> H_a -> M_Z(a)`:
/// - `M_Z(a) == 0` (prob `3/4`): exact `R_z(arcsin(1/3))` on `d` (done!).
/// - `M_Z(a) == 1` (prob `1/4`): exact `S = R_z(pi/2)` on `d` (retry; undo `S^f` at the end!).
fn rus_target_angle() -> f64 {
    (1.0f64 / 3.0).asin()
}

/// Execute one complete shot of the adaptive 2-block RUS `R_z(arcsin(1/3))` synthesis loop on
/// 4-qubit `LogicalState` (`[q_data=0, q_anc=1, q_res=2, q_ref=3]`).
/// Returns `(final_state, attempts, succeeded, timings, call_count)`.
fn run_rus_shot(
    lib: &mut SurfaceGadgetLib,
    cx_cache: &mut HashMap<CxWinKey, TwoBlockCxWindowPair>,
    max_attempts: usize,
    rng: &mut ShotRng,
    sched: &FaultSchedule,
) -> (LogicalState, usize, bool, ShotTimings, usize) {
    let mut state = bell_logical_state(4, 0, 3);
    let mut timings = ShotTimings::default();
    let mut call_idx = 0usize;
    let mut meas_idx = 0usize;

    // Initial QEC on data block `d` (`q = 0`, `L0`).
    let t_x = Instant::now();
    let init_d = {
        let gad = &mut lib.qec[0];
        apply_gadget_maybe_injected(gad, &mut state, &[0], &BitMask::ZERO, rng, sched, &mut call_idx)
    };
    timings.xdem_ns += t_x.elapsed().as_nanos();
    let mut trk_d = BlockTrack {
        layout: 0,
        frame: init_d.syndrome,
        prev_kind: SegKind::Qec,
        prev_layout: 0,
        prev_raw_dets: init_d.detectors,
        prev_prior_frame: BitMask::ZERO,
        prev_carried_dets: Vec::new(),
        pending_h: false,
    };

    let mut attempts = 0usize;
    let mut failures = 0usize;
    let mut succeeded = false;

    for _ in 0..max_attempts {
        attempts += 1;
        // 1) Prepare fresh encoded `|0>_a` in `L0` (`q_anc = 1`).
        let t_i = Instant::now();
        let init_a = {
            let gad = lib.init0.as_mut().unwrap();
            apply_gadget_maybe_injected(gad, &mut state, &[1], &BitMask::ZERO, rng, sched, &mut call_idx)
        };
        timings.xdem_ns += t_i.elapsed().as_nanos();
        let mut trk_a = BlockTrack {
            layout: 0,
            frame: init_a.syndrome,
            prev_kind: SegKind::Init0,
            prev_layout: 0,
            prev_raw_dets: init_a.detectors,
            prev_prior_frame: BitMask::ZERO,
            prev_carried_dets: Vec::new(),
            pending_h: false,
        };

        // 2) `H_a (L0->L1) -> T_a (L1) -> H_a (L1->L0) -> S_a (L0)`
        step_single_block_h(lib, &mut trk_a, &mut state, 1, rng, sched, &mut call_idx, &mut timings);
        exec_logical_t(lib, &mut trk_a, &mut state, 1, 2, rng, sched, &mut call_idx, &mut meas_idx, &mut timings);
        step_single_block_h(lib, &mut trk_a, &mut state, 1, rng, sched, &mut call_idx, &mut timings);
        exec_logical_s(lib, &mut trk_a, &mut state, 1, 2, rng, sched, &mut call_idx, &mut meas_idx, &mut timings);

        // 3) `CX(d -> a)` (`L0, L0`)
        step_two_block_cx(
            lib, cx_cache, &mut trk_d, &mut trk_a, &mut state, 0, 1, rng, sched, &mut call_idx, &mut timings,
        );

        // 4) `T_a (L0)`
        exec_logical_t(lib, &mut trk_a, &mut state, 1, 2, rng, sched, &mut call_idx, &mut meas_idx, &mut timings);

        // 5) `CX(d -> a)` (`L0, L0`)
        step_two_block_cx(
            lib, cx_cache, &mut trk_d, &mut trk_a, &mut state, 0, 1, rng, sched, &mut call_idx, &mut timings,
        );

        // 6) `H_a (L0->L1) -> destructive M_Z(a) (L1)`
        step_single_block_h(lib, &mut trk_a, &mut state, 1, rng, sched, &mut call_idx, &mut timings);
        let m_anc = step_single_block_segment(
            lib, &mut trk_a, &mut state, 1, 2, SegKind::MeasZ, rng, sched, &mut call_idx, &mut meas_idx, &mut timings,
        )
        .unwrap();

        if !m_anc {
            succeeded = true;
            break;
        }
        failures += 1;
    }

    // Undo accumulated `S^{failures}` on `d` (`S^{-1} = S Z`, `S^{-2} = Z`, `S^{-3} = S`).
    match failures & 3 {
        0 => {}
        1 => {
            exec_logical_s(lib, &mut trk_d, &mut state, 0, 2, rng, sched, &mut call_idx, &mut meas_idx, &mut timings);
            LPauli::hermitian(0, 1).apply(&mut state.amps, &[0]);
        }
        2 => {
            LPauli::hermitian(0, 1).apply(&mut state.amps, &[0]);
        }
        3 => {
            exec_logical_s(lib, &mut trk_d, &mut state, 0, 2, rng, sched, &mut call_idx, &mut meas_idx, &mut timings);
        }
        _ => unreachable!(),
    }

    // Final QEC + noiseless closing codespace projection on `d`.
    step_single_block_segment(
        lib, &mut trk_d, &mut state, 0, 2, SegKind::Qec, rng, sched, &mut call_idx, &mut meas_idx, &mut timings,
    );
    step_single_block_segment(
        lib, &mut trk_d, &mut state, 0, 2, SegKind::QecClose, rng, sched, &mut call_idx, &mut meas_idx, &mut timings,
    );

    (state, attempts, succeeded, timings, call_idx)
}

// ============================================================================
// Test 1: Sparse Blossom Certification on Real d = 3, 5, 7, 9 Surface-Code DEMs
// ============================================================================

#[test]
fn sparse_blossom_surface_dem_windows_certified() {
    let mut rng = ShotRng::new(0xB105_5011);
    let mut sc = SparseMwpmScratch::default();
    let mut out_e = Vec::new();
    let mut n_certified = 0usize;

    // Certify Sparse Blossom by exact LP primal-dual optimality certificates (dual feasibility on
    // every edge + zero duality gap + exact defect parity) on real `Qec -> Ttele` surface-code
    // DEM windows across `d = 3, 5, 7, 9` (up to 720-vertex subgraphs and 80 defects).
    for &(d, p, max_m, shots) in &[
        (3usize, 3e-3, 12usize, 40usize),
        (5, 3e-3, 30, 40),
        (7, 3e-3, 60, 25),
        (9, 3e-3, 80, 15),
    ] {
        let mut lib = SurfaceGadgetLib::new(d, p, 0.0, 0xCAFE ^ d as u64);
        let wkey = WinKey {
            prev: SegKind::Qec,
            prev_layout: 0,
            has_h: false,
            cur: SegKind::Ttele,
        };
        let win = lib.get_or_build_window(wkey);
        let g = win.graph(1).unwrap();
        for s in 0..shots {
            let m = 1 + (s * max_m / shots).max(1);
            let m = m.min(g.n_verts());
            let mut defs = Vec::with_capacity(m);
            while defs.len() < m {
                let v = (rng.next_u64() as usize % g.n_verts()) as u32;
                if !defs.contains(&v) {
                    defs.push(v);
                }
            }
            let w = g.sparse().decode_edges(&defs, &mut sc, &mut out_e).unwrap();
            let mut parity = vec![false; g.n_verts()];
            let mut w_sum = 0u64;
            for &eid in &out_e {
                let (u, v, ew) = g.edge_info(eid);
                w_sum += ew as u64;
                parity[u as usize] ^= true;
                if v != BOUNDARY {
                    parity[v as usize] ^= true;
                }
            }
            assert_eq!(w_sum, w, "d={d} shot={s}: edge sum mismatch");
            let mut want = vec![false; g.n_verts()];
            for &v in &defs {
                want[v as usize] = true;
            }
            assert_eq!(parity, want, "d={d} shot={s}: parity mismatch");
            g.sparse().verify_last_dual_certificate(&defs, &sc, w);
            n_certified += 1;
        }
    }
    println!("Sparse Blossom LP-certified on {n_certified} real d=3,5,7,9 surface-code DEM shots");
}

/// `RotatedSurface` syndrome-extraction schedules (both layouts, `d = 3..=15`) are depth-4 parallel
/// (no data qubit twice per `CX` layer), measure every `X`/`Z` stabilizer pair consistently (even
/// number of shared qubits touched `X`-first), and orient every 4-body hook (`ord[2], ord[3]`)
/// perpendicular to the same-type logical (`L0`: `X_L` vertical, `Z_L` horizontal; `L1`: swapped).
#[test]
fn surface_code_cx_schedule_parallel_commuting_hook_safe() {
    for d in [3usize, 5, 7, 9, 11, 13, 15] {
        for layout in [0usize, 1] {
            let sc = RotatedSurface::new(d, layout);
            for step in 0..4 {
                let mut used = vec![false; sc.n_data()];
                for (_, ord) in &sc.plaquettes {
                    if let Some(q) = ord[step] {
                        assert!(!used[q], "d={d} L{layout}: data ({}, {}) reused in CX layer {step}", q / d, q % d);
                        used[q] = true;
                    }
                }
            }
            for (xa, (ax, oa)) in sc.plaquettes.iter().enumerate() {
                for (zb, (bx, ob)) in sc.plaquettes.iter().enumerate() {
                    if !*ax || *bx {
                        continue;
                    }
                    let mut x_first = 0;
                    for (sa, qa) in oa.iter().enumerate() {
                        if let Some(sb) = ob.iter().position(|qb| qb.is_some() && qb == qa) {
                            x_first += usize::from(sa < sb);
                        }
                    }
                    assert_eq!(x_first % 2, 0, "d={d} L{layout}: X plaq {xa} / Z plaq {zb} measured inconsistently");
                }
            }
            for (is_x, ord) in &sc.plaquettes {
                if let [Some(_), Some(_), Some(a), Some(b)] = *ord {
                    let same_row = a / d == b / d;
                    assert_eq!(same_row, *is_x == (layout == 0), "d={d} L{layout}: hook ({a}, {b}) parallel to logical");
                }
            }
        }
    }
}

// ============================================================================
// Test 2: Exact Noiseless Verification + Exhaustive Weight-1 FT (d=3) & Weight-2 FT (d=5)
// ============================================================================

#[test]
fn rot_synth_noiseless_and_exhaustive_weight1_ft_d3() {
    let target_rz = rz_unitary(PI / 5.0);

    // 2A: Verify exact noiseless `F_e` of all 7 Ross-Selinger `R_z(pi/5)` words through `xdem 2`.
    let mut lib_clean = SurfaceGadgetLib::new(3, 0.0, 0.0, 0x1001);
    let mut rng = ShotRng::new(0x2002);
    let no_faults = FaultSchedule::default();
    let mut prev_op_err = f64::INFINITY;
    println!("Ross-Selinger R_z(pi/5) noiseless verification:");
    for &(label, t_want, word) in RZ_PI_OVER_5_WORDS {
        assert_eq!(word.chars().filter(|&c| c == 'T').count(), t_want);
        let u_word = eval_word_unitary(word);
        let (op_err, fe_synth) = unitary_distance_and_fe(u_word, target_rz);
        assert!(op_err < prev_op_err, "{label}: op_err not strictly decreasing");
        prev_op_err = op_err;
        let ideal_word = ideal_choi_state(3, 0, 2, u_word);
        let ideal_rz = ideal_choi_state(3, 0, 2, target_rz);
        let (st, _, _) = run_clifford_t_shot(&mut lib_clean, word, &mut rng, &no_faults);
        let fe_vs_word = st.fidelity(&ideal_word);
        let fe_vs_rz = st.fidelity(&ideal_rz);
        assert!((1.0 - fe_vs_word).abs() < 1e-12, "{label}: noiseless word fidelity {fe_vs_word}");
        assert!((fe_vs_rz - fe_synth).abs() < 1e-12, "{label}: noiseless R_z fidelity {fe_vs_rz} vs {fe_synth}");
        println!(
            "  {label} | len={:3} | op_err={op_err:.3e} | 1-F_e(synth)={:.3e} | noiseless_err={:.2e}",
            word.len(),
            1.0 - fe_synth,
            (1.0 - fe_vs_word).abs()
        );
    }

    // 2B: Verify noiseless 2-block adaptive RUS for forced 0, 1, 2, 3 failures before success!
    lib_clean.enable_rus_gadgets(0x3003);
    let mut cx_clean = HashMap::new();
    let ideal_rus = ideal_choi_state(4, 0, 3, rz_unitary(rus_target_angle()));
    for f in 0..=3usize {
        // Each attempt has 4 measurements (T1, S1, T2, ancilla) when T measurements are forced to 0.
        let mut sched = FaultSchedule {
            inject: Some(HashMap::new()),
            force_meas: HashMap::new(),
        };
        let mut mi = 0usize;
        for att in 0..=f {
            sched.force_meas.insert(mi, false); mi += 1; // T1 -> 0
            sched.force_meas.insert(mi, false); mi += 1; // S1 -> 0
            sched.force_meas.insert(mi, false); mi += 1; // T2 -> 0
            sched.force_meas.insert(mi, att < f); mi += 1; // ancilla -> 1 for failures, 0 on final attempt
        }
        // If `f % 4` is 1 or 3, final `S` recovery has 1 more measurement -> force 0.
        if (f & 1) == 1 {
            sched.force_meas.insert(mi, false);
        }
        let (st, atts, ok, _, _) = run_rus_shot(&mut lib_clean, &mut cx_clean, f + 2, &mut rng, &sched);
        assert!(ok && atts == f + 1);
        let fe = st.fidelity(&ideal_rus);
        assert!((1.0 - fe).abs() < 1e-12, "noiseless RUS f={f}: 1-F_e={:.3e}", 1.0 - fe);
    }

    // 2C: EXHAUSTIVE weight-1 circuit-level fault injection at `d = 3` (`p_magic = 0`) on multi-gate
    // Clifford+T word `"HTHT"` under BOTH adaptive branches (`m = 0` and `m = 1` on every T/S)!
    let mut lib_d3 = SurfaceGadgetLib::new(3, 1e-3, 0.0, 0x4004);
    let test_word = "HTHT";
    let ideal_test = ideal_choi_state(3, 0, 2, eval_word_unitary(test_word));
    let mut total_w1_checked = 0usize;

    for branch_bit in [false, true] {
        let mut base_sched = FaultSchedule {
            inject: Some(HashMap::new()),
            force_meas: HashMap::new(),
        };
        for m in 0..16 {
            base_sched.force_meas.insert(m, branch_bit);
        }
        let (st0, _, n_calls) = run_clifford_t_shot(&mut lib_d3, test_word, &mut rng, &base_sched);
        assert!((1.0 - st0.fidelity(&ideal_test)).abs() < 1e-12);

        // Identify the gadget executed at each call index by re-walking `test_word` with `branch_bit`.
        let mut call_models: Vec<(usize, usize)> = Vec::new(); // (n_in, num_lines)
        let mut push_m = |m: &OpenPortModel| call_models.push((m.file.n_in, m.file.core.num_lines()));
        push_m(&lib_d3.qec[0].model);
        let mut lay = 0usize;
        for ch in test_word.chars() {
            match ch {
                'H' => {
                    push_m(&lib_d3.h[lay].model);
                    lay = 1 - lay;
                }
                'T' => {
                    push_m(&lib_d3.t_tele[lay].model);
                    if branch_bit {
                        push_m(&lib_d3.s_tele[lay].model);
                    }
                }
                'S' => push_m(&lib_d3.s_tele[lay].model),
                _ => {}
            }
        }
        push_m(&lib_d3.qec[lay].model);
        push_m(&lib_d3.qec_close[lay].model);
        assert_eq!(call_models.len(), n_calls);

        for (cidx, &(n_in, nl)) in call_models.iter().enumerate() {
            for line in n_in..nl {
                let mut sched = base_sched.clone();
                sched.inject.as_mut().unwrap().insert(cidx, vec![line]);
                let (st, _, _) = run_clifford_t_shot(&mut lib_d3, test_word, &mut rng, &sched);
                let infid = 1.0 - st.fidelity(&ideal_test);
                assert!(
                    infid.abs() < 1e-12,
                    "d=3 Clifford+T weight-1 failure! branch={branch_bit} call={cidx} line={line}: 1-F_e={infid:.3e}"
                );
                total_w1_checked += 1;
            }
        }
    }

    // 2D: EXHAUSTIVE weight-1 circuit-level fault injection at `d = 3` on every single-fault site of the
    // 2-block RUS chain under three adaptive branches:
    //   (a) 1 attempt, all `T/S` outcomes 0;
    //   (b) 1 attempt, all `T/S` outcomes 1: adaptive `S_a` after BOTH `T_a` (the second one sits
    //       between `CX_1` and `CX_2`, so `CX_2`'s `a`-window starts from `S_tele`);
    //   (c) failed attempt + successful retry + deferred `S^{-1}` recovery (`S_tele` + `Z`) on `d`.
    lib_d3.enable_rus_gadgets(0x5005);
    let mut cx_d3 = HashMap::new();
    // `(n_in, num_lines)` of every gadget call, in execution order.
    let rus_call_ranges = |lib: &SurfaceGadgetLib, attempts: usize, t_ones: bool, recover_s: bool| {
        let r = |m: &OpenPortModel| (m.file.n_in, m.file.core.num_lines());
        let mut v = vec![r(&lib.qec[0].model)];
        for _ in 0..attempts {
            v.push(r(&lib.init0.as_ref().unwrap().model));
            v.push(r(&lib.h[0].model));
            v.push(r(&lib.t_tele[1].model));
            if t_ones {
                v.push(r(&lib.s_tele[1].model));
            }
            v.push(r(&lib.h[1].model));
            v.push(r(&lib.s_tele[0].model));
            v.push(r(&lib.cx_2blk.as_ref().unwrap().model));
            v.push(r(&lib.t_tele[0].model));
            if t_ones {
                v.push(r(&lib.s_tele[0].model));
            }
            v.push(r(&lib.cx_2blk.as_ref().unwrap().model));
            v.push(r(&lib.h[0].model));
            v.push(r(&lib.meas_z1.as_ref().unwrap().model));
        }
        if recover_s {
            v.push(r(&lib.s_tele[0].model));
        }
        v.push(r(&lib.qec[0].model));
        v.push(r(&lib.qec_close[0].model));
        v
    };
    let rus_branches: [(&str, usize, bool, bool, Vec<bool>); 3] = [
        ("1 attempt, T/S=0", 1, false, false, vec![false; 4]),
        ("1 attempt, T/S=1", 1, true, false, vec![true, true, true, true, true, false]),
        ("retry + S^-1 recovery", 2, false, true, (0..9).map(|m| m == 3).collect()),
    ];
    let mut rus_w1_checked = 0usize;
    for (label, attempts, t_ones, recover_s, outcomes) in rus_branches {
        let base = FaultSchedule {
            inject: Some(HashMap::new()),
            force_meas: outcomes.into_iter().enumerate().collect(),
        };
        let ranges = rus_call_ranges(&lib_d3, attempts, t_ones, recover_s);
        let (st0, atts0, ok0, tm0, n_calls) = run_rus_shot(&mut lib_d3, &mut cx_d3, 3, &mut rng, &base);
        assert!(ok0 && atts0 == attempts && n_calls == ranges.len(), "{label}: call sequence mismatch");
        assert_eq!(tm0.adaptive_s, if t_ones { 2 * attempts } else { 0 }, "{label}");
        assert!((1.0 - st0.fidelity(&ideal_rus)).abs() < 1e-12, "{label}: fault-free shot");
        for (cidx, &(n_in, nl)) in ranges.iter().enumerate() {
            for line in n_in..nl {
                let mut sched = base.clone();
                sched.inject.as_mut().unwrap().insert(cidx, vec![line]);
                let (st, atts, ok, _, _) = run_rus_shot(&mut lib_d3, &mut cx_d3, 3, &mut rng, &sched);
                let infid = 1.0 - st.fidelity(&ideal_rus);
                assert!(
                    ok && atts == attempts && infid.abs() < 1e-12,
                    "d=3 RUS weight-1 failure ({label})! call={cidx} line={line}: ok={ok} atts={atts} 1-F_e={infid:.3e}"
                );
                rus_w1_checked += 1;
            }
        }
    }

    // 2E: Weight-1 and weight-2 fault tolerance spot-check at `d = 5` (`t = 2`, random fault pairs)!
    let mut lib_d5 = SurfaceGadgetLib::new(5, 1e-3, 0.0, 0x6006);
    let mut base_d5 = FaultSchedule {
        inject: Some(HashMap::new()),
        force_meas: HashMap::new(),
    };
    for m in 0..8 {
        base_d5.force_meas.insert(m, true); // exercise adaptive S_tele branch too!
    }
    let d5_word = "HT";
    let ideal_d5 = ideal_choi_state(3, 0, 2, eval_word_unitary(d5_word));
    let d5_ranges: Vec<(usize, usize)> = [
        &lib_d5.qec[0].model,
        &lib_d5.h[0].model,
        &lib_d5.t_tele[1].model,
        &lib_d5.s_tele[1].model,
        &lib_d5.qec[1].model,
        &lib_d5.qec_close[1].model,
    ]
    .iter()
    .map(|m| (m.file.n_in, m.file.core.num_lines()))
    .collect();
    // Collect all nonzero-probability `(call_idx, line)` pairs.
    let all_d5_sites: Vec<(usize, usize)> = d5_ranges
        .iter()
        .enumerate()
        .flat_map(|(c, &(lo, hi))| (lo..hi).map(move |l| (c, l)))
        .collect();
    // Exhaustive weight-1 at `d = 5` (adaptive `S_tele` branch) before the random weight-2 pairs.
    for &(c, l) in &all_d5_sites {
        let mut sched = base_d5.clone();
        sched.inject.as_mut().unwrap().insert(c, vec![l]);
        let (st, _, _) = run_clifford_t_shot(&mut lib_d5, d5_word, &mut rng, &sched);
        let infid = 1.0 - st.fidelity(&ideal_d5);
        assert!(infid.abs() < 1e-12, "d=5 weight-1 failure ({c}:{l}): 1-F_e={infid:.3e}");
    }
    let n_w2_trials = if is_release() { 400 } else { 80 };
    for trial in 0..n_w2_trials {
        let (c1, l1) = all_d5_sites[(rng.next_u64() as usize) % all_d5_sites.len()];
        let (c2, l2) = all_d5_sites[(rng.next_u64() as usize) % all_d5_sites.len()];
        let mut sched = base_d5.clone();
        let mp = sched.inject.as_mut().unwrap();
        mp.entry(c1).or_default().push(l1);
        if (c1, l1) != (c2, l2) {
            mp.entry(c2).or_default().push(l2);
        }
        let (st, _, _) = run_clifford_t_shot(&mut lib_d5, d5_word, &mut rng, &sched);
        let infid = 1.0 - st.fidelity(&ideal_d5);
        assert!(
            infid.abs() < 1e-12,
            "d=5 weight-2 failure on trial {trial} ({c1}:{l1}, {c2}:{l2}): 1-F_e={infid:.3e}"
        );
    }

    println!(
        "Exhaustive FT PASSED: d=3 Clifford+T {total_w1_checked}/{total_w1_checked} weight-1 (1-F_e<1e-12), \
         d=3 2-block RUS (3 adaptive branches) {rus_w1_checked}/{rus_w1_checked} weight-1 (1-F_e<1e-12), \
         d=5 {}/{} weight-1 + {n_w2_trials}/{n_w2_trials} weight-2 (1-F_e<1e-12)",
        all_d5_sites.len(),
        all_d5_sites.len()
    );
}

// ============================================================================
// Test 3: Distance Scaling (d = 3, 5, 7) & Magic-State Noise Floor (p_magic)
// ============================================================================

#[test]
fn rot_synth_distance_scaling_d3_d5_d7() {
    let (_, t_cnt, word) = RZ_PI_OVER_5_WORDS[3]; // T = 18 Ross-Selinger R_z(pi/5)
    let u_word = eval_word_unitary(word);
    let ideal_word = ideal_choi_state(3, 0, 2, u_word);
    let ideal_rz = ideal_choi_state(3, 0, 2, rz_unitary(PI / 5.0));

    let distances: &[usize] = if is_release() { &[3, 5, 7] } else { &[3, 5] };
    let p_grid: &[f64] = if is_release() { &[1e-3, 2e-3, 3e-3] } else { &[2e-3] };
    let shots = if is_release() { 1_000 } else { 40 };

    println!("\n=== Study 3A: Distance scaling on T={t_cnt} R_z(pi/5) (p_magic = 0, {shots} shots/pt) ===");
    println!(
        "{:>4} | {:>8} | {:>11} | {:>11} | {:>9} | {:>8}",
        "d", "p_phys", "1-F_e(word)", "1-F_e(Rz)", "err_shots", "ms/shot"
    );

    let mut infid_by_p: BTreeMap<u64, Vec<(usize, f64)>> = BTreeMap::new();
    for &p_phys in p_grid {
        for &d in distances {
            let mut lib = SurfaceGadgetLib::new(d, p_phys, 0.0, 0xA000 + (d as u64) * 97 + p_phys.to_bits());
            let mut rng = ShotRng::new(0xB000 + (d as u64) * 31 + p_phys.to_bits());
            let no_faults = FaultSchedule::default();

            let t0 = Instant::now();
            let mut sum_infid_w = 0.0;
            let mut sum_infid_rz = 0.0;
            let mut err_shots = 0usize;
            for _ in 0..shots {
                let (st, _, _) = run_clifford_t_shot(&mut lib, word, &mut rng, &no_faults);
                let iw = shot_infidelity(&st, &ideal_word);
                let irz = shot_infidelity(&st, &ideal_rz);
                sum_infid_w += iw;
                sum_infid_rz += irz;
                if iw > 1e-6 {
                    err_shots += 1;
                }
            }
            let ms_per_shot = t0.elapsed().as_secs_f64() * 1e3 / shots as f64;
            let mean_w = sum_infid_w / shots as f64;
            let mean_rz = sum_infid_rz / shots as f64;
            println!(
                "{d:4} | {p_phys:8.1e} | {mean_w:11.3e} | {mean_rz:11.3e} | {err_shots:5}/{shots:<3} | {ms_per_shot:8.3}"
            );
            infid_by_p.entry(p_phys.to_bits()).or_default().push((d, mean_w));
        }
    }

    // Verify exponential suppression with distance at `p_phys = 1e-3, 2e-3, 3e-3` in release (high shot count).
    if is_release() {
        for (&pb, rows) in &infid_by_p {
            let p = f64::from_bits(pb);
            if rows.len() >= 2 && rows[0].1 > 0.01 {
                assert!(
                    rows[1].1 < rows[0].1,
                    "p={p:.1e}: expected d={} infidelity ({:.3e}) < d={} ({:.3e})",
                    rows[1].0, rows[1].1, rows[0].0, rows[0].1
                );
            }
            if rows.len() >= 3 && rows[1].1 > 0.005 {
                assert!(
                    rows[2].1 < rows[1].1,
                    "p={p:.1e}: expected d={} infidelity ({:.3e}) < d={} ({:.3e})",
                    rows[2].0, rows[2].1, rows[1].0, rows[1].1
                );
            }
        }
    }

    // 3B: Compare magic-state factory noise regimes (`p_magic = 0`, distilled `35 p^3`, raw `p`) at `p_phys = 2e-3`.
    let p_phys = 2e-3;
    let magic_regimes = [
        ("ideal (0)", 0.0),
        ("distilled (35 p^3)", 35.0 * p_phys * p_phys * p_phys),
        ("raw (p)", p_phys),
    ];
    let shots_m = if is_release() { 600 } else { 30 };
    println!("\n=== Study 3B: Coherent magic-state noise floor on T={t_cnt} (p_phys = {p_phys:.1e}, {shots_m} shots/pt) ===");
    println!(
        "{:>18} | {:>4} | {:>11} | {:>11} | {:>11}",
        "magic regime", "d", "p_magic", "1-F_e(word)", "1-F_e(Rz)"
    );
    for &(label, p_magic) in &magic_regimes {
        for &d in distances {
            let mut lib = SurfaceGadgetLib::new(d, p_phys, p_magic, 0xC000 + d as u64 + p_magic.to_bits());
            let mut rng = ShotRng::new(0xD000 + d as u64 + p_magic.to_bits());
            let no_faults = FaultSchedule::default();
            if p_magic > 0.0 {
                assert_eq!(
                    lib.t_tele[0].model.file.port.directions.len(),
                    1,
                    "p_magic > 0 must produce rotating non-Pauli direction in T_tele"
                );
            }
            let mut sw = 0.0;
            let mut srz = 0.0;
            for _ in 0..shots_m {
                let (st, _, _) = run_clifford_t_shot(&mut lib, word, &mut rng, &no_faults);
                sw += shot_infidelity(&st, &ideal_word);
                srz += shot_infidelity(&st, &ideal_rz);
            }
            println!(
                "{label:>18} | {d:4} | {p_magic:11.2e} | {:11.3e} | {:11.3e}",
                sw / shots_m as f64,
                srz / shots_m as f64
            );
        }
    }
}

/// Study 3B's magic-state noise is simulated EXACTLY (coherently), not Pauli-twirled.
///
/// With `p_phys = 0`, the `T_tele` resource sees `DEP1(p) -> T -> DEP1(p)` on `|+>`, and `xdem 2`
/// compiles the pre-`T` `X`/`Y` components into rotating (non-Pauli) lines. Exactly, pre-`T` `X`
/// acts trivially on `|+>` (`F_e = 1`) and pre-`T` `Y` acts as `Z` (`F_e = 0`), whereas their Pauli
/// twirls would give `F_e = 1/2` each. The mean `1 - F_e = 4p/3 - 8p^2/9` is twirl-invariant here,
/// so we enumerate every subset of fired lines and both `M_Z` outcomes (each `1/2` on a Bell input)
/// and assert the exact per-shot distribution: resource `Z` (`F_e = 0`) with probability
/// `p - 8p^2/9`, resource `X`/`Y` (wrong `S^{±1}`, `F_e = 1/2`) with probability `2p/3`.
#[test]
fn magic_state_noise_is_exact_coherent_non_pauli() {
    let word = "T";
    let ideal = ideal_choi_state(3, 0, 2, eval_word_unitary(word));
    for p in [0.05f64, 0.2] {
        let mut lib = SurfaceGadgetLib::new(3, 0.0, p, 0x3B3B);
        let (lines, rotating) = {
            let model = &lib.t_tele[0].model;
            assert_eq!(model.file.port.directions.len(), 1, "p_magic > 0 must rotate one direction");
            let lines: Vec<(usize, f64)> = (model.file.n_in..model.file.core.num_lines())
                .map(|i| (i, model.file.core.p[i]))
                .filter(|&(_, pi)| pi > 0.0)
                .collect();
            let table = model.single_fault_table(false).unwrap();
            let rotating: Vec<usize> = table.into_iter().filter(|b| b.is_rotating).map(|b| b.line).collect();
            (lines, rotating)
        };
        assert!(lines.len() <= 10, "unexpected magic-state line count {}", lines.len());
        // Exact `1 - F_e` of one fault-free-decoded shot with fired `ids` and forced `T` outcome `m1`.
        let mut infid = |ids: &[usize], m1: bool| -> f64 {
            let sched = FaultSchedule {
                inject: Some(HashMap::from([(1, ids.to_vec())])),
                force_meas: HashMap::from([(0, m1), (1, false)]),
            };
            let (st, _, _) = run_clifford_t_shot(&mut lib, word, &mut ShotRng::new(1), &sched);
            1.0 - st.fidelity(&ideal)
        };
        let mut rot_inf: Vec<f64> = rotating
            .iter()
            .flat_map(|&l| [false, true].map(|m1| (l, m1)))
            .map(|(l, m1)| infid(&[l], m1))
            .collect();
        rot_inf.sort_by(f64::total_cmp);
        assert!(
            rot_inf.len() == 4 && rot_inf[..2].iter().all(|x| x.abs() < 1e-12) && rot_inf[2..].iter().all(|x| (x - 1.0).abs() < 1e-12),
            "p={p}: rotating pre-T X/Y lines must act coherently (1 - F_e = 0 and 1), got {rot_inf:?}"
        );
        let (mut p_half, mut p_one, mut mean) = (0.0, 0.0, 0.0);
        for sub in 0usize..(1 << lines.len()) {
            let mut prob = 0.5;
            let mut ids = Vec::new();
            for (k, &(id, pk)) in lines.iter().enumerate() {
                if sub >> k & 1 == 1 {
                    prob *= pk;
                    ids.push(id);
                } else {
                    prob *= 1.0 - pk;
                }
            }
            for m1 in [false, true] {
                let x = infid(&ids, m1);
                if (x - 0.5).abs() < 1e-12 {
                    p_half += prob;
                } else if (x - 1.0).abs() < 1e-12 {
                    p_one += prob;
                } else {
                    assert!(x.abs() < 1e-12, "p={p}: lines {ids:?} m1={m1}: 1-F_e={x} not in {{0, 1/2, 1}}");
                }
                mean += prob * x;
            }
        }
        let (want_half, want_one) = (2.0 * p / 3.0, p - 8.0 * p * p / 9.0);
        assert!((p_half - want_half).abs() < 1e-12, "p={p}: P(1-F_e=1/2)={p_half} vs exact {want_half}");
        assert!((p_one - want_one).abs() < 1e-12, "p={p}: P(1-F_e=1)={p_one} vs exact {want_one}");
        assert!((mean - (want_one + 0.5 * want_half)).abs() < 1e-12, "p={p}: mean 1-F_e={mean}");
    }
}

// ============================================================================
// Test 4: Accuracy vs T-Count FTQC Tradeoff Curve for R_z(pi / 5)
// ============================================================================

#[test]
fn rot_synth_accuracy_vs_tcount_tradeoff() {
    let target_rz = rz_unitary(PI / 5.0);
    let ideal_rz = ideal_choi_state(3, 0, 2, target_rz);
    let regimes: &[(usize, f64)] = if is_release() {
        &[(3, 2e-3), (5, 2e-3), (7, 2e-3), (7, 1e-3)]
    } else {
        &[(3, 2e-3)]
    };
    let shots = if is_release() { 500 } else { 25 };

    println!(
        "\n=== Study 4: End-to-end R_z(pi/5) accuracy vs T-count (distilled p_magic = 35 p^3, {shots} shots/pt) ==="
    );
    println!(
        "{:>4} | {:>7} | {:>4} | {:>11} | {:>11} | {:>11} | {:>9}",
        "d", "p_phys", "T", "1-F_e(syn)", "1-F_e(log)", "1-F_e(tot)", "ms/shot"
    );

    for &(d, p_phys) in regimes {
        let p_magic = 35.0 * p_phys * p_phys * p_phys;
        let mut lib = SurfaceGadgetLib::new(d, p_phys, p_magic, 0xE000 + d as u64 + p_phys.to_bits());
        let mut rng = ShotRng::new(0xF000 + d as u64 + p_phys.to_bits());
        let no_faults = FaultSchedule::default();
        let mut best_t = 0usize;
        let mut best_tot = f64::INFINITY;
        let mut first_tot = 0.0;

        for (idx, &(_label, t_cnt, word)) in RZ_PI_OVER_5_WORDS.iter().enumerate() {
            let u_word = eval_word_unitary(word);
            let (_, fe_syn) = unitary_distance_and_fe(u_word, target_rz);
            let ideal_word = ideal_choi_state(3, 0, 2, u_word);

            let t0 = Instant::now();
            let mut sum_log = 0.0;
            let mut sum_tot = 0.0;
            for _ in 0..shots {
                let (st, _, _) = run_clifford_t_shot(&mut lib, word, &mut rng, &no_faults);
                sum_log += shot_infidelity(&st, &ideal_word);
                sum_tot += shot_infidelity(&st, &ideal_rz);
            }
            let ms = t0.elapsed().as_secs_f64() * 1e3 / shots as f64;
            let inf_syn = 1.0 - fe_syn;
            let inf_log = sum_log / shots as f64;
            let inf_tot = sum_tot / shots as f64;
            if idx == 0 {
                first_tot = inf_tot;
            }
            if inf_tot < best_tot {
                best_tot = inf_tot;
                best_t = t_cnt;
            }
            println!("{d:4} | {p_phys:7.1e} | {t_cnt:4} | {inf_syn:11.3e} | {inf_log:11.3e} | {inf_tot:11.3e} | {ms:9.3}");
        }
        println!("  -> Optimal synthesis depth at d={d}, p={p_phys:.1e}: T* = {best_t} (total 1-F_e = {best_tot:.3e})");
        assert!(best_tot < first_tot, "deeper synthesis must beat coarse T=5 word");
    }
}

// ============================================================================
// Test 5: Fault-Tolerant Adaptive 2-Block RUS R_z(arcsin(1/3)) at d = 3, 5, 7
// ============================================================================

#[test]
fn rot_synth_adaptive_rus_encoded_d3_d5_d7() {
    let theta = rus_target_angle();
    let ideal_rus = ideal_choi_state(4, 0, 3, rz_unitary(theta));
    let p_phys = 2e-3;
    let p_magic = 35.0 * p_phys * p_phys * p_phys;
    let distances: &[usize] = if is_release() { &[3, 5, 7] } else { &[3, 5] };
    let shots = if is_release() { 500 } else { 25 };

    println!(
        "\n=== Study 5: Adaptive 2-block RUS R_z(arcsin(1/3)) (p_phys={p_phys:.1e}, p_magic={p_magic:.1e}, {shots} shots/pt) ==="
    );
    println!(
        "{:>4} | {:>10} | {:>8} | {:>11} | {:>9} | {:>8}",
        "d", "p_succ(1)", "avg_att", "1-F_e(RUS)", "err_shots", "ms/shot"
    );

    let mut infids = Vec::new();
    for &d in distances {
        let mut lib = SurfaceGadgetLib::new(d, p_phys, p_magic, 0x5500 + d as u64);
        lib.enable_rus_gadgets(0x5600 + d as u64);
        let mut cx_cache = HashMap::new();
        let mut rng = ShotRng::new(0x5700 + d as u64);
        let no_faults = FaultSchedule::default();

        let t0 = Instant::now();
        let mut first_succ = 0usize;
        let mut tot_atts = 0usize;
        let mut sum_inf = 0.0;
        let mut err_shots = 0usize;
        for _ in 0..shots {
            let (st, atts, ok, _, _) = run_rus_shot(&mut lib, &mut cx_cache, 12, &mut rng, &no_faults);
            assert!(ok, "RUS should succeed within 12 attempts (fail prob 4^-12 ~ 6e-8)");
            if atts == 1 {
                first_succ += 1;
            }
            tot_atts += atts;
            let inf = shot_infidelity(&st, &ideal_rus);
            sum_inf += inf;
            if inf > 1e-6 {
                err_shots += 1;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / shots as f64;
        let p1 = first_succ as f64 / shots as f64;
        let avg_att = tot_atts as f64 / shots as f64;
        let mean_inf = sum_inf / shots as f64;
        println!("{d:4} | {p1:10.3} | {avg_att:8.3} | {mean_inf:11.3e} | {err_shots:5}/{shots:<3} | {ms:8.3}");
        if is_release() {
            assert!((p1 - 0.75).abs() < 0.08, "d={d}: empirical p_succ={p1:.3} far from 0.75");
            assert!((avg_att - 4.0 / 3.0).abs() < 0.25, "d={d}: avg_att={avg_att:.3} far from 1.333");
        }
        infids.push((d, mean_inf));
    }
    if is_release() && infids.len() >= 3 {
        assert!(
            infids[1].1 < infids[0].1 && infids[2].1 < infids[1].1,
            "RUS distance scaling failed: {infids:?}"
        );
    }
}

// ============================================================================
// Test 6: End-to-End Throughput Breakdown (xdem 2 Sampling vs MWPM Decoding)
// ============================================================================

#[test]
fn rot_synth_throughput_xdem_vs_decoder() {
    let distances: &[usize] = if is_release() { &[3, 5, 7] } else { &[3, 5] };
    let p_phys = 1e-3;
    let p_magic = 35.0 * p_phys * p_phys * p_phys;
    let words = [RZ_PI_OVER_5_WORDS[3], RZ_PI_OVER_5_WORDS[6]]; // T=18 and T=50
    let shots = if is_release() { 500 } else { 20 };

    println!(
        "\n=== Study 6: End-to-end throughput breakdown (p_phys={p_phys:.1e}, p_magic={p_magic:.1e}, {shots} shots) ==="
    );
    println!(
        "{:>4} | {:>4} | {:>9} | {:>9} | {:>10} | {:>10} | {:>9} | {:>10}",
        "d", "T", "comp(ms)", "wset(ms)", "xdem(us)", "mwpm(us)", "xdem(%)", "xdem/gate"
    );

    for &d in distances {
        let mut lib = SurfaceGadgetLib::new(d, p_phys, p_magic, 0x9000 + d as u64);
        let mut rng = ShotRng::new(0x9100 + d as u64);
        let no_faults = FaultSchedule::default();

        // Warm up window cache before timing steady-state shots.
        for &(_lbl, _t, word) in &words {
            let _ = run_clifford_t_shot(&mut lib, word, &mut rng, &no_faults);
        }

        for &(_lbl, t_cnt, word) in &words {
            let mut tot_x = 0u128;
            let mut tot_m = 0u128;
            let mut tot_gates = 0usize;
            for _ in 0..shots {
                let (_st, tm, calls) = run_clifford_t_shot(&mut lib, word, &mut rng, &no_faults);
                tot_x += tm.xdem_ns;
                tot_m += tm.mwpm_ns;
                tot_gates += calls;
            }
            let x_us = tot_x as f64 / (shots as f64 * 1e3);
            let m_us = tot_m as f64 / (shots as f64 * 1e3);
            let pct = 100.0 * x_us / (x_us + m_us).max(1e-9);
            let x_per_gate_ns = tot_x as f64 / tot_gates as f64;
            println!(
                "{d:4} | {t_cnt:4} | {:9.1} | {:9.1} | {x_us:10.1} | {m_us:10.1} | {pct:8.1}% | {x_per_gate_ns:8.0}ns",
                lib.compile_ms, lib.win_setup_ms
            );
        }
    }
}


// ============================================================================
// Test 7: High-Distance End-to-End Rotation Synthesis (d = 9, 11)
// ============================================================================

#[test]
fn rot_synth_high_distance_d9_d11() {
    let target_rz = rz_unitary(PI / 5.0);
    let (_lbl18, _t18, word18) = RZ_PI_OVER_5_WORDS[3]; // T=18 (49 gates)
    let (_lbl50, _t50, word50) = RZ_PI_OVER_5_WORDS[6]; // T=50 (128 gates)
    let u18 = eval_word_unitary(word18);
    let u50 = eval_word_unitary(word50);
    let ideal18 = ideal_choi_state(3, 0, 2, u18);
    let ideal50 = ideal_choi_state(3, 0, 2, u50);
    let ideal_rz = ideal_choi_state(3, 0, 2, target_rz);
    let no_faults = FaultSchedule::default();

    // 1) Exact noiseless verification at d = 9 (and d = 11 in release).
    let ds_clean: &[usize] = if is_release() { &[9, 11] } else { &[9] };
    for &d in ds_clean {
        let mut lib = SurfaceGadgetLib::new(d, 0.0, 0.0, 0xD900 + d as u64);
        let mut rng = ShotRng::new(0xD910 + d as u64);
        let (st18, _, _) = run_clifford_t_shot(&mut lib, word18, &mut rng, &no_faults);
        let err18 = (1.0 - st18.fidelity(&ideal18)).abs();
        assert!(err18 < 1e-12, "d={d} T=18 noiseless err {err18}");
        if is_release() {
            let (st50, _, _) = run_clifford_t_shot(&mut lib, word50, &mut rng, &no_faults);
            let err50 = (1.0 - st50.fidelity(&ideal50)).abs();
            assert!(err50 < 1e-12, "d={d} T=50 noiseless err {err50}");
        }
    }

    // 2) Noisy high-distance scaling & throughput breakdown (d = 9, 11 at p = 2e-3 & 3e-3).
    let configs: &[(usize, f64, usize)] = if is_release() {
        &[(9, 2e-3, 100), (9, 3e-3, 100), (11, 2e-3, 50), (11, 3e-3, 50)]
    } else {
        &[(9, 2e-3, 4)]
    };
    println!("\n=== Study 7: High-distance end-to-end R_z(pi/5) (T=18 & T=50, Sparse Blossom) ===");
    println!("   d |  p_phys |    T | comp(ms) | wset(ms) |  xdem(us) |  mwpm(us) | 1-F_e(word) |  1-F_e(Rz) | err_shots");
    for &(d, p, shots) in configs {
        let mut lib = SurfaceGadgetLib::new(d, p, 0.0, 0xD920 + (d as u64) * 17 + (p * 1e6) as u64);
        let mut rng = ShotRng::new(0xD930 + d as u64);
        // Warm up window cache.
        let _ = run_clifford_t_shot(&mut lib, word18, &mut rng, &no_faults);
        let _ = run_clifford_t_shot(&mut lib, word50, &mut rng, &no_faults);

        for &(t_cnt, word, ref ideal_w) in &[(18usize, word18, &ideal18), (50usize, word50, &ideal50)] {
            if !is_release() && t_cnt == 50 {
                continue;
            }
            let mut sum_w = 0.0;
            let mut sum_rz = 0.0;
            let mut err_shots = 0usize;
            let mut tot_x = 0u128;
            let mut tot_m = 0u128;
            for _ in 0..shots {
                let (st, tm, _) = run_clifford_t_shot(&mut lib, word, &mut rng, &no_faults);
                let iw = shot_infidelity(&st, ideal_w);
                sum_w += iw;
                sum_rz += shot_infidelity(&st, &ideal_rz);
                if iw > 1e-6 {
                    err_shots += 1;
                }
                tot_x += tm.xdem_ns;
                tot_m += tm.mwpm_ns;
            }
            let x_us = tot_x as f64 / (shots as f64 * 1e3);
            let m_us = tot_m as f64 / (shots as f64 * 1e3);
            println!(
                "{d:4} | {p:7.1e} | {t_cnt:4} | {:8.1} | {:8.1} | {x_us:9.1} | {m_us:9.1} | {:11.3e} | {:10.3e} | {:4}/{shots}",
                lib.compile_ms,
                lib.win_setup_ms,
                sum_w / shots as f64,
                sum_rz / shots as f64,
                err_shots
            );
        }
    }
}
