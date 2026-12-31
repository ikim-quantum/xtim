//! Purely algebraic `stim -> xdem` compiler (zero bare state).
//!
//! Handles Stim + `{T, T_DAG, CS, CS_DAG, CCZ, CH, TPP, TPP_DAG}` and classical Pauli feedback
//! (`CX/CY/CZ/XCZ/YCZ rec[-k] q`) using only Clifford conjugation, hybrid sparse/dense backward
//! sweeps, exact GF(2) canonical coordinates, and algebraic Z4 Gaussian-sum determinism checks.
//! `CH(c, t)` is decomposed directly into `(W T W†) CZ(c, t) (W T† W†)` (`W = S H`).

use std::collections::BTreeMap;
use std::sync::OnceLock;

use crate::bits::{highest, words_for, Bits};
use crate::error::{Result, XtimError};
use crate::pauli::{Pauli, PauliBasis};
use crate::stim::{
    coherentize_feedback_cow, corr_outcome_probs, defer_measurements, parse_stim_circuit,
    pauli_code_basis, pc2_first_code, pc2_second_code, Circuit, GateKind,
    InstrKind, InstrOrigin, NoiseChannel, ParsedStim,
};
use crate::xdem::{
    emit_with_comment, format_g17, push_g17, push_g19, push_u32, Axis, Rot, XdemFile,
};

const SWEEP_DENSE_RATIO: usize = 8;
const SWEEP_ROW_LIST_DIV: usize = 4;
const SWEEP_ROW_MIN_LIST: usize = 16;

#[derive(Debug, Clone, Copy)]
pub struct CompileOptions {
    /// Threshold for approximating non-factorable disjoint error channels (Stim semantics; `0.0` = exact only).
    pub approximate_disjoint_errors: f64,
    /// Refuse circuits that violate canonical single-stage xdem form (`(C1')`, `(C2')`).
    pub require_canonical: bool,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            approximate_disjoint_errors: 0.0,
            require_canonical: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompileTextResult {
    /// Canonical `.xdem` v1 text (when `extended == true`) or standard Stim `.dem` text.
    pub text: String,
    pub extended: bool,
    pub d: usize,
    pub o: usize,
    pub r: usize,
    pub m: usize,
    pub num_axes: usize,
    pub num_lines: usize,
    pub absorbed_faults: u64,
    pub absorbed_mass: f64,
}

#[derive(Debug, Clone)]
pub struct CompileResult {
    /// Canonical `.xdem` v1 text (when `extended == true`) or standard Stim `.dem` text.
    pub text: String,
    /// Parsed `XdemFile` ready for `XdemSampler::new`.
    pub file: XdemFile,
    /// `true` if the output is an extended `.xdem` v1 model; `false` for plain Stim `.dem`.
    pub extended: bool,
    /// Number of absorbed zero-effect fault events (extended `.xdem` only).
    pub absorbed_faults: u64,
    /// Summed probability mass of absorbed zero-effect fault events (extended `.xdem` only).
    pub absorbed_mass: f64,
}

// ============================================================================
// Residue tables for diagonal 3rd-level gates: T, T_DAG, CS, CS_DAG, CCZ
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DiagGate {
    T = 0,
    TDag = 1,
    CS = 2,
    CSDag = 3,
    CCZ = 4,
}

impl DiagGate {
    #[inline]
    fn arity(self) -> usize {
        match self {
            DiagGate::T | DiagGate::TDag => 1,
            DiagGate::CS | DiagGate::CSDag => 2,
            DiagGate::CCZ => 3,
        }
    }

    #[inline]
    fn phase_of(self, z: &[i32]) -> i32 {
        match self {
            DiagGate::T => z[0],
            DiagGate::TDag => -z[0],
            DiagGate::CS => 2 * z[0] * z[1],
            DiagGate::CSDag => -2 * z[0] * z[1],
            DiagGate::CCZ => 4 * z[0] * z[1] * z[2],
        }
    }

    /// Net number of pi/8 rotations of `self` about `Z(v)` (`1 <= v < 2^arity`).
    fn rotation_count(self, v: u32) -> i32 {
        let m = self.arity();
        let mut s = 0i32;
        let mut z = [0i32; 3];
        for t in 0..(1u32 << m) {
            for i in 0..m {
                z[i] = ((t >> i) & 1) as i32;
            }
            let ph = self.phase_of(&z[..m]);
            if ((v & t).count_ones() & 1) != 0 {
                s -= ph;
            } else {
                s += ph;
            }
        }
        let num = -2 * s;
        debug_assert_eq!(num % (1 << m), 0);
        num / (1 << m)
    }
}

fn compute_residue(g: DiagGate, x: u32) -> Vec<(usize, i32)> {
    let m = g.arity();
    let nz = 1usize << m;
    let mut zs = Vec::with_capacity(nz);
    for t in 0..nz {
        let mut z = [0i32; 3];
        for i in 0..m {
            z[i] = ((t >> (m - 1 - i)) & 1) as i32;
        }
        zs.push(z);
    }
    let mut gvals = Vec::with_capacity(nz);
    for z in &zs {
        let mut zx = *z;
        for i in 0..m {
            zx[i] ^= ((x >> i) & 1) as i32;
        }
        gvals.push((g.phase_of(&zx[..m]) - g.phase_of(&z[..m])).rem_euclid(8));
    }
    let mut h = Vec::with_capacity(nz);
    for &gv in &gvals {
        let hv = (gv - gvals[0]).rem_euclid(8);
        debug_assert_eq!(hv % 2, 0);
        h.push(hv / 2);
    }
    let mut zint = Vec::with_capacity(nz);
    for z in &zs {
        let mut v = 0u32;
        for i in 0..m {
            v |= (z[i] as u32) << i;
        }
        zint.push(v);
    }
    let l = nz - 1;
    let total = 1usize << (2 * l);
    for wt in 0..=l {
        for t in 0..total {
            let mut es = [0i32; 7];
            let mut w = 0usize;
            for i in 0..l {
                es[i] = ((t >> (2 * (l - 1 - i))) & 3) as i32;
                if es[i] != 0 {
                    w += 1;
                }
            }
            if w != wt {
                continue;
            }
            let mut ok = true;
            for zi in 0..nz {
                let mut s = 0i32;
                for i in 0..l {
                    if ((((i + 1) as u32) & zint[zi]).count_ones() & 1) != 0 {
                        s += es[i];
                    }
                }
                if s.rem_euclid(4) != h[zi] {
                    ok = false;
                    break;
                }
            }
            if ok {
                let mut out = Vec::new();
                for i in 0..l {
                    if es[i] != 0 {
                        out.push((i + 1, es[i]));
                    }
                }
                return out;
            }
        }
    }
    unreachable!("residue_terms always has a Z4 solution");
}

fn residue_terms(g: DiagGate, x: u32) -> &'static [(usize, i32)] {
    static TABLE: OnceLock<[[Vec<(usize, i32)>; 8]; 5]> = OnceLock::new();
    let tbl = TABLE.get_or_init(|| {
        let gates = [
            DiagGate::T,
            DiagGate::TDag,
            DiagGate::CS,
            DiagGate::CSDag,
            DiagGate::CCZ,
        ];
        std::array::from_fn(|gi| {
            let g = gates[gi];
            std::array::from_fn(|xx| {
                if xx >= 1 && xx < (1usize << g.arity()) {
                    compute_residue(g, xx as u32)
                } else {
                    Vec::new()
                }
            })
        })
    });
    &tbl[g as usize][x as usize]
}

// ============================================================================
// Helpers: bit vectors & sorted mod-2 parity reduction
// ============================================================================

#[inline]
fn getb(w: &[u64], i: usize) -> bool {
    ((w[i >> 6] >> (i & 63)) & 1) != 0
}

#[inline]
fn flipb(w: &mut [u64], i: usize) {
    w[i >> 6] ^= 1u64 << (i & 63);
}

#[inline]
fn xorw(dst: &mut [u64], src: &[u64]) {
    for (a, &b) in dst.iter_mut().zip(src.iter()) {
        *a ^= b;
    }
}

fn parity_reduce_sorted_from(v: &mut Vec<i32>, from: usize) {
    if v.len() <= from + 1 {
        return;
    }
    v[from..].sort_unstable();
    let mut w = from;
    let mut i = from;
    while i < v.len() {
        let mut j = i + 1;
        while j < v.len() && v[j] == v[i] {
            j += 1;
        }
        if ((j - i) & 1) != 0 {
            v[w] = v[i];
            w += 1;
        }
        i = j;
    }
    v.truncate(w);
}

fn parity_reduced(mut v: Vec<i32>) -> Vec<i32> {
    parity_reduce_sorted_from(&mut v, 0);
    v
}

/// Low-bit pivot RREF echelon with combination tracking.
struct LowEchelon {
    rows: Vec<Vec<u64>>,
    combos: Vec<Vec<u64>>,
    pivots: Vec<usize>,
}

impl LowEchelon {
    fn new() -> Self {
        Self {
            rows: Vec::new(),
            combos: Vec::new(),
            pivots: Vec::new(),
        }
    }

    fn reduce(&self, v: &mut [u64], c: &mut [u64]) -> bool {
        for i in 0..self.rows.len() {
            if getb(v, self.pivots[i]) {
                xorw(v, &self.rows[i]);
                xorw(c, &self.combos[i]);
            }
        }
        v.iter().any(|&w| w != 0)
    }

    fn insert(&mut self, v: Vec<u64>, c: Vec<u64>) {
        let piv = v
            .iter()
            .enumerate()
            .find_map(|(w, &x)| {
                if x != 0 {
                    Some(w * 64 + x.trailing_zeros() as usize)
                } else {
                    None
                }
            })
            .expect("LowEchelon::insert called with zero vector");
        self.rows.push(v);
        self.combos.push(c);
        self.pivots.push(piv);
    }
}

// ============================================================================
// Clifford skeleton + writer model
// ============================================================================

#[derive(Clone, Copy)]
enum SkOp {
    H(usize),
    S(usize),
    Sdg(usize),
    X(usize),
    Y(usize),
    Z(usize),
    CX(usize, usize),
    CZ(usize, usize),
    Loc(usize),
}

#[inline]
fn conj_backward(m: &mut Pauli, op: SkOp) {
    match op {
        SkOp::H(a) => m.conj_h(a),
        SkOp::S(a) => m.conj_sdg(a),
        SkOp::Sdg(a) => m.conj_s(a),
        SkOp::X(a) => m.conj_x(a),
        SkOp::Y(a) => m.conj_y(a),
        SkOp::Z(a) => m.conj_z(a),
        SkOp::CX(a, b) => m.conj_cx(a, b),
        SkOp::CZ(a, b) => m.conj_cz(a, b),
        SkOp::Loc(_) => {}
    }
}

struct Group {
    gate: DiagGate,
    /// Index `v - 1` -> `(axis_id, sign)` where `axis_id < 0` means identity.
    v_axis: Vec<(i32, i32)>,
}

struct RawAxis {
    img: Bits,
    k: Vec<u64>,
    b: u8,
}

struct Skeleton {
    n: usize,
    ops: Vec<SkOp>,
    op_of_stream: Vec<usize>,
    group_qubits: Vec<Vec<usize>>,
    reads: Vec<(PauliBasis, usize)>,
    targets: Vec<Vec<i32>>,
    axis_q: Vec<Pauli>,
    axis_p0: Vec<Pauli>,
}

struct WriterModel {
    d: usize,
    o: usize,
    r: usize,
    groups: Vec<Group>,
    axes: Vec<RawAxis>,
    sk: Skeleton,
    diag_violations: Vec<String>,
}

fn build_writer_model(
    p: &ParsedStim,
    deferred: &Circuit,
    reads: &[(PauliBasis, usize)],
) -> Result<WriterModel> {
    let n = deferred.n;
    let mut ops: Vec<SkOp> = Vec::with_capacity(deferred.stream.len());
    let mut op_of_stream = vec![0usize; deferred.stream.len() + 1];
    let mut ggate: Vec<DiagGate> = Vec::new();
    let mut glabel: Vec<String> = Vec::new();
    let mut group_qubits: Vec<Vec<usize>> = Vec::new();

    for (i, ins) in deferred.stream.iter().enumerate() {
        op_of_stream[i] = ops.len();
        match ins {
            InstrKind::Gate {
                gate,
                targets,
                arity,
            } => {
                let t0 = targets[0] as usize;
                let t1 = targets[1] as usize;
                match gate {
                    GateKind::H => ops.push(SkOp::H(t0)),
                    GateKind::S => ops.push(SkOp::S(t0)),
                    GateKind::Sdg => ops.push(SkOp::Sdg(t0)),
                    GateKind::X => ops.push(SkOp::X(t0)),
                    GateKind::Y => ops.push(SkOp::Y(t0)),
                    GateKind::Z => ops.push(SkOp::Z(t0)),
                    GateKind::CX => ops.push(SkOp::CX(t0, t1)),
                    GateKind::CZ => ops.push(SkOp::CZ(t0, t1)),
                    GateKind::CH => {
                        // CH(c, t) = (W T W†) CZ(c, t) (W T† W†), W = S H:
                        // time order: S† H T† H S ; CZ ; S† H T H S on target t.
                        let (c, q) = (t0, t1);
                        for r in 0..2 {
                            ops.push(SkOp::Sdg(q));
                            ops.push(SkOp::H(q));
                            let g = ggate.len();
                            ggate.push(if r == 0 { DiagGate::TDag } else { DiagGate::T });
                            glabel.push(format!(
                                "{} (CH, rotation {}/2)",
                                if r == 0 { "T_DAG" } else { "T" },
                                r + 1
                            ));
                            group_qubits.push(vec![q]);
                            ops.push(SkOp::Loc(g));
                            ops.push(SkOp::H(q));
                            ops.push(SkOp::S(q));
                            if r == 0 {
                                ops.push(SkOp::CZ(c, q));
                            }
                        }
                    }
                    GateKind::T
                    | GateKind::TDag
                    | GateKind::CS
                    | GateKind::CSDag
                    | GateKind::CCZ => {
                        let dg = match gate {
                            GateKind::T => DiagGate::T,
                            GateKind::TDag => DiagGate::TDag,
                            GateKind::CS => DiagGate::CS,
                            GateKind::CSDag => DiagGate::CSDag,
                            GateKind::CCZ => DiagGate::CCZ,
                            _ => unreachable!(),
                        };
                        let g = ggate.len();
                        ggate.push(dg);
                        glabel.push(gate.name().to_string());
                        group_qubits.push(
                            targets[..*arity as usize]
                                .iter()
                                .map(|&q| q as usize)
                                .collect(),
                        );
                        ops.push(SkOp::Loc(g));
                    }
                }
            }
            InstrKind::IfBegin { .. } | InstrKind::IfEnd => {
                return Err(XtimError::compile(
                    "xdem writer: IF blocks are outside the format (refusing)",
                ));
            }
            InstrKind::Reset { .. } | InstrKind::ControlledPauli { .. } => {
                return Err(XtimError::Internal(
                    "xdem writer: Reset/ControlledPauli survived deferral".into(),
                ));
            }
            InstrKind::Noise(_) | InstrKind::Measure { .. } | InstrKind::Observable(_) => {}
        }
    }
    op_of_stream[deferred.stream.len()] = ops.len();

    let d = p.detectors.len();
    let o = p.observables.keys().next_back().map_or(0, |&m| m + 1);
    let mut targets: Vec<Vec<i32>> = vec![Vec::new(); d + o];
    for det in 0..d {
        targets[det] = parity_reduced(p.detectors[det].clone());
    }
    for (&oid, recs) in &p.observables {
        targets[d + oid] = parity_reduced(recs.clone());
    }
    let m_reads = reads.len();
    for (t_idx, recs) in targets.iter().enumerate() {
        for &j in recs {
            if j < 0 || (j as usize) >= m_reads {
                let name = if t_idx < d {
                    format!("D{t_idx}")
                } else {
                    format!("L{}", t_idx - d)
                };
                return Err(XtimError::compile(format!(
                    "{name} references an out-of-range measurement"
                )));
            }
        }
    }

    let num_groups = ggate.len();
    let mut lq: Vec<(usize, usize)> = Vec::new();
    let mut lq_off = vec![0usize; num_groups + 1];
    for g in 0..num_groups {
        lq_off[g] = lq.len();
        for i in 0..group_qubits[g].len() {
            lq.push((g, i));
        }
    }
    lq_off[num_groups] = lq.len();

    let k_tot = lq.len();
    let mut diag_violations = Vec::new();
    let mut axis_q: Vec<Pauli> = Vec::new();
    let mut axis_p0: Vec<Pauli> = Vec::new();
    let mut groups: Vec<Group> = Vec::with_capacity(num_groups);
    let mut axes: Vec<RawAxis> = Vec::new();
    let mut r = 0usize;

    if k_tot > 0 {
        let kw = words_for(k_tot);
        let mut x_plane = vec![0u64; n * kw];
        let mut z_plane = vec![0u64; n * kw];
        let mut ph_lo = vec![0u64; kw];
        let mut ph_hi = vec![0u64; kw];

        // Bit-sliced 64-wide Clifford gate replay across `0..aw` words (`0..64*aw` Paulis at once).
        #[inline(always)]
        fn bitslice_op(
            op: SkOp,
            backward: bool,
            kw: usize,
            aw: usize,
            xp: &mut [u64],
            zp: &mut [u64],
            pl: &mut [u64],
            ph: &mut [u64],
        ) {
            match op {
                SkOp::H(a) => {
                    let oa = a * kw;
                    for w in 0..aw {
                        let x = xp[oa + w];
                        let z = zp[oa + w];
                        xp[oa + w] = z;
                        zp[oa + w] = x;
                        ph[w] ^= x & z;
                    }
                }
                SkOp::S(a) | SkOp::Sdg(a) => {
                    let add1 = matches!(op, SkOp::S(_)) ^ backward;
                    let oa = a * kw;
                    if add1 {
                        for w in 0..aw {
                            let x = xp[oa + w];
                            zp[oa + w] ^= x;
                            ph[w] ^= pl[w] & x;
                            pl[w] ^= x;
                        }
                    } else {
                        for w in 0..aw {
                            let x = xp[oa + w];
                            zp[oa + w] ^= x;
                            let c = pl[w] & x;
                            pl[w] ^= x;
                            ph[w] ^= x ^ c;
                        }
                    }
                }
                SkOp::X(a) => {
                    let oa = a * kw;
                    for w in 0..aw {
                        ph[w] ^= zp[oa + w];
                    }
                }
                SkOp::Z(a) => {
                    let oa = a * kw;
                    for w in 0..aw {
                        ph[w] ^= xp[oa + w];
                    }
                }
                SkOp::Y(a) => {
                    let oa = a * kw;
                    for w in 0..aw {
                        ph[w] ^= xp[oa + w] ^ zp[oa + w];
                    }
                }
                SkOp::CX(a, b) => {
                    let oa = a * kw;
                    let ob = b * kw;
                    for w in 0..aw {
                        let xa = xp[oa + w];
                        xp[ob + w] ^= xa;
                        let zb = zp[ob + w];
                        zp[oa + w] ^= zb;
                    }
                }
                SkOp::CZ(a, b) => {
                    let oa = a * kw;
                    let ob = b * kw;
                    for w in 0..aw {
                        let xa = xp[oa + w];
                        let xb = xp[ob + w];
                        zp[oa + w] ^= xb;
                        zp[ob + w] ^= xa;
                        ph[w] ^= xa & xb;
                    }
                }
                SkOp::Loc(_) => {}
            }
        }

        // Forward 64-wide bit-sliced pass: carry Z on every location qubit to the end; check diagonality.
        {
            let mut active_words = 0usize;
            for &op in &ops {
                if let SkOp::Loc(g) = op {
                    let qs = &group_qubits[g];
                    if active_words > 0 {
                        // Collect any active k with X/Y on any qubit in `qs` in ascending k order.
                        for w in 0..active_words {
                            let mut any = 0u64;
                            for &q in qs {
                                any |= x_plane[q * kw + w];
                            }
                            while any != 0 {
                                let bit = any.trailing_zeros() as usize;
                                any &= any - 1;
                                let k = w * 64 + bit;
                                let m = 1u64 << bit;
                                for &q in qs {
                                    if (x_plane[q * kw + w] & m) != 0 {
                                        let (ag, ai) = lq[k];
                                        let qa = group_qubits[ag][ai];
                                        let letter = if (z_plane[q * kw + w] & m) != 0 {
                                            "Y"
                                        } else {
                                            "X"
                                        };
                                        diag_violations.push(format!(
                                            "G{ag} ({}, wire {qa}): its Z reaches the later location G{g} ({}, wire {q}) with {letter}",
                                            glabel[ag], glabel[g]
                                        ));
                                    }
                                }
                            }
                        }
                    }
                    for (i, &q) in qs.iter().enumerate() {
                        let k = lq_off[g] + i;
                        let w = k >> 6;
                        z_plane[q * kw + w] |= 1u64 << (k & 63);
                        if w + 1 > active_words {
                            active_words = w + 1;
                        }
                    }
                } else if active_words > 0 {
                    bitslice_op(
                        op,
                        false,
                        kw,
                        active_words,
                        &mut x_plane,
                        &mut z_plane,
                        &mut ph_lo,
                        &mut ph_hi,
                    );
                }
            }
        }
        let mut fwd = vec![Pauli::identity(n); k_tot];
        for q in 0..n {
            let qw = q >> 6;
            let qbit = 1u64 << (q & 63);
            let row_off = q * kw;
            for w in 0..kw {
                let mut xm = x_plane[row_off + w];
                while xm != 0 {
                    let k = w * 64 + xm.trailing_zeros() as usize;
                    xm &= xm - 1;
                    fwd[k].x[qw] |= qbit;
                }
                let mut zm = z_plane[row_off + w];
                while zm != 0 {
                    let k = w * 64 + zm.trailing_zeros() as usize;
                    zm &= zm - 1;
                    fwd[k].z[qw] |= qbit;
                }
            }
        }
        for k in 0..k_tot {
            let w = k >> 6;
            let b = k & 63;
            fwd[k].phase = ((((ph_hi[w] >> b) & 1) << 1) | ((ph_lo[w] >> b) & 1)) as u8;
        }

        // Backward 64-wide bit-sliced pass: pull Z on every location qubit back to start.
        x_plane.fill(0);
        z_plane.fill(0);
        ph_lo.fill(0);
        ph_hi.fill(0);
        {
            let mut active = false;
            for &op in ops.iter().rev() {
                if let SkOp::Loc(g) = op {
                    for (i, &q) in group_qubits[g].iter().enumerate() {
                        let k = lq_off[g] + i;
                        z_plane[q * kw + (k >> 6)] |= 1u64 << (k & 63);
                    }
                    active = true;
                } else if active {
                    bitslice_op(
                        op,
                        true,
                        kw,
                        kw,
                        &mut x_plane,
                        &mut z_plane,
                        &mut ph_lo,
                        &mut ph_hi,
                    );
                }
            }
        }
        let mut bwd = vec![Pauli::identity(n); k_tot];
        for q in 0..n {
            let qw = q >> 6;
            let qbit = 1u64 << (q & 63);
            let row_off = q * kw;
            for w in 0..kw {
                let mut xm = x_plane[row_off + w];
                while xm != 0 {
                    let k = w * 64 + xm.trailing_zeros() as usize;
                    xm &= xm - 1;
                    bwd[k].x[qw] |= qbit;
                }
                let mut zm = z_plane[row_off + w];
                while zm != 0 {
                    let k = w * 64 + zm.trailing_zeros() as usize;
                    zm &= zm - 1;
                    bwd[k].z[qw] |= qbit;
                }
            }
        }
        for k in 0..k_tot {
            let w = k >> 6;
            let b = k & 63;
            bwd[k].phase = ((((ph_hi[w] >> b) & 1) << 1) | ((ph_lo[w] >> b) & 1)) as u8;
        }
        drop(x_plane);
        drop(z_plane);

        // Dedupe axes by (Q.x, Q.z) in first-appearance order via zero-clone open-addressed index table.
        let mut ax_buckets: Vec<u32> = vec![u32::MAX; 64];
        let mut ax_hashes: Vec<u64> = Vec::new();
        let hash_xz = |p: &Pauli| -> u64 {
            let mut h = 0x243F_6A88_85A3_08D3u64;
            for &w in &p.x {
                h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            h ^= 0x517C_C1B7_2722_0A95;
            for &w in &p.z {
                h = (h ^ w).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            }
            h ^ (h >> 29)
        };

        for g in 0..num_groups {
            let arity = group_qubits[g].len();
            let mut v_axis = Vec::with_capacity((1usize << arity) - 1);
            for v in 1u32..(1u32 << arity) {
                let mut q_end = Pauli::identity(n);
                let mut p0 = Pauli::identity(n);
                for i in 0..arity {
                    if ((v >> i) & 1) != 0 {
                        q_end.mul_assign(&fwd[lq_off[g] + i]);
                        p0.mul_assign(&bwd[lq_off[g] + i]);
                    }
                }
                let hs = q_end.herm_sign();
                if hs < 0 {
                    return Err(XtimError::compile(
                        "xdem writer: theory check failed: propagated Z(v) is not Hermitian",
                    ));
                }
                let s: i32 = if hs == 0 { 1 } else { -1 };
                if q_end.is_identity_xz() {
                    v_axis.push((-1, 0));
                    continue;
                }
                if (axis_q.len() + 1) * 2 >= ax_buckets.len() {
                    let ncap = ax_buckets.len() * 2;
                    let nmask = ncap - 1;
                    let mut nb = vec![u32::MAX; ncap];
                    for (id, &hh) in ax_hashes.iter().enumerate() {
                        let mut sl = (hh as usize) & nmask;
                        while nb[sl] != u32::MAX {
                            sl = (sl + 1) & nmask;
                        }
                        nb[sl] = id as u32;
                    }
                    ax_buckets = nb;
                }
                let h = hash_xz(&q_end);
                let mask = ax_buckets.len() - 1;
                let mut sl = (h as usize) & mask;
                let aid = loop {
                    let cur = ax_buckets[sl];
                    if cur == u32::MAX {
                        let id = axis_q.len();
                        ax_buckets[sl] = id as u32;
                        ax_hashes.push(h);
                        let mut qu = q_end;
                        qu.phase = (qu.xz_overlap() & 3) as u8;
                        axis_q.push(qu);
                        if s < 0 {
                            p0.phase = (p0.phase + 2) & 3;
                        }
                        axis_p0.push(p0);
                        break id;
                    }
                    let id = cur as usize;
                    if ax_hashes[id] == h && axis_q[id].same_xz(&q_end) {
                        break id;
                    }
                    sl = (sl + 1) & mask;
                };
                v_axis.push((aid as i32, s));
            }
            groups.push(Group {
                gate: ggate[g],
                v_axis,
            });
        }

        let num_axes = axis_q.len();
        let tw = words_for(d + o);
        axes.reserve(num_axes);

        // Sparse inverted wire -> reads and read -> targets CSR so each axis only visits its support qubits.
        let mut wire_read_off = vec![0usize; n + 1];
        for &(_, w) in reads {
            wire_read_off[w + 1] += 1;
        }
        for w in 0..n {
            wire_read_off[w + 1] += wire_read_off[w];
        }
        let mut wire_reads = vec![(PauliBasis::Z, 0usize); m_reads];
        let mut wcur = wire_read_off[..n].to_vec();
        for (j, &(b, w)) in reads.iter().enumerate() {
            wire_reads[wcur[w]] = (b, j);
            wcur[w] += 1;
        }

        let mut rt_off = vec![0usize; m_reads + 1];
        for recs in &targets {
            for &j in recs {
                rt_off[j as usize + 1] += 1;
            }
        }
        for j in 0..m_reads {
            rt_off[j + 1] += rt_off[j];
        }
        let mut rt_data = vec![0i32; rt_off[m_reads]];
        let mut rcur = rt_off[..m_reads].to_vec();
        for (t, recs) in targets.iter().enumerate() {
            for &j in recs {
                let ju = j as usize;
                rt_data[rcur[ju]] = t as i32;
                rcur[ju] += 1;
            }
        }

        for a in 0..num_axes {
            let q_op = &axis_q[a];
            let mut img_w = vec![0u64; tw];
            for wi in 0..q_op.x.len() {
                let mut supp = q_op.x[wi] | q_op.z[wi];
                let base = wi << 6;
                while supp != 0 {
                    let w = base + supp.trailing_zeros() as usize;
                    supp &= supp - 1;
                    if w >= n {
                        break;
                    }
                    let xb = q_op.xbit(w);
                    let zb = q_op.zbit(w);
                    for &(b, j) in &wire_reads[wire_read_off[w]..wire_read_off[w + 1]] {
                        let ac = match b {
                            PauliBasis::X => zb,
                            PauliBasis::Z => xb,
                            PauliBasis::Y => xb != zb,
                        };
                        if ac {
                            for &t in &rt_data[rt_off[j]..rt_off[j + 1]] {
                                let tu = t as usize;
                                img_w[tu >> 6] ^= 1u64 << (tu & 63);
                            }
                        }
                    }
                }
            }
            axes.push(RawAxis {
                img: Bits { w: img_w },
                k: Vec::new(),
                b: 0,
            });
        }

        // kappa: information set J = highest-bit RREF pivots of X(axis_p0).
        let mut info_j: Vec<usize> = Vec::new();
        let mut ker: Vec<Vec<u64>> = Vec::new();
        {
            let aw = words_for(num_axes).max(1);
            let mut basis: BTreeMap<usize, (Vec<u64>, Vec<u64>)> = BTreeMap::new();
            for a in 0..num_axes {
                let mut v = axis_p0[a].x.clone();
                let mut c = vec![0u64; aw];
                flipb(&mut c, a);
                for (&pv, (bv, bc)) in basis.iter().rev() {
                    if getb(&v, pv) {
                        xorw(&mut v, bv);
                        xorw(&mut c, bc);
                    }
                }
                match highest(&v) {
                    None => ker.push(c),
                    Some(h) => {
                        basis.insert(h, (v, c));
                    }
                }
            }
            for &pv in basis.keys() {
                info_j.push(pv);
            }
        }
        r = info_j.len();
        let rw = words_for(r);
        for a in 0..num_axes {
            let mut k = vec![0u64; rw];
            for (i, &q) in info_j.iter().enumerate() {
                if axis_p0[a].xbit(q) {
                    k[i >> 6] |= 1u64 << (i & 63);
                }
            }
            axes[a].k = k;
        }

        // b: sigma on ker kappa (sign of <prod Q_a> on S's final state).
        if diag_violations.is_empty() && !ker.is_empty() {
            let gw = words_for(num_axes + 1);
            let mut graph: Vec<Vec<u64>> = Vec::with_capacity(ker.len());
            for c in &ker {
                let mut prod = Pauli::identity(n);
                for a in 0..num_axes {
                    if getb(c, a) {
                        prod.mul_assign(&axis_p0[a]);
                    }
                }
                let s = prod.pulled_sign();
                if s < 0 {
                    return Err(XtimError::compile(
                        "xdem writer: theory check failed: kernel product of axes is not +- a stabilizer",
                    ));
                }
                let mut gv = vec![0u64; gw];
                if s != 0 {
                    gv[0] |= 1;
                }
                for a in 0..num_axes {
                    if getb(c, a) {
                        flipb(&mut gv, a + 1);
                    }
                }
                graph.push(gv);
            }
            let mut rr: BTreeMap<usize, Vec<u64>> = BTreeMap::new();
            for mut v in graph.clone() {
                for (&pv, bv) in rr.iter().rev() {
                    if getb(&v, pv) {
                        xorw(&mut v, bv);
                    }
                }
                let h = highest(&v).expect("kernel combos are independent");
                for bv in rr.values_mut() {
                    if getb(bv, h) {
                        xorw(bv, &v);
                    }
                }
                rr.insert(h, v);
            }
            for (&pv, bv) in &rr {
                if (bv[0] & 1) != 0 {
                    axes[pv - 1].b = 1;
                }
            }
            for (i, c) in ker.iter().enumerate() {
                let mut par = 0u8;
                for a in 0..num_axes {
                    if getb(c, a) {
                        par ^= axes[a].b;
                    }
                }
                if par != (graph[i][0] & 1) as u8 {
                    return Err(XtimError::compile(
                        "xdem writer: theory check failed: b does not reproduce sigma on ker kappa",
                    ));
                }
            }
        }
    }

    Ok(WriterModel {
        d,
        o,
        r,
        groups,
        axes,
        sk: Skeleton {
            n,
            ops,
            op_of_stream,
            group_qubits,
            reads: reads.to_vec(),
            targets,
            axis_q,
            axis_p0,
        },
        diag_violations,
    })
}

// ============================================================================
// Hybrid sparse/dense ColumnStore & backward sweep (LM-3)
// ============================================================================

struct ColumnStore {
    n: usize,
    cw: usize,
    up: usize,
    down: usize,
    dense: bool,
    x_plane: Vec<u64>,
    z_plane: Vec<u64>,
    ls: Vec<Vec<i32>>,
    did: Vec<i32>,
    pool: Vec<u64>,
    free: Vec<i32>,
    slots: usize,
    tmp: Vec<i32>,
    cap: isize,
}

impl ColumnStore {
    fn new(n: usize, cw: usize) -> Self {
        let up = SWEEP_ROW_MIN_LIST.max(cw / SWEEP_ROW_LIST_DIV);
        let down = up / 4;
        // Start directly in dense planes when compact (`cw <= 28` and <= 4 MB), avoiding all
        // per-row Vec allocations and sparse-to-dense conversion.
        if cw <= 28 && n.saturating_mul(cw).saturating_mul(16) <= 4 * 1024 * 1024 {
            return Self {
                n,
                cw,
                up,
                down,
                dense: true,
                x_plane: vec![0u64; n * cw],
                z_plane: vec![0u64; n * cw],
                ls: Vec::new(),
                did: Vec::new(),
                pool: Vec::new(),
                free: Vec::new(),
                slots: 0,
                tmp: Vec::new(),
                cap: 0,
            };
        }
        Self {
            n,
            cw,
            up,
            down,
            dense: false,
            x_plane: Vec::new(),
            z_plane: Vec::new(),
            ls: vec![Vec::new(); 2 * n],
            did: vec![-1; 2 * n],
            pool: Vec::new(),
            free: Vec::new(),
            slots: 0,
            tmp: Vec::new(),
            cap: 0,
        }
    }

    fn sparse_bytes(&self) -> f64 {
        4.0 * (self.cap as f64 + self.tmp.capacity() as f64)
            + 8.0 * (self.pool.capacity() as f64)
            + (self.ls.len() as f64)
                * ((std::mem::size_of::<Vec<i32>>() + std::mem::size_of::<i32>()) as f64)
    }

    fn planes_bytes(&self) -> f64 {
        16.0 * (self.n as f64) * (self.cw as f64)
    }

    fn planes_pay(&self) -> bool {
        self.planes_bytes() <= (SWEEP_DENSE_RATIO as f64) * self.sparse_bytes()
    }

    fn go_dense(&mut self) {
        if self.dense {
            return;
        }
        self.x_plane = vec![0u64; self.n * self.cw];
        self.z_plane = vec![0u64; self.n * self.cw];
        for r in 0..self.ls.len() {
            let off = (r >> 1) * self.cw;
            let dst = if (r & 1) != 0 {
                &mut self.z_plane[off..off + self.cw]
            } else {
                &mut self.x_plane[off..off + self.cw]
            };
            if self.did[r] >= 0 {
                let s_off = (self.did[r] as usize) * self.cw;
                dst.copy_from_slice(&self.pool[s_off..s_off + self.cw]);
            } else {
                for &c in &self.ls[r] {
                    dst[(c as usize) >> 6] |= 1u64 << (c & 63);
                }
            }
        }
        self.ls = Vec::new();
        self.did = Vec::new();
        self.pool = Vec::new();
        self.free = Vec::new();
        self.tmp = Vec::new();
        self.cap = 0;
        self.dense = true;
    }

    #[inline]
    fn popcount_row(&self, r: usize) -> usize {
        let off = (self.did[r] as usize) * self.cw;
        self.pool[off..off + self.cw]
            .iter()
            .map(|&w| w.count_ones() as usize)
            .sum()
    }

    fn to_bits(&mut self, r: usize) {
        let s = if let Some(slot) = self.free.pop() {
            slot
        } else {
            let slot = self.slots as i32;
            self.slots += 1;
            self.pool.resize(self.slots * self.cw, 0);
            slot
        };
        self.did[r] = s;
        let off = (s as usize) * self.cw;
        self.pool[off..off + self.cw].fill(0);
        for &c in &self.ls[r] {
            self.pool[off + ((c as usize) >> 6)] |= 1u64 << (c & 63);
        }
        self.cap -= self.ls[r].capacity() as isize;
        self.ls[r] = Vec::new();
    }

    fn to_list(&mut self, r: usize) {
        let cnt = self.popcount_row(r);
        let mut v = Vec::with_capacity(cnt);
        let off = (self.did[r] as usize) * self.cw;
        for k in 0..self.cw {
            let mut x = self.pool[off + k];
            while x != 0 {
                v.push((k * 64 + x.trailing_zeros() as usize) as i32);
                x &= x - 1;
            }
        }
        self.cap += v.capacity() as isize;
        self.ls[r] = v;
        self.free.push(self.did[r]);
        self.did[r] = -1;
    }

    fn settle(&mut self, r: usize, cap0: usize) {
        let len = self.ls[r].len();
        if self.ls[r].capacity() > 4 * len + 64 {
            self.ls[r].shrink_to_fit();
        }
        self.cap += self.ls[r].capacity() as isize - cap0 as isize;
        if len > self.up {
            self.to_bits(r);
        }
    }

    fn set_end(&mut self, zpart: bool, w: usize, c: i32) {
        if self.dense {
            let p = if zpart {
                &mut self.z_plane
            } else {
                &mut self.x_plane
            };
            p[w * self.cw + ((c as usize) >> 6)] |= 1u64 << (c & 63);
            return;
        }
        let r = 2 * w + usize::from(zpart);
        if self.did[r] >= 0 {
            let off = (self.did[r] as usize) * self.cw;
            self.pool[off + ((c as usize) >> 6)] |= 1u64 << (c & 63);
            return;
        }
        let cap0 = self.ls[r].capacity();
        self.ls[r].push(c);
        self.settle(r, cap0);
    }

    fn op_h(&mut self, a: usize) {
        if self.dense {
            let off = a * self.cw;
            for k in 0..self.cw {
                std::mem::swap(&mut self.x_plane[off + k], &mut self.z_plane[off + k]);
            }
        } else {
            self.ls.swap(2 * a, 2 * a + 1);
            self.did.swap(2 * a, 2 * a + 1);
        }
    }

    fn op_s(&mut self, a: usize) {
        if self.dense {
            let off = a * self.cw;
            for k in 0..self.cw {
                self.z_plane[off + k] ^= self.x_plane[off + k];
            }
        } else {
            self.xor_rows(2 * a + 1, 2 * a);
        }
    }

    fn op_cx(&mut self, a: usize, b: usize) {
        if self.dense {
            let cw = self.cw;
            let oa = a * cw;
            let ob = b * cw;
            if a < b {
                let (xlo, xhi) = self.x_plane.split_at_mut(ob);
                let xa = &xlo[oa..oa + cw];
                let xb = &mut xhi[..cw];
                for k in 0..cw {
                    xb[k] ^= xa[k];
                }
                let (zlo, zhi) = self.z_plane.split_at_mut(ob);
                let za = &mut zlo[oa..oa + cw];
                let zb = &zhi[..cw];
                for k in 0..cw {
                    za[k] ^= zb[k];
                }
            } else {
                let (xlo, xhi) = self.x_plane.split_at_mut(oa);
                let xb = &mut xlo[ob..ob + cw];
                let xa = &xhi[..cw];
                for k in 0..cw {
                    xb[k] ^= xa[k];
                }
                let (zlo, zhi) = self.z_plane.split_at_mut(oa);
                let zb = &zlo[ob..ob + cw];
                let za = &mut zhi[..cw];
                for k in 0..cw {
                    za[k] ^= zb[k];
                }
            }
        } else {
            self.xor_rows(2 * b, 2 * a);
            self.xor_rows(2 * a + 1, 2 * b + 1);
        }
    }

    fn op_cz(&mut self, a: usize, b: usize) {
        if self.dense {
            let cw = self.cw;
            let oa = a * cw;
            let ob = b * cw;
            let xa = &self.x_plane[oa..oa + cw];
            let xb = &self.x_plane[ob..ob + cw];
            if a < b {
                let (zlo, zhi) = self.z_plane.split_at_mut(ob);
                let za = &mut zlo[oa..oa + cw];
                let zb = &mut zhi[..cw];
                for k in 0..cw {
                    za[k] ^= xb[k];
                    zb[k] ^= xa[k];
                }
            } else {
                let (zlo, zhi) = self.z_plane.split_at_mut(oa);
                let zb = &mut zlo[ob..ob + cw];
                let za = &mut zhi[..cw];
                for k in 0..cw {
                    za[k] ^= xb[k];
                    zb[k] ^= xa[k];
                }
            }
        } else {
            self.xor_rows(2 * a + 1, 2 * b);
            self.xor_rows(2 * b + 1, 2 * a);
        }
    }

    fn toggle(&mut self, zpart: bool, w: usize, c: i32) {
        if self.dense {
            let p = if zpart {
                &mut self.z_plane
            } else {
                &mut self.x_plane
            };
            p[w * self.cw + ((c as usize) >> 6)] ^= 1u64 << (c & 63);
            return;
        }
        let r = 2 * w + usize::from(zpart);
        if self.did[r] >= 0 {
            let off = (self.did[r] as usize) * self.cw;
            self.pool[off + ((c as usize) >> 6)] ^= 1u64 << (c & 63);
            return;
        }
        let cap0 = self.ls[r].capacity();
        match self.ls[r].binary_search(&c) {
            Ok(pos) => {
                self.ls[r].remove(pos);
            }
            Err(pos) => {
                self.ls[r].insert(pos, c);
            }
        }
        self.settle(r, cap0);
    }

    fn xor_list_into(&mut self, d: usize, src: &[i32]) {
        if src.is_empty() {
            return;
        }
        if self.did[d] >= 0 {
            let off = (self.did[d] as usize) * self.cw;
            for &c in src {
                self.pool[off + ((c as usize) >> 6)] ^= 1u64 << (c & 63);
            }
            return;
        }
        let cap0 = self.ls[d].capacity();
        if self.ls[d].is_empty() {
            self.ls[d].extend_from_slice(src);
        } else {
            self.tmp.clear();
            let dst = &self.ls[d];
            let (mut i, mut j) = (0usize, 0usize);
            while i < dst.len() && j < src.len() {
                if dst[i] < src[j] {
                    self.tmp.push(dst[i]);
                    i += 1;
                } else if src[j] < dst[i] {
                    self.tmp.push(src[j]);
                    j += 1;
                } else {
                    i += 1;
                    j += 1;
                }
            }
            self.tmp.extend_from_slice(&dst[i..]);
            self.tmp.extend_from_slice(&src[j..]);
            std::mem::swap(&mut self.ls[d], &mut self.tmp);
        }
        self.settle(d, cap0);
    }

    fn toggle_list(&mut self, zpart: bool, w: usize, cs: &[i32]) {
        if self.dense {
            let off = w * self.cw;
            let p = if zpart {
                &mut self.z_plane[off..off + self.cw]
            } else {
                &mut self.x_plane[off..off + self.cw]
            };
            for &c in cs {
                p[(c as usize) >> 6] ^= 1u64 << (c & 63);
            }
            return;
        }
        self.xor_list_into(2 * w + usize::from(zpart), cs);
    }

    fn xor_rows(&mut self, d: usize, s: usize) {
        if d == s {
            if self.did[d] >= 0 {
                let off = (self.did[d] as usize) * self.cw;
                self.pool[off..off + self.cw].fill(0);
                self.to_list(d);
            } else {
                let cap0 = self.ls[d].capacity();
                self.ls[d].clear();
                self.settle(d, cap0);
            }
            return;
        }
        if self.did[s] >= 0 && self.popcount_row(s) <= self.down {
            self.to_list(s);
        }
        if self.did[s] < 0 {
            if self.ls[s].is_empty() {
                return;
            }
            if self.did[d] >= 0 {
                let off = (self.did[d] as usize) * self.cw;
                for &c in &self.ls[s] {
                    self.pool[off + ((c as usize) >> 6)] ^= 1u64 << (c & 63);
                }
                return;
            }
            let cap0 = self.ls[d].capacity();
            if self.ls[d].is_empty() {
                let cloned = self.ls[s].clone();
                self.ls[d] = cloned;
            } else {
                self.tmp.clear();
                let dst = &self.ls[d];
                let src = &self.ls[s];
                let (mut i, mut j) = (0usize, 0usize);
                while i < dst.len() && j < src.len() {
                    if dst[i] < src[j] {
                        self.tmp.push(dst[i]);
                        i += 1;
                    } else if src[j] < dst[i] {
                        self.tmp.push(src[j]);
                        j += 1;
                    } else {
                        i += 1;
                        j += 1;
                    }
                }
                self.tmp.extend_from_slice(&dst[i..]);
                self.tmp.extend_from_slice(&src[j..]);
                std::mem::swap(&mut self.ls[d], &mut self.tmp);
            }
            self.settle(d, cap0);
            return;
        }
        if self.did[d] < 0 {
            self.to_bits(d);
        }
        let od = (self.did[d] as usize) * self.cw;
        let os = (self.did[s] as usize) * self.cw;
        let mut pop = 0usize;
        for k in 0..self.cw {
            let v = self.pool[od + k] ^ self.pool[os + k];
            self.pool[od + k] = v;
            pop += v.count_ones() as usize;
        }
        if pop <= self.down {
            self.to_list(d);
        }
    }

    fn push_row(&self, zpart: bool, w: usize, out: &mut Vec<i32>) {
        let slice: &[u64] = if self.dense {
            let off = w * self.cw;
            if zpart {
                &self.z_plane[off..off + self.cw]
            } else {
                &self.x_plane[off..off + self.cw]
            }
        } else {
            let r = 2 * w + usize::from(zpart);
            if self.did[r] < 0 {
                out.extend_from_slice(&self.ls[r]);
                return;
            }
            let off = (self.did[r] as usize) * self.cw;
            &self.pool[off..off + self.cw]
        };
        for (k, &word) in slice.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                out.push((k * 64 + b.trailing_zeros() as usize) as i32);
                b &= b - 1;
            }
        }
    }

    fn take_x(self, keep: usize) -> XStart {
        let kw = words_for(keep).max(1);
        if self.dense {
            if kw < self.cw {
                let mut trimmed = vec![0u64; self.n * kw];
                for w in 0..self.n {
                    trimmed[w * kw..w * kw + kw]
                        .copy_from_slice(&self.x_plane[w * self.cw..w * self.cw + kw]);
                }
                return XStart::Dense {
                    words: trimmed,
                    cw: kw,
                };
            }
            return XStart::Dense {
                words: self.x_plane,
                cw: self.cw,
            };
        }
        let mut off = vec![0usize; keep + 1];
        for w in 0..self.n {
            let r = 2 * w;
            if self.did[r] < 0 {
                for &c in &self.ls[r] {
                    if (c as usize) >= keep {
                        break;
                    }
                    off[c as usize + 1] += 1;
                }
            } else {
                let po = (self.did[r] as usize) * self.cw;
                'words1: for k in 0..self.cw {
                    let mut x = self.pool[po + k];
                    while x != 0 {
                        let c = k * 64 + x.trailing_zeros() as usize;
                        if c >= keep {
                            break 'words1;
                        }
                        off[c + 1] += 1;
                        x &= x - 1;
                    }
                }
            }
        }
        for c in 1..off.len() {
            off[c] += off[c - 1];
        }
        if 4 * off[keep] > 8 * self.n * kw {
            let lim = kw * 64;
            let mut words = vec![0u64; self.n * kw];
            for w in 0..self.n {
                let r = 2 * w;
                if self.did[r] < 0 {
                    for &c in &self.ls[r] {
                        let cu = c as usize;
                        if cu >= lim {
                            break;
                        }
                        words[w * kw + (cu >> 6)] |= 1u64 << (cu & 63);
                    }
                } else {
                    let po = (self.did[r] as usize) * self.cw;
                    words[w * kw..w * kw + kw].copy_from_slice(&self.pool[po..po + kw]);
                }
            }
            return XStart::Dense { words, cw: kw };
        }
        let mut wire = vec![0i32; off[keep]];
        let mut cur = off[..keep].to_vec();
        for w in 0..self.n {
            let r = 2 * w;
            if self.did[r] < 0 {
                for &c in &self.ls[r] {
                    let cu = c as usize;
                    if cu >= keep {
                        break;
                    }
                    wire[cur[cu]] = w as i32;
                    cur[cu] += 1;
                }
            } else {
                let po = (self.did[r] as usize) * self.cw;
                'words2: for k in 0..self.cw {
                    let mut x = self.pool[po + k];
                    while x != 0 {
                        let c = k * 64 + x.trailing_zeros() as usize;
                        if c >= keep {
                            break 'words2;
                        }
                        wire[cur[c]] = w as i32;
                        cur[c] += 1;
                        x &= x - 1;
                    }
                }
            }
        }
        XStart::Sparse { off, wire }
    }
}

enum XStart {
    Empty,
    Dense { words: Vec<u64>, cw: usize },
    Sparse { off: Vec<usize>, wire: Vec<i32> },
}

/// Flat CSR storing per-(noise ordinal, qubit index, X/Z-fault) anticommuting column lists
/// without per-slot heap allocations.
struct SweepCsr {
    slot_off: Vec<u32>,
    ranges: Vec<(u32, u32)>,
    data: Vec<i32>,
}

impl SweepCsr {
    #[inline]
    fn slice(&self, li: usize, qi: usize, z_fault: usize) -> &[i32] {
        let idx = self.slot_off[li] as usize + qi * 2 + z_fault;
        let (a, b) = self.ranges[idx];
        &self.data[a as usize..b as usize]
    }
}

#[allow(clippy::too_many_arguments)]
fn backward_sweep(
    sk: &Skeleton,
    def: &Circuit,
    num_cols: usize,
    end: Option<&[Pauli]>,
    end_base: usize,
    read_cols: Option<&[Vec<i32>]>,
    loc_base: Option<usize>,
    keep_x_start: Option<usize>,
    record_noise: bool,
) -> Result<(SweepCsr, XStart)> {
    let cw = words_for(num_cols).max(1);
    let mut st = ColumnStore::new(sk.n, cw);
    if let Some(end_p) = end {
        for (c, q_op) in end_p.iter().enumerate() {
            let col_id = (end_base + c) as i32;
            for zpart in 0..2 {
                let qw = if zpart != 0 { &q_op.z } else { &q_op.x };
                for (k, &word) in qw.iter().enumerate() {
                    let mut b = word;
                    while b != 0 {
                        let w = k * 64 + b.trailing_zeros() as usize;
                        if w < sk.n {
                            st.set_end(zpart != 0, w, col_id);
                        }
                        b &= b - 1;
                    }
                }
            }
        }
    }
    if !st.dense && st.planes_pay() {
        st.go_dense();
    }

    let mut lq_off = Vec::new();
    if loc_base.is_some() {
        lq_off.resize(sk.group_qubits.len() + 1, 0usize);
        for g in 0..sk.group_qubits.len() {
            lq_off[g + 1] = lq_off[g] + sk.group_qubits[g].len();
        }
    }

    let mut noise_ord = if record_noise {
        vec![-1i32; def.stream.len()]
    } else {
        Vec::new()
    };
    let mut read_ord = vec![-1i32; def.stream.len()];
    let mut slot_off = Vec::new();
    let mut total_entries = 0u32;
    let mut nn = 0usize;
    let mut nr = 0usize;
    for (i, ins) in def.stream.iter().enumerate() {
        match ins {
            InstrKind::Noise(nd) if record_noise => {
                noise_ord[i] = nn as i32;
                slot_off.push(total_entries);
                total_entries += (nd.qubits.len() * 2) as u32;
                nn += 1;
            }
            InstrKind::Measure { .. } => {
                read_ord[i] = nr as i32;
                nr += 1;
            }
            _ => {}
        }
    }
    if nr != sk.reads.len() {
        return Err(XtimError::Internal(
            "backward_sweep: Measure count mismatch".into(),
        ));
    }

    let mut ranges = if record_noise {
        vec![(0u32, 0u32); total_entries as usize]
    } else {
        Vec::new()
    };
    let mut data: Vec<i32> = Vec::new();
    for i in (0..def.stream.len()).rev() {
        for oi in (sk.op_of_stream[i]..sk.op_of_stream[i + 1]).rev() {
            match sk.ops[oi] {
                SkOp::H(a) => st.op_h(a),
                SkOp::S(a) | SkOp::Sdg(a) => st.op_s(a),
                SkOp::CX(a, b) => st.op_cx(a, b),
                SkOp::CZ(a, b) => st.op_cz(a, b),
                SkOp::Loc(g) => {
                    if let Some(lb) = loc_base {
                        for (qi, &w) in sk.group_qubits[g].iter().enumerate() {
                            st.toggle(true, w, (lb + lq_off[g] + qi) as i32);
                        }
                    }
                }
                SkOp::X(_) | SkOp::Y(_) | SkOp::Z(_) => {}
            }
        }
        if read_ord[i] >= 0 {
            if let Some(rc) = read_cols {
                let rj = read_ord[i] as usize;
                let (b, w) = sk.reads[rj];
                let cs = &rc[rj];
                if b == PauliBasis::X || b == PauliBasis::Y {
                    st.toggle_list(false, w, cs);
                }
                if b == PauliBasis::Z || b == PauliBasis::Y {
                    st.toggle_list(true, w, cs);
                }
            }
        } else if record_noise && noise_ord[i] >= 0 {
            if let InstrKind::Noise(nd) = &def.stream[i] {
                let base = slot_off[noise_ord[i] as usize] as usize;
                for (qi, &q) in nd.qubits.iter().enumerate() {
                    let s0 = data.len() as u32;
                    st.push_row(true, q, &mut data);
                    let e0 = data.len() as u32;
                    ranges[base + qi * 2] = (s0, e0);

                    let s1 = data.len() as u32;
                    st.push_row(false, q, &mut data);
                    let e1 = data.len() as u32;
                    ranges[base + qi * 2 + 1] = (s1, e1);
                }
            }
        }
        if !st.dense && st.planes_pay() {
            st.go_dense();
        }
    }
    data.shrink_to_fit();

    let xs = match keep_x_start {
        Some(keep) => st.take_x(keep),
        None => XStart::Empty,
    };
    Ok((
        SweepCsr {
            slot_off,
            ranges,
            data,
        },
        xs,
    ))
}

struct FaultColumns {
    xid: Vec<(usize, usize)>,
    at: SweepCsr,
    x_start: XStart,
}

impl FaultColumns {
    fn signature(&self, li: usize, factors: &[(usize, PauliBasis)], sig: &mut Vec<i32>) {
        sig.clear();
        for &(qi, pb) in factors {
            if pb == PauliBasis::X || pb == PauliBasis::Y {
                sig.extend_from_slice(self.at.slice(li, qi, 0));
            }
            if pb == PauliBasis::Z || pb == PauliBasis::Y {
                sig.extend_from_slice(self.at.slice(li, qi, 1));
            }
        }
        parity_reduce_sorted_from(sig, 0);
    }
}

/// Fused backward sweep: when `include_tau` is true and `sk.axis_q` is non-empty, packs
/// `[targets 0..ncols | group locs ncols..ncols+nx | axis_q ncols+nx..ncols+nx+A]` into a
/// single sweep and a single `SweepCsr`, eliminating the second `tau_at` sweep entirely.
fn build_fault_columns_fused(
    sk: &Skeleton,
    def: &Circuit,
    include_tau: bool,
) -> Result<FaultColumns> {
    let ncols = sk.targets.len();
    let mut xid = Vec::new();
    for (g, qs) in sk.group_qubits.iter().enumerate() {
        for i in 0..qs.len() {
            xid.push((g, i));
        }
    }
    let mut read_cols: Vec<Vec<i32>> = vec![Vec::new(); sk.reads.len()];
    for (c, recs) in sk.targets.iter().enumerate() {
        for &j in recs {
            read_cols[j as usize].push(c as i32);
        }
    }
    let nx = xid.len();
    let (num_cols, end, end_base) = if include_tau && !sk.axis_q.is_empty() {
        (
            ncols + nx + sk.axis_q.len(),
            Some(sk.axis_q.as_slice()),
            ncols + nx,
        )
    } else {
        (ncols + nx, None, 0)
    };
    let (at, x_start) = backward_sweep(
        sk,
        def,
        num_cols,
        end,
        end_base,
        Some(&read_cols),
        Some(ncols),
        Some(ncols),
        true,
    )?;
    Ok(FaultColumns { xid, at, x_start })
}

/// Determinism-only backward sweep: computes `x_start` on `0..ncols` without recording any
/// noise slots, group locations, or axis pullbacks.
fn build_x_start_only(sk: &Skeleton, def: &Circuit) -> Result<XStart> {
    let ncols = sk.targets.len();
    let mut read_cols: Vec<Vec<i32>> = vec![Vec::new(); sk.reads.len()];
    for (c, recs) in sk.targets.iter().enumerate() {
        for &j in recs {
            read_cols[j as usize].push(c as i32);
        }
    }
    let (_, x_start) = backward_sweep(
        sk,
        def,
        ncols,
        None,
        0,
        Some(&read_cols),
        None,
        Some(ncols),
        false,
    )?;
    Ok(x_start)
}

// ============================================================================
// Purely algebraic determinism check & exact Z4 Gaussian sum (zero bare state)
// ============================================================================

fn transpose_chunk<F>(
    nrows: usize,
    c0: usize,
    c1: usize,
    row_word: F,
    off: &mut Vec<usize>,
    cur: &mut Vec<usize>,
    idx: &mut Vec<i32>,
) where
    F: Fn(usize, usize) -> u64,
{
    let w0 = c0 >> 6;
    let w1 = (c1 + 63) >> 6;
    let last = if (c1 & 63) != 0 {
        (1u64 << (c1 & 63)) - 1
    } else {
        !0u64
    };
    off.clear();
    off.resize(c1 - c0 + 1, 0);
    for i in 0..nrows {
        for w in w0..w1 {
            let mut b = row_word(i, w);
            if w + 1 == w1 {
                b &= last;
            }
            while b != 0 {
                off[(w - w0) * 64 + b.trailing_zeros() as usize + 1] += 1;
                b &= b - 1;
            }
        }
    }
    for j in 1..off.len() {
        off[j] += off[j - 1];
    }
    idx.resize(off[c1 - c0], 0);
    cur.clear();
    cur.extend_from_slice(&off[..c1 - c0]);
    for i in 0..nrows {
        for w in w0..w1 {
            let mut b = row_word(i, w);
            if w + 1 == w1 {
                b &= last;
            }
            while b != 0 {
                let col = (w - w0) * 64 + b.trailing_zeros() as usize;
                idx[cur[col]] = i as i32;
                cur[col] += 1;
                b &= b - 1;
            }
        }
    }
}

fn nondeterministic_columns(wm: &WriterModel, x_start: &XStart) -> Vec<usize> {
    let num_axes = wm.axes.len();
    let n = wm.sk.n;
    let r = wm.r;
    let t_total = wm.d + wm.o;
    if t_total == 0 {
        return Vec::new();
    }

    // Clifford-only fast path: with no magic axes, column t is non-deterministic iff x_start[:, t] != 0.
    if num_axes == 0 {
        let mut bad = Vec::new();
        match x_start {
            XStart::Sparse { off, .. } => {
                for t in 0..t_total {
                    if off[t + 1] > off[t] {
                        bad.push(t);
                    }
                }
            }
            XStart::Dense { words, cw } => {
                let tw = words_for(t_total);
                let mut any_x = vec![0u64; tw];
                for wire in 0..n {
                    let row = &words[wire * *cw..wire * *cw + tw];
                    for w in 0..tw {
                        any_x[w] |= row[w];
                    }
                }
                if (t_total & 63) != 0 {
                    any_x[tw - 1] &= (1u64 << (t_total & 63)) - 1;
                }
                for (w, &word) in any_x.iter().enumerate() {
                    let mut b = word;
                    while b != 0 {
                        bad.push(w * 64 + b.trailing_zeros() as usize);
                        b &= b - 1;
                    }
                }
            }
            XStart::Empty => {}
        }
        return bad;
    }

    let mut rot_n = vec![0i32; num_axes];
    for gr in &wm.groups {
        for (vi, &(a, s)) in gr.v_axis.iter().enumerate() {
            if a < 0 {
                continue;
            }
            let delta = s * gr.gate.rotation_count((vi + 1) as u32);
            rot_n[a as usize] = (rot_n[a as usize] + delta).rem_euclid(8);
        }
    }
    let mut wa = vec![0u8; num_axes];
    for a in 0..num_axes {
        let mult = if wm.axes[a].b != 0 { -1 } else { 1 };
        wa[a] = (rot_n[a] * mult).rem_euclid(4) as u8;
    }

    // Fully reduced echelon of X(axis_p0) (low-bit pivot) storing folded k-vectors directly
    // (width `rw` instead of `aw`, eliminating the per-column axis-combination unpack).
    let nw = words_for(n);
    let rw = words_for(r).max(1);
    let mut rows: Vec<Vec<u64>> = Vec::new();
    let mut row_k: Vec<Vec<u64>> = Vec::new();
    let mut pivot_row = vec![-1i32; n];
    let mut app: Vec<i32> = Vec::new();
    for a in 0..num_axes {
        let mut v = wm.sk.axis_p0[a].x.clone();
        v.resize(nw, 0);
        let mut rk = vec![0u64; rw];
        let ka = &wm.axes[a].k;
        let ncp = ka.len().min(rw);
        rk[..ncp].copy_from_slice(&ka[..ncp]);
        app.clear();
        for w in 0..nw {
            let mut b = v[w];
            while b != 0 {
                let q = w * 64 + b.trailing_zeros() as usize;
                if q < n && pivot_row[q] >= 0 {
                    app.push(pivot_row[q]);
                }
                b &= b - 1;
            }
        }
        for &idx in &app {
            xorw(&mut v, &rows[idx as usize]);
            xorw(&mut rk, &row_k[idx as usize]);
        }
        let h = v.iter().enumerate().find_map(|(w, &val)| {
            if val != 0 {
                Some(w * 64 + val.trailing_zeros() as usize)
            } else {
                None
            }
        });
        let Some(h) = h else {
            continue;
        };
        for i in 0..rows.len() {
            if getb(&rows[i], h) {
                xorw(&mut rows[i], &v);
                xorw(&mut row_k[i], &rk);
            }
        }
        pivot_row[h] = rows.len() as i32;
        rows.push(v);
        row_k.push(rk);
    }

    let tw = words_for(t_total);
    let mut wnnz = vec![0usize; tw];
    let tmask = if (t_total & 63) != 0 {
        (1u64 << (t_total & 63)) - 1
    } else {
        !0u64
    };
    match x_start {
        XStart::Sparse { off, .. } => {
            for w in 0..tw {
                wnnz[w] += off[t_total.min((w + 1) * 64)] - off[w * 64];
            }
        }
        XStart::Dense { words, cw } => {
            for wire in 0..n {
                for w in 0..tw {
                    let mask = if w + 1 == tw { tmask } else { !0u64 };
                    wnnz[w] += (words[wire * *cw + w] & mask).count_ones() as usize;
                }
            }
        }
        XStart::Empty => {}
    }
    for a in 0..num_axes {
        let iw = &wm.axes[a].img.w;
        for w in 0..tw {
            let v = iw.get(w).copied().unwrap_or(0);
            let mask = if w + 1 == tw { tmask } else { !0u64 };
            wnnz[w] += (v & mask).count_ones() as usize;
        }
    }

    let budget = 2 * (n + num_axes) * tw;
    let mut bad = Vec::new();
    let mut x = vec![0u64; nw];
    let mut kb = vec![0u64; rw];
    let mut alpha = vec![0u8; r];
    let mut alpha_on = vec![false; r];
    let mut alpha_list: Vec<usize> = Vec::new();
    let mut beta: Vec<Vec<u64>> = vec![Vec::new(); r];
    let mut brow_on = vec![false; r];
    let mut brows: Vec<usize> = Vec::new();

    let mut xoff = Vec::new();
    let mut ioff = Vec::new();
    let mut cur = Vec::new();
    let mut xidx = Vec::new();
    let mut iidx = Vec::new();

    let mut tw0 = 0usize;
    while tw0 < tw {
        let mut tw1 = tw0 + 1;
        let mut acc = wnnz[tw0];
        while tw1 < tw && acc + wnnz[tw1] <= budget {
            acc += wnnz[tw1];
            tw1 += 1;
        }
        let c0 = tw0 * 64;
        let c1 = t_total.min(tw1 * 64);
        let (xo_slice, xi_slice): (&[usize], &[i32]) = match x_start {
            XStart::Sparse { off, wire } => (&off[c0..=c1], wire.as_slice()),
            XStart::Dense { words, cw } => {
                transpose_chunk(
                    n,
                    c0,
                    c1,
                    |w, tw_i| words[w * *cw + tw_i],
                    &mut xoff,
                    &mut cur,
                    &mut xidx,
                );
                (&xoff, &xidx)
            }
            XStart::Empty => {
                xoff.clear();
                xoff.resize(c1 - c0 + 1, 0);
                xidx.clear();
                (&xoff, &xidx)
            }
        };
        transpose_chunk(
            num_axes,
            c0,
            c1,
            |a, tw_i| wm.axes[a].img.w.get(tw_i).copied().unwrap_or(0),
            &mut ioff,
            &mut cur,
            &mut iidx,
        );

        for t in c0..c1 {
            let j = t - c0;
            app.clear();
            for &wire in &xi_slice[xo_slice[j]..xo_slice[j + 1]] {
                let pr = pivot_row[wire as usize];
                if pr >= 0 {
                    app.push(pr);
                }
            }
            if app.is_empty() && xo_slice[j + 1] > xo_slice[j] {
                bad.push(t);
                continue;
            }
            kb.fill(0);
            if !app.is_empty() {
                for &wire in &xi_slice[xo_slice[j]..xo_slice[j + 1]] {
                    let wu = wire as usize;
                    x[wu >> 6] |= 1u64 << (wu & 63);
                }
                for &idx in &app {
                    xorw(&mut x, &rows[idx as usize]);
                    xorw(&mut kb, &row_k[idx as usize]);
                }
                let nz = x.iter().any(|&w| w != 0);
                x.fill(0);
                if nz {
                    bad.push(t);
                    continue;
                }
            }

            for w in 0..rw {
                let mut b = kb[w];
                while b != 0 {
                    let i = w * 64 + b.trailing_zeros() as usize;
                    if i >= r {
                        break;
                    }
                    alpha[i] = 2;
                    if !alpha_on[i] {
                        alpha_on[i] = true;
                        alpha_list.push(i);
                    }
                    b &= b - 1;
                }
            }
            for &ax_i in &iidx[ioff[j]..ioff[j + 1]] {
                let a = ax_i as usize;
                let w_a = wa[a];
                if w_a == 0 {
                    continue;
                }
                let ka = &wm.axes[a].k;
                for (w, &word) in ka.iter().enumerate() {
                    let mut b = word;
                    while b != 0 {
                        let i = w * 64 + b.trailing_zeros() as usize;
                        if i >= r {
                            break;
                        }
                        alpha[i] = (alpha[i] + w_a) & 3;
                        if !alpha_on[i] {
                            alpha_on[i] = true;
                            alpha_list.push(i);
                        }
                        if (w_a & 1) != 0 {
                            if beta[i].is_empty() {
                                beta[i] = vec![0u64; rw];
                            }
                            if !brow_on[i] {
                                brow_on[i] = true;
                                brows.push(i);
                            }
                            for u in 0..ka.len().min(rw) {
                                beta[i][u] ^= ka[u];
                            }
                        }
                        b &= b - 1;
                    }
                }
            }

            let mut det = true;
            for &i in &alpha_list {
                if (alpha[i] & 3) != 0 {
                    det = false;
                }
                alpha[i] = 0;
                alpha_on[i] = false;
            }
            alpha_list.clear();
            for &i in &brows {
                beta[i][i >> 6] &= !(1u64 << (i & 63));
                if beta[i].iter().any(|&w| w != 0) {
                    det = false;
                }
                beta[i].fill(0);
                brow_on[i] = false;
            }
            brows.clear();
            if !det {
                bad.push(t);
            }
        }
        tw0 = tw1;
    }

    bad
}

struct GaussZ4 {
    zero: bool,
    h: i32,
    p8: i32,
}

fn gauss_z4(mut alpha: Vec<u8>, mut adj: Vec<Vec<u64>>) -> GaussZ4 {
    let m = alpha.len();
    let mw = words_for(m).max(1);
    for row in &mut adj {
        row.resize(mw, 0);
    }
    let mut g = GaussZ4 {
        zero: false,
        h: 0,
        p8: 0,
    };
    let mut k_const = 0i32;
    let mut alive = vec![true; m];
    let mut ni: Vec<usize> = Vec::new();
    let mut ms: Vec<usize> = Vec::new();
    let mut ni_mask = vec![0u64; mw];
    let mut ms_mask = vec![0u64; mw];

    let fill_nbrs = |adj_row: &[u64], out: &mut Vec<usize>| {
        out.clear();
        for (w, &word) in adj_row.iter().enumerate() {
            let mut b = word;
            while b != 0 {
                out.push(w * 64 + b.trailing_zeros() as usize);
                b &= b - 1;
            }
        }
    };

    for i in 0..m {
        if !alive[i] {
            continue;
        }
        let ai = (alpha[i] & 3) as i32;
        ni_mask.copy_from_slice(&adj[i]);
        fill_nbrs(&ni_mask, &mut ni);
        for &k in &ni {
            adj[k][i >> 6] &= !(1u64 << (i & 63));
        }
        adj[i].fill(0);
        alive[i] = false;

        if (ai & 1) != 0 {
            g.h += 1;
            g.p8 += if ai == 1 { 1 } else { 7 };
            let delta = 4 - ai;
            for &k in &ni {
                alpha[k] = ((alpha[k] as i32 + delta) & 3) as u8;
                let row = &mut adj[k];
                for w in 0..mw {
                    row[w] ^= ni_mask[w];
                }
                row[k >> 6] ^= 1u64 << (k & 63);
            }
            continue;
        }
        if ni.is_empty() {
            if ai == 2 {
                g.zero = true;
                return g;
            }
            continue;
        }
        let c = ai >> 1;
        let j = ni[0];
        let s = &ni[1..];
        let aj = (alpha[j] & 3) as i32;
        ms_mask.copy_from_slice(&adj[j]);
        fill_nbrs(&ms_mask, &mut ms);
        for &k in &ms {
            adj[k][j >> 6] &= !(1u64 << (j & 63));
        }
        adj[j].fill(0);
        alive[j] = false;

        // s_mask = ni_mask without j
        ni_mask[j >> 6] &= !(1u64 << (j & 63));

        g.h += 2;
        k_const = (k_const + aj * c) & 3;
        let s_delta = 4 + aj * (1 - 2 * c);
        for &k in s {
            alpha[k] = ((alpha[k] as i32 + s_delta) & 3) as u8;
        }
        if (aj & 1) != 0 {
            for &k in s {
                let row = &mut adj[k];
                for w in 0..mw {
                    row[w] ^= ni_mask[w];
                }
                row[k >> 6] ^= 1u64 << (k & 63);
            }
        }
        if c != 0 {
            for &mm in &ms {
                alpha[mm] = (alpha[mm] + 2) & 3;
            }
        }
        // Diagonal contributions from s ∩ ms:
        for w in 0..mw {
            let mut both = ni_mask[w] & ms_mask[w];
            while both != 0 {
                let u = w * 64 + both.trailing_zeros() as usize;
                alpha[u] = (alpha[u] + 2) & 3;
                both &= both - 1;
            }
        }
        // Off-diagonal symmetric bipartite toggle between s and ms:
        for &k in s {
            let row = &mut adj[k];
            for w in 0..mw {
                row[w] ^= ms_mask[w];
            }
            row[k >> 6] &= !(1u64 << (k & 63));
        }
        for &mm in &ms {
            let row = &mut adj[mm];
            for w in 0..mw {
                row[w] ^= ni_mask[w];
            }
            row[mm >> 6] &= !(1u64 << (mm & 63));
        }
    }
    g.p8 = (g.p8 + 2 * k_const) & 7;
    g
}

struct ColExpPrep {
    ech: LowEchelon,
    rot_n: Vec<i32>,
    nw: usize,
    aw: usize,
}

impl ColExpPrep {
    fn new(wm: &WriterModel) -> Self {
        let sk = &wm.sk;
        let num_axes = wm.axes.len();
        let nw = words_for(sk.n);
        let aw = num_axes / 64 + 1;
        let mut ech = LowEchelon::new();
        for a in 0..num_axes {
            let mut v = sk.axis_p0[a].x.clone();
            v.resize(nw, 0);
            let mut cb = vec![0u64; aw];
            cb[a >> 6] |= 1u64 << (a & 63);
            if ech.reduce(&mut v, &mut cb) {
                ech.insert(v, cb);
            }
        }
        let mut rot_n = vec![0i32; num_axes];
        for gr in &wm.groups {
            for (vi, &(a, s)) in gr.v_axis.iter().enumerate() {
                if a < 0 {
                    continue;
                }
                rot_n[a as usize] = (rot_n[a as usize]
                    + s * gr.gate.rotation_count((vi + 1) as u32))
                .rem_euclid(8);
            }
        }
        Self { ech, rot_n, nw, aw }
    }

    fn expectation(&self, wm: &WriterModel, t: usize) -> f64 {
        let sk = &wm.sk;
        let num_axes = wm.axes.len();
        let n = sk.n;
        let r = wm.r;
        if sk.targets[t].is_empty() {
            return 1.0;
        }
        let mut p_op = Pauli::identity(n);
        let mut ny = 0usize;
        for &j in &sk.targets[t] {
            let (b, q) = sk.reads[j as usize];
            match b {
                PauliBasis::X => p_op.set_x(q),
                PauliBasis::Y => {
                    p_op.set_x(q);
                    p_op.set_z(q);
                    ny += 1;
                }
                PauliBasis::Z => p_op.set_z(q),
            }
        }
        p_op.phase = (ny & 3) as u8;
        for &op in sk.ops.iter().rev() {
            conj_backward(&mut p_op, op);
        }

        let mut x = p_op.x.clone();
        x.resize(self.nw, 0);
        let mut cb = vec![0u64; self.aw];
        if self.ech.reduce(&mut x, &mut cb) {
            return 0.0;
        }

        let mut w_op = p_op;
        let mut b_b = 0i32;
        let rw = words_for(r).max(1);
        let mut kb = vec![0u64; rw];
        for (w, &word) in cb.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let a = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if a >= num_axes {
                    break;
                }
                w_op.mul_assign(&sk.axis_p0[a]);
                b_b ^= wm.axes[a].b as i32;
                for u in 0..wm.axes[a].k.len().min(rw) {
                    kb[u] ^= wm.axes[a].k[u];
                }
            }
        }
        let mut ph8 = 2 * (w_op.phase as i32 & 3) + 4 * b_b;
        let mut c0 = 0i32;
        let mut loc = vec![-1i32; r];
        let mut vars: Vec<usize> = Vec::new();
        let mut lid = |i: usize| -> usize {
            if loc[i] < 0 {
                loc[i] = vars.len() as i32;
                vars.push(i);
            }
            loc[i] as usize
        };
        let mut wa_axes: Vec<(usize, u8)> = Vec::new();
        for a in 0..num_axes {
            if !getb(&wm.axes[a].img.w, t) {
                continue;
            }
            ph8 -= self.rot_n[a];
            c0 += self.rot_n[a] * (wm.axes[a].b as i32);
            let mult = if wm.axes[a].b != 0 { -1 } else { 1 };
            let wa = (self.rot_n[a] * mult).rem_euclid(4) as u8;
            if wa == 0 {
                continue;
            }
            wa_axes.push((a, wa));
            for (w, &word) in wm.axes[a].k.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let i = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if i < r {
                        lid(i);
                    }
                }
            }
        }
        for (w, &word) in kb.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if i < r {
                    lid(i);
                }
            }
        }
        let m = vars.len();
        let mw = words_for(m).max(1);
        let mut alpha = vec![0u8; m];
        let mut adj = vec![vec![0u64; mw]; m];
        for (w, &word) in kb.iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let i = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if i < r {
                    alpha[loc[i] as usize] = 2;
                }
            }
        }
        let mut ka_loc = Vec::new();
        for &(a, wa) in &wa_axes {
            ka_loc.clear();
            for (w, &word) in wm.axes[a].k.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let i = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if i < r {
                        ka_loc.push(loc[i] as usize);
                    }
                }
            }
            for &li in &ka_loc {
                alpha[li] = (alpha[li] + wa) & 3;
            }
            if (wa & 1) != 0 {
                for x1 in 0..ka_loc.len() {
                    for y1 in (x1 + 1)..ka_loc.len() {
                        let (u, v) = (ka_loc[x1], ka_loc[y1]);
                        adj[u][v >> 6] ^= 1u64 << (v & 63);
                        adj[v][u >> 6] ^= 1u64 << (u & 63);
                    }
                }
            }
        }
        let g = gauss_z4(alpha, adj);
        if g.zero {
            return 0.0;
        }
        ph8 = (ph8 + 2 * c0 + g.p8).rem_euclid(8);
        let mag = if (g.h & 1) != 0 {
            0.5f64.sqrt() * 2.0f64.powi(-(g.h - 1) / 2)
        } else {
            2.0f64.powi(-g.h / 2)
        };
        if ph8 == 0 {
            mag
        } else {
            -mag
        }
    }
}

// ============================================================================
// Canonical coordinates (SPEC §2) + t_c + canonical violation check
// ============================================================================

struct Canon {
    r: usize,
    m: usize,
    kappa: Vec<Vec<u64>>,
    hidden: Vec<Vec<i32>>,
    bhat: Vec<u8>,
}

fn canonical_coordinates(wm: &WriterModel) -> Result<Canon> {
    let num_axes = wm.axes.len();
    let rw_cap = words_for(wm.r).max(1);
    let mut pivot = vec![false; num_axes];
    let mut kappa = vec![Vec::new(); num_axes];
    let mut hidden = vec![Vec::new(); num_axes];
    let mut bhat = vec![0u8; num_axes];

    let mut g_ech = LowEchelon::new();
    let mut piv_axes: Vec<usize> = Vec::new();
    for a in 0..num_axes {
        let mut v = wm.axes[a].k.clone();
        let mut c = vec![0u64; rw_cap];
        if g_ech.reduce(&mut v, &mut c) {
            let mut u = vec![0u64; rw_cap];
            flipb(&mut u, piv_axes.len());
            kappa[a] = u.clone();
            xorw(&mut u, &c);
            g_ech.insert(v, u);
            pivot[a] = true;
            piv_axes.push(a);
        } else {
            kappa[a] = c;
        }
    }
    let r = piv_axes.len();
    let rw = words_for(r);
    for k in &mut kappa {
        k.resize(rw, 0);
    }

    // Use precomputed axis_p0[a] = U^dag Q_a U directly:
    //   U^dag (prod_{i in c_a} Q_i) U = prod_{i in c_a} axis_p0[i]
    // avoids O((A - r) * |sk.ops|) backward skeleton pullbacks; and because U^dag (.) U is
    // a Pauli isomorphism with X(p0) == 0 for every stabilizer cycle c_a, the Z-support of p0
    // gives the exact same hidden-syndrome basis and coordinates at half the echelon width.
    let mut hdn = LowEchelon::new();
    let mut m = 0usize;
    let hw = words_for((num_axes - r).min(wm.sk.n)).max(1);
    let mut p0_op = Pauli::identity(wm.sk.n);
    let mut c_buf = vec![0u64; hw];
    for a in 0..num_axes {
        if pivot[a] {
            continue;
        }
        p0_op.x.copy_from_slice(&wm.sk.axis_p0[a].x);
        p0_op.z.copy_from_slice(&wm.sk.axis_p0[a].z);
        p0_op.phase = wm.sk.axis_p0[a].phase;
        for (w, &word) in kappa[a].iter().enumerate() {
            let mut bits = word;
            while bits != 0 {
                let t = w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                p0_op.mul_assign(&wm.sk.axis_p0[piv_axes[t]]);
            }
        }
        let s = p0_op.pulled_sign();
        if s < 0 {
            let mut what = format!("{{{a}");
            for (t, &pa) in piv_axes.iter().enumerate() {
                if getb(&kappa[a], t) {
                    what.push_str(&format!(",{pa}"));
                }
            }
            what.push('}');
            return Err(XtimError::compile(format!(
                "xdem writer: theory check failed: product of axes {what} is not +- a stabilizer"
            )));
        }
        bhat[a] = s as u8;
        let mut v = p0_op.z.clone();
        c_buf.fill(0);
        if hdn.reduce(&mut v, &mut c_buf) {
            let mut u = vec![0u64; hw];
            flipb(&mut u, m);
            xorw(&mut u, &c_buf);
            hdn.insert(v, u);
            hidden[a].push(m as i32);
            m += 1;
        } else {
            for (w, &word) in c_buf.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let t = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if t < m {
                        hidden[a].push(t as i32);
                    }
                }
            }
        }
    }

    Ok(Canon {
        r,
        m,
        kappa,
        hidden,
        bhat,
    })
}

struct TcPoint {
    record: i32,
    detector: i32,
    step: i32,
}

fn last_detector_point(p: &ParsedStim) -> Result<TcPoint> {
    let mut t = TcPoint {
        record: -1,
        detector: -1,
        step: -1,
    };
    for (d, recs) in p.detectors.iter().enumerate() {
        for r in parity_reduced(recs.clone()) {
            if r > t.record {
                t.record = r;
                t.detector = d as i32;
            }
        }
    }
    if t.record < 0 {
        return Ok(t);
    }
    let mut k = 0i32;
    for (i, ins) in p.circuit.stream.iter().enumerate() {
        if matches!(ins, InstrKind::Measure { .. }) {
            if k == t.record {
                t.step = p.stream_step[i];
                return Ok(t);
            }
            k += 1;
        }
    }
    Err(XtimError::compile(
        "detector references an out-of-range measurement",
    ))
}

fn late_group_count(p: &ParsedStim, step_c: i32) -> usize {
    let mut count = 0usize;
    for (i, ins) in p.circuit.stream.iter().enumerate() {
        if let InstrKind::Gate { gate, .. } = ins {
            if gate.is_nonclifford() && p.stream_step[i] < step_c {
                count += if *gate == GateKind::CH { 2 } else { 1 };
            }
        }
    }
    count
}

fn canonical_violation(p: &ParsedStim, tcp: &TcPoint) -> Option<String> {
    let meas: Vec<usize> = p
        .circuit
        .stream
        .iter()
        .enumerate()
        .filter_map(|(i, ins)| matches!(ins, InstrKind::Measure { .. }).then_some(i))
        .collect();
    let line_of = |r: usize| p.stream_line[meas[r]].to_string();
    let tc_desc = if tcp.record >= 0 {
        format!(
            "the last detector record (record #{} of D{}, line {})",
            tcp.record,
            tcp.detector,
            line_of(tcp.record as usize)
        )
    } else {
        "t_c = the start of the circuit (no detector reads a record)".to_string()
    };
    let mut first: Option<String> = None;
    let mut more = 0usize;
    let mut note = |why: String| {
        if first.is_none() {
            first = Some(why);
        } else {
            more += 1;
        }
    };
    for (&oid, raw_recs) in &p.observables {
        let recs = parity_reduced(raw_recs.clone());
        let l_name = format!("observable L{oid}");
        let Some(&r) = recs.last() else {
            note(format!("{l_name} reads no record (none measured after {tc_desc})"));
            continue;
        };
        let s = p.stream_step[meas[r as usize]];
        if s > tcp.step {
            continue;
        }
        let rel = if s == tcp.step {
            "by the same instruction"
        } else {
            "before it"
        };
        note(format!(
            "{l_name} reads no record measured after {tc_desc}: its latest, record #{r} (line {}), is measured {rel}",
            line_of(r as usize)
        ));
    }

    let mut last_nc: Option<usize> = None;
    for (i, ins) in p.circuit.stream.iter().enumerate() {
        if let InstrKind::Gate { gate, .. } = ins {
            if gate.is_nonclifford() && p.stream_step[i] > tcp.step {
                last_nc = Some(i);
            }
        }
    }
    if let Some(lnc) = last_nc {
        let nc_name = match &p.circuit.stream[lnc] {
            InstrKind::Gate { gate, .. } => format!(
                "the last non-Clifford gate ({}, line {})",
                gate.name(),
                p.stream_line[lnc]
            ),
            _ => String::new(),
        };
        for (i, ins) in p.circuit.stream[..lnc].iter().enumerate() {
            if p.stream_step[i] <= tcp.step {
                continue;
            }
            match ins {
                InstrKind::Noise(nd) => {
                    if nd.probs.iter().any(|&q| q > 0.0) {
                        note(format!(
                            "noise {} at line {} acts between {tc_desc} and {nc_name}",
                            nd.channel.name(),
                            p.stream_line[i]
                        ));
                    }
                }
                InstrKind::Measure { readout_flip_p, .. } if *readout_flip_p > 0.0 => {
                    let r = meas.binary_search(&i).unwrap_or(0);
                    note(format!(
                        "noisy measurement at line {} (record #{r}, readout flip p={readout_flip_p}) acts between {tc_desc} and {nc_name}",
                        p.stream_line[i]
                    ));
                }
                _ => {}
            }
        }
    }

    first.map(|mut msg| {
        if more > 0 {
            msg.push_str(&format!(" (and {more} more violation(s))"));
        }
        msg
    })
}

// ============================================================================
// Exact FWHT channel solver (Stim categorical -> independent mechanisms)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum SolveStatus {
    Ok,
    OverMixing,
    Negative,
}

fn fwht(a: &mut [f64]) {
    let g = a.len();
    let mut h = 1usize;
    while h < g {
        let mut i = 0usize;
        while i < g {
            for j in i..(i + h) {
                let x = a[j];
                let y = a[j + h];
                a[j] = x + y;
                a[j + h] = x - y;
            }
            i += 2 * h;
        }
        h <<= 1;
    }
}

fn solve_pauli_channel_fwht(
    merged: &BTreeMap<Vec<i32>, f64>,
    out: &mut Vec<(Vec<i32>, f64)>,
) -> SolveStatus {
    out.clear();
    if merged.is_empty() {
        return SolveStatus::Ok;
    }
    if merged.len() == 1 {
        let (sg, &pr) = merged.iter().next().unwrap();
        if pr > 0.0 {
            out.push((sg.clone(), pr));
        }
        return SolveStatus::Ok;
    }
    // Collect distinct target IDs
    let mut ids: Vec<i32> = Vec::new();
    for sg in merged.keys() {
        ids.extend_from_slice(sg);
    }
    ids.sort_unstable();
    ids.dedup();
    let uw = words_for(ids.len());
    let mut row_of_bit = vec![-1i32; uw * 64];
    let mut rows: Vec<Vec<u64>> = Vec::new();

    let mut coords: Vec<(u64, f64)> = Vec::with_capacity(merged.len());
    for (sg, &pr) in merged {
        let mut cur = vec![0u64; uw];
        for &t in sg {
            let pos = ids.binary_search(&t).unwrap();
            cur[pos >> 6] ^= 1u64 << (pos & 63);
        }
        let mut c = 0u64;
        loop {
            let lb = cur.iter().enumerate().find_map(|(w, &x)| {
                if x != 0 {
                    Some(w * 64 + x.trailing_zeros() as usize)
                } else {
                    None
                }
            });
            let Some(lb) = lb else { break };
            let r = row_of_bit[lb];
            if r < 0 {
                let nr = rows.len();
                row_of_bit[lb] = nr as i32;
                if nr < 64 {
                    c |= 1u64 << nr;
                }
                rows.push(cur);
                break;
            }
            let ru = r as usize;
            for w in 0..uw {
                cur[w] ^= rows[ru][w];
            }
            if ru < 64 {
                c ^= 1u64 << ru;
            }
        }
        coords.push((c, pr));
    }

    let m = rows.len();
    if m == 0 {
        return SolveStatus::Ok;
    }
    debug_assert!(m <= 20);
    let g = 1usize << m;
    let mut a = vec![0.0f64; g];
    for &(co, pr) in &coords {
        a[co as usize] += pr;
    }
    fwht(&mut a);
    let s0 = a[0];
    for v in &mut a {
        let d = *v - s0;
        if !(1.0 + d > 1e-12) {
            return SolveStatus::OverMixing;
        }
        *v = d.ln_1p();
    }
    fwht(&mut a);
    let scale = -2.0 / (g as f64);
    let mut q = vec![0.0f64; g];
    for h in 1..g {
        q[h] = -(scale * a[h]).exp_m1() / 2.0;
        if q[h] < -1e-12 {
            return SolveStatus::Negative;
        }
    }
    // Gray walk: matches dem_solve_channel.cpp order
    let mut cur = vec![0u64; uw];
    for step in 1..g {
        let r = step.trailing_zeros() as usize;
        for w in 0..uw {
            cur[w] ^= rows[r][w];
        }
        let h = step ^ (step >> 1);
        if q[h] > 0.0 {
            let mut sig = Vec::new();
            for w in 0..uw {
                let mut x = cur[w];
                while x != 0 {
                    sig.push(ids[w * 64 + x.trailing_zeros() as usize]);
                    x &= x - 1;
                }
            }
            out.push((sig, q[h]));
        }
    }
    SolveStatus::Ok
}

/// Generator-basis solver for 1-qubit (2 generators, 3 slots) and 2-qubit (4 generators, 15 slots)
/// Pauli channels. Eliminates `BTreeMap<Vec<i32>, f64>`, per-alternative `Sig` materialization,
/// and `binary_search` over target IDs via a single linear merge of the 2 or 4 generator slices,
/// bitset lexicographic ordering, stack FWHT, and direct bitset-to-LineKey emission.
struct GenChannelSolver {
    ids: Vec<i32>,
    gen_masks: Vec<u8>,
    gen_bits: Vec<u64>, // up to 4 * uw
    alt_bits: Vec<u64>, // up to 15 * uw
    alt_p: [f64; 15],
    order: [usize; 15],
    row_of_bit: Vec<i32>,
    rows: Vec<u64>,     // up to 4 * uw
    cur: Vec<u64>,      // uw
}

const PAULI_CODE_MASK: [u8; 4] = [0, 1, 3, 2]; // I=0, X=1, Y=3(X^Z), Z=2

#[inline]
fn cmp_bitset_lex(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
    for w in 0..a.len() {
        let diff = a[w] ^ b[w];
        if diff != 0 {
            let bit = diff.trailing_zeros();
            let m = 1u64 << bit;
            if (a[w] & m) != 0 {
                let b_above = (b[w] >> bit) != 0 || b[w + 1..].iter().any(|&x| x != 0);
                return if b_above {
                    std::cmp::Ordering::Less
                } else {
                    std::cmp::Ordering::Greater
                };
            } else {
                let a_above = (a[w] >> bit) != 0 || a[w + 1..].iter().any(|&x| x != 0);
                return if a_above {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Less
                };
            }
        }
    }
    std::cmp::Ordering::Equal
}

fn solve_uniform_fwht<const NG: usize>(p_each: f64) -> (SolveStatus, [f64; 16]) {
    let g = 1usize << NG;
    let mut a = [p_each; 16];
    a[0] = 0.0;
    fwht(&mut a[..g]);
    let s0 = a[0];
    for v in &mut a[..g] {
        let d = *v - s0;
        if !(1.0 + d > 1e-12) {
            return (SolveStatus::OverMixing, [0.0; 16]);
        }
        *v = d.ln_1p();
    }
    fwht(&mut a[..g]);
    let scale = -2.0 / (g as f64);
    let mut q = [0.0f64; 16];
    for h in 1..g {
        q[h] = -(scale * a[h]).exp_m1() / 2.0;
        if q[h] < -1e-12 {
            return (SolveStatus::Negative, [0.0; 16]);
        }
    }
    (SolveStatus::Ok, q)
}

impl GenChannelSolver {
    fn new() -> Self {
        Self {
            ids: Vec::new(),
            gen_masks: Vec::new(),
            gen_bits: Vec::new(),
            alt_bits: Vec::new(),
            alt_p: [0.0; 15],
            order: [0; 15],
            row_of_bit: Vec::new(),
            rows: Vec::new(),
            cur: Vec::new(),
        }
    }

    fn merge_sorted_slices<const NG: usize>(&mut self, slices: [&[i32]; NG]) {
        let mut idx = [0usize; NG];
        loop {
            let mut min_v = i32::MAX;
            let mut found = false;
            for g in 0..NG {
                if idx[g] < slices[g].len() {
                    let v = slices[g][idx[g]];
                    if !found || v < min_v {
                        min_v = v;
                        found = true;
                    }
                }
            }
            if !found {
                break;
            }
            let mut mask = 0u8;
            for g in 0..NG {
                if idx[g] < slices[g].len() && slices[g][idx[g]] == min_v {
                    mask |= 1u8 << g;
                    idx[g] += 1;
                }
            }
            self.ids.push(min_v);
            self.gen_masks.push(mask);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn solve_and_emit<const NG: usize, FAbsorb, FEmit>(
        &mut self,
        fc_slices: [&[i32]; NG],
        slot_probs: &[(u8, f64)],
        uniform_cached: Option<(SolveStatus, [f64; 16])>,
        channel_name: &str,
        stream_idx: usize,
        approx_thresh: f64,
        has_groups: bool,
        mut absorb: FAbsorb,
        mut emit: FEmit,
    ) -> Result<()>
    where
        FAbsorb: FnMut(f64),
        FEmit: FnMut(&[i32], &[u64], f64, &mut FAbsorb),
    {
        self.ids.clear();
        self.gen_masks.clear();
        self.merge_sorted_slices(fc_slices);

        let n_ids = self.ids.len();
        if n_ids == 0 {
            if has_groups {
                for &(_, pr) in slot_probs {
                    if pr > 0.0 {
                        absorb(pr);
                    }
                }
            }
            return Ok(());
        }
        let uw = words_for(n_ids);
        let gb_len = NG * uw;
        if self.gen_bits.len() < gb_len {
            self.gen_bits.resize(gb_len, 0);
        }
        self.gen_bits[..gb_len].fill(0);
        for (pos, &m) in self.gen_masks.iter().enumerate() {
            let w = pos >> 6;
            let bit = 1u64 << (pos & 63);
            for g in 0..NG {
                if (m & (1u8 << g)) != 0 {
                    self.gen_bits[g * uw + w] |= bit;
                }
            }
        }

        let max_alts = slot_probs.len();
        if self.alt_bits.len() < max_alts * uw {
            self.alt_bits.resize(max_alts * uw, 0);
        }
        let mut n_alt = 0usize;
        let mut max_chan_arg = 0.0f64;
        for &(mask, pr) in slot_probs {
            if pr <= 0.0 {
                continue;
            }
            if pr > max_chan_arg {
                max_chan_arg = pr;
            }
            let dst = &mut self.alt_bits[n_alt * uw..(n_alt + 1) * uw];
            dst.fill(0);
            for g in 0..NG {
                if (mask & (1u8 << g)) != 0 {
                    let src = &self.gen_bits[g * uw..(g + 1) * uw];
                    for w in 0..uw {
                        dst[w] ^= src[w];
                    }
                }
            }
            if dst.iter().all(|&x| x == 0) {
                if has_groups {
                    absorb(pr);
                }
            } else {
                self.alt_p[n_alt] = pr;
                self.order[n_alt] = n_alt;
                n_alt += 1;
            }
        }
        if n_alt == 0 {
            return Ok(());
        }
        if n_alt == 1 {
            emit(&self.ids, &self.alt_bits[0..uw], self.alt_p[0], &mut absorb);
            return Ok(());
        }

        // Insertion sort <= 15 entries into exact lexicographic Sig order.
        for i in 1..n_alt {
            let key_idx = self.order[i];
            let mut j = i;
            while j > 0 {
                let prev_idx = self.order[j - 1];
                let a = &self.alt_bits[prev_idx * uw..(prev_idx + 1) * uw];
                let b = &self.alt_bits[key_idx * uw..(key_idx + 1) * uw];
                if cmp_bitset_lex(a, b) == std::cmp::Ordering::Greater {
                    self.order[j] = prev_idx;
                    j -= 1;
                } else {
                    break;
                }
            }
            self.order[j] = key_idx;
        }

        // Merge adjacent equal bitsets in place.
        let mut n_uniq = 1usize;
        for i in 1..n_alt {
            let cur_idx = self.order[i];
            let prev_idx = self.order[n_uniq - 1];
            let a = &self.alt_bits[prev_idx * uw..(prev_idx + 1) * uw];
            let b = &self.alt_bits[cur_idx * uw..(cur_idx + 1) * uw];
            if a == b {
                self.alt_p[prev_idx] += self.alt_p[cur_idx];
            } else {
                self.order[n_uniq] = cur_idx;
                n_uniq += 1;
            }
        }

        if n_uniq == 1 {
            let idx = self.order[0];
            if self.alt_p[idx] > 0.0 {
                emit(&self.ids, &self.alt_bits[idx * uw..(idx + 1) * uw], self.alt_p[idx], &mut absorb);
            }
            return Ok(());
        }

        // GF(2) elimination into <= NG rows (lowest-bit pivots).
        let nbits = uw * 64;
        if self.row_of_bit.len() < nbits {
            self.row_of_bit.resize(nbits, -1);
        }
        if self.rows.len() < NG * uw {
            self.rows.resize(NG * uw, 0);
        }
        if self.cur.len() < uw {
            self.cur.resize(uw, 0);
        }
        let mut piv_bits = [0usize; 4];
        let mut m = 0usize;
        let mut coords = [0usize; 15];
        for ui in 0..n_uniq {
            let idx = self.order[ui];
            self.cur[..uw].copy_from_slice(&self.alt_bits[idx * uw..(idx + 1) * uw]);
            let mut c = 0usize;
            loop {
                let mut lb = usize::MAX;
                for w in 0..uw {
                    let x = self.cur[w];
                    if x != 0 {
                        lb = w * 64 + x.trailing_zeros() as usize;
                        break;
                    }
                }
                if lb == usize::MAX {
                    break;
                }
                let r = self.row_of_bit[lb];
                if r < 0 {
                    self.row_of_bit[lb] = m as i32;
                    piv_bits[m] = lb;
                    self.rows[m * uw..(m + 1) * uw].copy_from_slice(&self.cur[..uw]);
                    c |= 1usize << m;
                    m += 1;
                    break;
                }
                let ru = r as usize;
                let row = &self.rows[ru * uw..(ru + 1) * uw];
                for w in 0..uw {
                    self.cur[w] ^= row[w];
                }
                c ^= 1usize << ru;
            }
            coords[ui] = c;
        }
        for &lb in &piv_bits[..m] {
            self.row_of_bit[lb] = -1;
        }

        let g = 1usize << m;
        let (st, q) = if m == NG && n_uniq == g - 1 && uniform_cached.is_some() {
            uniform_cached.unwrap()
        } else {
            let mut a = [0.0f64; 16];
            for ui in 0..n_uniq {
                a[coords[ui]] += self.alt_p[self.order[ui]];
            }
            fwht(&mut a[..g]);
            let s0 = a[0];
            let mut st = SolveStatus::Ok;
            for v in &mut a[..g] {
                let d = *v - s0;
                if !(1.0 + d > 1e-12) {
                    st = SolveStatus::OverMixing;
                    break;
                }
                *v = d.ln_1p();
            }
            let mut q = [0.0f64; 16];
            if st == SolveStatus::Ok {
                fwht(&mut a[..g]);
                let scale = -2.0 / (g as f64);
                for h in 1..g {
                    q[h] = -(scale * a[h]).exp_m1() / 2.0;
                    if q[h] < -1e-12 {
                        st = SolveStatus::Negative;
                        break;
                    }
                }
            }
            (st, q)
        };

        if st != SolveStatus::Ok {
            if !(approx_thresh > 0.0) {
                let msg = match st {
                    SolveStatus::OverMixing => format!(
                        "{channel_name} at deferred stream index {stream_idx}: over-mixing categorical channel; not exactly DEM-convertible"
                    ),
                    SolveStatus::Negative => format!(
                        "Encountered {channel_name} at deferred stream index {stream_idx}: channel is not a product of independent mechanisms; \
                         requires `approximate_disjoint_errors`"
                    ),
                    SolveStatus::Ok => unreachable!(),
                };
                return Err(XtimError::compile(msg));
            }
            if max_chan_arg > approx_thresh {
                return Err(XtimError::compile(format!(
                    "{channel_name} at deferred stream index {stream_idx}: probability argument ({max_chan_arg}) exceeds approximate_disjoint_errors ({approx_thresh})"
                )));
            }
            for ui in 0..n_uniq {
                let idx = self.order[ui];
                let pr = self.alt_p[idx];
                if pr > 0.0 {
                    emit(&self.ids, &self.alt_bits[idx * uw..(idx + 1) * uw], pr, &mut absorb);
                }
            }
            return Ok(());
        }

        // Gray walk matching dem_solve_channel.cpp order, emitting bitsets directly.
        self.cur[..uw].fill(0);
        for step in 1..g {
            let r = step.trailing_zeros() as usize;
            let row = &self.rows[r * uw..(r + 1) * uw];
            for w in 0..uw {
                self.cur[w] ^= row[w];
            }
            let h = step ^ (step >> 1);
            if q[h] > 0.0 {
                emit(&self.ids, &self.cur[..uw], q[h], &mut absorb);
            }
        }
        Ok(())
    }
}

// ============================================================================
// LeanKeyBuilder & LeanLineAccumulator (SPEC §2, xdem_lean.cpp)
// ============================================================================

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TimeKey {
    step: i32,
    ordinal: i32,
    mech: i32,
}

struct LineKey {
    side: u8,
    f: Vec<i32>,
    tau: Vec<i32>,
    lt: Vec<(i32, u8)>,
    gt: Vec<(i32, u8)>,
}

impl LineKey {
    fn new() -> Self {
        Self {
            side: 0,
            f: Vec::new(),
            tau: Vec::new(),
            lt: Vec::new(),
            gt: Vec::new(),
        }
    }

    #[inline]
    fn clear(&mut self, side: u8) {
        self.side = side;
        self.f.clear();
        self.tau.clear();
        self.lt.clear();
        self.gt.clear();
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.f.is_empty() && self.tau.is_empty() && self.lt.is_empty() && self.gt.is_empty()
    }

    #[inline]
    fn hash64(&self) -> u64 {
        let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ (self.side as u64);
        let mut mix = |v: u64| {
            h ^= v
                .wrapping_add(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(h << 6)
                .wrapping_add(h >> 2);
        };
        mix(self.f.len() as u64);
        for &v in &self.f {
            mix(v as u32 as u64);
        }
        mix(self.tau.len() as u64);
        for &v in &self.tau {
            mix(v as u32 as u64);
        }
        mix(self.lt.len() as u64);
        for &(a, e) in &self.lt {
            mix(((a as u32 as u64) << 8) | (e as u64));
        }
        mix(self.gt.len() as u64);
        for &(a, e) in &self.gt {
            mix(((a as u32 as u64) << 8) | (e as u64));
        }
        h
    }
}

struct LeanKeyBuilder {
    ncols: usize,
    nx: usize,
    gl: usize,
    img_nz: Vec<Vec<usize>>,
    elt: Vec<u8>,
    egt: Vec<u8>,
    axis_hit: Vec<bool>,
    axes_list: Vec<usize>,
    f: Vec<u64>,
    word_hit: Vec<bool>,
    words_list: Vec<usize>,
    x_buf: Vec<(usize, u32)>,
}

impl LeanKeyBuilder {
    fn new(axes: &[Axis], nx: usize, ncols: usize, gl: usize) -> Self {
        let w = words_for(ncols);
        let a_cnt = axes.len();
        let mut img_nz = vec![Vec::new(); a_cnt];
        for (a, ax) in axes.iter().enumerate() {
            for (wi, &word) in ax.img.w.iter().enumerate() {
                if word != 0 {
                    img_nz[a].push(wi);
                }
            }
        }
        Self {
            ncols,
            nx,
            gl,
            img_nz,
            elt: vec![0u8; a_cnt],
            egt: vec![0u8; a_cnt],
            axis_hit: vec![false; a_cnt],
            axes_list: Vec::new(),
            f: vec![0u64; w],
            word_hit: vec![false; w],
            words_list: Vec::new(),
            x_buf: Vec::new(),
        }
    }

    #[inline(always)]
    fn push_id(&mut self, id: usize, xid: &[(usize, usize)], key: &mut LineKey) {
        if id < self.ncols {
            key.f.push(id as i32);
        } else if id < self.ncols + self.nx {
            let (g, bit) = xid[id - self.ncols];
            if self.x_buf.last().map_or(true, |&(lg, _)| lg != g) {
                self.x_buf.push((g, 0));
            }
            self.x_buf.last_mut().unwrap().1 |= 1u32 << bit;
        } else {
            key.tau.push((id - self.ncols - self.nx) as i32);
        }
    }

    fn finish_into(&mut self, groups: &[Group], axes: &[Axis], key: &mut LineKey) {
        debug_assert!(key.f.windows(2).all(|w| w[0] < w[1]));
        if self.x_buf.is_empty() {
            return;
        }
        for &(g, xg) in &self.x_buf {
            let gr = &groups[g];
            let target_e = if g < self.gl {
                &mut self.elt
            } else {
                &mut self.egt
            };
            for &(v, e) in residue_terms(gr.gate, xg) {
                let (a, sgn) = gr.v_axis[v - 1];
                if a < 0 {
                    continue;
                }
                let au = a as usize;
                if !self.axis_hit[au] {
                    self.axis_hit[au] = true;
                    self.axes_list.push(au);
                }
                let delta = ((sgn * e) & 3) as u8;
                target_e[au] = (target_e[au] + 4 - delta) & 3;
            }
        }

        if self.axes_list.len() > 1 {
            self.axes_list.sort_unstable();
        }
        let mut any_fold = false;
        for &a in &self.axes_list {
            let mut lt = self.elt[a];
            let mut gt = self.egt[a];
            let folds = usize::from(lt == 2) + usize::from(gt == 2);
            if folds == 1 {
                if !any_fold {
                    any_fold = true;
                    for &col in &key.f {
                        let cu = col as usize;
                        let w = cu >> 6;
                        if !self.word_hit[w] {
                            self.word_hit[w] = true;
                            self.words_list.push(w);
                        }
                        self.f[w] ^= 1u64 << (cu & 63);
                    }
                    key.f.clear();
                }
                for &w in &self.img_nz[a] {
                    if !self.word_hit[w] {
                        self.word_hit[w] = true;
                        self.words_list.push(w);
                    }
                    self.f[w] ^= axes[a].img.w[w];
                }
            }
            if lt == 2 {
                lt = 0;
            }
            if gt == 2 {
                gt = 0;
            }
            if lt != 0 {
                key.lt.push((a as i32, lt));
            }
            if gt != 0 {
                key.gt.push((a as i32, gt));
            }
            self.elt[a] = 0;
            self.egt[a] = 0;
            self.axis_hit[a] = false;
        }
        self.axes_list.clear();

        if any_fold {
            self.words_list.sort_unstable();
            for &w in &self.words_list {
                let mut b = self.f[w];
                while b != 0 {
                    key.f.push((w * 64 + b.trailing_zeros() as usize) as i32);
                    b &= b - 1;
                }
                self.f[w] = 0;
                self.word_hit[w] = false;
            }
            self.words_list.clear();
        }
    }

    fn build_into(
        &mut self,
        groups: &[Group],
        axes: &[Axis],
        xid: &[(usize, usize)],
        sig: &[i32],
        side: u8,
        key: &mut LineKey,
    ) {
        key.clear(side);
        self.x_buf.clear();
        for &id_raw in sig {
            self.push_id(id_raw as usize, xid, key);
        }
        self.finish_into(groups, axes, key);
    }

    #[allow(clippy::too_many_arguments)]
    fn build_into_bitset(
        &mut self,
        groups: &[Group],
        axes: &[Axis],
        xid: &[(usize, usize)],
        ids: &[i32],
        bits: &[u64],
        side: u8,
        key: &mut LineKey,
    ) {
        key.clear(side);
        self.x_buf.clear();
        for (w, &word) in bits.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let pos = w * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                self.push_id(ids[pos] as usize, xid, key);
            }
        }
        self.finish_into(groups, axes, key);
    }
}

#[inline(never)]
fn xor_compose(p_acc: f64, p: f64) -> f64 {
    p_acc + p - 2.0 * p_acc * p
}

/// Flat-arena line accumulator with an open-addressed `u32` index hash table:
/// stores every distinct `LineKey` exactly ONCE in contiguous arena arrays (zero per-key `Vec`
/// allocations and zero key cloning).
struct LeanLineAccumulator {
    key_side: Vec<u8>,
    key_hash: Vec<u64>,
    f_off: Vec<u32>,
    f_data: Vec<i32>,
    tau_off: Vec<u32>,
    tau_data: Vec<i32>,
    lt_off: Vec<u32>,
    lt_data: Vec<(i32, u8)>,
    gt_off: Vec<u32>,
    gt_data: Vec<(i32, u8)>,
    buckets: Vec<u32>,
    mechs: Vec<(u32, f64, TimeKey)>,
    any_rot: bool,
}

impl LeanLineAccumulator {
    fn new() -> Self {
        Self {
            key_side: Vec::new(),
            key_hash: Vec::new(),
            f_off: vec![0],
            f_data: Vec::new(),
            tau_off: vec![0],
            tau_data: Vec::new(),
            lt_off: vec![0],
            lt_data: Vec::new(),
            gt_off: vec![0],
            gt_data: Vec::new(),
            buckets: vec![u32::MAX; 64],
            mechs: Vec::new(),
            any_rot: false,
        }
    }

    #[inline]
    fn key_f(&self, id: usize) -> &[i32] {
        &self.f_data[self.f_off[id] as usize..self.f_off[id + 1] as usize]
    }
    #[inline]
    fn key_tau(&self, id: usize) -> &[i32] {
        &self.tau_data[self.tau_off[id] as usize..self.tau_off[id + 1] as usize]
    }
    #[inline]
    fn key_lt(&self, id: usize) -> &[(i32, u8)] {
        &self.lt_data[self.lt_off[id] as usize..self.lt_off[id + 1] as usize]
    }
    #[inline]
    fn key_gt(&self, id: usize) -> &[(i32, u8)] {
        &self.gt_data[self.gt_off[id] as usize..self.gt_off[id + 1] as usize]
    }

    #[inline]
    fn key_eq(&self, id: usize, k: &LineKey) -> bool {
        self.key_side[id] == k.side
            && self.key_f(id) == k.f.as_slice()
            && self.key_tau(id) == k.tau.as_slice()
            && self.key_lt(id) == k.lt.as_slice()
            && self.key_gt(id) == k.gt.as_slice()
    }

    fn grow_buckets(&mut self) {
        let new_cap = (self.buckets.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut nb = vec![u32::MAX; new_cap];
        for (id, &h) in self.key_hash.iter().enumerate() {
            let mut slot = (h as usize) & mask;
            while nb[slot] != u32::MAX {
                slot = (slot + 1) & mask;
            }
            nb[slot] = id as u32;
        }
        self.buckets = nb;
    }

    fn add(&mut self, key: &LineKey, p: f64, t: TimeKey) {
        if !(p > 0.0) || key.is_empty() {
            return;
        }
        if !key.lt.is_empty() || !key.gt.is_empty() {
            self.any_rot = true;
        }
        if (self.key_side.len() + 1) * 10 >= self.buckets.len() * 7 {
            self.grow_buckets();
        }
        let h = key.hash64();
        let mask = self.buckets.len() - 1;
        let mut slot = (h as usize) & mask;
        let kid = loop {
            let cur = self.buckets[slot];
            if cur == u32::MAX {
                let id = self.key_side.len() as u32;
                self.key_side.push(key.side);
                self.key_hash.push(h);
                self.f_data.extend_from_slice(&key.f);
                self.f_off.push(self.f_data.len() as u32);
                self.tau_data.extend_from_slice(&key.tau);
                self.tau_off.push(self.tau_data.len() as u32);
                self.lt_data.extend_from_slice(&key.lt);
                self.lt_off.push(self.lt_data.len() as u32);
                self.gt_data.extend_from_slice(&key.gt);
                self.gt_off.push(self.gt_data.len() as u32);
                self.buckets[slot] = id;
                break id;
            }
            let id = cur as usize;
            if self.key_hash[id] == h && self.key_eq(id, key) {
                break cur;
            }
            slot = (slot + 1) & mask;
        };
        self.mechs.push((kid, p, t));
    }

    /// Reconstruct plain-DEM flip probabilities when `has_groups && !any_rot`.
    fn into_plain_acc(self) -> BTreeMap<Vec<i32>, f64> {
        let mut acc: BTreeMap<Vec<i32>, f64> = BTreeMap::new();
        for (kid, mp, _) in &self.mechs {
            let f = self.key_f(*kid as usize);
            if !f.is_empty() {
                if let Some(e) = acc.get_mut(f) {
                    *e = xor_compose(*e, *mp);
                } else {
                    acc.insert(f.to_vec(), *mp);
                }
            }
        }
        acc
    }

    /// Merge mechanisms into file lines. With `want_mech_lines`, also returns, for every
    /// mechanism index, the id of the file line it was folded into (empty otherwise).
    fn to_file(
        mut self,
        d: usize,
        o: usize,
        canon: &Canon,
        axes: Vec<Axis>,
        want_mech_lines: bool,
    ) -> Result<(XdemFile, Vec<u32>)> {
        // Free interning hash table immediately before merge.
        self.buckets = Vec::new();
        self.key_hash = Vec::new();

        let k_keys = self.key_side.len();
        let a_cnt = axes.len();
        let mut mech_line: Vec<u32> = if want_mech_lines {
            vec![u32::MAX; self.mechs.len()]
        } else {
            Vec::new()
        };

        let (line_key, line_p) = {
            let m_mechs = self.mechs.len();
            let mut order: Vec<u32> = (0..m_mechs as u32).collect();
            order.sort_by_key(|&i| self.mechs[i as usize].2);
            let mut last_of = vec![0u32; k_keys];
            for (r, &mi) in order.iter().enumerate() {
                last_of[self.mechs[mi as usize].0 as usize] = r as u32;
            }

            // Zero-image axis prune (exact, matching xdem_lean.cpp)
            let w_img = axes.first().map_or(0, |a| a.img.w.len());
            let mut zid = vec![-1i32; a_cnt];
            let mut zimg: Vec<u64> = Vec::new();
            let mut nz = 0usize;
            for (a, ax) in axes.iter().enumerate() {
                if ax.img.w.iter().any(|&w| w != 0) {
                    zid[a] = nz as i32;
                    nz += 1;
                    zimg.extend_from_slice(&ax.img.w);
                }
            }
            let aw = words_for(nz);

            // Flat open-addressed class interning over (tau & Z, odd & Z) directly into c_ax.
            let mut c_ax: Vec<i32> = Vec::new();
            let mut c_off: Vec<u32> = vec![0];
            let mut c_mid: Vec<u32> = Vec::new();
            let mut c_bits: Vec<u64> = Vec::new();
            let mut cls_of_key = vec![0u32; k_keys];
            {
                let mut bcap = 16usize;
                while bcap < k_keys.saturating_mul(2) {
                    bcap <<= 1;
                }
                let bmask = bcap - 1;
                let mut cbuck = vec![-1i32; bcap];
                let mut chash: Vec<u64> = Vec::with_capacity(k_keys);
                let mut ut: Vec<i32> = Vec::new();
                let mut uo: Vec<i32> = Vec::new();
                for k in 0..k_keys {
                    ut.clear();
                    uo.clear();
                    for &a in self.key_tau(k) {
                        let za = zid[a as usize];
                        if za >= 0 {
                            ut.push(za);
                        }
                    }
                    let lt = self.key_lt(k);
                    let gt = self.key_gt(k);
                    let (mut i, mut j) = (0usize, 0usize);
                    while i < lt.len() || j < gt.len() {
                        let a = if j >= gt.len() || (i < lt.len() && lt[i].0 <= gt[j].0) {
                            lt[i].0
                        } else {
                            gt[j].0
                        };
                        let mut e = 0u8;
                        if i < lt.len() && lt[i].0 == a {
                            e += lt[i].1;
                            i += 1;
                        }
                        if j < gt.len() && gt[j].0 == a {
                            e += gt[j].1;
                            j += 1;
                        }
                        if (e & 1) != 0 {
                            let za = zid[a as usize];
                            if za >= 0 {
                                uo.push(za);
                            }
                        }
                    }
                    let mut h =
                        0x9e37_79b9_7f4a_7c15u64 ^ ((ut.len() as u64) << 32) ^ (uo.len() as u64);
                    for &x in &ut {
                        h ^= (x as u32 as u64)
                            .wrapping_add(0x9e37_79b9_7f4a_7c15)
                            .wrapping_add(h << 6)
                            .wrapping_add(h >> 2);
                    }
                    h ^= u64::MAX
                        .wrapping_add(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(h << 6)
                        .wrapping_add(h >> 2);
                    for &x in &uo {
                        h ^= (x as u32 as u64)
                            .wrapping_add(0x9e37_79b9_7f4a_7c15)
                            .wrapping_add(h << 6)
                            .wrapping_add(h >> 2);
                    }
                    let mut slot = (h as usize) & bmask;
                    let cid = loop {
                        let cur = cbuck[slot];
                        if cur < 0 {
                            let c = c_mid.len() as u32;
                            let start = c_ax.len();
                            c_ax.extend_from_slice(&ut);
                            let mid = c_ax.len();
                            c_mid.push(mid as u32);
                            c_ax.extend_from_slice(&uo);
                            c_off.push(c_ax.len() as u32);
                            let b0 = c_bits.len();
                            c_bits.resize(b0 + 2 * aw, 0);
                            for &ax_z in &c_ax[start..mid] {
                                let zu = ax_z as usize;
                                c_bits[b0 + (zu >> 6)] |= 1u64 << (zu & 63);
                            }
                            for &ax_z in &c_ax[mid..c_ax.len()] {
                                let zu = ax_z as usize;
                                c_bits[b0 + aw + (zu >> 6)] |= 1u64 << (zu & 63);
                            }
                            chash.push(h);
                            cbuck[slot] = c as i32;
                            break c;
                        }
                        let cu = cur as usize;
                        if chash[cu] == h {
                            let t0 = c_off[cu] as usize;
                            let tm = c_mid[cu] as usize;
                            let t1 = c_off[cu + 1] as usize;
                            if tm - t0 == ut.len()
                                && t1 - tm == uo.len()
                                && c_ax[t0..tm] == ut[..]
                                && c_ax[tm..t1] == uo[..]
                            {
                                break cu as u32;
                            }
                        }
                        slot = (slot + 1) & bmask;
                    };
                    cls_of_key[k] = cid;
                }
            }

            let nc = c_mid.len();
            struct Class {
                lines: Vec<u32>,
                listed: bool,
                gen: i32,
                expire: u32,
            }
            let mut cls: Vec<Class> = (0..nc)
                .map(|_| Class {
                    lines: Vec::new(),
                    listed: false,
                    gen: 0,
                    expire: 0,
                })
                .collect();
            let mut open_line: Vec<i32> = vec![-1; k_keys];
            let mut line_key: Vec<u32> = Vec::new();
            let mut line_p: Vec<f64> = Vec::new();
            let mut is_open: Vec<bool> = Vec::new();
            // Adaptive active-class tracking: while <= 64 open unexpired classes exist, scan
            // `active_cls` directly (zero axis-bucket scanning); switch lazily to `by_tau`/`by_odd`
            // if open classes ever exceed 64.
            let mut indexed = false;
            let mut active_cls: Vec<u32> = Vec::new();
            let mut by_tau: Vec<Vec<(u32, i32)>> = Vec::new();
            let mut by_odd: Vec<Vec<(u32, i32)>> = Vec::new();
            let mut stamp = vec![-1i32; nc];
            let mut cand: Vec<u32> = Vec::new();
            let mut acc = vec![0u64; w_img];
            let mut now = 0i32;

            #[inline(always)]
            fn is_visible(
                c: usize,
                kc: usize,
                aw: usize,
                w_img: usize,
                c_bits: &[u64],
                zimg: &[u64],
                acc: &mut [u64],
            ) -> bool {
                if aw == 1 {
                    let s =
                        (c_bits[c * 2] & c_bits[kc * 2 + 1]) ^ (c_bits[kc * 2] & c_bits[c * 2 + 1]);
                    if s == 0 {
                        return false;
                    }
                    if (s & (s - 1)) == 0 {
                        return true;
                    }
                    let mut b = s;
                    while b != 0 {
                        let ax_z = b.trailing_zeros() as usize;
                        let im = &zimg[ax_z * w_img..(ax_z + 1) * w_img];
                        for q in 0..w_img {
                            acc[q] ^= im[q];
                        }
                        b &= b - 1;
                    }
                    let mut nzr = false;
                    for q in 0..w_img {
                        nzr |= acc[q] != 0;
                        acc[q] = 0;
                    }
                    return nzr;
                }
                let tc = &c_bits[c * 2 * aw..c * 2 * aw + aw];
                let oc = &c_bits[c * 2 * aw + aw..c * 2 * aw + 2 * aw];
                let tk = &c_bits[kc * 2 * aw..kc * 2 * aw + aw];
                let ok = &c_bits[kc * 2 * aw + aw..kc * 2 * aw + 2 * aw];
                let mut total_bits = 0u32;
                for w in 0..aw {
                    let s = (tc[w] & ok[w]) ^ (tk[w] & oc[w]);
                    if s != 0 {
                        total_bits += s.count_ones();
                        if total_bits >= 2 {
                            break;
                        }
                    }
                }
                if total_bits == 0 {
                    return false;
                }
                // Every axis in Z has nonzero img, so a weight-1 swap set is always visible!
                if total_bits == 1 {
                    return true;
                }
                for w in 0..aw {
                    let mut s = (tc[w] & ok[w]) ^ (tk[w] & oc[w]);
                    while s != 0 {
                        let ax_z = w * 64 + s.trailing_zeros() as usize;
                        let im = &zimg[ax_z * w_img..(ax_z + 1) * w_img];
                        for q in 0..w_img {
                            acc[q] ^= im[q];
                        }
                        s &= s - 1;
                    }
                }
                let mut nzr = false;
                for q in 0..w_img {
                    nzr |= acc[q] != 0;
                    acc[q] = 0;
                }
                nzr
            }

            for (r, &mi) in order.iter().enumerate() {
                let r_u32 = r as u32;
                let (mk_u32, mp, _) = self.mechs[mi as usize];
                let mk = mk_u32 as usize;
                let kc = cls_of_key[mk] as usize;
                let kc_empty = c_off[kc] == c_off[kc + 1];
                let was_listed = cls[kc].listed;
                let last = last_of[mk];

                if open_line[mk] >= 0 {
                    let id = open_line[mk] as usize;
                    line_p[id] = xor_compose(line_p[id], mp);
                    if want_mech_lines {
                        mech_line[mi as usize] = id as u32;
                    }
                    if last == r_u32 {
                        is_open[id] = false;
                        open_line[mk] = -1;
                    }
                } else {
                    let id = line_key.len();
                    line_key.push(mk_u32);
                    line_p.push(mp);
                    if want_mech_lines {
                        mech_line[mi as usize] = id as u32;
                    }
                    if last == r_u32 {
                        // Last occurrence of key mk: can never be joined later, so never track as open.
                        is_open.push(false);
                    } else if kc_empty {
                        // Pure-flip / zero-image class: commutes with everything, stays permanently open.
                        is_open.push(true);
                        open_line[mk] = id as i32;
                    } else {
                        is_open.push(true);
                        open_line[mk] = id as i32;
                        if cls[kc].expire <= r_u32 {
                            cls[kc].lines.clear();
                            cls[kc].expire = last;
                        } else if cls[kc].lines.is_empty() || last > cls[kc].expire {
                            cls[kc].expire = last;
                        }
                        cls[kc].lines.push(id as u32);
                        if !cls[kc].listed {
                            cls[kc].listed = true;
                            cls[kc].gen += 1;
                            if indexed {
                                let g = cls[kc].gen;
                                for &ax_z in &c_ax[c_off[kc] as usize..c_mid[kc] as usize] {
                                    by_tau[ax_z as usize].push((kc as u32, g));
                                }
                                for &ax_z in &c_ax[c_mid[kc] as usize..c_off[kc + 1] as usize] {
                                    by_odd[ax_z as usize].push((kc as u32, g));
                                }
                            } else {
                                active_cls.push(kc as u32);
                                if active_cls.len() > 64 {
                                    // Purge expired classes before paying the switch to indexed mode.
                                    let mut idx = 0usize;
                                    while idx < active_cls.len() {
                                        let c = active_cls[idx] as usize;
                                        if cls[c].expire <= r_u32 {
                                            cls[c].lines.clear();
                                            cls[c].listed = false;
                                            active_cls.swap_remove(idx);
                                        } else {
                                            idx += 1;
                                        }
                                    }
                                    if active_cls.len() > 64 {
                                        indexed = true;
                                        by_tau = vec![Vec::new(); nz];
                                        by_odd = vec![Vec::new(); nz];
                                        for &cu in &active_cls {
                                            let c = cu as usize;
                                            let g = cls[c].gen;
                                            for &ax_z in &c_ax[c_off[c] as usize..c_mid[c] as usize]
                                            {
                                                by_tau[ax_z as usize].push((cu, g));
                                            }
                                            for &ax_z in
                                                &c_ax[c_mid[c] as usize..c_off[c + 1] as usize]
                                            {
                                                by_odd[ax_z as usize].push((cu, g));
                                            }
                                        }
                                        active_cls.clear();
                                    }
                                }
                            }
                        }
                    }
                }

                // Pure-flip / zero-image event commutes with everything; and because `is_visible`
                // is symmetric, if `kc` was already listed before step `r` then by invariant no
                // other listed class `c != kc` can satisfy `is_visible(c, kc)`.
                if kc_empty || was_listed {
                    continue;
                }

                if !indexed {
                    let mut idx = 0usize;
                    while idx < active_cls.len() {
                        let c = active_cls[idx] as usize;
                        if cls[c].expire <= r_u32 {
                            cls[c].lines.clear();
                            cls[c].listed = false;
                            active_cls.swap_remove(idx);
                            continue;
                        }
                        if c != kc && is_visible(c, kc, aw, w_img, &c_bits, &zimg, &mut acc) {
                            for &lu in &cls[c].lines {
                                let l = lu as usize;
                                if is_open[l] {
                                    is_open[l] = false;
                                    open_line[line_key[l] as usize] = -1;
                                }
                            }
                            cls[c].lines.clear();
                            cls[c].listed = false;
                            active_cls.swap_remove(idx);
                            continue;
                        }
                        idx += 1;
                    }
                } else {
                    now += 1;
                    cand.clear();
                    for &ax_z in &c_ax[c_mid[kc] as usize..c_off[kc + 1] as usize] {
                        let v = &mut by_tau[ax_z as usize];
                        let mut keep = 0usize;
                        for idx in 0..v.len() {
                            let (cu, g) = v[idx];
                            let c = cu as usize;
                            if !cls[c].listed || cls[c].gen != g {
                                continue;
                            }
                            if cls[c].expire <= r_u32 {
                                cls[c].lines.clear();
                                cls[c].listed = false;
                                continue;
                            }
                            v[keep] = (cu, g);
                            keep += 1;
                            if c != kc && stamp[c] != now {
                                stamp[c] = now;
                                cand.push(cu);
                            }
                        }
                        v.truncate(keep);
                    }
                    for &ax_z in &c_ax[c_off[kc] as usize..c_mid[kc] as usize] {
                        let v = &mut by_odd[ax_z as usize];
                        let mut keep = 0usize;
                        for idx in 0..v.len() {
                            let (cu, g) = v[idx];
                            let c = cu as usize;
                            if !cls[c].listed || cls[c].gen != g {
                                continue;
                            }
                            if cls[c].expire <= r_u32 {
                                cls[c].lines.clear();
                                cls[c].listed = false;
                                continue;
                            }
                            v[keep] = (cu, g);
                            keep += 1;
                            if c != kc && stamp[c] != now {
                                stamp[c] = now;
                                cand.push(cu);
                            }
                        }
                        v.truncate(keep);
                    }
                    for &cu in &cand {
                        let c = cu as usize;
                        if !is_visible(c, kc, aw, w_img, &c_bits, &zimg, &mut acc) {
                            continue;
                        }
                        for &lu in &cls[c].lines {
                            let l = lu as usize;
                            if is_open[l] {
                                is_open[l] = false;
                                open_line[line_key[l] as usize] = -1;
                            }
                        }
                        cls[c].lines.clear();
                        cls[c].listed = false;
                    }
                }
            }
            (line_key, line_p)
        };
        // Drop mechanisms vector before allocating exact-capacity XdemFile CSR arrays.
        self.mechs = Vec::new();

        let nl = line_key.len();
        let mut tot_f = 0usize;
        let mut tot_tau = 0usize;
        let mut tot_lt = 0usize;
        let mut tot_gt = 0usize;
        for &kid_u32 in &line_key {
            let kid = kid_u32 as usize;
            tot_f += (self.f_off[kid + 1] - self.f_off[kid]) as usize;
            tot_tau += (self.tau_off[kid + 1] - self.tau_off[kid]) as usize;
            tot_lt += (self.lt_off[kid + 1] - self.lt_off[kid]) as usize;
            tot_gt += (self.gt_off[kid + 1] - self.gt_off[kid]) as usize;
        }

        let mut flip_off = Vec::with_capacity(nl + 1);
        let mut tau_off = Vec::with_capacity(nl + 1);
        let mut rot_off = Vec::with_capacity(nl + 1);
        let mut late_off = Vec::with_capacity(nl + 1);
        flip_off.push(0);
        tau_off.push(0);
        rot_off.push(0);
        late_off.push(0);

        let mut file = XdemFile {
            extended: true,
            d,
            o,
            r: canon.r,
            m: canon.m,
            tc: 0,
            axes,
            p: line_p,
            flip_off,
            flip_cols: Vec::with_capacity(tot_f),
            tau_off,
            tau_ax: Vec::with_capacity(tot_tau),
            rot_off,
            rot: Vec::with_capacity(tot_lt),
            late_off,
            late: Vec::with_capacity(tot_gt),
            src_line: vec![-1; nl],
        };

        for (i, &kid_u32) in line_key.iter().enumerate() {
            let kid = kid_u32 as usize;
            if self.key_side[kid] == 0 {
                if file.tc != i {
                    return Err(XtimError::Internal(
                        "xdem writer: a line before t_c follows a line after it".into(),
                    ));
                }
                file.tc += 1;
            }
            file.flip_cols.extend_from_slice(self.key_f(kid));
            file.tau_ax.extend_from_slice(self.key_tau(kid));
            for &(a, e) in self.key_lt(kid) {
                file.rot.push(Rot { axis: a, e });
            }
            for &(a, e) in self.key_gt(kid) {
                file.late.push(Rot { axis: a, e });
            }
            file.flip_off.push(file.flip_cols.len() as u64);
            file.tau_off.push(file.tau_ax.len() as u64);
            file.rot_off.push(file.rot.len() as u64);
            file.late_off.push(file.late.len() as u64);
        }

        Ok((file, mech_line))
    }
}

// ============================================================================
// Plain Stim DEM emission (for Clifford-only or non-rotating circuits)
// ============================================================================

fn emit_plain_dem(
    p: &ParsedStim,
    d: usize,
    o: usize,
    acc: &BTreeMap<Vec<i32>, f64>,
) -> String {
    let mut out = String::with_capacity(acc.len() * 32 + d * 24 + p.observables.len() * 24);
    let mut covered = vec![false; (d + o).max(1)];
    for (sig, &prob) in acc {
        if prob <= 0.0 {
            continue;
        }
        out.push_str("error(");
        push_g17(&mut out, prob);
        out.push(')');
        for &t in sig {
            let tu = t as usize;
            if tu < covered.len() {
                covered[tu] = true;
            }
            if tu < d {
                out.push_str(" D");
                push_u32(&mut out, tu as u32);
            } else {
                out.push_str(" L");
                push_u32(&mut out, (tu - d) as u32);
            }
        }
        out.push('\n');
    }
    for det in 0..d {
        let coords = p.detector_coords.get(det).map(Vec::as_slice).unwrap_or(&[]);
        if !coords.is_empty() {
            out.push_str("detector(");
            for (i, &c) in coords.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_g19(&mut out, c);
            }
            out.push_str(") D");
            push_u32(&mut out, det as u32);
            out.push('\n');
        } else if !covered[det] {
            out.push_str("detector D");
            push_u32(&mut out, det as u32);
            out.push('\n');
        }
    }
    for &oid in p.observables.keys() {
        if !covered[d + oid] {
            out.push_str("logical_observable L");
            push_u32(&mut out, oid as u32);
            out.push('\n');
        }
    }
    out
}

fn plain_acc_to_xdem_file(d: usize, o: usize, acc: &BTreeMap<Vec<i32>, f64>) -> XdemFile {
    let mut nl = 0usize;
    let mut tot_f = 0usize;
    for (sig, &prob) in acc {
        if prob > 0.0 {
            nl += 1;
            tot_f += sig.len();
        }
    }
    let mut p = Vec::with_capacity(nl);
    let mut flip_off = Vec::with_capacity(nl + 1);
    let mut flip_cols = Vec::with_capacity(tot_f);
    flip_off.push(0);
    for (sig, &prob) in acc {
        if prob <= 0.0 {
            continue;
        }
        p.push(prob);
        flip_cols.extend_from_slice(sig);
        flip_off.push(flip_cols.len() as u64);
    }
    XdemFile {
        extended: false,
        d,
        o,
        r: 0,
        m: 0,
        tc: nl,
        axes: Vec::new(),
        p,
        flip_off,
        flip_cols,
        tau_off: vec![0; nl + 1],
        tau_ax: Vec::new(),
        rot_off: vec![0; nl + 1],
        rot: Vec::new(),
        late_off: vec![0; nl + 1],
        late: Vec::new(),
        src_line: vec![-1; nl],
    }
}

// ============================================================================
// Public entry point: compile_stim_to_xdem
// ============================================================================

pub(crate) struct RawDeterminism {
    pub d: usize,
    pub o: usize,
    pub det_parities: Vec<f64>,
    pub obs_parities: Vec<f64>,
    pub nondet: Vec<usize>,
    pub declared_obs: Vec<usize>,
}

pub(crate) fn canonical_report_from_parsed(parsed: &ParsedStim) -> Result<Option<String>> {
    let tcp = last_detector_point(parsed)?;
    Ok(canonical_violation(parsed, &tcp))
}

pub(crate) fn detector_determinism_raw_from_parsed(parsed: &ParsedStim) -> Result<RawDeterminism> {
    if parsed.circuit.inputs.iter().any(|p| !p.is_bits) {
        return Err(XtimError::compile(
            "detector_determinism: INPUT_QUBITS ports are not supported by closed-circuit determinism checks",
        ));
    }
    let coherent = coherentize_feedback_cow(&parsed.circuit)?;
    let mut inverts: Vec<bool> = Vec::new();
    for ins in &coherent.stream {
        if let InstrKind::Measure { invert, .. } = ins {
            inverts.push(*invert);
        }
    }
    let deferred = defer_measurements(&coherent)?;
    let mut reads: Vec<(PauliBasis, usize)> = Vec::with_capacity(inverts.len());
    for ins in &deferred.stream {
        if let InstrKind::Measure { basis, qubit, .. } = ins {
            reads.push((*basis, *qubit as usize));
        }
    }
    let wm = build_writer_model(parsed, &deferred, &reads)?;
    if !wm.diag_violations.is_empty() {
        return Err(XtimError::compile(format!(
            "detector_determinism: non-diagonal magic residue: {}",
            wm.diag_violations[0]
        )));
    }
    let x_start = build_x_start_only(&wm.sk, &deferred)?;
    let nondet = nondeterministic_columns(&wm, &x_start);

    let inv_sign = |recs: &[i32]| -> f64 {
        let mut cnt = 0usize;
        for &r in recs {
            if r >= 0 && (r as usize) < inverts.len() && inverts[r as usize] {
                cnt ^= 1;
            }
        }
        if cnt != 0 { -1.0 } else { 1.0 }
    };

    let prep = ColExpPrep::new(&wm);
    let mut det_parities = Vec::with_capacity(wm.d);
    for t in 0..wm.d {
        let raw = prep.expectation(&wm, t) * inv_sign(&wm.sk.targets[t]);
        det_parities.push(if raw.abs() < 5e-7 { 0.0 } else { raw });
    }
    let mut obs_parities = Vec::with_capacity(wm.o);
    for oi in 0..wm.o {
        let t = wm.d + oi;
        let raw = prep.expectation(&wm, t) * inv_sign(&wm.sk.targets[t]);
        obs_parities.push(if raw.abs() < 5e-7 { 0.0 } else { raw });
    }
    let declared_obs: Vec<usize> = parsed.observables.keys().copied().collect();
    Ok(RawDeterminism {
        d: wm.d,
        o: wm.o,
        det_parities,
        obs_parities,
        nondet,
        declared_obs,
    })
}

pub(crate) struct DemCoreOut {
    pub file: XdemFile,
    pub extended: bool,
    pub acc_plain: BTreeMap<Vec<i32>, f64>,
    pub detector_coords: Vec<Vec<f64>>,
    pub declared_obs: Vec<usize>,
    pub dropped_observables: Vec<usize>,
    pub absorbed_faults: u64,
    pub absorbed_mass: f64,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_for_dem(
    stim_text: &str,
    opts: CompileOptions,
    drop_gauge_observables: bool,
    trusted_detectors: &[usize],
    trusted_observables: &[usize],
) -> Result<DemCoreOut> {
    let parsed = parse_stim_circuit(stim_text)?;
    if parsed.circuit.inputs.iter().any(|p| !p.is_bits) {
        return Err(XtimError::compile(
            "export_dem: INPUT_QUBITS ports require the open-port compiler",
        ));
    }
    let declared_obs_all: Vec<usize> = parsed.observables.keys().copied().collect();
    let detector_coords = parsed.detector_coords.clone();

    let out = compile_core_from_parsed(
        parsed,
        opts,
        false,
        true,
        drop_gauge_observables,
        trusted_detectors,
        trusted_observables,
        None,
    )?;
    let dropped_observables = out.dropped_observables;
    let declared_obs: Vec<usize> = declared_obs_all
        .into_iter()
        .filter(|o| !dropped_observables.contains(o))
        .collect();
    Ok(DemCoreOut {
        file: out.file,
        extended: out.extended,
        acc_plain: out.acc_plain.unwrap_or_default(),
        detector_coords,
        declared_obs,
        dropped_observables,
        absorbed_faults: out.absorbed_faults,
        absorbed_mass: out.absorbed_mass,
    })
}

struct CoreOut {
    file: XdemFile,
    extended: bool,
    plain_text: Option<String>,
    acc_plain: Option<BTreeMap<Vec<i32>, f64>>,
    dropped_observables: Vec<usize>,
    absorbed_faults: u64,
    absorbed_mass: f64,
}

fn compile_core(stim_text: &str, opts: CompileOptions, want_plain_text: bool) -> Result<CoreOut> {
    let parsed = parse_stim_circuit(stim_text)?;
    if parsed.circuit.inputs.iter().any(|p| !p.is_bits) {
        return Err(XtimError::compile(
            "compile_stim_to_xdem: INPUT_QUBITS ports require the open-port compiler",
        ));
    }
    compile_core_from_parsed(parsed, opts, want_plain_text, false, false, &[], &[], None)
}

/// Open-port (`xdem 2`) compiler hook: the writer model's exact Pauli data for every file axis,
/// captured before the writer model is freed. File axis `a` is writer-model axis `a`.
#[derive(Debug, Clone, Default)]
pub(crate) struct AxisPullbacks {
    /// Qubit count of the deferred circuit (all wires start in `|0>`).
    pub n: usize,
    /// `axis_q[a]`: the axis `Q_a` at the end of the deferred circuit (positive Hermitian representative).
    pub axis_q: Vec<Pauli>,
    /// `axis_p0[a] = U^dag Q_a U`: the axis pulled back through the full Clifford skeleton onto `|0>^n`,
    /// with its exact phase.
    pub axis_p0: Vec<Pauli>,
    /// Noiseless expectation of every observable (`+1.0` = parity 0) of the deferred reads, excluding
    /// measurement-inversion (`!`) signs (the open-port compiler never emits inverted reads).
    pub obs_expectations: Vec<f64>,
    /// Request: trace every single physical fault alternative to the file line it fires.
    pub trace_faults: bool,
    /// Per user noise site (`origin_index`): the instruction's user-level qubits.
    pub site_qubits: Vec<Vec<usize>>,
    /// Traced faults (filled only when `trace_faults`), in stream order.
    pub traced: Vec<TracedFault>,
}

/// Location of a traced physical fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TracedSite {
    /// Target slot `slot` of user noise site `site` (slot = target index for 1-qubit channels, pair index
    /// for 2-qubit channels, `0` for `CORRELATED_ERROR`).
    Noise { site: usize, slot: usize },
    /// Classical readout flip of measurement record `record`.
    Readout { record: usize },
}

/// One physical fault alternative and the file line whose single firing is exactly that fault (`None`:
/// the fault acts trivially and was absorbed).
#[derive(Debug, Clone)]
pub(crate) struct TracedFault {
    pub site: TracedSite,
    /// `(user qubit, basis)` factors (empty for a readout flip).
    pub pauli: Vec<(usize, PauliBasis)>,
    pub line: Option<usize>,
}

/// Unresolved provenance of a traced fault (resolved to a file line once the lines are formed).
enum TracePending {
    Trivial,
    /// Index into `LeanLineAccumulator::mechs`.
    Mech(usize),
    /// Plain-DEM flip signature (no gauge groups).
    Plain(Vec<i32>),
}

/// Compiles like [`compile_stim_to_xdem`] and additionally returns the per-axis pulled-back Paulis
/// (the open-port compiler's stabilizer-code compression input) and, with `trace_faults`, the
/// single-fault line provenance (`AxisPullbacks::traced`). Byte-identical `xdem 1` output either way.
pub(crate) fn compile_stim_to_xdem_traced(
    stim_text: &str,
    opts: CompileOptions,
    trace_faults: bool,
) -> Result<(CompileResult, AxisPullbacks)> {
    let parsed = parse_stim_circuit(stim_text)?;
    let mut pb = AxisPullbacks {
        trace_faults,
        ..AxisPullbacks::default()
    };
    let out = compile_core_from_parsed(parsed, opts, true, false, false, &[], &[], Some(&mut pb))?;
    let text = if out.extended {
        let comment = format!(
            "# xdem absorbed faults={} mass={}",
            out.absorbed_faults,
            format_g17(out.absorbed_mass)
        );
        emit_with_comment(&out.file, Some(&comment))
    } else {
        out.plain_text.unwrap()
    };
    Ok((
        CompileResult {
            text,
            file: out.file,
            extended: out.extended,
            absorbed_faults: out.absorbed_faults,
            absorbed_mass: out.absorbed_mass,
        },
        pb,
    ))
}

#[allow(clippy::too_many_arguments)]
fn compile_core_from_parsed(
    mut parsed: ParsedStim,
    opts: CompileOptions,
    want_plain_text: bool,
    keep_plain_acc: bool,
    drop_gauge_observables: bool,
    trusted_detectors: &[usize],
    trusted_observables: &[usize],
    pullbacks: Option<&mut AxisPullbacks>,
) -> Result<CoreOut> {
    // Reject unsupported extensions for xdem cleanly
    let has_exp = parsed
        .circuit
        .stream
        .iter()
        .any(|ins| matches!(ins, InstrKind::Observable(_)));
    if has_exp {
        return Err(XtimError::compile(
            "PAULI_EXPECTATION columns are outside the xdem format (refusing)",
        ));
    }
    if !parsed.decisions.is_empty() && parsed.circuit.has_nonclifford() {
        return Err(XtimError::compile(
            "DECISION columns with non-Clifford gates are outside the xdem format (refusing)",
        ));
    }

    // Precompute source-tracked metadata before dropping parsed.circuit.
    let tcp = last_detector_point(&parsed)?;
    let gl = late_group_count(&parsed, tcp.step);
    let keep_circuit_for_canon = drop_gauge_observables && opts.require_canonical;
    let mut canon_err = if opts.require_canonical && !keep_circuit_for_canon {
        canonical_violation(&parsed, &tcp)
    } else {
        None
    };

    let mut pullbacks = pullbacks;
    let trace = pullbacks.as_ref().is_some_and(|pb| pb.trace_faults);
    // Stamp user noise site indices and collect user steps for noise sites & measurements.
    let mut site_step: Vec<i32> = Vec::new();
    let mut rec_step: Vec<i32> = Vec::new();
    for (i, ins) in parsed.circuit.stream.iter_mut().enumerate() {
        match ins {
            InstrKind::Noise(nd) => {
                nd.origin = InstrOrigin::UserSite;
                nd.origin_index = site_step.len() as i32;
                site_step.push(parsed.stream_step[i]);
                if trace {
                    if let Some(pb) = pullbacks.as_deref_mut() {
                        pb.site_qubits.push(nd.qubits.clone());
                    }
                }
            }
            InstrKind::Measure { .. } => {
                rec_step.push(parsed.stream_step[i]);
            }
            _ => {}
        }
    }

    // Coherentize all classical Pauli feedback -> pure Clifford gates, defer measurements,
    // extract readout flips, and free intermediate circuits eagerly.
    let (deferred, readout_flips) = {
        let coherent = coherentize_feedback_cow(&parsed.circuit)?;
        let deferred = defer_measurements(&coherent)?;
        let mut readout_flips: Vec<f64> = Vec::with_capacity(rec_step.len());
        for ins in &coherent.stream {
            if let InstrKind::Measure { readout_flip_p, .. } = ins {
                readout_flips.push(*readout_flip_p);
            }
        }
        (deferred, readout_flips)
    };
    if !keep_circuit_for_canon {
        parsed.circuit = Circuit::default();
        parsed.stream_line = Vec::new();
        parsed.stream_step = Vec::new();
    }

    // Terminal reads in record order.
    let mut reads: Vec<(PauliBasis, usize)> = Vec::with_capacity(rec_step.len());
    for ins in &deferred.stream {
        if let InstrKind::Measure { basis, qubit, .. } = ins {
            reads.push((*basis, *qubit as usize));
        }
    }
    let m_reads = reads.len();
    if m_reads != rec_step.len() {
        return Err(XtimError::Internal(
            "compile_stim_to_xdem: measurement count changed across deferral".into(),
        ));
    }

    // Build writer model (skeleton, CH expansion, forward/backward axis passes, diag check).
    let mut wm = build_writer_model(&parsed, &deferred, &reads)?;
    if !wm.diag_violations.is_empty() {
        let extra = if wm.diag_violations.len() > 1 {
            format!(" (and {} more such pair(s))", wm.diag_violations.len() - 1)
        } else {
            String::new()
        };
        return Err(XtimError::compile(format!(
            "xdem writer: a non-Clifford gate's residue does not stay diagonal: {}{extra}; \
             the format covers circuits whose location Z's never reach a later location as X/Y (refusing)",
            wm.diag_violations[0]
        )));
    }

    // Fused backward fault+tau column sweep + purely algebraic determinism gate.
    let mut fault_cols = build_fault_columns_fused(&wm.sk, &deferred, !wm.groups.is_empty())?;
    let mut raw_nd = nondeterministic_columns(&wm, &fault_cols.x_start);
    let mut dropped_observables: Vec<usize> = Vec::new();
    if drop_gauge_observables && !parsed.observables.is_empty() {
        for &t in &raw_nd {
            if t >= wm.d {
                let oi = t - wm.d;
                if !trusted_observables.contains(&oi) && parsed.observables.remove(&oi).is_some() {
                    dropped_observables.push(oi);
                }
            }
        }
        if !dropped_observables.is_empty() {
            dropped_observables.sort_unstable();
            wm = build_writer_model(&parsed, &deferred, &reads)?;
            fault_cols = build_fault_columns_fused(&wm.sk, &deferred, !wm.groups.is_empty())?;
            raw_nd = nondeterministic_columns(&wm, &fault_cols.x_start);
        }
    }
    if keep_circuit_for_canon {
        canon_err = canonical_violation(&parsed, &tcp);
        parsed.circuit = Circuit::default();
        parsed.stream_line = Vec::new();
        parsed.stream_step = Vec::new();
    }

    let nd: Vec<usize> = raw_nd
        .into_iter()
        .filter(|&t| {
            if t < wm.d {
                !trusted_detectors.contains(&t)
            } else {
                !trusted_observables.contains(&(t - wm.d))
            }
        })
        .collect();
    if !nd.is_empty() {
        let t0 = nd[0];
        let kind_str = if t0 < wm.d { "detector" } else { "observable" };
        let label = if t0 < wm.d {
            format!("D{t0}")
        } else {
            format!("L{}", t0 - wm.d)
        };
        let prep = ColExpPrep::new(&wm);
        let mut nd_targets = Vec::with_capacity(nd.len());
        let mut nd_exps = Vec::with_capacity(nd.len());
        for &t in &nd {
            nd_targets.push(if t < wm.d {
                format!("D{t}")
            } else {
                format!("L{}", t - wm.d)
            });
            let ev_t = prep.expectation(&wm, t);
            nd_exps.push(if ev_t.abs() < 5e-7 { 0.0 } else { ev_t });
        }
        let ev_abs = nd_exps[0].abs();
        return Err(XtimError::compile_nondet(
            format!(
                "non-deterministic {kind_str} {label} (noiseless parity expectation |<P>| = {ev_abs:.6}, not 1); \
                 not DEM-expressible"
            ),
            nd_targets,
            nd_exps,
        ));
    }
    fault_cols.x_start = XStart::Empty;

    if let Some(pb) = pullbacks.as_deref_mut() {
        pb.n = wm.sk.n;
        pb.axis_q = wm.sk.axis_q.clone();
        pb.axis_p0 = wm.sk.axis_p0.clone();
        let prep = ColExpPrep::new(&wm);
        pb.obs_expectations = (0..wm.o).map(|oi| prep.expectation(&wm, wm.d + oi)).collect();
    }

    let d = wm.d;
    let o = wm.o;
    let t_total = d + o;

    // Targets fed by each read (for readout flips).
    let mut targets_fed_by_read: Vec<Vec<i32>> = vec![Vec::new(); m_reads];
    for (t, recs) in wm.sk.targets.iter().enumerate() {
        for &j in recs {
            targets_fed_by_read[j as usize].push(t as i32);
        }
    }

    let has_groups = !wm.groups.is_empty();
    let (canon, xdem_axes, li_step) = if has_groups {
        let canon = canonical_coordinates(&wm)?;
        let mut xdem_axes = Vec::with_capacity(wm.axes.len());
        for a in 0..wm.axes.len() {
            xdem_axes.push(Axis {
                img: wm.axes[a].img.clone(),
                k: canon.kappa[a].clone(),
                hidden: canon.hidden[a].clone(),
                b: canon.bhat[a],
            });
        }
        let mut li_step = Vec::new();
        for ins in &deferred.stream {
            if let InstrKind::Noise(nd) = ins {
                let st = match nd.origin {
                    InstrOrigin::UserSite => site_step[nd.origin_index as usize],
                    InstrOrigin::ReadoutFold => rec_step[nd.origin_index as usize],
                    InstrOrigin::None => {
                        return Err(XtimError::Internal(
                            "deferred noise instruction missing provenance".into(),
                        ));
                    }
                };
                li_step.push(st);
            }
        }
        (Some(canon), xdem_axes, li_step)
    } else {
        (None, Vec::new(), Vec::new())
    };
    drop(site_step);

    let nx = fault_cols.xid.len();
    let mut key_builder = if has_groups {
        Some(LeanKeyBuilder::new(&xdem_axes, nx, t_total, gl))
    } else {
        None
    };
    let mut acc_xdem = LeanLineAccumulator::new();
    let mut acc_plain: BTreeMap<Vec<i32>, f64> = BTreeMap::new();
    let mut absorbed_faults = 0u64;
    let mut absorbed_mass = 0.0f64;

    let mut absorb = |prob: f64| {
        if prob > 0.0 {
            absorbed_mass += prob;
            absorbed_faults += 1;
        }
    };

    let mut sig = Vec::new();
    let mut plain_sig = Vec::new();
    let mut mechs: Vec<(Vec<i32>, f64)> = Vec::new();
    let mut merged: BTreeMap<Vec<i32>, f64> = BTreeMap::new();
    let mut chan_args: Vec<f64> = Vec::new();
    let mut key_scratch = LineKey::new();
    let mut gen_solver = GenChannelSolver::new();
    // Single-fault provenance (open-port oracle hook): per traced fault, its site, its factors
    // `(target index, basis)` and its unresolved mechanism.
    let mut trace_pending: Vec<(TracedSite, Vec<(usize, PauliBasis)>, TracePending)> = Vec::new();
    let mut trace_key = LineKey::new();
    let mut trace_sig: Vec<i32> = Vec::new();
    // Per target slot of the current instruction: the accumulator mechanism range it emitted.
    let mut slot_mechs: Vec<(usize, usize)> = Vec::new();

    let mut li = 0usize;
    for (k, ins) in deferred.stream.iter().enumerate() {
        let InstrKind::Noise(nd) = ins else {
            continue;
        };
        let channel = &nd.channel;
        let qubits = nd.qubits.as_slice();
        let probs = nd.probs.as_slice();
        let corr = nd.corr.as_slice();
        let cur_li = li;
        li += 1;
        let mut xdem_seq = 0i32;
        let instr_m0 = acc_xdem.mechs.len();
        slot_mechs.clear();

        let mut add_alt = |prob: f64,
                           factors: &[(usize, PauliBasis)],
                           merged: &mut BTreeMap<Vec<i32>, f64>,
                           chan_args: &mut Vec<f64>,
                           absorb_fn: &mut dyn FnMut(f64)| {
            if prob <= 0.0 {
                return;
            }
            chan_args.push(prob);
            // `fault_cols.at` already fuses `tau` at `t_total + nx` when `has_groups`.
            fault_cols.signature(cur_li, factors, &mut sig);
            if !sig.is_empty() {
                if let Some(e) = merged.get_mut(&sig) {
                    *e += prob;
                } else {
                    merged.insert(sig.clone(), prob);
                }
            } else if has_groups {
                absorb_fn(prob);
            }
        };

        let mut flush = |merged: &mut BTreeMap<Vec<i32>, f64>,
                         chan_args: &mut Vec<f64>,
                         absorb_fn: &mut dyn FnMut(f64)|
         -> Result<()> {
            if merged.is_empty() {
                chan_args.clear();
                return Ok(());
            }
            let st = solve_pauli_channel_fwht(merged, &mut mechs);
            if st != SolveStatus::Ok {
                if !(opts.approximate_disjoint_errors > 0.0) {
                    let msg = match st {
                        SolveStatus::OverMixing => format!(
                            "{} at deferred stream index {k}: over-mixing categorical channel; not exactly DEM-convertible",
                            channel.name()
                        ),
                        SolveStatus::Negative => format!(
                            "Encountered {} at deferred stream index {k}: channel is not a product of independent mechanisms; \
                             requires `approximate_disjoint_errors`",
                            channel.name()
                        ),
                        SolveStatus::Ok => unreachable!(),
                    };
                    return Err(XtimError::compile(msg));
                }
                for &a in chan_args.iter() {
                    if a > opts.approximate_disjoint_errors {
                        return Err(XtimError::compile(format!(
                            "{} at deferred stream index {k}: probability argument ({a}) exceeds approximate_disjoint_errors ({})",
                            channel.name(),
                            opts.approximate_disjoint_errors
                        )));
                    }
                }
                mechs.clear();
                for (sg, &pr) in merged.iter() {
                    if pr > 0.0 && !sg.is_empty() {
                        mechs.push((sg.clone(), pr));
                    }
                }
            }
            if has_groups {
                let step = li_step[cur_li];
                let side = u8::from(step > tcp.step);
                let kb = key_builder.as_mut().unwrap();
                for (msig, mp) in mechs.drain(..) {
                    kb.build_into(
                        &wm.groups,
                        &xdem_axes,
                        &fault_cols.xid,
                        &msig,
                        side,
                        &mut key_scratch,
                    );
                    if key_scratch.is_empty() {
                        absorb_fn(mp);
                    } else {
                        acc_xdem.add(
                            &key_scratch,
                            mp,
                            TimeKey {
                                step,
                                ordinal: cur_li as i32,
                                mech: xdem_seq,
                            },
                        );
                    }
                    xdem_seq += 1;
                }
            } else {
                for (msig, mp) in mechs.drain(..) {
                    if !msig.is_empty() {
                        let e = acc_plain.entry(msig).or_insert(0.0);
                        *e = xor_compose(*e, mp);
                    }
                }
            }
            merged.clear();
            chan_args.clear();
            Ok(())
        };

        match channel {
            NoiseChannel::XError | NoiseChannel::YError | NoiseChannel::ZError => {
                let pr = probs[0];
                if pr > 0.0 {
                    let step = if has_groups { li_step[cur_li] } else { 0 };
                    let side = u8::from(step > tcp.step);
                    for qi in 0..qubits.len() {
                        if trace {
                            let m = acc_xdem.mechs.len();
                            slot_mechs.push((m, m));
                        }
                        let s: &[i32] = match channel {
                            NoiseChannel::XError => fault_cols.at.slice(cur_li, qi, 0),
                            NoiseChannel::ZError => fault_cols.at.slice(cur_li, qi, 1),
                            NoiseChannel::YError => {
                                let a = fault_cols.at.slice(cur_li, qi, 0);
                                let b = fault_cols.at.slice(cur_li, qi, 1);
                                sig.clear();
                                let (mut i, mut j) = (0usize, 0usize);
                                while i < a.len() && j < b.len() {
                                    if a[i] < b[j] {
                                        sig.push(a[i]);
                                        i += 1;
                                    } else if b[j] < a[i] {
                                        sig.push(b[j]);
                                        j += 1;
                                    } else {
                                        i += 1;
                                        j += 1;
                                    }
                                }
                                sig.extend_from_slice(&a[i..]);
                                sig.extend_from_slice(&b[j..]);
                                &sig
                            }
                            _ => unreachable!(),
                        };
                        if s.is_empty() {
                            if has_groups {
                                absorb(pr);
                            }
                        } else if has_groups {
                            let kb = key_builder.as_mut().unwrap();
                            kb.build_into(
                                &wm.groups,
                                &xdem_axes,
                                &fault_cols.xid,
                                s,
                                side,
                                &mut key_scratch,
                            );
                            if key_scratch.is_empty() {
                                absorb(pr);
                            } else {
                                acc_xdem.add(
                                    &key_scratch,
                                    pr,
                                    TimeKey {
                                        step,
                                        ordinal: cur_li as i32,
                                        mech: xdem_seq,
                                    },
                                );
                            }
                            xdem_seq += 1;
                        } else if let Some(e) = acc_plain.get_mut(s) {
                            *e = xor_compose(*e, pr);
                        } else {
                            acc_plain.insert(s.to_vec(), pr);
                        }
                        if let Some(last) = slot_mechs.last_mut() {
                            last.1 = acc_xdem.mechs.len();
                        }
                    }
                }
            }
            NoiseChannel::Depolarize1 | NoiseChannel::PauliChannel1 => {
                let dep = *channel == NoiseChannel::Depolarize1;
                if dep && !(probs[0] > 0.0) {
                    continue;
                }
                let p_each = if dep { probs[0] / 3.0 } else { 0.0 };
                let uniform_cached = dep.then(|| solve_uniform_fwht::<2>(p_each));
                let slots = [
                    (1u8, if dep { p_each } else { probs[0] }),
                    (3u8, if dep { p_each } else { probs[1] }),
                    (2u8, if dep { p_each } else { probs[2] }),
                ];
                let step = if has_groups { li_step[cur_li] } else { 0 };
                let side = u8::from(step > tcp.step);
                for qi in 0..qubits.len() {
                    let sm0 = acc_xdem.mechs.len();
                    let fc = [
                        fault_cols.at.slice(cur_li, qi, 0),
                        fault_cols.at.slice(cur_li, qi, 1),
                    ];
                    gen_solver.solve_and_emit::<2, _, _>(
                        fc,
                        &slots,
                        uniform_cached,
                        channel.name(),
                        k,
                        opts.approximate_disjoint_errors,
                        has_groups,
                        &mut absorb,
                        |ids, bits, mp, absorb_fn| {
                            if has_groups {
                                let kb = key_builder.as_mut().unwrap();
                                kb.build_into_bitset(
                                    &wm.groups,
                                    &xdem_axes,
                                    &fault_cols.xid,
                                    ids,
                                    bits,
                                    side,
                                    &mut key_scratch,
                                );
                                if key_scratch.is_empty() {
                                    absorb_fn(mp);
                                } else {
                                    acc_xdem.add(
                                        &key_scratch,
                                        mp,
                                        TimeKey {
                                            step,
                                            ordinal: cur_li as i32,
                                            mech: xdem_seq,
                                        },
                                    );
                                }
                                xdem_seq += 1;
                            } else {
                                plain_sig.clear();
                                for (w, &word) in bits.iter().enumerate() {
                                    let mut x = word;
                                    while x != 0 {
                                        plain_sig.push(ids[w * 64 + x.trailing_zeros() as usize]);
                                        x &= x - 1;
                                    }
                                }
                                if !plain_sig.is_empty() {
                                    if let Some(e) = acc_plain.get_mut(plain_sig.as_slice()) {
                                        *e = xor_compose(*e, mp);
                                    } else {
                                        acc_plain.insert(plain_sig.clone(), mp);
                                    }
                                }
                            }
                        },
                    )?;
                    if trace {
                        slot_mechs.push((sm0, acc_xdem.mechs.len()));
                    }
                }
            }
            NoiseChannel::Depolarize2 | NoiseChannel::PauliChannel2 => {
                let dep = *channel == NoiseChannel::Depolarize2;
                if dep && !(probs[0] > 0.0) {
                    continue;
                }
                let p_each = if dep { probs[0] / 15.0 } else { 0.0 };
                let uniform_cached = dep.then(|| solve_uniform_fwht::<4>(p_each));
                let mut slots = [(0u8, 0.0f64); 15];
                for idx in 0..15 {
                    let c1 = pc2_first_code(idx) as usize;
                    let c2 = pc2_second_code(idx) as usize;
                    let mask = PAULI_CODE_MASK[c1] | (PAULI_CODE_MASK[c2] << 2);
                    let pr = if dep { p_each } else { probs[idx] };
                    slots[idx] = (mask, pr);
                }
                let step = if has_groups { li_step[cur_li] } else { 0 };
                let side = u8::from(step > tcp.step);
                let mut qi = 0usize;
                while qi + 1 < qubits.len() {
                    let sm0 = acc_xdem.mechs.len();
                    let fc = [
                        fault_cols.at.slice(cur_li, qi, 0),
                        fault_cols.at.slice(cur_li, qi, 1),
                        fault_cols.at.slice(cur_li, qi + 1, 0),
                        fault_cols.at.slice(cur_li, qi + 1, 1),
                    ];
                    gen_solver.solve_and_emit::<4, _, _>(
                        fc,
                        &slots,
                        uniform_cached,
                        channel.name(),
                        k,
                        opts.approximate_disjoint_errors,
                        has_groups,
                        &mut absorb,
                        |ids, bits, mp, absorb_fn| {
                            if has_groups {
                                let kb = key_builder.as_mut().unwrap();
                                kb.build_into_bitset(
                                    &wm.groups,
                                    &xdem_axes,
                                    &fault_cols.xid,
                                    ids,
                                    bits,
                                    side,
                                    &mut key_scratch,
                                );
                                if key_scratch.is_empty() {
                                    absorb_fn(mp);
                                } else {
                                    acc_xdem.add(
                                        &key_scratch,
                                        mp,
                                        TimeKey {
                                            step,
                                            ordinal: cur_li as i32,
                                            mech: xdem_seq,
                                        },
                                    );
                                }
                                xdem_seq += 1;
                            } else {
                                plain_sig.clear();
                                for (w, &word) in bits.iter().enumerate() {
                                    let mut x = word;
                                    while x != 0 {
                                        plain_sig.push(ids[w * 64 + x.trailing_zeros() as usize]);
                                        x &= x - 1;
                                    }
                                }
                                if !plain_sig.is_empty() {
                                    if let Some(e) = acc_plain.get_mut(plain_sig.as_slice()) {
                                        *e = xor_compose(*e, mp);
                                    } else {
                                        acc_plain.insert(plain_sig.clone(), mp);
                                    }
                                }
                            }
                        },
                    )?;
                    if trace {
                        slot_mechs.push((sm0, acc_xdem.mechs.len()));
                    }
                    qi += 2;
                }
            }
            NoiseChannel::Correlated => {
                let q = corr_outcome_probs(probs);
                if probs.len() > 1 {
                    if !(opts.approximate_disjoint_errors > 0.0) {
                        return Err(XtimError::compile(format!(
                            "Encountered ELSE_CORRELATED_ERROR at deferred stream index {k}; \
                             requires `approximate_disjoint_errors`"
                        )));
                    }
                    for &a in &q {
                        if a > opts.approximate_disjoint_errors {
                            return Err(XtimError::compile(format!(
                                "CORRELATED_ERROR at deferred stream index {k}: component probability ({a}) \
                                 exceeds approximate_disjoint_errors ({})",
                                opts.approximate_disjoint_errors
                            )));
                        }
                    }
                }
                let nq = qubits.len();
                let mut facs = Vec::with_capacity(nq);
                for (t_idx, &qt) in q.iter().enumerate() {
                    facs.clear();
                    for qi in 0..nq {
                        let c = corr[t_idx * nq + qi];
                        if c != 0 {
                            facs.push((qi, pauli_code_basis(c)));
                        }
                    }
                    if facs.is_empty() {
                        continue;
                    }
                    add_alt(qt, &facs, &mut merged, &mut chan_args, &mut absorb);
                    flush(&mut merged, &mut chan_args, &mut absorb)?;
                }
            }
        }

        if trace {
            let site = match nd.origin {
                InstrOrigin::UserSite => Some(TracedSite::Noise {
                    site: nd.origin_index as usize,
                    slot: 0,
                }),
                InstrOrigin::ReadoutFold => Some(TracedSite::Readout {
                    record: nd.origin_index as usize,
                }),
                InstrOrigin::None => None,
            };
            if let Some(site0) = site {
                // (slot, mechanism range, alternatives as `(target index, basis)` factor lists).
                let mut alts: Vec<(usize, (usize, usize), Vec<Vec<(usize, PauliBasis)>>)> = Vec::new();
                let bases = [PauliBasis::X, PauliBasis::Y, PauliBasis::Z];
                let range = |s: usize| slot_mechs.get(s).copied();
                match channel {
                    NoiseChannel::XError | NoiseChannel::YError | NoiseChannel::ZError => {
                        let b = match channel {
                            NoiseChannel::XError => PauliBasis::X,
                            NoiseChannel::YError => PauliBasis::Y,
                            _ => PauliBasis::Z,
                        };
                        if probs[0] > 0.0 {
                            for qi in 0..qubits.len() {
                                if let Some(r) = range(qi) {
                                    alts.push((qi, r, vec![vec![(qi, b)]]));
                                }
                            }
                        }
                    }
                    NoiseChannel::Depolarize1 | NoiseChannel::PauliChannel1 => {
                        let dep = *channel == NoiseChannel::Depolarize1;
                        // PAULI_CHANNEL_1 argument order is (pX, pY, pZ).
                        let alt_ok = |a: usize| if dep { probs[0] > 0.0 } else { probs[a] > 0.0 };
                        for qi in 0..qubits.len() {
                            if let Some(r) = range(qi) {
                                let v = (0..3).filter(|&a| alt_ok(a)).map(|a| vec![(qi, bases[a])]).collect();
                                alts.push((qi, r, v));
                            }
                        }
                    }
                    NoiseChannel::Depolarize2 | NoiseChannel::PauliChannel2 => {
                        let dep = *channel == NoiseChannel::Depolarize2;
                        let mut qi = 0usize;
                        let mut slot = 0usize;
                        while qi + 1 < qubits.len() {
                            if let Some(r) = range(slot) {
                                let mut v = Vec::new();
                                for idx in 0..15 {
                                    if !(if dep { probs[0] > 0.0 } else { probs[idx] > 0.0 }) {
                                        continue;
                                    }
                                    let mut f = Vec::with_capacity(2);
                                    for (t, c) in [(qi, pc2_first_code(idx)), (qi + 1, pc2_second_code(idx))] {
                                        if c != 0 {
                                            f.push((t, pauli_code_basis(c)));
                                        }
                                    }
                                    v.push(f);
                                }
                                alts.push((slot, r, v));
                            }
                            qi += 2;
                            slot += 1;
                        }
                    }
                    NoiseChannel::Correlated => {
                        let nq = qubits.len();
                        let q = corr_outcome_probs(probs);
                        let mut v = Vec::new();
                        for (t_idx, &qt) in q.iter().enumerate() {
                            if !(qt > 0.0) {
                                continue;
                            }
                            let f: Vec<(usize, PauliBasis)> = (0..nq)
                                .filter(|&qi| corr[t_idx * nq + qi] != 0)
                                .map(|qi| (qi, pauli_code_basis(corr[t_idx * nq + qi])))
                                .collect();
                            if !f.is_empty() {
                                v.push(f);
                            }
                        }
                        alts.push((0, (instr_m0, acc_xdem.mechs.len()), v));
                    }
                }
                let side = if has_groups {
                    u8::from(li_step[cur_li] > tcp.step)
                } else {
                    0
                };
                for (slot, (m0, m1), list) in alts {
                    let site = match site0 {
                        TracedSite::Noise { site, .. } => TracedSite::Noise { site, slot },
                        r => r,
                    };
                    for factors in list {
                        fault_cols.signature(cur_li, &factors, &mut trace_sig);
                        let pend = if trace_sig.is_empty() {
                            TracePending::Trivial
                        } else if has_groups {
                            let kb = key_builder.as_mut().unwrap();
                            kb.build_into(
                                &wm.groups,
                                &xdem_axes,
                                &fault_cols.xid,
                                &trace_sig,
                                side,
                                &mut trace_key,
                            );
                            if trace_key.is_empty() {
                                TracePending::Trivial
                            } else {
                                let hit = (m0..m1)
                                    .find(|&mi| acc_xdem.key_eq(acc_xdem.mechs[mi].0 as usize, &trace_key));
                                match hit {
                                    Some(mi) => TracePending::Mech(mi),
                                    None => {
                                        return Err(XtimError::Internal(format!(
                                            "fault provenance: a {} fault at deferred stream index {k} is not a \
                                             single emitted mechanism",
                                            channel.name()
                                        )))
                                    }
                                }
                            }
                        } else {
                            TracePending::Plain(trace_sig.clone())
                        };
                        trace_pending.push((site, factors, pend));
                    }
                }
            }
        }
    }

    // Readout flips: classical record flips (no state action).
    for (j, &pflip) in readout_flips.iter().enumerate() {
        if !(pflip > 0.0) {
            continue;
        }
        let targets = &targets_fed_by_read[j];
        if trace {
            let pend = if targets.is_empty() {
                TracePending::Trivial
            } else if has_groups {
                // Resolved right after the accumulator push below (or trivial if the key is empty).
                TracePending::Mech(usize::MAX)
            } else {
                TracePending::Plain(targets.clone())
            };
            trace_pending.push((TracedSite::Readout { record: j }, Vec::new(), pend));
        }
        if has_groups {
            if targets.is_empty() {
                absorb(pflip);
            } else {
                let step = rec_step[j];
                let side = u8::from(step > tcp.step);
                let kb = key_builder.as_mut().unwrap();
                kb.build_into(
                    &wm.groups,
                    &xdem_axes,
                    &fault_cols.xid,
                    targets,
                    side,
                    &mut key_scratch,
                );
                if key_scratch.is_empty() {
                    absorb(pflip);
                } else {
                    acc_xdem.add(
                        &key_scratch,
                        pflip,
                        TimeKey {
                            step,
                            ordinal: (li + j) as i32,
                            mech: 0,
                        },
                    );
                }
                if trace {
                    if let Some(last) = trace_pending.last_mut() {
                        last.2 = if key_scratch.is_empty() {
                            TracePending::Trivial
                        } else {
                            TracePending::Mech(acc_xdem.mechs.len() - 1)
                        };
                    }
                }
            }
        } else if !targets.is_empty() {
            if let Some(e) = acc_plain.get_mut(targets.as_slice()) {
                *e = xor_compose(*e, pflip);
            } else {
                acc_plain.insert(targets.clone(), pflip);
            }
        }
    }

    // Free all pre-merge compiler structures BEFORE `to_file` / `emit` to minimize peak RSS.
    drop(key_scratch);
    drop(sig);
    drop(plain_sig);
    drop(mechs);
    drop(merged);
    drop(chan_args);
    drop(key_builder);
    drop(fault_cols);
    drop(deferred);
    drop(wm);
    drop(targets_fed_by_read);
    drop(readout_flips);
    drop(reads);
    drop(rec_step);
    drop(li_step);

    if let Some(why) = canon_err {
        return Err(XtimError::compile(format!(
            "require_canonical=true: the circuit is not in canonical single-stage form: {why} (refusing)"
        )));
    }

    drop(trace_key);
    drop(trace_sig);
    // Resolve the traced faults to file lines and hand them to the open-port hook.
    type Pending = Vec<(TracedSite, Vec<(usize, PauliBasis)>, TracePending)>;
    fn publish_trace(
        pullbacks: Option<&mut AxisPullbacks>,
        trace_pending: &Pending,
        resolved: Vec<Option<usize>>,
    ) {
        if let Some(pb) = pullbacks {
            for ((site, factors, _), line) in trace_pending.iter().zip(resolved) {
                let pauli = match *site {
                    TracedSite::Noise { site, .. } => factors
                        .iter()
                        .map(|&(t, b)| (pb.site_qubits[site][t], b))
                        .collect(),
                    TracedSite::Readout { .. } => Vec::new(),
                };
                pb.traced.push(TracedFault {
                    site: *site,
                    pauli,
                    line,
                });
            }
        }
    }

    if has_groups && acc_xdem.any_rot {
        drop(parsed);
        let canon = canon.unwrap();
        let (file, mech_line) = acc_xdem.to_file(d, o, &canon, xdem_axes, trace)?;
        if trace {
            let resolved = trace_pending
                .iter()
                .map(|(_, _, p)| match p {
                    TracePending::Mech(mi) => Some(mech_line[*mi] as usize),
                    _ => None,
                })
                .collect();
            publish_trace(pullbacks.as_deref_mut(), &trace_pending, resolved);
        }
        Ok(CoreOut {
            file,
            extended: true,
            plain_text: None,
            acc_plain: None,
            dropped_observables,
            absorbed_faults,
            absorbed_mass,
        })
    } else {
        if has_groups {
            if trace {
                for (_, _, p) in trace_pending.iter_mut() {
                    if let TracePending::Mech(mi) = *p {
                        let f = acc_xdem.key_f(acc_xdem.mechs[mi].0 as usize);
                        *p = if f.is_empty() {
                            TracePending::Trivial
                        } else {
                            TracePending::Plain(f.to_vec())
                        };
                    }
                }
            }
            acc_plain = acc_xdem.into_plain_acc();
        }
        if trace {
            // Plain-file line ids: positive-probability entries in signature order.
            let mut pos: std::collections::HashMap<&[i32], usize> = std::collections::HashMap::new();
            for (sg, &pr) in &acc_plain {
                if pr > 0.0 {
                    let id = pos.len();
                    pos.insert(sg.as_slice(), id);
                }
            }
            let resolved = trace_pending
                .iter()
                .map(|(_, _, p)| match p {
                    TracePending::Plain(sg) => pos.get(sg.as_slice()).copied(),
                    _ => None,
                })
                .collect();
            drop(pos);
            publish_trace(pullbacks.as_deref_mut(), &trace_pending, resolved);
        }
        let plain_text = want_plain_text.then(|| emit_plain_dem(&parsed, d, o, &acc_plain));
        let file = plain_acc_to_xdem_file(d, o, &acc_plain);
        let kept_acc = if keep_plain_acc { Some(acc_plain) } else { None };
        drop(parsed);
        Ok(CoreOut {
            file,
            extended: false,
            plain_text,
            acc_plain: kept_acc,
            dropped_observables,
            absorbed_faults: 0,
            absorbed_mass: 0.0,
        })
    }
}

/// Compiles a Stim circuit directly into an `XdemFile` for `XdemSampler::new` without allocating
/// the serialized `.xdem` text buffer.
pub fn compile_stim_to_xdem_file(stim_text: &str, opts: CompileOptions) -> Result<XdemFile> {
    Ok(compile_core(stim_text, opts, false)?.file)
}

/// Compiles a Stim circuit directly to `.xdem` (or plain `.dem`) text and drops the intermediate
/// `XdemFile` before returning.
pub fn compile_stim_to_xdem_text(
    stim_text: &str,
    opts: CompileOptions,
) -> Result<CompileTextResult> {
    let out = compile_core(stim_text, opts, true)?;
    let d = out.file.d;
    let o = out.file.o;
    let r = out.file.r;
    let m = out.file.m;
    let num_axes = out.file.axes.len();
    let num_lines = out.file.num_lines();
    let text = if out.extended {
        let comment = format!(
            "# xdem absorbed faults={} mass={}",
            out.absorbed_faults,
            format_g17(out.absorbed_mass)
        );
        emit_with_comment(&out.file, Some(&comment))
    } else {
        out.plain_text.unwrap()
    };
    drop(out.file);
    Ok(CompileTextResult {
        text,
        extended: out.extended,
        d,
        o,
        r,
        m,
        num_axes,
        num_lines,
        absorbed_faults: out.absorbed_faults,
        absorbed_mass: out.absorbed_mass,
    })
}

/// Compiles a Stim (with optional `{T, T_DAG, CS, CS_DAG, CCZ, CH, TPP, TPP_DAG}` and classical
/// Pauli feedback) circuit directly into an `.xdem` v1 model (or plain Stim `.dem` if no fault
/// rotates any magic axis), purely algebraically with zero bare-state construction.
pub fn compile_stim_to_xdem(stim_text: &str, opts: CompileOptions) -> Result<CompileResult> {
    let out = compile_core(stim_text, opts, true)?;
    let text = if out.extended {
        let comment = format!(
            "# xdem absorbed faults={} mass={}",
            out.absorbed_faults,
            format_g17(out.absorbed_mass)
        );
        emit_with_comment(&out.file, Some(&comment))
    } else {
        out.plain_text.unwrap()
    };
    Ok(CompileResult {
        text,
        file: out.file,
        extended: out.extended,
        absorbed_faults: out.absorbed_faults,
        absorbed_mass: out.absorbed_mass,
    })
}
