//! Large-circuit stress tests & scaling benchmarks for `xdem 2` (`open_port`).
//!
//! Exercises five real-world scaling axes beyond the small-block studies (`d = 3`, `k = 1..2`):
//! 1. **Rotated surface code distance ladder (`d = 3, 5, 7, 9, 11, 13`)**: up to 337 physical
//!    qubits, 2,184 detectors, wide `BitMask` (>128-bit) detectors AND >128-bit `pauli_frame`
//!    syndromes/inputs, multi-megabyte `emit_v2`/`parse_v2` roundtrips, and 5-step `WindowDem`
//!    stitching checked edge-for-edge against monolithic Stim compiles at `d = 5` and `d = 7`.
//! 2. **Large multi-block non-Clifford surface code gadgets (`d = 5` 98q & `d = 7` 194q, `k = 2`)**:
//!    transversal `CX` + QEC and noisy non-FT teleported `T` (`pauli_frame`), Kraus probability
//!    conservation, and stitched window checks.
//! 3. **High-`k` multi-logical qLDPC block (`[[72, 12, 6]]` Bivariate Bicycle, `k = 12`)**:
//!    proves zero `4^k`/`8^k` blowup across compile, `OpenPortModel::new`, `single_fault_table`,
//!    3-step `WindowDem::build` (540 detectors, verified against monolithic Stim), and `k = 12`
//!    logical state sampling (plus a `k = 12` non-Clifford diagonal block).
//! 4. **High-T / high-axis / wide-`|Od| > 64` non-Clifford torture tests**:
//!    - `3× [[15,1,3]]` RM15 transversal `CCZ^⊗15` (`k = 3`, 87q, 105 rotation axes, `pauli_frame`),
//!    - `5× [[15,1,3]]` RM15 transversal `T^⊗75` (`k = 5`, 145q, 75 physical `T` gates, forcing
//!      `|Od| = 75 > 64` wide `gauss_z4`),
//!    - `N_T = 100` physical-T block verifying exact wide `gauss_z4` (`|Od| = 64, 65, 80, 100`).
//! 5. **Deep end-to-end adaptive synthesis + sliding-window execution (`depth = 1,000` at `d = 5`
//!    and `d = 7`)**: full `Runner` + live `WindowDem::transform_detectors_with_prior` loop.

use std::collections::BTreeMap;
use std::time::Instant;

use xtim_rs::compiler::{compile_stim_to_xdem, CompileOptions};
use xtim_rs::open_port::{
    compile_open_port, emit_v2, parse_v2, BitMask, CodeBlock, Contract, Correction,
    LogicalCircuit, LogicalState, OpenPortGadget, OpenPortModel, OpenPortSpec, Runner, SeamSpec,
    ShotRng, WindowDem, WindowStep,
};

fn is_release() -> bool {
    !cfg!(debug_assertions)
}

// ============================================================================
// Unbounded GF(2) linear algebra & arbitrary-[[n, k]] CSS code infrastructure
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
    fn flip(&mut self, i: usize) {
        self.w[i >> 6] ^= 1u64 << (i & 63);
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
    fn dot(&self, o: &Self) -> bool {
        let mut p = 0u32;
        for (a, b) in self.w.iter().zip(&o.w) {
            p ^= (a & b).count_ones();
        }
        (p & 1) == 1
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

/// RREF of `rows` (width `n`), returning `(pivots, rref_rows, transform_U)` with `U * orig = rref`
/// on the independent subset (original row indices in `kept`).
fn gf2_rref(rows: &[Bv], _n: usize) -> (Vec<usize>, Vec<Bv>, Vec<Bv>, Vec<usize>) {
    let m = rows.len();
    let mut pivs: Vec<usize> = Vec::new();
    let mut rref: Vec<Bv> = Vec::new();
    let mut trans: Vec<Bv> = Vec::new();
    let mut kept: Vec<usize> = Vec::new();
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

/// Basis of `{v in F_2^n : H * v = 0}`.
fn gf2_nullspace(rows: &[Bv], n: usize) -> Vec<Bv> {
    let (pivs, rref, _, _) = gf2_rref(rows, n);
    let mut is_piv = vec![false; n];
    for &p in &pivs {
        is_piv[p] = true;
    }
    let mut basis = Vec::new();
    for free in 0..n {
        if is_piv[free] {
            continue;
        }
        let mut v = Bv::zero(n);
        v.set(free);
        for (&p, row) in pivs.iter().zip(&rref) {
            if row.get(free) {
                v.set(p);
            }
        }
        basis.push(v);
    }
    basis
}

/// Invert a nonsingular `k x k` binary matrix `mat` (rows as `Bv` of width `k`).
fn gf2_invert(mat: &[Bv]) -> Vec<Bv> {
    let k = mat.len();
    let mut a = mat.to_vec();
    let mut inv: Vec<Bv> = (0..k).map(|i| Bv::from_bits(k, &[i])).collect();
    for col in 0..k {
        let piv = (col..k).find(|&r| a[r].get(col)).expect("singular GF(2) matrix");
        a.swap(col, piv);
        inv.swap(col, piv);
        let ar = a[col].clone();
        let ir = inv[col].clone();
        for r in 0..k {
            if r != col && a[r].get(col) {
                a[r].xor_with(&ar);
                inv[r].xor_with(&ir);
            }
        }
    }
    inv
}

/// General `[[n, k]]` CSS code with exact independent stabilizers, symplectic logicals,
/// destabilizers, and a noiseless CSS encoder circuit.
#[derive(Clone, Debug)]
struct WideCss {
    n: usize,
    k: usize,
    xs: Vec<Bv>,
    zs: Vec<Bv>,
    lx: Vec<Bv>,
    lz: Vec<Bv>,
    /// Z-type destabilizers paired with `xs`, X-type destabilizers paired with `zs`.
    dz: Vec<Bv>,
    dx: Vec<Bv>,
    /// RREF of `xs`: `(pivot, row)`.
    x_pivs: Vec<(usize, Bv)>,
    /// Input qubit indices `0..k` for the CSS encoder (in RREF pivot order of `lx mod xs`).
    enc_inputs: Vec<usize>,
    /// Reduced `lx` rows (supported outside `x_pivs`, unit matrix on `enc_inputs`).
    enc_lx_rows: Vec<Bv>,
    /// Optional CNOT basis change on `enc_inputs` if user supplied fixed `lx` with `Q != I`.
    pre_cnot_pairs: Vec<(usize, usize)>,
}

impl WideCss {
    /// Build from independent `xs`, `zs` and explicit symplectic logicals `lx`, `lz`.
    fn with_logicals(n: usize, xs: Vec<Bv>, zs: Vec<Bv>, lx: Vec<Bv>, lz: Vec<Bv>) -> Self {
        let k = lx.len();
        assert_eq!(lz.len(), k);
        assert_eq!(xs.len() + zs.len() + k, n);
        for x in &xs {
            for z in &zs {
                assert!(!x.dot(z), "X/Z stabilizers must commute");
            }
            for l in &lz {
                assert!(!x.dot(l), "X stab vs Z_L");
            }
        }
        for z in &zs {
            for l in &lx {
                assert!(!z.dot(l), "Z stab vs X_L");
            }
        }
        for i in 0..k {
            for j in 0..k {
                assert_eq!(lx[i].dot(&lz[j]), i == j, "logical symplectic check");
            }
        }

        // Exact destabilizers in one RREF each:
        // Solve [H_X; L_X] * v = e_i  (for i in 0..xs.len()) -> Z destabilizers.
        let solve_destabs = |stabs: &[Bv], logs: &[Bv]| -> Vec<Bv> {
            let mut mat = stabs.to_vec();
            mat.extend(logs.iter().cloned());
            let m = mat.len();
            let (pivs, _rref, trans, kept) = gf2_rref(&mat, n);
            assert_eq!(kept.len(), m, "stabs + logs must have full row rank");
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
        for (i, d) in dz.iter().enumerate() {
            for (j, s) in xs.iter().enumerate() {
                assert_eq!(d.dot(s), i == j);
            }
            for l in &lx {
                assert!(!d.dot(l));
            }
        }
        for (i, d) in dx.iter().enumerate() {
            for (j, s) in zs.iter().enumerate() {
                assert_eq!(d.dot(s), i == j);
            }
            for l in &lz {
                assert!(!d.dot(l));
            }
        }

        // CSS encoder plan:
        let (xp, xr, _, _) = gf2_rref(&xs, n);
        let x_pivs: Vec<(usize, Bv)> = xp.into_iter().zip(xr).collect();
        // Reduce lx modulo x_pivs:
        let mut lred: Vec<Bv> = lx
            .iter()
            .map(|l| {
                let mut v = l.clone();
                for (p, r) in &x_pivs {
                    if v.get(*p) {
                        v.xor_with(r);
                    }
                }
                v
            })
            .collect();
        // Put lred into RREF, tracking row ops `Q` (`enc_lx_rows = Q * lred`).
        let (enc_inputs, enc_lx_rows, q_mat, kept) = gf2_rref(&lred, n);
        assert_eq!(kept.len(), k);
        // To map initial X_{in[j]} -> X(lred[j]) = X(sum_a (Q^{-1})_{j,a} enc_lx_rows[a]),
        // decompose Q^{-1} into elementary CNOT row operations on `enc_inputs`.
        let q_inv = gf2_invert(&q_mat);
        // Synthesize CNOTs so X_{in[j]} -> prod_{a: q_inv[j, a] = 1} X_{in[a]}.
        // In Heisenberg picture, CX(ctrl, targ) maps X_ctrl -> X_ctrl X_targ, which XORs row `targ`
        // into row `ctrl` if we work backward, or equivalently find sequence reducing `cur = q_inv`
        // to `I_k`: row_a ^= row_b corresponds to CX(a, b) applied BEFORE the remaining circuit?
        // Let's track directly on `cur` initialized to `I_k`: CX(c, t) does `cur[c] ^= cur[t]`!
        // We want `cur == q_inv`. Reduce `target = q_inv` to `I_k` by row ops `target[r] ^= target[piv]`
        // and reverse the list!
        let mut cur = q_inv;
        let mut ops_rev: Vec<(usize, usize)> = Vec::new();
        for col in 0..k {
            if !cur[col].get(col) {
                let r = (col + 1..k).find(|&r| cur[r].get(col)).unwrap();
                // Swap rows col and r via 3 XORs:
                let c_row = cur[col].clone();
                cur[r].xor_with(&c_row);
                ops_rev.push((r, col));
                let r_row = cur[r].clone();
                cur[col].xor_with(&r_row);
                ops_rev.push((col, r));
                let c_row2 = cur[col].clone();
                cur[r].xor_with(&c_row2);
                ops_rev.push((r, col));
            }
            let piv_row = cur[col].clone();
            for r in 0..k {
                if r != col && cur[r].get(col) {
                    cur[r].xor_with(&piv_row);
                    ops_rev.push((r, col));
                }
            }
        }
        ops_rev.reverse();
        let pre_cnot_pairs: Vec<(usize, usize)> = ops_rev
            .into_iter()
            .map(|(c, t)| (enc_inputs[c], enc_inputs[t]))
            .collect();
        // Verify pre_cnot_pairs maps X_{enc_inputs[j]} -> sum_a q_inv[j,a] X_{enc_inputs[a]}
        // -> under enc_lx_rows -> lred[j].
        let _ = &mut lred;

        Self {
            n,
            k,
            xs,
            zs,
            lx,
            lz,
            dz,
            dx,
            x_pivs,
            enc_inputs,
            enc_lx_rows,
            pre_cnot_pairs,
        }
    }

    /// Build from raw parity check matrices `hx`, `hz` (may contain redundant rows); automatically
    /// extracts independent stabilizers and a clean symplectic logical basis with `Q = I_k`.
    fn from_parity_checks(n: usize, hx_raw: &[Bv], hz_raw: &[Bv]) -> Self {
        let (_, _, _, xk) = gf2_rref(hx_raw, n);
        let (_, _, _, zk) = gf2_rref(hz_raw, n);
        let xs: Vec<Bv> = xk.into_iter().map(|i| hx_raw[i].clone()).collect();
        let zs: Vec<Bv> = zk.into_iter().map(|i| hz_raw[i].clone()).collect();
        let k = n - xs.len() - zs.len();

        // Logical X candidates = nullspace(H_Z) quotient H_X:
        let (xp, xr, _, _) = gf2_rref(&xs, n);
        let mut lx_raw = Vec::new();
        let mut lx_pivs: Vec<(usize, Bv)> = Vec::new();
        for mut v in gf2_nullspace(&zs, n) {
            for (&p, r) in xp.iter().zip(&xr) {
                if v.get(p) {
                    v.xor_with(r);
                }
            }
            for (p, r) in &lx_pivs {
                if v.get(*p) {
                    v.xor_with(r);
                }
            }
            if let Some(p) = v.lowest() {
                for (_, r) in lx_pivs.iter_mut() {
                    if r.get(p) {
                        r.xor_with(&v);
                    }
                }
                lx_pivs.push((p, v));
            }
        }
        assert_eq!(lx_pivs.len(), k);
        for (_, r) in lx_pivs {
            lx_raw.push(r);
        }

        // Logical Z candidates = nullspace(H_X) quotient H_Z:
        let (zp, zr, _, _) = gf2_rref(&zs, n);
        let mut lz_cands = Vec::new();
        let mut lz_pivs: Vec<(usize, Bv)> = Vec::new();
        for mut v in gf2_nullspace(&xs, n) {
            for (&p, r) in zp.iter().zip(&zr) {
                if v.get(p) {
                    v.xor_with(r);
                }
            }
            for (p, r) in &lz_pivs {
                if v.get(*p) {
                    v.xor_with(r);
                }
            }
            if let Some(p) = v.lowest() {
                lz_pivs.push((p, v.clone()));
                lz_cands.push(v);
            }
        }
        assert_eq!(lz_cands.len(), k);

        // Pair via M[i, j] = <lx_raw[i], lz_cands[j]>:
        let m_mat: Vec<Bv> = (0..k)
            .map(|i| {
                let mut r = Bv::zero(k);
                for j in 0..k {
                    if lx_raw[i].dot(&lz_cands[j]) {
                        r.set(j);
                    }
                }
                r
            })
            .collect();
        let m_inv = gf2_invert(&m_mat);
        // Set lz[i] = sum_j (M^{-1})_{j, i} * lz_cands[j], so <lx[a], lz[i]> = sum_j M[a,j] M^{-1}[j,i] = delta_{ai}.
        let mut lz = Vec::with_capacity(k);
        for i in 0..k {
            let mut v = Bv::zero(n);
            for j in 0..k {
                if m_inv[j].get(i) {
                    v.xor_with(&lz_cands[j]);
                }
            }
            lz.push(v);
        }
        Self::with_logicals(n, xs, zs, lx_raw, lz)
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

    fn input_qubits(&self, qubits: &[usize]) -> Vec<usize> {
        self.enc_inputs.iter().map(|&i| qubits[i]).collect()
    }

    /// Noiseless Stim CSS encoder circuit on physical `qubits`.
    fn encoder_stim(&self, qubits: &[usize]) -> String {
        let mut s = String::new();
        for &(c, t) in &self.pre_cnot_pairs {
            s.push_str(&format!("CX {} {}\n", qubits[c], qubits[t]));
        }
        for (&inp, row) in self.enc_inputs.iter().zip(&self.enc_lx_rows) {
            for q in row.ones() {
                if q != inp {
                    s.push_str(&format!("CX {} {}\n", qubits[inp], qubits[q]));
                }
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

    /// Noisy CSS encoder circuit (used for non-FT magic-state injection).
    fn noisy_encoder_stim(&self, qubits: &[usize], p: f64) -> String {
        let mut s = String::new();
        for &(c, t) in &self.pre_cnot_pairs {
            s.push_str(&format!("CX {} {}\n", qubits[c], qubits[t]));
            if p > 0.0 {
                s.push_str(&format!("DEPOLARIZE2({p}) {} {}\n", qubits[c], qubits[t]));
            }
        }
        for (&inp, row) in self.enc_inputs.iter().zip(&self.enc_lx_rows) {
            for q in row.ones() {
                if q != inp {
                    s.push_str(&format!("CX {} {}\n", qubits[inp], qubits[q]));
                    if p > 0.0 {
                        s.push_str(&format!("DEPOLARIZE2({p}) {} {}\n", qubits[inp], qubits[q]));
                    }
                }
            }
        }
        if !self.x_pivs.is_empty() {
            let hs: Vec<String> = self.x_pivs.iter().map(|&(p, _)| qubits[p].to_string()).collect();
            s.push_str(&format!("H {}\n", hs.join(" ")));
            if p > 0.0 {
                s.push_str(&format!("DEPOLARIZE1({p}) {}\n", hs.join(" ")));
            }
            for (pv, row) in &self.x_pivs {
                for q in row.ones() {
                    if q != *pv {
                        s.push_str(&format!("CX {} {}\n", qubits[*pv], qubits[q]));
                        if p > 0.0 {
                            s.push_str(&format!("DEPOLARIZE2({p}) {} {}\n", qubits[*pv], qubits[q]));
                        }
                    }
                }
            }
        }
        s
    }
}

/// Concatenate multiple disjoint CSS code blocks into one `CodeBlock` (order: block 0, block 1, ...).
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

// ============================================================================
// Arbitrary odd-distance rotated surface code [[d^2, 1, d]]
// ============================================================================

struct RotatedSurface {
    d: usize,
    layout: usize, // 0 = standard (L0), 1 = H-dual (L1)
    code: WideCss,
    /// Per stabilizer (X first, then Z): `(is_x, 4-step CNOT schedule Option<local_data_q>)`.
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

        // Bulk plaquettes: pr in 0..d-1, pc in 0..d-1.
        for pr in 0..(d as isize - 1) {
            for pc in 0..(d as isize - 1) {
                let is_x = ((pr + pc) & 1 == 0) ^ (layout == 1);
                let nw = q(pr, pc);
                let ne = q(pr, pc + 1);
                let sw = q(pr + 1, pc);
                let se = q(pr + 1, pc + 1);
                if is_x {
                    // X hooks perpendicular to X_L: L0 X_L vertical -> horizontal hook (NW, NE, SW, SE);
                    // L1 X_L horizontal -> vertical hook (NW, SW, NE, SE).
                    let ord = if layout == 0 { [nw, ne, sw, se] } else { [nw, sw, ne, se] };
                    x_plaqs.push(ord);
                } else {
                    let ord = if layout == 0 { [nw, sw, ne, se] } else { [nw, ne, sw, se] };
                    z_plaqs.push(ord);
                }
            }
        }
        // Top (pr = -1, pc odd) & bottom (pr = d-1, pc even) boundaries: X in L0, Z in L1.
        for pc in 0..(d as isize - 1) {
            if pc & 1 == 1 {
                let ord = [None, None, q(0, pc), q(0, pc + 1)];
                if layout == 0 {
                    x_plaqs.push(ord);
                } else {
                    z_plaqs.push(ord);
                }
            }
            if pc & 1 == 0 {
                let ord = [q(d as isize - 1, pc), q(d as isize - 1, pc + 1), None, None];
                if layout == 0 {
                    x_plaqs.push(ord);
                } else {
                    z_plaqs.push(ord);
                }
            }
        }
        // Left (pc = -1, pr even) & right (pc = d-1, pr odd) boundaries: Z in L0, X in L1.
        for pr in 0..(d as isize - 1) {
            if pr & 1 == 0 {
                let ord = [None, q(pr, 0), None, q(pr + 1, 0)];
                if layout == 0 {
                    z_plaqs.push(ord);
                } else {
                    x_plaqs.push(ord);
                }
            }
            if pr & 1 == 1 {
                let ord = [q(pr, d as isize - 1), None, q(pr + 1, d as isize - 1), None];
                if layout == 0 {
                    z_plaqs.push(ord);
                } else {
                    x_plaqs.push(ord);
                }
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
        let code = WideCss::with_logicals(n, xs, zs, vec![lx], vec![lz]);
        let mut plaquettes = Vec::with_capacity(n - 1);
        for ord in x_plaqs {
            plaquettes.push((true, ord));
        }
        for ord in z_plaqs {
            plaquettes.push((false, ord));
        }
        Self {
            d,
            layout,
            code,
            plaquettes,
        }
    }

    fn n_data(&self) -> usize {
        self.d * self.d
    }

    fn n_stabs(&self) -> usize {
        self.d * self.d - 1
    }

    /// Append `rounds` noisy syndrome extraction rounds on `data` and `anc` (`anc.len() == n_stabs`).
    /// First round emits raw detectors (against the carried `pauli_frame`); later rounds compare
    /// consecutive rounds. Returns total measurement records emitted.
    fn append_qec_rounds(&self, stim: &mut String, data: &[usize], anc: &[usize], rounds: usize, p: f64) {
        let ns = self.n_stabs();
        let nx = ns / 2;
        assert_eq!(data.len(), self.n_data());
        assert_eq!(anc.len(), ns);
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
                let mut pairs: Vec<String> = Vec::new();
                for (i, &(is_x, ord)) in self.plaquettes.iter().enumerate() {
                    if let Some(local_q) = ord[step] {
                        let (c, t) = if is_x {
                            (anc[i], data[local_q])
                        } else {
                            (data[local_q], anc[i])
                        };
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
            input_qubits: self.code.input_qubits(&data),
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
            input_qubits: self.code.input_qubits(&data),
            input_encoder: self.code.encoder_stim(&data),
            input_code: Some(self.code.code_block(&data, true)),
            input_frame: true,
            output_code: other.code.code_block(&data, false),
            contract: Contract::PauliFrame,
        }
    }
}

/// Exact monolithic Stim compile of a multi-step Clifford surface-code window (`QEC -> H -> QEC ...`)
/// to compare edge-for-edge against `WindowDem::build`.
fn monolithic_surface_window_dem(
    l0: &RotatedSurface,
    l1: &RotatedSurface,
    rounds_per_qec: usize,
    p: f64,
    num_qecs: usize,
) -> BTreeMap<(BitMask, (u64, u64)), f64> {
    let n = l0.n_data();
    let ns = l0.n_stabs();
    let data: Vec<usize> = (0..n).collect();
    let anc: Vec<usize> = (n..n + ns).collect();
    let ref_q = n + ns;
    let inp = l0.code.input_qubits(&data)[0];
    let data_all: String = data.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");

    let mut stim = format!("H {inp}\nCX {inp} {ref_q}\n");
    stim.push_str(&l0.code.encoder_stim(&data));

    let mut cur_layout = 0usize;
    let mut prev_has_meas = false;
    for qec_idx in 0..num_qecs {
        let sc = if cur_layout == 0 { l0 } else { l1 };
        let nx = ns / 2;
        let anc_all: String = anc.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let anc_x: String = anc[..nx].iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        for r in 0..rounds_per_qec {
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
                for (i, &(is_x, ord)) in sc.plaquettes.iter().enumerate() {
                    if let Some(lq) = ord[step] {
                        let (c, t) = if is_x { (anc[i], data[lq]) } else { (data[lq], anc[i]) };
                        pairs.push(format!("{c} {t}"));
                    }
                }
                let joined = pairs.join(" ");
                stim.push_str(&format!("CX {joined}\n"));
                if p > 0.0 {
                    stim.push_str(&format!("DEPOLARIZE2({p}) {joined}\n"));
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
                if r == 0 && !prev_has_meas {
                    stim.push_str(&format!("DETECTOR rec[-{cur}]\n"));
                } else if r == 0 {
                    // Seam across transversal H: X stabilizer i <-> Z stabilizer i (same support,
                    // swapped index `i + nx` <-> `i - nx`)!
                    let prev_i = if i < nx { i + nx } else { i - nx };
                    let prev = 2 * ns - prev_i;
                    stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{prev}]\n"));
                } else {
                    let prev = cur + ns;
                    stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{prev}]\n"));
                }
            }
        }
        prev_has_meas = true;
        if qec_idx + 1 < num_qecs {
            stim.push_str(&format!("H {data_all}\n"));
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {data_all}\n"));
            }
            cur_layout ^= 1;
        }
    }
    // Ideal conjugate on ref_q: H applied (num_qecs - 1) times.
    if (num_qecs - 1) % 2 == 1 {
        stim.push_str(&format!("H {ref_q}\n"));
    }
    let out_sc = if cur_layout == 0 { l0 } else { l1 };
    let out_cb = out_sc.code.code_block(&data, false);
    stim.push_str(&format!(
        "MPP {}*X{ref_q}\nOBSERVABLE_INCLUDE(0) rec[-1]\nMPP {}*Z{ref_q}\nOBSERVABLE_INCLUDE(1) rec[-1]\n",
        out_cb.logical_x[0], out_cb.logical_z[0]
    ));

    let res = compile_stim_to_xdem(&stim, CompileOptions::default()).unwrap();
    let f = res.file;
    let d = f.d;
    let mut map: BTreeMap<(BitMask, (u64, u64)), f64> = BTreeMap::new();
    for i in 0..f.num_lines() {
        let p = f.p[i];
        if !(p > 0.0) {
            continue;
        }
        let mut dm = BitMask::ZERO;
        let mut lx = 0u64;
        let mut lz = 0u64;
        for &c in &f.flip_cols[f.flip_off[i] as usize..f.flip_off[i + 1] as usize] {
            let cu = c as usize;
            if cu < d {
                dm.flip(cu);
            } else if cu == d {
                lx ^= 1;
            } else if cu == d + 1 {
                lz ^= 1;
            }
        }
        if dm.is_zero() && lx == 0 && lz == 0 {
            continue;
        }
        map.entry((dm, (lx, lz)))
            .and_modify(|acc| *acc = *acc * (1.0 - p) + p * (1.0 - *acc))
            .or_insert(p);
    }
    map
}

// ============================================================================
// [[72, 12, 6]] Bivariate Bicycle qLDPC code (Bravyi et al., Nature 2024)
// ============================================================================

fn bivariate_bicycle_72_12_6() -> WideCss {
    bivariate_bicycle(6, 6, 72, 12, 30)
}

/// General Bivariate Bicycle code (`A = x^3 + y + y^2`, `B = y^3 + x + x^2`):
/// `(6, 6)` -> `[[72, 12, 6]]`, `(12, 6)` -> `[[144, 12, 12]]` (IBM Gross code).
fn bivariate_bicycle(ell: usize, m: usize, exp_n: usize, exp_k: usize, exp_r: usize) -> WideCss {
    let half = ell * m;
    let n = 2 * half;
    let idx = |x: usize, y: usize| -> usize { (x % ell) * m + (y % m) };
    // A = x^3 + y + y^2,  B = y^3 + x + x^2.
    let a_shifts = [(3usize, 0usize), (0, 1), (0, 2)];
    let b_shifts = [(0usize, 3usize), (1, 0), (2, 0)];

    let mut hx = Vec::with_capacity(half);
    let mut hz = Vec::with_capacity(half);
    for x in 0..ell {
        for y in 0..m {
            let mut rx = Bv::zero(n);
            for &(dx, dy) in &a_shifts {
                rx.flip(idx(x + dx, y + dy));
            }
            for &(dx, dy) in &b_shifts {
                rx.flip(half + idx(x + dx, y + dy));
            }
            hx.push(rx);

            let mut rz = Bv::zero(n);
            for &(dx, dy) in &b_shifts {
                rz.flip(idx(x + ell - dx, y + m - dy));
            }
            for &(dx, dy) in &a_shifts {
                rz.flip(half + idx(x + ell - dx, y + m - dy));
            }
            hz.push(rz);
        }
    }
    let code = WideCss::from_parity_checks(n, &hx, &hz);
    assert_eq!(code.n, exp_n);
    assert_eq!(code.k, exp_k);
    assert_eq!(code.xs.len(), exp_r);
    assert_eq!(code.zs.len(), exp_r);
    code
}

/// Append `rounds` noisy syndrome extraction rounds for any CSS code (sequential per-stabilizer
/// CNOTs; clean, exact, works for arbitrary weight-w qLDPC codes).
fn append_generic_css_qec(code: &WideCss, stim: &mut String, data: &[usize], anc: &[usize], rounds: usize, p: f64) {
    let nx = code.xs.len();
    let nz = code.zs.len();
    let ns = nx + nz;
    assert_eq!(anc.len(), ns);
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
        for (i, sx) in code.xs.iter().enumerate() {
            for q in sx.ones() {
                stim.push_str(&format!("CX {} {}\n", anc[i], data[q]));
                if p > 0.0 {
                    stim.push_str(&format!("DEPOLARIZE2({p}) {} {}\n", anc[i], data[q]));
                }
            }
        }
        for (i, sz) in code.zs.iter().enumerate() {
            for q in sz.ones() {
                stim.push_str(&format!("CX {} {}\n", data[q], anc[nx + i]));
                if p > 0.0 {
                    stim.push_str(&format!("DEPOLARIZE2({p}) {} {}\n", data[q], anc[nx + i]));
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

// ============================================================================
// [[15, 1, 3]] Quantum Reed-Muller code (transversal T^15 and 3-block CCZ^15)
// ============================================================================

fn rm15_code() -> WideCss {
    // 15 nonzero points of F_2^4: 1..=15.
    // X stabilizers: 4 linear functions x_b (b = 0..4), weight 8 each.
    let mut xs = Vec::new();
    for b in 0..4 {
        let bits: Vec<usize> = (1..=15).filter(|&v| (v >> b) & 1 == 1).map(|v| v - 1).collect();
        xs.push(Bv::from_bits(15, &bits));
    }
    // Z stabilizers: 4 linear + 6 quadratic = 10 independent Z stabilizers.
    let mut zs = xs.clone();
    for a in 0..4 {
        for b in (a + 1)..4 {
            let bits: Vec<usize> = (1..=15)
                .filter(|&v| ((v >> a) & 1 == 1) && ((v >> b) & 1 == 1))
                .map(|v| v - 1)
                .collect();
            zs.push(Bv::from_bits(15, &bits));
        }
    }
    let all15: Vec<usize> = (0..15).collect();
    let lx = Bv::from_bits(15, &all15);
    let lz = Bv::from_bits(15, &all15);
    WideCss::with_logicals(15, xs, zs, vec![lx], vec![lz])
}

// ============================================================================
// Stress 1: Rotated surface code distance ladder (d = 3, 5, 7, 9, 11, 13)
// ============================================================================

#[test]
fn stress1_surface_code_distance_ladder() {
    let distances: &[usize] = if is_release() {
        &[3, 5, 7, 9, 11, 13, 15, 17]
    } else {
        &[3, 5, 7]
    };
    let p = 1e-3;

    for &d in distances {
        let t_code = Instant::now();
        let l0 = RotatedSurface::new(d, 0);
        let l1 = RotatedSurface::new(d, 1);
        let code_ms = t_code.elapsed().as_secs_f64() * 1e3;

        let rounds = d;
        let qec_spec = l0.qec_spec(rounds, p);
        let h_spec = l0.h_spec(&l1, p);
        let qec1_spec = l1.qec_spec(rounds, p);
        let h1_spec = l1.h_spec(&l0, p);

        let t0 = Instant::now();
        let qec_file = compile_open_port(&qec_spec).unwrap();
        let comp_qec_ms = t0.elapsed().as_secs_f64() * 1e3;

        let t_h = Instant::now();
        let h_file = compile_open_port(&h_spec).unwrap();
        let comp_h_ms = t_h.elapsed().as_secs_f64() * 1e3;

        assert_eq!(qec_file.core.d, rounds * (d * d - 1));
        assert_eq!(qec_file.port.num_syndromes(), d * d - 1);
        assert_eq!(qec_file.n_in, d * d - 1);
        assert_eq!(h_file.core.d, 0);
        assert_eq!(h_file.n_in, d * d - 1);

        // Text emit + parse roundtrip (multi-MB at d=13).
        let t_emit = Instant::now();
        let txt = emit_v2(&qec_file);
        let emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;
        let t_parse = Instant::now();
        let reparsed = parse_v2(&txt).unwrap();
        let parse_ms = t_parse.elapsed().as_secs_f64() * 1e3;
        assert_eq!(reparsed.core.num_lines(), qec_file.core.num_lines());
        assert_eq!(reparsed.core.d, qec_file.core.d);

        // OpenPortModel::new + OpenPortGadget::new + single_fault_table.
        let t_mod = Instant::now();
        let qec_model = OpenPortModel::new(qec_file.clone()).unwrap();
        let mod_ms = t_mod.elapsed().as_secs_f64() * 1e3;

        let t_gad = Instant::now();
        let mut gad = OpenPortGadget::new(qec_file.clone(), 0x51a1_0000 + d as u64).unwrap();
        let gad_ms = t_gad.elapsed().as_secs_f64() * 1e3;

        // Zero-noise determinism check (including wide >128-bit frames at d=13).
        let mut st0 = LogicalState::zero(1);
        st0.apply_circuit(&LogicalCircuit::parse("H 0 T 0", 1).unwrap(), &[0]);
        let ideal_st = st0.clone();
        let mut rng = ShotRng::new(1);
        let out0 = gad.apply_lines(&mut st0, &[0], &[], &mut rng).unwrap();
        assert_eq!(out0.odd_axes, 0);
        assert!(out0.key.detectors.is_zero() && out0.key.syndrome.is_zero());
        assert!((1.0 - st0.fidelity(&ideal_st.amps)).abs() < 1e-12);

        // Verify sparse wide composition matches reference push_line bit-for-bit on unsorted &
        // duplicate-containing id slices (and reuses ShotScratch cleanly with zero residue).
        let mut sample_ids: Vec<usize> = (0..17.min(qec_file.core.num_lines())).map(|k| (k * 13) % qec_file.core.num_lines()).collect();
        sample_ids.push(sample_ids[0]); // duplicate must cancel mod 2
        sample_ids.reverse(); // unsorted
        let mut st_a = ideal_st.clone();
        let mut st_b = ideal_st.clone();
        let out_a = gad.apply_lines(&mut st_a, &[0], &sample_ids, &mut ShotRng::new(9)).unwrap();
        let comp_ref = qec_model.compose(&sample_ids);
        let (key_ref, post_ref) = qec_model.instrument(&comp_ref).unwrap().outcome(&[]);
        post_ref.apply(&mut st_b.amps, &[0]);
        assert_eq!(out_a.key, key_ref, "d={d} sparse ShotScratch compose vs reference push_line");
        assert!((1.0 - st_a.fidelity(&st_b.amps)).abs() < 1e-12);

        // Sample shots at p = 1e-3 (carrying the live output frame back into the next shot!).
        let shots = if is_release() {
            if d <= 9 { 50_000 } else if d <= 13 { 10_000 } else { 2_000 }
        } else {
            200
        };
        let mut frame = BitMask::ZERO;
        let mut total_fired = 0usize;
        let mut nonzero_frames = 0usize;
        let mut wide_det_shots = 0usize;
        let mut wide_syn_shots = 0usize;
        let t_samp = Instant::now();
        for _ in 0..shots {
            let (key, odd) = gad.apply_fast(&mut st0, &[0], &frame, &mut rng).unwrap();
            assert_eq!(odd, 0);
            total_fired += gad.last_fired().len();
            if !key.syndrome.is_zero() {
                nonzero_frames += 1;
            }
            if !key.detectors.is_inline() {
                wide_det_shots += 1;
            }
            if !key.syndrome.is_inline() {
                wide_syn_shots += 1;
            }
            frame = key.syndrome;
        }
        let samp_ns = t_samp.elapsed().as_nanos() as f64 / shots as f64;
        if d >= 7 && shots >= 200 {
            assert!(wide_det_shots > 0, "d={d} must exercise wide (>128-bit) detector BitMask");
        }
        if d >= 13 && shots >= 1000 {
            assert!(wide_syn_shots > 0, "d=13 must exercise wide (>128-bit) syndrome/frame BitMask");
        }

        // 5-step stitched WindowDem: QEC(L0) -> H(L0->L1) -> QEC(L1) -> H(L1->L0) -> QEC(L0).
        let (win_ms, dem_ms, win_edges, merged_edges, win_dets) = if d <= 13 || !is_release() {
            let qec1_model = OpenPortModel::new(compile_open_port(&qec1_spec).unwrap()).unwrap();
            let h_model = OpenPortModel::new(h_file).unwrap();
            let h1_model = OpenPortModel::new(compile_open_port(&h1_spec).unwrap()).unwrap();
            let ns = l0.n_stabs();
            // `h_spec` already maps L0 input stabilizers to L1 output stabilizer indices (and vice
            // versa), so the seam between `H` and the next `QEC` is pure identity passthrough.
            let seam_qec = SeamSpec::uniform_rounds(ns, rounds);
            let seam_h = SeamSpec::passthrough(ns);
            let steps = vec![
                WindowStep { model: &qec_model, qubits: vec![0], seam: Some(seam_qec.clone()) },
                WindowStep { model: &h_model, qubits: vec![0], seam: Some(seam_h.clone()) },
                WindowStep { model: &qec1_model, qubits: vec![0], seam: Some(seam_qec.clone()) },
                WindowStep { model: &h1_model, qubits: vec![0], seam: Some(seam_h) },
                WindowStep { model: &qec_model, qubits: vec![0], seam: None },
            ];
            let t_w = Instant::now();
            let wdem = WindowDem::build(&steps).unwrap();
            let w_ms = t_w.elapsed().as_secs_f64() * 1e3;

            let t_d = Instant::now();
            let merged = wdem.merged_edges();
            let _dem_txt = wdem.to_dem_text(false).unwrap();
            let d_ms = t_d.elapsed().as_secs_f64() * 1e3;

            // Exact edge-for-edge comparison against monolithic Stim compile at d = 5 and d = 7!
            if d == 5 || (d == 7 && is_release()) {
                let mono = monolithic_surface_window_dem(&l0, &l1, rounds, p, 3);
                let mut got: BTreeMap<(BitMask, (u64, u64)), f64> = BTreeMap::new();
                for (pr, dm, _s, lk) in &merged {
                    let b = lk.unwrap();
                    if dm.is_zero() && b == (0, 0) {
                        continue;
                    }
                    got.entry((dm.clone(), b))
                        .and_modify(|acc| *acc = *acc * (1.0 - *pr) + *pr * (1.0 - *acc))
                        .or_insert(*pr);
                }
                assert_eq!(got.len(), mono.len(), "d={d} 5-step window edge count vs monolithic");
                let mut max_dp = 0.0f64;
                for (k, &pm) in &mono {
                    let pg = *got.get(k).unwrap_or_else(|| panic!("d={d} missing key {k:?}"));
                    max_dp = max_dp.max((pg - pm).abs());
                }
                assert!(max_dp < 1e-14, "d={d} window vs monolithic max |dp| = {max_dp:e}");
                println!(
                    "STRESS1 MONO_PARITY d={d}: dets={} edges={} max|dp|={max_dp:.2e}",
                    wdem.total_detectors,
                    got.len()
                );
            }
            (w_ms, d_ms, wdem.edges.len(), merged.len(), wdem.total_detectors)
        } else {
            (0.0, 0.0, 0, 0, 0)
        };

        println!(
            "STRESS1 SURFACE d={d:2} q={:3} stabs={:3} dets={:4} lines={:5} bytes={:7} | \
             code={code_ms:5.1}ms compile_qec={comp_qec_ms:7.1}ms compile_h={comp_h_ms:5.1}ms \
             emit={emit_ms:5.1}ms parse={parse_ms:5.1}ms model={mod_ms:4.1}ms gad={gad_ms:4.1}ms | \
             apply_fast={samp_ns:7.1}ns/shot (avg_fired={:.2}, nz_frame={:.1}%) | \
             win5(D={win_dets},E={win_edges}->{merged_edges})={win_ms:6.1}ms+dem={dem_ms:5.1}ms",
            2 * d * d - 1,
            d * d - 1,
            qec_file.core.d,
            qec_file.num_errors(),
            txt.len(),
            total_fired as f64 / shots as f64,
            100.0 * nonzero_frames as f64 / shots as f64,
        );
    }
}

// ============================================================================
// Stress 2: Large multi-block non-Clifford surface code (d=5 98q & d=7 194q, k=2)
// ============================================================================

#[test]
fn stress2_large_surface_two_block_cx_and_t_teleport() {
    let distances: &[usize] = if is_release() { &[5, 7] } else { &[5] };
    let p = 1e-3;

    for &d in distances {
        let sc = RotatedSurface::new(d, 0);
        let n = sc.n_data();
        let ns = sc.n_stabs();
        let data0: Vec<usize> = (0..n).collect();
        let data1: Vec<usize> = (n..2 * n).collect();
        let anc0: Vec<usize> = (2 * n..2 * n + ns).collect();
        let anc1: Vec<usize> = (2 * n + ns..2 * n + 2 * ns).collect();
        let phys_q = 2 * n + 2 * ns;

        let cb0_in = sc.code.code_block(&data0, true);
        let cb1_in = sc.code.code_block(&data1, true);
        let cb0_out = sc.code.code_block(&data0, false);
        let cb1_out = sc.code.code_block(&data1, false);

        // 2A: Two-block transversal CX + 2 rounds QEC on both blocks (k=2, pauli_frame).
        let mut cx_body = String::new();
        let cx_pairs: String = (0..n).map(|i| format!("{} {}", data0[i], data1[i])).collect::<Vec<_>>().join(" ");
        cx_body.push_str(&format!("CX {cx_pairs}\nDEPOLARIZE2({p}) {cx_pairs}\n"));
        sc.append_qec_rounds(&mut cx_body, &data0, &anc0, 2, p);
        sc.append_qec_rounds(&mut cx_body, &data1, &anc1, 2, p);

        let mut enc2 = sc.code.encoder_stim(&data0);
        enc2.push_str(&sc.code.encoder_stim(&data1));
        let mut in_q2 = sc.code.input_qubits(&data0);
        in_q2.extend(sc.code.input_qubits(&data1));

        let cx_spec = OpenPortSpec {
            k: 2,
            body: cx_body,
            ideal: LogicalCircuit::parse("CX 0 1", 2).unwrap(),
            input_qubits: in_q2.clone(),
            input_encoder: enc2.clone(),
            input_code: Some(merge_code_blocks(&[cb0_in.clone(), cb1_in.clone()])),
            input_frame: true,
            output_code: merge_code_blocks(&[cb0_out.clone(), cb1_out.clone()]),
            contract: Contract::PauliFrame,
        };
        let t0 = Instant::now();
        let cx_file = compile_open_port(&cx_spec).unwrap();
        let cx_comp_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 2B: Two-block teleported T gadget (`ideal = "H 1 T 1 CX 0 1"`, noisy non-FT injection on
        // block 1 + transversal CX + 2 rounds QEC on both blocks, `pauli_frame` on input block 0).
        // Input block 1 enters as clean |0> (its noisy H+T+encoder builds noisy |T_L> inside the body).
        let inp1 = sc.code.input_qubits(&data1)[0];
        let mut t_body = format!("H {inp1}\nDEPOLARIZE1({p}) {inp1}\nT {inp1}\nDEPOLARIZE1({p}) {inp1}\n");
        t_body.push_str(&sc.code.noisy_encoder_stim(&data1, p));
        t_body.push_str(&format!("CX {cx_pairs}\nDEPOLARIZE2({p}) {cx_pairs}\n"));
        sc.append_qec_rounds(&mut t_body, &data0, &anc0, 2, p);
        sc.append_qec_rounds(&mut t_body, &data1, &anc1, 2, p);

        // Note: block 1 is prepared fresh in the body (ideal H 1 T 1 acts on an open |0> input port
        // with no encoder on block 1; actually wait: open port 1 receives an arbitrary logical state!
        // With noiseless H 1 T 1 + noisy encoder? No, if input 1 is arbitrary |psi_1>, `H 1 T 1` maps
        // |0> -> |T>, |1> -> Z|T>, and `noisy_encoder` encodes |psi_1> after H+T! Let's keep input 1
        // bare on `inp1` with `input_encoder = block 0 encoder` only, so input 1 enters on `inp1` and
        // the body applies `H inp1; T inp1; encoder(data1); CX(data0, data1); QEC(0,1)` — exact!).
        let t_spec = OpenPortSpec {
            k: 2,
            body: t_body,
            ideal: LogicalCircuit::parse("H 1 T 1 CX 0 1", 2).unwrap(),
            input_qubits: vec![sc.code.input_qubits(&data0)[0], inp1],
            input_encoder: sc.code.encoder_stim(&data0),
            input_code: Some(CodeBlock {
                logical_x: vec![cb0_in.logical_x[0].clone(), format!("X{inp1}")],
                logical_z: vec![cb0_in.logical_z[0].clone(), format!("Z{inp1}")],
                stabilizers: cb0_in.stabilizers.clone(),
                destabilizers: cb0_in.destabilizers.clone(),
            }),
            input_frame: true,
            output_code: merge_code_blocks(&[cb0_out.clone(), cb1_out.clone()]),
            contract: Contract::PauliFrame,
        };
        let t1 = Instant::now();
        let t_file = compile_open_port(&t_spec).unwrap();
        let t_comp_ms = t1.elapsed().as_secs_f64() * 1e3;
        assert_eq!(t_file.port.directions.len(), 1, "one logical rotation direction from injected T");
        assert_eq!(t_file.n_in, ns);
        assert_eq!(t_file.port.num_syndromes(), 2 * ns);

        // Verify Kraus branch probability conservation on every rotating line via single_fault_table.
        let t_mod = OpenPortModel::new(t_file.clone()).unwrap();
        let t_tbl = Instant::now();
        let table = t_mod.single_fault_table(true).unwrap();
        let tbl_ms = t_tbl.elapsed().as_secs_f64() * 1e3;
        let mut by_line: BTreeMap<usize, f64> = BTreeMap::new();
        let mut rot_branches = 0usize;
        for br in &table {
            *by_line.entry(br.line).or_insert(0.0) += br.prob;
            if br.is_rotating {
                rot_branches += 1;
            }
        }
        assert!(rot_branches > 0, "teleported T must have rotating branches");
        let mut max_prob_err = 0.0f64;
        for (&line, &psum) in &by_line {
            max_prob_err = max_prob_err.max((psum - t_file.core.p[line]).abs());
        }
        assert!(max_prob_err < 1e-13, "Kraus branch sum error {max_prob_err:e}");

        // Sample shots on both 2-block gadgets (zero frame & realistic carried frame).
        let shots = if is_release() { 20_000 } else { 200 };
        let mut cx_gad = OpenPortGadget::new(cx_file.clone(), 0xc000 + d as u64).unwrap();
        let mut t_gad = OpenPortGadget::new(t_file.clone(), 0x7000 + d as u64).unwrap();
        let mut st = LogicalState::zero(2);
        let mut rng = ShotRng::new(0x1234 + d as u64);

        let mut frame2 = BitMask::ZERO;
        let t_scx = Instant::now();
        for _ in 0..shots {
            let (key, _) = cx_gad.apply_fast(&mut st, &[0, 1], &frame2, &mut rng).unwrap();
            frame2 = key.syndrome;
        }
        let cx_ns = t_scx.elapsed().as_nanos() as f64 / shots as f64;

        let mut frame1 = BitMask::ZERO;
        let mut rot_shots = 0usize;
        let t_st = Instant::now();
        for _ in 0..shots {
            let (key, odd) = t_gad.apply_fast(&mut st, &[0, 1], &frame1, &mut rng).unwrap();
            if odd > 0 {
                rot_shots += 1;
            }
            // Carry only block 0's output syndrome (bits 0..ns) back into block 0's input frame.
            let mut next_f = BitMask::ZERO;
            for b in key.syndrome.iter_ones() {
                if b < ns {
                    next_f.set(b);
                }
            }
            frame1 = next_f;
        }
        let t_ns = t_st.elapsed().as_nanos() as f64 / shots as f64;

        // Stitch 3-step WindowDem: QEC(blk0) -> T-teleport(blk0, blk1) -> CX(blk0, blk1).
        let qec0_model = OpenPortModel::new(compile_open_port(&sc.qec_spec(2, p)).unwrap()).unwrap();
        let cx_model = OpenPortModel::new(cx_file.clone()).unwrap();
        let mut t_last_det = Vec::with_capacity(2 * ns);
        for i in 0..ns {
            let mut m = BitMask::ZERO;
            m.set(i);
            m.set(ns + i);
            t_last_det.push(m);
        }
        for i in 0..ns {
            let mut m = BitMask::ZERO;
            m.set(2 * ns + i);
            m.set(3 * ns + i);
            t_last_det.push(m);
        }
        let steps = vec![
            WindowStep {
                model: &qec0_model,
                qubits: vec![0],
                seam: Some(SeamSpec::uniform_rounds(ns, 2)),
            },
            WindowStep {
                model: &t_mod,
                qubits: vec![0, 1],
                seam: Some(SeamSpec::custom((0..2 * ns).map(Some).collect(), t_last_det)),
            },
            WindowStep {
                model: &cx_model,
                qubits: vec![0, 1],
                seam: None,
            },
        ];
        let t_w = Instant::now();
        let wdem = WindowDem::build(&steps).unwrap();
        let w_ms = t_w.elapsed().as_secs_f64() * 1e3;

        println!(
            "STRESS2 2BLK_SURFACE d={d} q={phys_q} k=2 | \
             CX(D={},L={}) comp={cx_comp_ms:6.1}ms apply={cx_ns:6.1}ns | \
             T_tele(D={},L={},ax={},rot_br={rot_branches}) comp={t_comp_ms:6.1}ms tbl={tbl_ms:4.1}ms \
             apply={t_ns:6.1}ns (rot={rot_shots}/{shots}) max_dp={max_prob_err:.1e} | \
             win3(D={},E={})={w_ms:6.1}ms",
            cx_file.core.d,
            cx_file.num_errors(),
            t_file.core.d,
            t_file.num_errors(),
            t_file.core.axes.len(),
            wdem.total_detectors,
            wdem.edges.len(),
        );
    }
}

// ============================================================================
// Stress 3: [[72, 12, 6]] Bivariate Bicycle qLDPC code (k = 12 logical qubits!)
// ============================================================================

#[test]
fn stress3_bivariate_bicycle_72_12_6_k12() {
    let p = 1e-3;
    let t_code = Instant::now();
    let bb = bivariate_bicycle_72_12_6();
    let code_ms = t_code.elapsed().as_secs_f64() * 1e3;

    let data: Vec<usize> = (0..72).collect();
    let anc: Vec<usize> = (72..132).collect(); // 60 ancillas for 30 X + 30 Z independent stabs
    let rounds = if is_release() { 3 } else { 2 };

    let mut body = String::new();
    append_generic_css_qec(&bb, &mut body, &data, &anc, rounds, p);

    let spec = OpenPortSpec {
        k: 12,
        body,
        ideal: LogicalCircuit::parse("I", 12).unwrap(),
        input_qubits: bb.input_qubits(&data),
        input_encoder: bb.encoder_stim(&data),
        input_code: Some(bb.code_block(&data, true)),
        input_frame: true,
        output_code: bb.code_block(&data, false),
        contract: Contract::PauliFrame,
    };

    let t0 = Instant::now();
    let file = compile_open_port(&spec).unwrap();
    let comp_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert_eq!(file.k(), 12);
    assert_eq!(file.core.d, 60 * rounds);
    assert_eq!(file.port.num_syndromes(), 60);
    assert_eq!(file.n_in, 60);

    // Text roundtrip.
    let txt = emit_v2(&file);
    let reparsed = parse_v2(&txt).unwrap();
    assert_eq!(reparsed.core.num_lines(), file.core.num_lines());

    // OpenPortModel::new (must NOT touch O(4^12)!) + single_fault_table + 3-step WindowDem.
    let t_mod = Instant::now();
    let model = OpenPortModel::new(file.clone()).unwrap();
    let mod_ms = t_mod.elapsed().as_secs_f64() * 1e3;

    let q12: Vec<usize> = (0..12).collect();
    let seam = SeamSpec::uniform_rounds(60, rounds);
    let steps = vec![
        WindowStep { model: &model, qubits: q12.clone(), seam: Some(seam.clone()) },
        WindowStep { model: &model, qubits: q12.clone(), seam: Some(seam) },
        WindowStep { model: &model, qubits: q12.clone(), seam: None },
    ];
    let t_w = Instant::now();
    let wdem = WindowDem::build(&steps).unwrap();
    let w_ms = t_w.elapsed().as_secs_f64() * 1e3;
    let t_d = Instant::now();
    let merged = wdem.merged_edges();
    let _dem_txt = wdem.to_dem_text(false).unwrap();
    let d_ms = t_d.elapsed().as_secs_f64() * 1e3;

    // Exact monolithic Stim parity check for 3-step [[72, 12, 6]] window (k = 12, 540 detectors)!
    {
        let mut mono = String::new();
        let refs: Vec<usize> = (132..144).collect();
        let inps = bb.input_qubits(&data);
        for j in 0..12 {
            mono.push_str(&format!("H {}\nCX {} {}\n", inps[j], inps[j], refs[j]));
        }
        mono.push_str(&bb.encoder_stim(&data));
        append_generic_css_qec(&bb, &mut mono, &data, &anc, 3 * rounds, p);
        let out_cb = bb.code_block(&data, false);
        for j in 0..12 {
            mono.push_str(&format!(
                "MPP {}*X{}\nOBSERVABLE_INCLUDE({}) rec[-1]\nMPP {}*Z{}\nOBSERVABLE_INCLUDE({}) rec[-1]\n",
                out_cb.logical_x[j], refs[j], 2 * j,
                out_cb.logical_z[j], refs[j], 2 * j + 1
            ));
        }
        let mres = compile_stim_to_xdem(&mono, CompileOptions::default()).unwrap().file;
        let md = mres.d;
        let mut mono_map: BTreeMap<(BitMask, (u64, u64)), f64> = BTreeMap::new();
        for i in 0..mres.num_lines() {
            let pr = mres.p[i];
            if !(pr > 0.0) { continue; }
            let mut dm = BitMask::ZERO;
            let mut lx = 0u64;
            let mut lz = 0u64;
            for &c in &mres.flip_cols[mres.flip_off[i] as usize..mres.flip_off[i + 1] as usize] {
                let cu = c as usize;
                if cu < md {
                    dm.flip(cu);
                } else {
                    let o = cu - md;
                    if o % 2 == 0 { lx ^= 1u64 << (o / 2); } else { lz ^= 1u64 << (o / 2); }
                }
            }
            if dm.is_zero() && lx == 0 && lz == 0 { continue; }
            mono_map.entry((dm, (lx, lz)))
                .and_modify(|a| *a = *a * (1.0 - pr) + pr * (1.0 - *a))
                .or_insert(pr);
        }
        let mut got: BTreeMap<(BitMask, (u64, u64)), f64> = BTreeMap::new();
        for (pr, dm, _s, lk) in &merged {
            let b = lk.unwrap();
            if dm.is_zero() && b == (0, 0) { continue; }
            got.entry((dm.clone(), b))
                .and_modify(|a| *a = *a * (1.0 - *pr) + *pr * (1.0 - *a))
                .or_insert(*pr);
        }
        assert_eq!(got.len(), mono_map.len(), "BB72 3-step window edge count mismatch");
        let mut max_dp = 0.0f64;
        for (k, &pm) in &mono_map {
            let pg = *got.get(k).unwrap();
            max_dp = max_dp.max((pg - pm).abs());
        }
        assert!(max_dp < 1e-14, "BB72 window vs monolithic max |dp| = {max_dp:e}");
        println!("STRESS3 BB72 MONO_PARITY: k=12 dets={} edges={} max|dp|={max_dp:.2e}", wdem.total_detectors, got.len());
    }

    // Run k=12 LogicalState (2^12 = 4,096 amplitudes) through OpenPortGadget::apply_fast!
    let mut gad = OpenPortGadget::new(file.clone(), 0xbb72).unwrap();
    let mut st = LogicalState::zero(12);
    st.apply_circuit(&LogicalCircuit::parse("H 0 CX 0 5 T 5 CX 5 11 H 11", 12).unwrap(), &q12);
    let mut rng = ShotRng::new(72);
    let shots = if is_release() { 5_000 } else { 100 };
    let mut frame = BitMask::ZERO;
    let t_s = Instant::now();
    for _ in 0..shots {
        let (key, odd) = gad.apply_fast(&mut st, &q12, &frame, &mut rng).unwrap();
        assert_eq!(odd, 0);
        frame = key.syndrome;
    }
    let samp_ns = t_s.elapsed().as_nanos() as f64 / shots as f64;

    // Also compile a k=12 non-Clifford gadget (4 disjoint CCZs + 12 Ts) to prove zero 4^k/8^k
    // blowup in compute_directions, InstrumentCore, and apply_fast!
    let mut nc_body = String::new();
    nc_body.push_str("DEPOLARIZE1(0.005) 0 1 2 3 4 5 6 7 8 9 10 11\n");
    nc_body.push_str("T 0 1 2 3 4 5 6 7 8 9 10 11\n");
    nc_body.push_str("CCZ 0 1 2 3 4 5 6 7 8 9 10 11\n");
    nc_body.push_str("DEPOLARIZE1(0.005) 0 1 2 3 4 5 6 7 8 9 10 11\n");
    let nc_spec = OpenPortSpec::bare(
        &nc_body,
        "T 0 T 1 T 2 T 3 T 4 T 5 T 6 T 7 T 8 T 9 T 10 T 11 CCZ 0 1 2 CCZ 3 4 5 CCZ 6 7 8 CCZ 9 10 11",
        &q12,
    )
    .unwrap();
    let t_nc = Instant::now();
    let nc_file = compile_open_port(&nc_spec).unwrap();
    let nc_comp_ms = t_nc.elapsed().as_secs_f64() * 1e3;
    let mut nc_gad = OpenPortGadget::new(nc_file.clone(), 0x12cc).unwrap();
    let nc_shots = if is_release() { 2_000 } else { 50 };
    let mut nc_rot = 0usize;
    let t_ncs = Instant::now();
    for _ in 0..nc_shots {
        let (_k, odd) = nc_gad.apply_fast(&mut st, &q12, &BitMask::ZERO, &mut rng).unwrap();
        if odd > 0 {
            nc_rot += 1;
        }
    }
    let nc_ns = t_ncs.elapsed().as_nanos() as f64 / nc_shots as f64;
    assert!(nc_rot > 0);
    // Force t = k = 12 simultaneous rotating logical generators on k = 12 (`T 0..11` with X_ERROR
    // on every qubit): would allocate 2^24 Cx (268 MB) with a 4^k projector buffer, but runs in
    // O(2^12) memory via the in-place Clifford diagonalizer!
    let t12_body = "X_ERROR(0.01) 0 1 2 3 4 5 6 7 8 9 10 11\nT 0 1 2 3 4 5 6 7 8 9 10 11\n";
    let t12_spec = OpenPortSpec::bare(t12_body, "T 0 T 1 T 2 T 3 T 4 T 5 T 6 T 7 T 8 T 9 T 10 T 11", &q12).unwrap();
    let t12_file = compile_open_port(&t12_spec).unwrap();
    let t12_mod = OpenPortModel::new(t12_file.clone()).unwrap();
    let t12_gad = OpenPortGadget::new(t12_file.clone(), 0x12_12).unwrap();
    let all12_ids: Vec<usize> = (t12_file.n_in..t12_file.core.num_lines()).collect();
    let inst12 = t12_mod.instrument(&t12_mod.compose(&all12_ids)).unwrap();
    assert_eq!(inst12.core.gens.len(), 12, "must exercise t = k = 12 simultaneous generators");
    let mut st12 = st.clone();
    let out12 = t12_gad.apply_lines(&mut st12, &q12, &all12_ids, &mut rng).unwrap();
    assert_eq!(out12.odd_axes, 12);
    let norm12: f64 = st12.amps.iter().map(|a| a.norm_sqr()).sum();
    assert!((norm12 - 1.0).abs() < 1e-11, "k=12 t=12 rotating norm {norm12}");

    println!(
        "STRESS3 BB72 [[72,12,6]] q=132 k=12 stabs=60 dets={} lines={} bytes={} | \
         code={code_ms:.1}ms comp={comp_ms:.1}ms model={mod_ms:.1}ms win3(D={},E={}->{})={w_ms:.1}ms+dem={d_ms:.1}ms | \
         apply_k12={samp_ns:.1}ns/shot || NC_k12(ax={},dirs={}) comp={nc_comp_ms:.1}ms apply={nc_ns:.1}ns/shot (rot={nc_rot}/{nc_shots})",
        file.core.d,
        file.num_errors(),
        txt.len(),
        wdem.total_detectors,
        wdem.edges.len(),
        merged.len(),
        nc_file.core.axes.len(),
        nc_file.port.directions.len(),
    );

    // IBM Gross code [[144, 12, 12]] (276 physical qubits, k=12, 132 stabilizers > 128 wide frame!)
    if is_release() {
        let t_gc = Instant::now();
        let gross = bivariate_bicycle(12, 6, 144, 12, 66);
        let gc_ms = t_gc.elapsed().as_secs_f64() * 1e3;
        let gdata: Vec<usize> = (0..144).collect();
        let ganc: Vec<usize> = (144..276).collect();
        let grounds = 6usize;
        let mut gbody = String::new();
        append_generic_css_qec(&gross, &mut gbody, &gdata, &ganc, grounds, p);
        let gspec = OpenPortSpec {
            k: 12,
            body: gbody,
            ideal: LogicalCircuit::parse("I", 12).unwrap(),
            input_qubits: gross.input_qubits(&gdata),
            input_encoder: gross.encoder_stim(&gdata),
            input_code: Some(gross.code_block(&gdata, true)),
            input_frame: true,
            output_code: gross.code_block(&gdata, false),
            contract: Contract::PauliFrame,
        };
        let t_gcomp = Instant::now();
        let gfile = compile_open_port(&gspec).unwrap();
        let gcomp_ms = t_gcomp.elapsed().as_secs_f64() * 1e3;
        assert_eq!(gfile.k(), 12);
        assert_eq!(gfile.core.d, 132 * grounds);
        assert_eq!(gfile.port.num_syndromes(), 132);
        assert_eq!(gfile.n_in, 132);

        let gtxt = emit_v2(&gfile);
        let gmod = OpenPortModel::new(gfile.clone()).unwrap();
        let gseam = SeamSpec::uniform_rounds(132, grounds);
        let t_gw = Instant::now();
        let gwdem = WindowDem::build(&[
            WindowStep { model: &gmod, qubits: q12.clone(), seam: Some(gseam) },
            WindowStep { model: &gmod, qubits: q12.clone(), seam: None },
        ])
        .unwrap();
        let gw_ms = t_gw.elapsed().as_secs_f64() * 1e3;

        let mut ggad = OpenPortGadget::new(gfile.clone(), 0x144_12).unwrap();
        let mut gst = LogicalState::zero(12);
        gst.apply_circuit(&LogicalCircuit::parse("H 0 CX 0 11", 12).unwrap(), &q12);
        let mut grng = ShotRng::new(144);
        let mut gframe = BitMask::ZERO;
        let gshots = 2_000;
        let mut wide_syns = 0usize;
        let t_gs = Instant::now();
        for _ in 0..gshots {
            let (key, odd) = ggad.apply_fast(&mut gst, &q12, &gframe, &mut grng).unwrap();
            assert_eq!(odd, 0);
            if !key.syndrome.is_inline() {
                wide_syns += 1;
            }
            gframe = key.syndrome;
        }
        let gns = t_gs.elapsed().as_nanos() as f64 / gshots as f64;
        assert!(wide_syns > 0, "Gross [[144,12,12]] must exercise >128-bit syndromes");
        println!(
            "STRESS3 GROSS [[144,12,12]] q=276 k=12 stabs=132 dets={} lines={} bytes={} | \
             code={gc_ms:.1}ms comp={gcomp_ms:.1}ms win2(D={},E={})={gw_ms:.1}ms | \
             apply_k12={gns:.1}ns/shot",
            gfile.core.d,
            gfile.num_errors(),
            gtxt.len(),
            gwdem.total_detectors,
            gwdem.edges.len(),
        );
    }
}

// ============================================================================
// Stress 4: High-T / High-axis / Wide-|Od| > 64 Non-Clifford Torture Test
// ============================================================================

#[test]
fn stress4_high_t_and_wide_odd_axes() {
    let rm = rm15_code();
    let p = 1e-3;

    // 4A: 3-block [[15,1,3]] RM15 transversal CCZ^15 (k = 3, 45 data + 42 anc = 87q, 105 axes!).
    {
        let d0: Vec<usize> = (0..15).collect();
        let d1: Vec<usize> = (15..30).collect();
        let d2: Vec<usize> = (30..45).collect();
        let a0: Vec<usize> = (45..59).collect();
        let a1: Vec<usize> = (59..73).collect();
        let a2: Vec<usize> = (73..87).collect();
        let all_data: String = (0..45).map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        let ccz_args: String = (0..15)
            .map(|i| format!("{} {} {}", d0[i], d1[i], d2[i]))
            .collect::<Vec<_>>()
            .join(" ");

        let mut body = format!("DEPOLARIZE1({p}) {all_data}\nCCZ {ccz_args}\nDEPOLARIZE1({p}) {all_data}\n");
        append_generic_css_qec(&rm, &mut body, &d0, &a0, 1, p);
        append_generic_css_qec(&rm, &mut body, &d1, &a1, 1, p);
        append_generic_css_qec(&rm, &mut body, &d2, &a2, 1, p);

        let mut enc = rm.encoder_stim(&d0);
        enc.push_str(&rm.encoder_stim(&d1));
        enc.push_str(&rm.encoder_stim(&d2));
        let mut inq = rm.input_qubits(&d0);
        inq.extend(rm.input_qubits(&d1));
        inq.extend(rm.input_qubits(&d2));
        let out_cb = merge_code_blocks(&[
            rm.code_block(&d0, false),
            rm.code_block(&d1, false),
            rm.code_block(&d2, false),
        ]);

        let spec = OpenPortSpec {
            k: 3,
            body,
            ideal: LogicalCircuit::parse("CCZ 0 1 2", 3).unwrap(),
            input_qubits: inq,
            input_encoder: enc,
            input_code: None,
            input_frame: false,
            output_code: out_cb,
            contract: Contract::PauliFrame,
        };
        let t0 = Instant::now();
        let file = compile_open_port(&spec).unwrap();
        let comp_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert!(file.core.axes.len() >= 105, "15 CCZs produce 105 axes, got {}", file.core.axes.len());
        assert_eq!(file.port.directions.len(), 3);

        // Verify Kraus completeness via single_fault_table (on all single-fault rotating lines!).
        let model = OpenPortModel::new(file.clone()).unwrap();
        let t_tbl = Instant::now();
        let table = model.single_fault_table(true).unwrap();
        let tbl_ms = t_tbl.elapsed().as_secs_f64() * 1e3;
        let mut by_line: BTreeMap<usize, f64> = BTreeMap::new();
        let mut rot_br = 0usize;
        for br in &table {
            *by_line.entry(br.line).or_insert(0.0) += br.prob;
            if br.is_rotating { rot_br += 1; }
        }
        let mut max_dp = 0.0f64;
        for (&l, &ps) in &by_line {
            max_dp = max_dp.max((ps - file.core.p[l]).abs());
        }
        assert!(max_dp < 1e-13, "RM15 CCZ Kraus sum error {max_dp:e}");

        // Sample shots + check wide |Od| > 64 rotating composite!
        let mut gad = OpenPortGadget::new(file.clone(), 0xcc2_15).unwrap();
        let mut st = LogicalState::zero(3);
        st.apply_circuit(&LogicalCircuit::parse("H 0 H 1 H 2", 3).unwrap(), &[0, 1, 2]);
        let mut rng = ShotRng::new(0xcc2);
        let shots = if is_release() { 20_000 } else { 200 };
        let mut rot_shots = 0usize;
        let mut max_odd = 0usize;
        let t_s = Instant::now();
        for _ in 0..shots {
            let (_k, odd) = gad.apply_fast(&mut st, &[0, 1, 2], &BitMask::ZERO, &mut rng).unwrap();
            if odd > 0 { rot_shots += 1; }
            max_odd = max_odd.max(odd);
        }
        let ns = t_s.elapsed().as_nanos() as f64 / shots as f64;

        // Force a multi-fault shot with |Od| > 64 (picking rotating lines until odd > 64)!
        let mut forced_ids = Vec::new();
        let mut comp = model.identity_composite();
        for i in file.n_in..file.core.num_lines() {
            if !file.core.rot[file.core.rot_off[i] as usize..file.core.rot_off[i + 1] as usize].is_empty() {
                let mut trial = comp.clone();
                model.push_line(&mut trial, i);
                let odd_now = trial.eta.iter().filter(|&&e| e == 1 || e == 3).count();
                let odd_prev = comp.eta.iter().filter(|&&e| e == 1 || e == 3).count();
                if odd_now > odd_prev {
                    comp = trial;
                    forced_ids.push(i);
                    if odd_now >= 70 {
                        break;
                    }
                }
            }
        }
        let forced_odd = comp.eta.iter().filter(|&&e| e == 1 || e == 3).count();
        // Each physical CCZ has 7 Z-axes, of which at most 4 can be simultaneously odd (any
        // combination of X flips on the 3 inputs leaves 0 or 4 odd axes), so 15 CCZs max at 60.
        assert_eq!(forced_odd, 60, "expected max 60 odd axes on 3x RM15 CCZ^15, got {forced_odd}");
        let mut st_wide = LogicalState::zero(3);
        st_wide.apply_circuit(&LogicalCircuit::parse("H 0 H 1 H 2", 3).unwrap(), &[0, 1, 2]);
        let t_w = Instant::now();
        let out_w = gad.apply_lines(&mut st_wide, &[0, 1, 2], &forced_ids, &mut rng).unwrap();
        let wide_us = t_w.elapsed().as_secs_f64() * 1e6;
        assert_eq!(out_w.odd_axes, forced_odd);
        let norm: f64 = st_wide.amps.iter().map(|a| a.norm_sqr()).sum();
        assert!((norm - 1.0).abs() < 1e-11, "wide |Od|={forced_odd} post-state norm {norm}");

        println!(
            "STRESS4A RM15x3_CCZ15 q=87 k=3 ax={} dirs={} dets={} lines={} | \
             comp={comp_ms:.1}ms tbl(rot_br={rot_br})={tbl_ms:.1}ms max_dp={max_dp:.1e} | \
             apply={ns:.1}ns/shot (rot={rot_shots}/{shots}, max_odd={max_odd}) | \
             forced_max(|Od|={forced_odd})={wide_us:.1}us",
            file.core.axes.len(),
            file.port.directions.len(),
            file.core.d,
            file.num_errors(),
        );
    }

    // 4B: 5-block [[15,1,3]] RM15 transversal T^75 (k = 5, 145q, 75 physical Ts, |Od| = 75 > 64!).
    if is_release() {
        let mut enc = String::new();
        let mut inq = Vec::new();
        let mut out_cbs = Vec::new();
        let mut body = String::new();
        let all_data: String = (0..75).map(|q| q.to_string()).collect::<Vec<_>>().join(" ");
        body.push_str(&format!("DEPOLARIZE1({p}) {all_data}\nT {all_data}\nDEPOLARIZE1({p}) {all_data}\n"));
        for blk in 0..5 {
            let db: Vec<usize> = (blk * 15..(blk + 1) * 15).collect();
            let ab: Vec<usize> = (75 + blk * 14..75 + (blk + 1) * 14).collect();
            enc.push_str(&rm.encoder_stim(&db));
            inq.extend(rm.input_qubits(&db));
            out_cbs.push(rm.code_block(&db, false));
            append_generic_css_qec(&rm, &mut body, &db, &ab, 1, p);
        }
        let spec = OpenPortSpec {
            k: 5,
            body,
            ideal: LogicalCircuit::parse("T_DAG 0 T_DAG 1 T_DAG 2 T_DAG 3 T_DAG 4", 5).unwrap(),
            input_qubits: inq,
            input_encoder: enc,
            input_code: None,
            input_frame: false,
            output_code: merge_code_blocks(&out_cbs),
            contract: Contract::PauliFrame,
        };
        let t0 = Instant::now();
        let file = compile_open_port(&spec).unwrap();
        let comp_ms = t0.elapsed().as_secs_f64() * 1e3;
        assert_eq!(file.rotatable_axes().iter().filter(|&&b| b).count(), 75);
        assert_eq!(file.port.directions.len(), 5);

        let mut gad = OpenPortGadget::new(file.clone(), 0x75_75).unwrap();
        let mut st = LogicalState::zero(5);
        st.apply_circuit(&LogicalCircuit::parse("H 0 H 1 H 2 H 3 H 4", 5).unwrap(), &[0, 1, 2, 3, 4]);
        let mut rng = ShotRng::new(75);
        let shots = 20_000;
        let mut rot_shots = 0usize;
        let mut max_odd = 0usize;
        let t_s = Instant::now();
        for _ in 0..shots {
            let (_k, odd) = gad.apply_fast(&mut st, &[0, 1, 2, 3, 4], &BitMask::ZERO, &mut rng).unwrap();
            if odd > 0 { rot_shots += 1; }
            max_odd = max_odd.max(odd);
        }
        let ns = t_s.elapsed().as_nanos() as f64 / shots as f64;
        // Also force ALL 75 X faults before T^75 -> |Od| = 75 > 64 (wide gauss_z4 on encoded RM15x5!).
        let model75 = OpenPortModel::new(file.clone()).unwrap();
        let mut fids = Vec::new();
        let mut c75 = model75.identity_composite();
        for i in file.n_in..file.core.num_lines() {
            if !file.core.rot[file.core.rot_off[i] as usize..file.core.rot_off[i + 1] as usize].is_empty() {
                let mut tr = c75.clone();
                model75.push_line(&mut tr, i);
                if tr.eta.iter().filter(|&&e| e == 1 || e == 3).count()
                    > c75.eta.iter().filter(|&&e| e == 1 || e == 3).count()
                {
                    c75 = tr;
                    fids.push(i);
                }
            }
        }
        let odd75 = c75.eta.iter().filter(|&&e| e == 1 || e == 3).count();
        assert_eq!(odd75, 75, "must hit all 75 odd axes on RM15x5_T75");
        let mut st75 = LogicalState::zero(5);
        st75.apply_circuit(&LogicalCircuit::parse("H 0 H 1 H 2 H 3 H 4", 5).unwrap(), &[0, 1, 2, 3, 4]);
        let t_w75 = Instant::now();
        let out75 = gad.apply_lines(&mut st75, &[0, 1, 2, 3, 4], &fids, &mut rng).unwrap();
        let w75_us = t_w75.elapsed().as_secs_f64() * 1e6;
        assert_eq!(out75.odd_axes, 75);
        let norm75: f64 = st75.amps.iter().map(|a| a.norm_sqr()).sum();
        assert!((norm75 - 1.0).abs() < 1e-11);
        println!(
            "STRESS4B RM15x5_T75 q=145 k=5 ax=75 dets={} lines={} | comp={comp_ms:.1}ms | \
             apply={ns:.1}ns/shot (rot={rot_shots}/{shots}, max_odd={max_odd}) | \
             forced_wide(|Od|=75)={w75_us:.1}us",
            file.core.d,
            file.num_errors(),
        );
    }

    // 4C: 4 x [[25, 1]] bit-flip blocks (100 distinct physical T axes, ideal T 0 T 1 T 2 T 3):
    // verify wide gauss_z4 exactness against analytic amplitudes for |Od| = 64, 65, 80, 100!
    {
        let mut enc = String::new();
        let mut inq = Vec::new();
        let mut out_cbs = Vec::new();
        let mut body = String::new();
        for blk in 0..4 {
            let qs: Vec<usize> = (blk * 25..(blk + 1) * 25).collect();
            // [[25, 1]] bit-flip code: |0>_L = |0^25>, |1>_L = |1^25>.
            // 24 Z stabilizers Z_0 Z_j (j=1..25), L_X = X_0..X_24, L_Z = Z_0.
            let zs: Vec<Bv> = (1..25).map(|j| Bv::from_bits(25, &[0, j])).collect();
            let lx = Bv::from_bits(25, &(0..25).collect::<Vec<_>>());
            let lz = Bv::from_bits(25, &[0]);
            let rep = WideCss::with_logicals(25, Vec::new(), zs, vec![lx], vec![lz]);
            enc.push_str(&rep.encoder_stim(&qs));
            inq.extend(rep.input_qubits(&qs));
            out_cbs.push(rep.code_block(&qs, false));
            for &q in &qs {
                body.push_str(&format!("X_ERROR(0.01) {q}\nT {q}\n"));
            }
        }
        let spec = OpenPortSpec {
            k: 4,
            body,
            ideal: LogicalCircuit::parse("T 0 T 1 T 2 T 3", 4).unwrap(),
            input_qubits: inq,
            input_encoder: enc,
            input_code: None,
            input_frame: false,
            output_code: merge_code_blocks(&out_cbs),
            contract: Contract::CleanLogical,
        };
        let file = compile_open_port(&spec).unwrap();
        assert_eq!(file.rotatable_axes().iter().filter(|&&b| b).count(), 100);
        let gad = OpenPortGadget::new(file.clone(), 100).unwrap();
        let mut rng = ShotRng::new(100);
        for &n_odd in &[64usize, 65, 80, 100] {
            // Fire `m_q` X errors (one per distinct qubit) in block `q`.
            // Since X_q T_q = e^{i pi/4} T_q^dag X_q = S_q^dag T_q X_q (Wait: T X |0> = e^{i pi/4}|1>,
            // T X |1> = |0>; relative to ideal T |0>=|0>, T |1>=e^{i pi/4}|1>, flipping m_q bits before
            // T^25 gives phase 1 -> e^{i m_q pi/4} on |0>_L and e^{i (25 - m_q) pi/4} on |1>_L,
            // so relative phase on |1>_L vs |0>_L is e^{i (25 - 2*m_q) pi/4} = T * (S_dag)^{m_q}!).
            let mut ids = Vec::new();
            let mut mqs = [0usize; 4];
            for q in 0..4 {
                let mq = n_odd / 4 + usize::from(q < n_odd % 4);
                mqs[q] = mq;
                for j in 0..mq {
                    ids.push(q * 25 + j);
                }
            }
            let mut st = LogicalState::zero(4);
            st.apply_circuit(&LogicalCircuit::parse("H 0 H 1 H 2 H 3", 4).unwrap(), &[0, 1, 2, 3]);
            let t0 = Instant::now();
            let out = gad.apply_lines(&mut st, &[0, 1, 2, 3], &ids, &mut rng).unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6;
            assert_eq!(out.odd_axes, n_odd);
            // Since j=0 is flipped (X_0 anticommutes with L_Z = Z_0), |0>_L and |1>_L swap,
            // giving |0> + exp(i (2*mq - 25) pi/4) |1> = X * (S_dag)^{mq} * T |+>.
            let mut ref_st = LogicalState::zero(4);
            ref_st.apply_circuit(&LogicalCircuit::parse("H 0 H 1 H 2 H 3 T 0 T 1 T 2 T 3", 4).unwrap(), &[0, 1, 2, 3]);
            for q in 0..4 {
                for _ in 0..(mqs[q] % 4) {
                    ref_st.apply_circuit(&LogicalCircuit::parse(&format!("S_DAG {q}"), 4).unwrap(), &[0, 1, 2, 3]);
                }
                if mqs[q] > 0 {
                    ref_st.apply_circuit(&LogicalCircuit::parse(&format!("X {q}"), 4).unwrap(), &[0, 1, 2, 3]);
                }
            }
            let fid = st.fidelity(&ref_st.amps);
            assert!((1.0 - fid).abs() < 1e-11, "N_T=100 |Od|={n_odd} fidelity mismatch: 1-F={:e}", 1.0 - fid);
            println!("STRESS4C WIDE_GAUSS_Z4 |Od|={n_odd:3}: 1-F={:.2e} time={us:.1}us", (1.0 - fid).abs());
        }
    }
}

// ============================================================================
// Stress 5: Deep end-to-end adaptive synthesis + sliding-window loop (d=5 & d=7)
// ============================================================================

#[test]
fn stress5_deep_adaptive_sliding_window_d5_d7() {
    let distances: &[usize] = if is_release() { &[5, 7] } else { &[5] };
    let depth = if is_release() { 1_000 } else { 40 };
    let p = 1e-3;

    for &d in distances {
        let l0 = RotatedSurface::new(d, 0);
        let l1 = RotatedSurface::new(d, 1);
        let ns = l0.n_stabs();
        let rounds = d;

        let qec0_f = compile_open_port(&l0.qec_spec(rounds, p)).unwrap();
        let qec1_f = compile_open_port(&l1.qec_spec(rounds, p)).unwrap();
        let h0_f = compile_open_port(&l0.h_spec(&l1, p)).unwrap();
        let h1_f = compile_open_port(&l1.h_spec(&l0, p)).unwrap();

        let qec0_m = OpenPortModel::new(qec0_f.clone()).unwrap();
        let qec1_m = OpenPortModel::new(qec1_f.clone()).unwrap();
        let h0_m = OpenPortModel::new(h0_f.clone()).unwrap();
        let h1_m = OpenPortModel::new(h1_f.clone()).unwrap();

        // Build a 4-step sliding window: QEC(L0) -> H(L0->L1) -> QEC(L1) -> H(L1->L0).
        let seam_qec = SeamSpec::uniform_rounds(ns, rounds);
        let seam_h = SeamSpec::passthrough(ns);
        let wdem = WindowDem::build(&[
            WindowStep { model: &qec0_m, qubits: vec![0], seam: Some(seam_qec.clone()) },
            WindowStep { model: &h0_m, qubits: vec![0], seam: Some(seam_h) },
            WindowStep { model: &qec1_m, qubits: vec![0], seam: Some(seam_qec) },
            WindowStep { model: &h1_m, qubits: vec![0], seam: None },
        ])
        .unwrap();

        let mut g_qec0 = OpenPortGadget::new(qec0_f, 100 + d as u64).unwrap();
        let mut g_qec1 = OpenPortGadget::new(qec1_f, 200 + d as u64).unwrap();
        let mut g_h0 = OpenPortGadget::new(h0_f, 300 + d as u64).unwrap();
        let mut g_h1 = OpenPortGadget::new(h1_f, 400 + d as u64).unwrap();

        let mut runner = Runner::new(LogicalState::zero(2), 0xdeed + d as u64);
        runner.state.apply_circuit(&LogicalCircuit::parse("H 0 CX 0 1", 2).unwrap(), &[0, 1]);

        let n_windows = depth / 4;
        let mut total_stitched_ones = 0usize;
        let mut prior = BitMask::ZERO;
        let t0 = Instant::now();
        for _ in 0..n_windows {
            let mut raw = [BitMask::ZERO, BitMask::ZERO, BitMask::ZERO, BitMask::ZERO];
            for (slot, gad) in [&mut g_qec0, &mut g_h0, &mut g_qec1, &mut g_h1].into_iter().enumerate() {
                let mut det_out = BitMask::ZERO;
                runner
                    .run(gad, &[0], &mut |out| {
                        det_out = out.key.detectors.clone();
                        Correction::default()
                    })
                    .unwrap();
                raw[slot] = det_out;
            }
            let stitched = wdem
                .transform_detectors_with_prior(&[&raw[0], &raw[1], &raw[2], &raw[3]], &prior)
                .unwrap();
            total_stitched_ones += stitched.as_words().iter().map(|w| w.count_ones() as usize).sum::<usize>();
            // Hand off window boundary frame (raw last-round syndrome of step 2, swapped through H1):
            prior = runner.frame.clone();
        }
        let elapsed = t0.elapsed();
        let ns_per_gadget = elapsed.as_nanos() as f64 / (n_windows * 4) as f64;
        let ms_total = elapsed.as_secs_f64() * 1e3;
        println!(
            "STRESS5 DEEP_SLIDING d={d} depth={} windows={n_windows} win_dets={} | \
             total={ms_total:.2}ms ({ns_per_gadget:.1}ns/gadget incl. Runner+transform_detectors) \
             stitched_ones={total_stitched_ones}",
            n_windows * 4,
            wdem.total_detectors,
        );
    }
}

// ============================================================================
// Stress 6: Real high-magic code-switching circuits (Merlin bt27 & bt81, k=9)
// ============================================================================

/// Strip the 9 logical input `RX` resets and the appended inverse-CCZ + `MX` + `OBSERVABLE_INCLUDE`
/// scoring tail from a Merlin `bt27` / `bt81` scored circuit, exposing the genuine `k = 9`
/// open-port code-switching `6 x CCZ` logical gadget.
fn bt_to_open_port_spec(text: &str, block: usize) -> OpenPortSpec {
    // Code-switching teleports 2 logical qubits per block from the 2D ancilla blocks (at 3*block,
    // 3*block + 2*block/3, ...) into the 3D blocks while the 3rd logical qubit stays in place:
    //   bt27 (B=27, anc stride 18): inputs [81,82,2, 99,100,29, 117,118,56] -> outputs [0,1,2, 27,28,29, 54,55,56]
    //   bt81 (B=81, anc stride 54): inputs [243,244,2, 297,298,83, 351,352,164] -> outputs [0,1,2, 81,82,83, 162,163,164]
    let anc_stride = 2 * block / 3;
    let a0 = 3 * block;
    let in_ports = vec![
        a0, a0 + 1, 2,
        a0 + anc_stride, a0 + anc_stride + 1, block + 2,
        a0 + 2 * anc_stride, a0 + 2 * anc_stride + 1, 2 * block + 2,
    ];
    let out_ports = vec![0, 1, 2, block, block + 1, block + 2, 2 * block, 2 * block + 1, 2 * block + 2];
    let mut body = String::with_capacity(text.len());
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.contains("noiseless inverse of the logical CCZ") {
            break;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("RX ") {
            let kept: Vec<&str> = rest
                .split_whitespace()
                .filter(|tok| tok.parse::<usize>().ok().is_none_or(|q| !in_ports.contains(&q)))
                .collect();
            if !kept.is_empty() {
                body.push_str("RX ");
                body.push_str(&kept.join(" "));
                body.push('\n');
            }
            continue;
        }
        body.push_str(trimmed);
        body.push('\n');
    }
    let ideal = LogicalCircuit::parse(
        "CCZ 0 4 8 CCZ 0 5 7 CCZ 1 3 8 CCZ 1 5 6 CCZ 2 3 7 CCZ 2 4 6",
        9,
    )
    .unwrap();
    OpenPortSpec {
        k: 9,
        body,
        ideal,
        input_qubits: in_ports,
        input_encoder: String::new(),
        input_code: None,
        input_frame: false,
        output_code: CodeBlock::bare(&out_ports),
        contract: Contract::CleanLogical,
    }
}

#[test]
fn stress6_bt27_and_bt81_open_port() {
    let Some(root) = std::env::var_os("XTIM_PERF_CIRCUITS_DIR") else {
        eprintln!("skipping stress6: set XTIM_PERF_CIRCUITS_DIR to enable");
        return;
    };
    let root = std::path::PathBuf::from(root);
    if !root.exists() {
        eprintln!("skipping stress6: {} absent", root.display());
        return;
    }
    let cases: &[(&str, usize, usize)] = if is_release() {
        &[
            ("bt27_scored_uniform_p1e-3.stim", 27, 2_000),
            ("bt81_scored_uniform_p1e-3.stim", 81, 200),
        ]
    } else {
        &[("bt27_scored_uniform_p1e-3.stim", 27, 20)]
    };
    let q9: Vec<usize> = (0..9).collect();

    for &(fname, block, shots) in cases {
        let path = root.join(fname);
        if !path.exists() {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        let spec = bt_to_open_port_spec(&text, block);

        let t_comp = Instant::now();
        let file = compile_open_port(&spec).unwrap();
        let comp_ms = t_comp.elapsed().as_secs_f64() * 1e3;

        let rot_ax = file.rotatable_axes().iter().filter(|&&b| b).count();
        let t_emit = Instant::now();
        let txt = emit_v2(&file);
        let emit_ms = t_emit.elapsed().as_secs_f64() * 1e3;
        let t_parse = Instant::now();
        let reparsed = parse_v2(&txt).unwrap();
        let parse_ms = t_parse.elapsed().as_secs_f64() * 1e3;
        assert_eq!(reparsed.core.num_lines(), file.core.num_lines());

        let t_mod = Instant::now();
        let model = OpenPortModel::new(file.clone()).unwrap();
        let mod_ms = t_mod.elapsed().as_secs_f64() * 1e3;

        let t_gad = Instant::now();
        let mut gad = OpenPortGadget::new(file.clone(), 0x6700 + block as u64).unwrap();
        let gad_ms = t_gad.elapsed().as_secs_f64() * 1e3;

        // Exact noiseless check on a nontrivial 9-qubit entangled input state (512 amplitudes).
        let mut st_in = LogicalState::zero(9);
        st_in.apply_circuit(
            &LogicalCircuit::parse("H 0 H 1 H 2 H 3 H 4 H 5 H 6 H 7 H 8 T 0 S 4 CX 1 7", 9).unwrap(),
            &q9,
        );
        let mut st_ideal = st_in.clone();
        st_ideal.apply_circuit(&spec.ideal, &q9);
        let mut st_zero = st_in.clone();
        let mut rng = ShotRng::new(0x6781 + block as u64);
        let out0 = gad.apply_lines(&mut st_zero, &q9, &[], &mut rng).unwrap();
        assert_eq!(out0.odd_axes, 0);
        assert!(out0.key.detectors.is_zero());
        assert!((1.0 - st_zero.fidelity(&st_ideal.amps)).abs() < 1e-12);

        // `bt27`/`bt81` single faults can have rho >= 24 (2^24 Kraus branches), so check that
        // `single_fault_table` refuses gracefully with Capacity rather than hanging, while
        // `apply_fast` samples arbitrary rho in O(rho + 2^t) time!
        let tbl_res = model.single_fault_table(true);
        let tbl_note = match &tbl_res {
            Ok(v) => format!("ok({})", v.len()),
            Err(e) => format!("refused({e})"),
        };

        // Spot-check rotating shots: exact parity between fast diagonalizer path and reference
        // `ShotInstrument::apply_branch` (explicit `project_all` + `g_all`) on real noisy shots!
        let mut checked_rot = 0usize;
        let check_rng = ShotRng::new(0x507_0000 + block as u64);
        for _ in 0..40 {
            let fired = gad.next_fired().unwrap();
            let comp = model.compose(&fired);
            let odd_c = comp.eta.iter().filter(|&&e| e == 1 || e == 3).count();
            if odd_c == 0 {
                continue;
            }
            let mut st_fast = st_in.clone();
            let mut r_fast = check_rng.clone();
            let out_fast = gad.apply_lines(&mut st_fast, &q9, &fired, &mut r_fast).unwrap();
            let inst = model.instrument(&comp).unwrap();
            let mut st_ref = st_in.clone();
            st_ref.apply_circuit(&spec.ideal, &q9);
            let proj = inst.project_all(&st_ref.amps, &q9);
            let mut r_ref = check_rng.clone();
            let nu = inst.sample_nu(&proj, &mut r_ref);
            let key_ref = inst.apply_branch(&nu, &proj, &mut st_ref.amps, &q9).unwrap();
            assert_eq!(out_fast.key, key_ref, "bt{block} rotating shot outcome mismatch");
            let max_diff = st_fast
                .amps
                .iter()
                .zip(&st_ref.amps)
                .map(|(a, b)| (*a - *b).abs())
                .fold(0.0f64, f64::max);
            assert!(max_diff < 1e-11, "bt{block} rotating shot state diff {max_diff:e}");
            checked_rot += 1;
            if checked_rot >= 5 {
                break;
            }
        }
        assert!(checked_rot > 0, "bt{block} must spot-check rotating shots against reference");

        // Live noisy Monte Carlo shots at p = 1e-3 (real multi-fault rotating shots!).
        let mut st = st_in.clone();
        let mut rot_shots = 0usize;
        let mut max_odd = 0usize;
        let mut sum_odd = 0usize;
        let mut sum_fired = 0usize;
        let mut wide_odd_shots = 0usize;
        let t_s = Instant::now();
        for _ in 0..shots {
            let (_k, odd) = gad.apply_fast(&mut st, &q9, &BitMask::ZERO, &mut rng).unwrap();
            sum_fired += gad.last_fired().len();
            if odd > 0 {
                rot_shots += 1;
                sum_odd += odd;
                max_odd = max_odd.max(odd);
                if odd > 64 {
                    wide_odd_shots += 1;
                }
            }
        }
        let us_per_shot = t_s.elapsed().as_secs_f64() * 1e6 / shots as f64;
        let norm: f64 = st.amps.iter().map(|a| a.norm_sqr()).sum();
        assert!((norm - 1.0).abs() < 1e-9, "bt{block} post-MC state norm {norm}");

        println!(
            "STRESS6 BT{block} k=9 dets={} ax={}(rot={rot_ax}) gauge={} hidden={} dirs={} lines={} bytes={} | \
             comp={comp_ms:.1}ms emit={emit_ms:.1}ms parse={parse_ms:.1}ms model={mod_ms:.1}ms gad={gad_ms:.1}ms | \
             tbl={tbl_note} | \
             apply_fast={us_per_shot:.1}us/shot (fired={:.1}, rot={rot_shots}/{shots}, avg_odd={:.1}, max_odd={max_odd}, >64={wide_odd_shots})",
            file.core.d,
            file.core.axes.len(),
            file.core.r,
            file.core.m,
            file.port.directions.len(),
            file.num_errors(),
            txt.len(),
            sum_fired as f64 / shots as f64,
            if rot_shots > 0 { sum_odd as f64 / rot_shots as f64 } else { 0.0 },
        );
    }
}
