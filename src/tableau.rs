//! Unified bit-packed Clifford tableau (`Xrow = U X U^\dagger`, `Zrow = U Z U^\dagger`),
//! sparse Pauli representation, sparse stabilizer disentangler, and direct affine support
//! extraction (replacing C++'s `clifford_tableau`, `clifford_frames`, `stab_disentangle`,
//! and `stab_affine` with one minimal representation).

use crate::bits::words_for;
use crate::error::{Result, XtimError};
use crate::pauli::{Pauli, PauliBasis};
use crate::stim::GateKind;

/// Sparse n-qubit Pauli operator (`i^phase * X^x * Z^z`, sorted ascending duplicate-free supports).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparsePauli {
    pub n: usize,
    pub phase: u8,
    pub x: Vec<u32>,
    pub z: Vec<u32>,
}

impl SparsePauli {
    pub fn identity(n: usize) -> Self {
        Self {
            n,
            phase: 0,
            x: Vec::new(),
            z: Vec::new(),
        }
    }

    pub fn from_dense(p: &Pauli) -> Self {
        let mut x = Vec::new();
        let mut z = Vec::new();
        for (w, &bits) in p.x.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                x.push((w * 64 + m.trailing_zeros() as usize) as u32);
                m &= m - 1;
            }
        }
        for (w, &bits) in p.z.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                z.push((w * 64 + m.trailing_zeros() as usize) as u32);
                m &= m - 1;
            }
        }
        Self {
            n: p.n,
            phase: p.phase & 3,
            x,
            z,
        }
    }

    pub fn to_dense(&self) -> Pauli {
        let mut p = Pauli::identity(self.n);
        p.phase = self.phase & 3;
        for &q in &self.x {
            p.set_x(q as usize);
        }
        for &q in &self.z {
            p.set_z(q as usize);
        }
        p
    }

    #[inline]
    pub fn weight(&self) -> usize {
        self.x.len() + self.z.len()
    }

    /// In-place dense product `acc = acc * self`.
    pub fn mul_into_dense(&self, acc: &mut Pauli) {
        let mut sign = 0u32;
        for &q in &self.x {
            let qu = q as usize;
            if acc.zbit(qu) {
                sign ^= 1;
            }
            acc.flip_x(qu);
        }
        for &q in &self.z {
            acc.flip_z(q as usize);
        }
        acc.phase = (acc.phase + self.phase + sign as u8 * 2) & 3;
    }

    /// Sparse-sparse product `self * other`.
    pub fn multiply(&self, other: &SparsePauli) -> SparsePauli {
        debug_assert_eq!(self.n, other.n);
        // Count intersections of self.z with other.x for commutation phase.
        let mut sign = 0u8;
        let (mut i, mut j) = (0usize, 0usize);
        while i < self.z.len() && j < other.x.len() {
            match self.z[i].cmp(&other.x[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    sign ^= 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        let x = sorted_sym_diff(&self.x, &other.x);
        let z = sorted_sym_diff(&self.z, &other.z);
        SparsePauli {
            n: self.n,
            phase: (self.phase + other.phase + sign * 2) & 3,
            x,
            z,
        }
    }
}

fn sorted_sym_diff(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            std::cmp::Ordering::Equal => {
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

/// One elementary Clifford gate `(kind, a, b)` (where `b` is ignored for 1-qubit gates).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CliffGate {
    pub kind: GateKind,
    pub a: usize,
    pub b: usize,
}

impl CliffGate {
    #[inline]
    pub fn g1(kind: GateKind, a: usize) -> Self {
        Self { kind, a, b: 0 }
    }

    #[inline]
    pub fn g2(kind: GateKind, a: usize, b: usize) -> Self {
        Self { kind, a, b }
    }

    #[inline]
    pub fn dagger(self) -> Self {
        let kind = match self.kind {
            GateKind::S => GateKind::Sdg,
            GateKind::Sdg => GateKind::S,
            other => other,
        };
        Self { kind, ..self }
    }
}

/// Invert a sequence of Clifford gates (`[g_0, ..., g_{m-1}]` applied `g_0` first -> `[g_{m-1}^\dagger, ..., g_0^\dagger]`).
pub fn dagger_cliff_list(gs: &[CliffGate]) -> Vec<CliffGate> {
    gs.iter().rev().map(|g| g.dagger()).collect()
}

/// Affine computational-basis support `{ b ^ sum_{j=0}^{d-1} t_j r_j : t in F_2^d }` of a
/// stabilizer state `|psi> = U|0...0>`, computed directly from a `CliffordTableau` via GF(2) RREF.
#[derive(Debug, Clone)]
pub struct AffineSupport {
    pub n: usize,
    pub d: usize,
    /// `d` RREF basis vectors `r_0..r_{d-1}` (each `words_for(n)` words), with pivot qubits `pivots[j]`.
    pub basis: Vec<Vec<u64>>,
    /// Ascending pivot qubit index for each basis vector `j in 0..d` (`basis[k]` has bit `pivots[j]` iff `k == j`).
    pub pivots: Vec<usize>,
    /// Base point `b` (`words_for(n)` bit-packed words) satisfying all pure-Z stabilizers of `|psi>`.
    pub b: Vec<u64>,
}

impl AffineSupport {
    /// Restrict a pure-Z Pauli `Z^m` to the support: returns `(col, cbit)` where `col` has `max(1, ceil(d/64))`
    /// words with bit `j = parity(m & r_j)` and `cbit = parity(m & b)`.
    pub fn restrict_z(&self, z: &Pauli) -> (Vec<u64>, bool) {
        let dw = words_for(self.d).max(1);
        let mut col = vec![0u64; dw];
        for (j, rj) in self.basis.iter().enumerate() {
            let mut acc = 0u32;
            for (w, &rw) in rj.iter().enumerate() {
                acc ^= (z.z[w] & rw).count_ones() & 1;
            }
            if acc != 0 {
                col[j >> 6] |= 1u64 << (j & 63);
            }
        }
        let mut cbit = 0u32;
        for (w, &bw) in self.b.iter().enumerate() {
            cbit ^= (z.z[w] & bw).count_ones() & 1;
        }
        (col, cbit != 0)
    }

    /// Construct a pure-Z Pauli `Z^m` whose restriction to `self` is `col` (`m . r_j == col_j`),
    /// along with its constant offset bit `m . b`. Runs in O(d) using the RREF pivots.
    pub fn z_string(&self, col: &[u64]) -> (Pauli, bool) {
        let mut z = Pauli::identity(self.n);
        let mut off = false;
        for j in 0..self.d {
            let w = j >> 6;
            if w < col.len() && ((col[w] >> (j & 63)) & 1) != 0 {
                let q = self.pivots[j];
                z.set_z(q);
                if ((self.b[q >> 6] >> (q & 63)) & 1) != 0 {
                    off = !off;
                }
            }
        }
        (z, off)
    }
}

/// Stim-style flat, column-major bit-packed Clifford tableau storing both the forward frame
/// (`x_row[a] = U X_a U^\dagger`, `z_row[a] = U Z_a U^\dagger`) and the exact inverse frame
/// (`xi[q] = U^\dagger X_q U`, `zi[q] = U^\dagger Z_q U`) in the same 4 contiguous bit-matrices:
///
/// - `fx_x[q * nw + w]` bit `a` = `x_row[a].xbit(q)` = `zi[q].zbit(a)`
/// - `fx_z[q * nw + w]` bit `a` = `x_row[a].zbit(q)` = `xi[q].zbit(a)`
/// - `fz_x[q * nw + w]` bit `a` = `z_row[a].xbit(q)` = `zi[q].xbit(a)`
/// - `fz_z[q * nw + w]` bit `a` = `z_row[a].zbit(q)` = `xi[q].xbit(a)`
///
/// Every row is Hermitian, represented by its Hermitian sign bit `s in {0, 1}` (`+1`/`-1`) where
/// `Pauli::phase == ((s << 1) + popcount(x & z)) & 3`. Thus `left_gate()` runs in O(n/64)
/// contiguous word operations and maintains the full inverse tableau for free (just `2 * nw`
/// words of `inv_signs`).
#[derive(Debug, Clone)]
pub struct CliffordTableau {
    pub n: usize,
    nw: usize,
    fx_x: Vec<u64>,
    fx_z: Vec<u64>,
    fz_x: Vec<u64>,
    fz_z: Vec<u64>,
    x_sign: Vec<u64>,
    z_sign: Vec<u64>,
    inv_signs: Option<(Vec<u64>, Vec<u64>)>,
}

#[inline]
fn mul_row_in_slice(rows: &mut [Pauli], dst: usize, src: usize) {
    debug_assert_ne!(dst, src);
    if dst < src {
        let (left, right) = rows.split_at_mut(src);
        left[dst].mul_assign(&right[0]);
    } else {
        let (left, right) = rows.split_at_mut(dst);
        right[0].mul_assign(&left[src]);
    }
}

/// Bit `j` of output = parity of bits `i < j` in `x`.
#[inline(always)]
fn prefix_xor_strict(mut x: u64) -> u64 {
    x <<= 1;
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x ^= x << 32;
    x
}

/// Compute `p = (2*popcnt(za & xb) + popcnt(xa & za) + popcnt(xb & zb) - popcnt((xa^xb)&(za^zb))) mod 4`
/// for multiplying two Hermitian Pauli strings `A * B`.
#[inline(always)]
fn herm_mul_phase_mod4(xa: &[u64], za: &[u64], xb: &[u64], zb: &[u64]) -> u32 {
    let mut swap2 = 0u32;
    let mut y_in = 0u32;
    let mut y_out = 0u32;
    for i in 0..xa.len() {
        let a_x = xa[i];
        let a_z = za[i];
        let b_x = xb[i];
        let b_z = zb[i];
        swap2 = swap2.wrapping_add((a_z & b_x).count_ones());
        y_in = y_in.wrapping_add((a_x & a_z).count_ones() + (b_x & b_z).count_ones());
        y_out = y_out.wrapping_add(((a_x ^ b_x) & (a_z ^ b_z)).count_ones());
    }
    (swap2 << 1).wrapping_add(y_in).wrapping_sub(y_out) & 3
}

/// Hermitian sign bit `0 => +1`, `1 => -1` from `Pauli::phase` and `#Y = popcnt(x & z)`.
#[inline(always)]
fn pauli_herm_sign_bit(p: &Pauli) -> u64 {
    let mut y = 0u32;
    for i in 0..p.x.len() {
        y += (p.x[i] & p.z[i]).count_ones();
    }
    (((p.phase.wrapping_sub(y as u8)) >> 1) & 1) as u64
}

/// Convert Hermitian sign bit `s` + `(x, z)` bit slices into `Pauli::phase` (`i^phase X^x Z^z`).
#[inline(always)]
fn herm_sign_to_phase(s: u64, x: &[u64], z: &[u64]) -> u8 {
    let mut y = 0u32;
    for i in 0..x.len() {
        y += (x[i] & z[i]).count_ones();
    }
    (((s as u8) << 1).wrapping_add(y as u8)) & 3
}

/// Copy `src` bit-slice into `dst` shifted left by `shift` bits (bitwise OR).
#[inline]
fn copy_shifted_bits(dst: &mut [u64], src: &[u64], shift: usize) {
    let wsh = shift >> 6;
    let bsh = shift & 63;
    if bsh == 0 {
        for (i, &v) in src.iter().enumerate() {
            dst[wsh + i] |= v;
        }
    } else {
        let rsh = 64 - bsh;
        for (i, &v) in src.iter().enumerate() {
            if v != 0 {
                dst[wsh + i] |= v << bsh;
                if wsh + i + 1 < dst.len() {
                    dst[wsh + i + 1] |= v >> rsh;
                }
            }
        }
    }
}

/// Single-wire helper for multiplying a column-major set of rows `row_x`, `row_z` by a
/// fixed Pauli bit `(xc, zc)` on rows masked by `mask`, accumulating 2-bit mod-4 phase
/// into `(acc_lo, acc_hi)` and XORing `mask` into `row_x`/`row_z`.
#[inline(always)]
fn col_mul_by_bit_masked(
    row_x: &mut [u64],
    row_z: &mut [u64],
    xc: bool,
    zc: bool,
    mask: &[u64],
    acc_lo: &mut [u64],
    acc_hi: &mut [u64],
) {
    match (xc, zc) {
        (false, false) => {}
        (true, false) => {
            for u in 0..row_x.len() {
                let xb = row_x[u];
                let zb = row_z[u];
                let lo = zb;
                let hi = xb & zb;
                let carry = acc_lo[u] & lo;
                acc_lo[u] ^= lo;
                acc_hi[u] ^= hi ^ carry;
                row_x[u] = xb ^ mask[u];
            }
        }
        (false, true) => {
            for u in 0..row_x.len() {
                let xb = row_x[u];
                let zb = row_z[u];
                let lo = xb;
                let hi = xb & !zb;
                let carry = acc_lo[u] & lo;
                acc_lo[u] ^= lo;
                acc_hi[u] ^= hi ^ carry;
                row_z[u] = zb ^ mask[u];
            }
        }
        (true, true) => {
            for u in 0..row_x.len() {
                let xb = row_x[u];
                let zb = row_z[u];
                let lo = xb ^ zb;
                let hi = !xb & zb;
                let carry = acc_lo[u] & lo;
                acc_lo[u] ^= lo;
                acc_hi[u] ^= hi ^ carry;
                let m = mask[u];
                row_x[u] = xb ^ m;
                row_z[u] = zb ^ m;
            }
        }
    }
}

/// Compute the sign flip bit for conjugating a Hermitian Pauli `(x, z)` by `prod_{b in T} CX(ctrl -> b)`
/// (where `ctrl` is not in `T`).
#[inline(always)]
fn conj_cx_batch_sign_flip(x: &[u64], z: &[u64], ctrl: usize, targ_mask: &[u64]) -> u64 {
    let cw = ctrl >> 6;
    let cbit = 1u64 << (ctrl & 63);
    if (x[cw] & cbit) == 0 {
        return 0;
    }
    let z_ctrl = ((z[cw] >> (ctrl & 63)) & 1) as u32;
    let mut k = 0u32;
    let mut k1 = 0u32;
    for u in 0..x.len() {
        let m = z[u] & targ_mask[u];
        k += m.count_ones();
        k1 += (m & x[u]).count_ones();
    }
    let k0 = k - k1;
    let diff = (z_ctrl + k1).wrapping_sub((z_ctrl ^ (k & 1)) + k0);
    ((diff >> 1) & 1) as u64
}

impl CliffordTableau {
    pub fn identity(n: usize) -> Self {
        let nw = words_for(n);
        let mut fx_x = vec![0u64; n * nw];
        let fx_z = vec![0u64; n * nw];
        let fz_x = vec![0u64; n * nw];
        let mut fz_z = vec![0u64; n * nw];
        for q in 0..n {
            let bit = 1u64 << (q & 63);
            let idx = q * nw + (q >> 6);
            fx_x[idx] = bit;
            fz_z[idx] = bit;
        }
        Self {
            n,
            nw,
            fx_x,
            fx_z,
            fz_x,
            fz_z,
            x_sign: vec![0u64; nw],
            z_sign: vec![0u64; nw],
            inv_signs: Some((vec![0u64; nw], vec![0u64; nw])),
        }
    }

    /// Identity tableau with its exact inverse tableau (`inv_signs`) already populated in O(n).
    #[inline]
    pub fn identity_with_dual(n: usize) -> Self {
        Self::identity(n)
    }

    /// Extract generator `x_row[a] = U X_a U^\dagger` as a dense `Pauli`.
    pub fn x_row_pauli(&self, a: usize) -> Pauli {
        let n = self.n;
        let nw = self.nw;
        let aw = a >> 6;
        let abit = 1u64 << (a & 63);
        let mut p = Pauli::identity(n);
        let mut y_cnt = 0u32;
        for q in 0..n {
            let base = q * nw + aw;
            let bx = (self.fx_x[base] & abit) != 0;
            let bz = (self.fx_z[base] & abit) != 0;
            if bx {
                p.x[q >> 6] |= 1u64 << (q & 63);
            }
            if bz {
                p.z[q >> 6] |= 1u64 << (q & 63);
            }
            if bx && bz {
                y_cnt += 1;
            }
        }
        let s = (self.x_sign[aw] >> (a & 63)) & 1;
        p.phase = (((s as u8) << 1).wrapping_add(y_cnt as u8)) & 3;
        p
    }

    /// Extract generator `z_row[a] = U Z_a U^\dagger` as a dense `Pauli`.
    pub fn z_row_pauli(&self, a: usize) -> Pauli {
        let n = self.n;
        let nw = self.nw;
        let aw = a >> 6;
        let abit = 1u64 << (a & 63);
        let mut p = Pauli::identity(n);
        let mut y_cnt = 0u32;
        for q in 0..n {
            let base = q * nw + aw;
            let bx = (self.fz_x[base] & abit) != 0;
            let bz = (self.fz_z[base] & abit) != 0;
            if bx {
                p.x[q >> 6] |= 1u64 << (q & 63);
            }
            if bz {
                p.z[q >> 6] |= 1u64 << (q & 63);
            }
            if bx && bz {
                y_cnt += 1;
            }
        }
        let s = (self.z_sign[aw] >> (a & 63)) & 1;
        p.phase = (((s as u8) << 1).wrapping_add(y_cnt as u8)) & 3;
        p
    }

    /// Extract generator `z_row[a]` directly into a `SparsePauli` (with optional sign flip `eps_a`).
    pub fn z_row_sparse(&self, a: usize, eps_flip: bool) -> SparsePauli {
        let n = self.n;
        let nw = self.nw;
        let aw = a >> 6;
        let abit = 1u64 << (a & 63);
        let mut x = Vec::new();
        let mut z = Vec::new();
        let mut y_cnt = 0u32;
        for q in 0..n {
            let base = q * nw + aw;
            let bx = (self.fz_x[base] & abit) != 0;
            let bz = (self.fz_z[base] & abit) != 0;
            if bx {
                x.push(q as u32);
            }
            if bz {
                z.push(q as u32);
            }
            if bx && bz {
                y_cnt += 1;
            }
        }
        let s = ((self.z_sign[aw] >> (a & 63)) & 1) ^ u64::from(eps_flip);
        let phase = (((s as u8) << 1).wrapping_add(y_cnt as u8)) & 3;
        SparsePauli { n, phase, x, z }
    }

    /// Extract all `n` forward `x_row` generators as dense `Pauli`s.
    pub fn x_rows(&self) -> Vec<Pauli> {
        (0..self.n).map(|a| self.x_row_pauli(a)).collect()
    }

    /// Extract all `n` forward `z_row` generators as dense `Pauli`s.
    pub fn z_rows(&self) -> Vec<Pauli> {
        (0..self.n).map(|a| self.z_row_pauli(a)).collect()
    }

    /// Set forward row `x_row[a]` from a Hermitian `Pauli` (caller manages `inv_signs`).
    fn set_x_row_raw(&mut self, a: usize, p: &Pauli) {
        let nw = self.nw;
        let aw = a >> 6;
        let abit = 1u64 << (a & 63);
        for q in 0..self.n {
            let base = q * nw + aw;
            if p.xbit(q) {
                self.fx_x[base] |= abit;
            } else {
                self.fx_x[base] &= !abit;
            }
            if p.zbit(q) {
                self.fx_z[base] |= abit;
            } else {
                self.fx_z[base] &= !abit;
            }
        }
        let s = pauli_herm_sign_bit(p);
        if s != 0 {
            self.x_sign[aw] |= abit;
        } else {
            self.x_sign[aw] &= !abit;
        }
    }

    /// Set forward row `z_row[a]` from a Hermitian `Pauli` (caller manages `inv_signs`).
    fn set_z_row_raw(&mut self, a: usize, p: &Pauli) {
        let nw = self.nw;
        let aw = a >> 6;
        let abit = 1u64 << (a & 63);
        for q in 0..self.n {
            let base = q * nw + aw;
            if p.xbit(q) {
                self.fz_x[base] |= abit;
            } else {
                self.fz_x[base] &= !abit;
            }
            if p.zbit(q) {
                self.fz_z[base] |= abit;
            } else {
                self.fz_z[base] &= !abit;
            }
        }
        let s = pauli_herm_sign_bit(p);
        if s != 0 {
            self.z_sign[aw] |= abit;
        } else {
            self.z_sign[aw] &= !abit;
        }
    }

    /// Fast column test: does single-qubit read `(basis, q)` couple to any `free` generator?
    #[inline]
    pub fn read_couples_free(&self, basis: PauliBasis, q: usize, free: &[usize]) -> bool {
        let off = q * self.nw;
        match basis {
            PauliBasis::Z => free.iter().any(|&fa| {
                let w = fa >> 6;
                let bit = 1u64 << (fa & 63);
                ((self.fz_x[off + w] | self.fx_x[off + w]) & bit) != 0
            }),
            PauliBasis::X => free.iter().any(|&fa| {
                let w = fa >> 6;
                let bit = 1u64 << (fa & 63);
                ((self.fz_z[off + w] | self.fx_z[off + w]) & bit) != 0
            }),
            PauliBasis::Y => free.iter().any(|&fa| {
                let w = fa >> 6;
                let bit = 1u64 << (fa & 63);
                (((self.fz_x[off + w] ^ self.fz_z[off + w])
                    | (self.fx_x[off + w] ^ self.fx_z[off + w]))
                    & bit)
                    != 0
            }),
        }
    }

    /// O(n/64) column test: does ANY stabilizer in `active_mask` anticommute with `(basis, q)`?
    #[inline]
    pub fn any_z_row_anticommutes_single(
        &self,
        basis: PauliBasis,
        q: usize,
        active_mask: &[u64],
    ) -> bool {
        let off = q * self.nw;
        let mut acc = 0u64;
        match basis {
            PauliBasis::X => {
                for u in 0..self.nw {
                    acc |= self.fz_z[off + u] & active_mask[u];
                }
            }
            PauliBasis::Z => {
                for u in 0..self.nw {
                    acc |= self.fz_x[off + u] & active_mask[u];
                }
            }
            PauliBasis::Y => {
                for u in 0..self.nw {
                    acc |= (self.fz_x[off + u] ^ self.fz_z[off + u]) & active_mask[u];
                }
            }
        }
        acc != 0
    }

    /// Apply right-multiplication `U <- U * CX(ctrl -> targ)` on the symplectic frame:
    /// `z_row[targ] *= z_row[ctrl]`, `x_row[ctrl] *= x_row[targ]`, updating `inv_signs` in-place.
    #[inline]
    pub fn apply_row_cnot(&mut self, ctrl: usize, targ: usize) {
        debug_assert_ne!(ctrl, targ);
        let nw = self.nw;
        let mut tm = [0u64; 16];
        let mut tm_heap;
        let tm_slice: &mut [u64] = if nw <= 16 {
            &mut tm[..nw]
        } else {
            tm_heap = vec![0u64; nw];
            &mut tm_heap
        };
        tm_slice[targ >> 6] = 1u64 << (targ & 63);
        self.apply_row_cnot_batch(ctrl, tm_slice);
    }

    /// Word-parallel batch right-multiplication `U <- U * prod_{b in targ_mask} CX(ctrl -> b)`
    /// (`ctrl` is ignored if set in `targ_mask`), updating both forward and inverse signs in
    /// O(n * nw) contiguous word operations.
    pub fn apply_row_cnot_batch(&mut self, ctrl: usize, targ_mask_in: &[u64]) {
        let n = self.n;
        let nw = self.nw;
        if n == 0 {
            return;
        }
        let cw = ctrl >> 6;
        let cbit = 1u64 << (ctrl & 63);

        let mut tm_arr = [0u64; 16];
        let mut tm_heap = Vec::new();
        let tm: &mut [u64] = if nw <= 16 {
            &mut tm_arr[..nw]
        } else {
            tm_heap.resize(nw, 0);
            &mut tm_heap
        };
        let mut any_t = 0u64;
        for u in 0..nw {
            let mut v = targ_mask_in.get(u).copied().unwrap_or(0);
            if u == cw {
                v &= !cbit;
            }
            tm[u] = v;
            any_t |= v;
        }
        if any_t == 0 {
            return;
        }

        // Phase A: update `inv_signs` using BEFORE bit-columns.
        if let Some((ref mut xi_s, ref mut zi_s)) = self.inv_signs {
            for w in 0..n {
                let off = w * nw;
                let fx = conj_cx_batch_sign_flip(
                    &self.fz_z[off..off + nw],
                    &self.fx_z[off..off + nw],
                    ctrl,
                    tm,
                );
                if fx != 0 {
                    xi_s[w >> 6] ^= 1u64 << (w & 63);
                }
                let fz = conj_cx_batch_sign_flip(
                    &self.fz_x[off..off + nw],
                    &self.fx_x[off..off + nw],
                    ctrl,
                    tm,
                );
                if fz != 0 {
                    zi_s[w >> 6] ^= 1u64 << (w & 63);
                }
            }
        }

        // Phase B: `z_row[b] *= z_row[ctrl]` for all `b in tm` simultaneously.
        let s_ctrl_mask = if ((self.z_sign[cw] >> (ctrl & 63)) & 1) != 0 {
            !0u64
        } else {
            0u64
        };
        let mut alo_arr = [0u64; 16];
        let mut ahi_arr = [0u64; 16];
        let mut alo_heap = Vec::new();
        let mut ahi_heap = Vec::new();
        let (acc_lo, acc_hi): (&mut [u64], &mut [u64]) = if nw <= 16 {
            (&mut alo_arr[..nw], &mut ahi_arr[..nw])
        } else {
            alo_heap.resize(nw, 0);
            ahi_heap.resize(nw, 0);
            (&mut alo_heap, &mut ahi_heap)
        };
        for w in 0..n {
            let off = w * nw;
            let xc = (self.fz_x[off + cw] & cbit) != 0;
            let zc = (self.fz_z[off + cw] & cbit) != 0;
            if xc || zc {
                col_mul_by_bit_masked(
                    &mut self.fz_x[off..off + nw],
                    &mut self.fz_z[off..off + nw],
                    xc,
                    zc,
                    tm,
                    acc_lo,
                    acc_hi,
                );
            }
        }
        for u in 0..nw {
            self.z_sign[u] ^= (acc_hi[u] ^ s_ctrl_mask) & tm[u];
        }

        // Phase C: `x_row[ctrl] *= prod_{b in tm} x_row[b]` in one O(n * nw) pass via `prefix_xor_strict`.
        let mut sm_arr = [0u64; 16];
        let mut sm_heap = Vec::new();
        let sm: &mut [u64] = if nw <= 16 {
            &mut sm_arr[..nw]
        } else {
            sm_heap.resize(nw, 0);
            &mut sm_heap
        };
        let mut s_in_par = 0u32;
        for u in 0..nw {
            let mut m = tm[u];
            if u == cw {
                m |= cbit;
            }
            sm[u] = m;
            s_in_par ^= (self.x_sign[u] & m).count_ones();
        }
        let mut swap_acc = 0u64;
        let mut sum_y_in = 0u32;
        let mut sum_y_out = 0u32;
        for w in 0..n {
            let off = w * nw;
            let mut running_z_par = 0u64;
            let mut wx = 0u32;
            let mut wz = 0u32;
            for u in 0..nw {
                let m = sm[u];
                let xu = self.fx_x[off + u] & m;
                let zu = self.fx_z[off + u] & m;
                swap_acc ^= (prefix_xor_strict(zu) ^ running_z_par) & xu;
                if (zu.count_ones() & 1) != 0 {
                    running_z_par = !running_z_par;
                }
                wx ^= xu.count_ones();
                wz ^= zu.count_ones();
                sum_y_in = sum_y_in.wrapping_add((xu & zu).count_ones());
            }
            let ox = (wx & 1) != 0;
            let oz = (wz & 1) != 0;
            if ox {
                self.fx_x[off + cw] |= cbit;
            } else {
                self.fx_x[off + cw] &= !cbit;
            }
            if oz {
                self.fx_z[off + cw] |= cbit;
            } else {
                self.fx_z[off + cw] &= !cbit;
            }
            if ox && oz {
                sum_y_out = sum_y_out.wrapping_add(1);
            }
        }
        let swap_par = swap_acc.count_ones() & 1;
        let y_diff = sum_y_in.wrapping_sub(sum_y_out);
        let new_sign = (s_in_par ^ swap_par ^ (y_diff >> 1)) & 1;
        if new_sign != 0 {
            self.x_sign[cw] |= cbit;
        } else {
            self.x_sign[cw] &= !cbit;
        }
    }

    /// Word-parallel stabilizer collapse for projective measurement Case (a):
    /// folds `s_j = (-1)^{eps[j]} z_row[j]` into all `z_row[b]` (`b in q.x, b != j`) and
    /// `x_row[b]` (`b in q.z, b != j`), then replaces `z_row[j] = newpiv`, `x_row[j] = s_j`.
    pub fn collapse_measurement_pivot(
        &mut self,
        j: usize,
        q: &Pauli,
        newpiv: &Pauli,
        eps: &mut [u8],
    ) {
        let n = self.n;
        let nw = self.nw;
        let jw = j >> 6;
        let jbit = 1u64 << (j & 63);

        let mut s_j = self.z_row_pauli(j);
        if eps[j] != 0 {
            s_j.phase = (s_j.phase + 2) & 3;
        }
        let sj_sign_mask = if pauli_herm_sign_bit(&s_j) != 0 {
            !0u64
        } else {
            0u64
        };

        // Build target masks for z_row (q.x \ {j}) and x_row (q.z \ {j}), folding eps[b] into z_sign[b].
        let mut zx_mask = vec![0u64; nw];
        let mut xx_mask = vec![0u64; nw];
        let mut any_z = 0u64;
        let mut any_x = 0u64;
        for u in 0..nw {
            let mut mz = q.x[u];
            let mut mx = q.z[u];
            if u == jw {
                mz &= !jbit;
                mx &= !jbit;
            }
            zx_mask[u] = mz;
            xx_mask[u] = mx;
            any_z |= mz;
            any_x |= mx;
            let mut m = mz;
            let base = u << 6;
            while m != 0 {
                let b = base + m.trailing_zeros() as usize;
                m &= m - 1;
                if eps[b] != 0 {
                    self.z_sign[u] ^= 1u64 << (b & 63);
                    eps[b] = 0;
                }
            }
        }

        if any_z != 0 {
            let mut alo = vec![0u64; nw];
            let mut ahi = vec![0u64; nw];
            for w in 0..n {
                let xc = s_j.xbit(w);
                let zc = s_j.zbit(w);
                if xc || zc {
                    let off = w * nw;
                    col_mul_by_bit_masked(
                        &mut self.fz_x[off..off + nw],
                        &mut self.fz_z[off..off + nw],
                        xc,
                        zc,
                        &zx_mask,
                        &mut alo,
                        &mut ahi,
                    );
                }
            }
            for u in 0..nw {
                self.z_sign[u] ^= (ahi[u] ^ sj_sign_mask) & zx_mask[u];
            }
        }
        if any_x != 0 {
            let mut alo = vec![0u64; nw];
            let mut ahi = vec![0u64; nw];
            for w in 0..n {
                let xc = s_j.xbit(w);
                let zc = s_j.zbit(w);
                if xc || zc {
                    let off = w * nw;
                    col_mul_by_bit_masked(
                        &mut self.fx_x[off..off + nw],
                        &mut self.fx_z[off..off + nw],
                        xc,
                        zc,
                        &xx_mask,
                        &mut alo,
                        &mut ahi,
                    );
                }
            }
            for u in 0..nw {
                self.x_sign[u] ^= (ahi[u] ^ sj_sign_mask) & xx_mask[u];
            }
        }

        self.set_z_row_raw(j, newpiv);
        self.set_x_row_raw(j, &s_j);
        eps[j] = 0;
        self.inv_signs = None;
    }

    pub fn from_rows(x_row: Vec<Pauli>, z_row: Vec<Pauli>) -> Result<Self> {
        let n = z_row.len();
        if x_row.len() != n {
            return Err(XtimError::InvalidArg(format!(
                "CliffordTableau::from_rows: x_row len {} != z_row len {n}",
                x_row.len()
            )));
        }
        for a in 0..n {
            if x_row[a].n != n || z_row[a].n != n {
                return Err(XtimError::InvalidArg(
                    "CliffordTableau: row qubit count mismatch".into(),
                ));
            }
            if x_row[a].herm_sign() < 0 || z_row[a].herm_sign() < 0 {
                return Err(XtimError::InvalidArg(format!(
                    "CliffordTableau: row {a} is not Hermitian"
                )));
            }
        }
        for a in 0..n {
            if x_row[a].anticommute_bit(&z_row[a]) != 1 {
                return Err(XtimError::InvalidArg(format!(
                    "CliffordTableau: X_row[{a}] and Z_row[{a}] commute (not symplectic)"
                )));
            }
            for b in (a + 1)..n {
                if !z_row[a].commutes_with(&z_row[b]) {
                    return Err(XtimError::InvalidArg(format!(
                        "CliffordTableau: Z_row[{a}] and Z_row[{b}] anticommute"
                    )));
                }
                if !x_row[a].commutes_with(&x_row[b]) {
                    return Err(XtimError::InvalidArg(format!(
                        "CliffordTableau: X_row[{a}] and X_row[{b}] anticommute"
                    )));
                }
                if !x_row[a].commutes_with(&z_row[b]) || !z_row[a].commutes_with(&x_row[b]) {
                    return Err(XtimError::InvalidArg(format!(
                        "CliffordTableau: cross-anticommutation between rows {a} and {b}"
                    )));
                }
            }
        }

        let nw = words_for(n);
        let mut tab = Self {
            n,
            nw,
            fx_x: vec![0u64; n * nw],
            fx_z: vec![0u64; n * nw],
            fz_x: vec![0u64; n * nw],
            fz_z: vec![0u64; n * nw],
            x_sign: vec![0u64; nw],
            z_sign: vec![0u64; nw],
            inv_signs: None,
        };
        for a in 0..n {
            tab.set_x_row_raw(a, &x_row[a]);
            tab.set_z_row_raw(a, &z_row[a]);
        }
        Ok(tab)
    }

    /// Validate that `(x_row, z_row)` forms a Hermitian symplectic frame.
    pub fn validate_symplectic(&self) -> Result<()> {
        let xr = self.x_rows();
        let zr = self.z_rows();
        let _ = Self::from_rows(xr, zr)?;
        Ok(())
    }

    #[inline]
    pub fn invalidate_dual(&mut self) {
        self.inv_signs = None;
    }

    #[inline]
    pub fn has_dual(&self) -> bool {
        self.inv_signs.is_some()
    }

    /// Left-multiply `U <- G * U` in O(n/64) contiguous word operations, simultaneously
    /// maintaining both the forward and inverse tableaus with zero heap allocations.
    pub fn left_gate(&mut self, g: CliffGate) {
        let nw = self.nw;
        let a = g.a;
        let b = g.b;
        let aoff = a * nw;
        let aw = a >> 6;
        let abit = 1u64 << (a & 63);

        // Update `inv_signs` first using BEFORE bit-columns where products are needed.
        if let Some((ref mut xi_s, ref mut zi_s)) = self.inv_signs {
            match g.kind {
                GateKind::H => {
                    let sx = (xi_s[aw] >> (a & 63)) & 1;
                    let sz = (zi_s[aw] >> (a & 63)) & 1;
                    if sx != sz {
                        xi_s[aw] ^= abit;
                        zi_s[aw] ^= abit;
                    }
                }
                GateKind::X => {
                    zi_s[aw] ^= abit;
                }
                GateKind::Z => {
                    xi_s[aw] ^= abit;
                }
                GateKind::Y => {
                    xi_s[aw] ^= abit;
                    zi_s[aw] ^= abit;
                }
                GateKind::S => {
                    // xi_new[a] = -i * xi[a] * zi[a]
                    let p = herm_mul_phase_mod4(
                        &self.fz_z[aoff..aoff + nw],
                        &self.fx_z[aoff..aoff + nw],
                        &self.fz_x[aoff..aoff + nw],
                        &self.fx_x[aoff..aoff + nw],
                    );
                    let sx = (xi_s[aw] >> (a & 63)) & 1;
                    let sz = (zi_s[aw] >> (a & 63)) & 1;
                    let ns = sx ^ sz ^ (((3u32.wrapping_add(p)) >> 1) & 1) as u64;
                    if ns != sx {
                        xi_s[aw] ^= abit;
                    }
                }
                GateKind::Sdg => {
                    // xi_new[a] = +i * xi[a] * zi[a]
                    let p = herm_mul_phase_mod4(
                        &self.fz_z[aoff..aoff + nw],
                        &self.fx_z[aoff..aoff + nw],
                        &self.fz_x[aoff..aoff + nw],
                        &self.fx_x[aoff..aoff + nw],
                    );
                    let sx = (xi_s[aw] >> (a & 63)) & 1;
                    let sz = (zi_s[aw] >> (a & 63)) & 1;
                    let ns = sx ^ sz ^ (((1u32.wrapping_add(p)) >> 1) & 1) as u64;
                    if ns != sx {
                        xi_s[aw] ^= abit;
                    }
                }
                GateKind::CX => {
                    let boff = b * nw;
                    let bw = b >> 6;
                    let bbit = 1u64 << (b & 63);
                    // xi_new[a] = xi[a] * xi[b]
                    let px = herm_mul_phase_mod4(
                        &self.fz_z[aoff..aoff + nw],
                        &self.fx_z[aoff..aoff + nw],
                        &self.fz_z[boff..boff + nw],
                        &self.fx_z[boff..boff + nw],
                    );
                    let sxb = (xi_s[bw] >> (b & 63)) & 1;
                    if (sxb ^ ((px >> 1) & 1) as u64) != 0 {
                        xi_s[aw] ^= abit;
                    }
                    // zi_new[b] = zi[b] * zi[a]
                    let pz = herm_mul_phase_mod4(
                        &self.fz_x[boff..boff + nw],
                        &self.fx_x[boff..boff + nw],
                        &self.fz_x[aoff..aoff + nw],
                        &self.fx_x[aoff..aoff + nw],
                    );
                    let sza = (zi_s[aw] >> (a & 63)) & 1;
                    if (sza ^ ((pz >> 1) & 1) as u64) != 0 {
                        zi_s[bw] ^= bbit;
                    }
                }
                GateKind::CZ => {
                    let boff = b * nw;
                    let bw = b >> 6;
                    let bbit = 1u64 << (b & 63);
                    // xi_new[a] = xi[a] * zi[b]
                    let pa = herm_mul_phase_mod4(
                        &self.fz_z[aoff..aoff + nw],
                        &self.fx_z[aoff..aoff + nw],
                        &self.fz_x[boff..boff + nw],
                        &self.fx_x[boff..boff + nw],
                    );
                    let szb = (zi_s[bw] >> (b & 63)) & 1;
                    if (szb ^ ((pa >> 1) & 1) as u64) != 0 {
                        xi_s[aw] ^= abit;
                    }
                    // xi_new[b] = xi[b] * zi[a]
                    let pb = herm_mul_phase_mod4(
                        &self.fz_z[boff..boff + nw],
                        &self.fx_z[boff..boff + nw],
                        &self.fz_x[aoff..aoff + nw],
                        &self.fx_x[aoff..aoff + nw],
                    );
                    let sza = (zi_s[aw] >> (a & 63)) & 1;
                    if (sza ^ ((pb >> 1) & 1) as u64) != 0 {
                        xi_s[bw] ^= bbit;
                    }
                }
                _ => unreachable!(),
            }
        }

        // Now apply the O(nw) word-parallel column update to forward (fx, fz, x_sign, z_sign).
        match g.kind {
            GateKind::H => {
                for u in 0..nw {
                    let xx = self.fx_x[aoff + u];
                    let xz = self.fx_z[aoff + u];
                    self.x_sign[u] ^= xx & xz;
                    self.fx_x[aoff + u] = xz;
                    self.fx_z[aoff + u] = xx;

                    let zx = self.fz_x[aoff + u];
                    let zz = self.fz_z[aoff + u];
                    self.z_sign[u] ^= zx & zz;
                    self.fz_x[aoff + u] = zz;
                    self.fz_z[aoff + u] = zx;
                }
            }
            GateKind::S => {
                for u in 0..nw {
                    let xx = self.fx_x[aoff + u];
                    let xz = self.fx_z[aoff + u];
                    self.x_sign[u] ^= xx & xz;
                    self.fx_z[aoff + u] = xz ^ xx;

                    let zx = self.fz_x[aoff + u];
                    let zz = self.fz_z[aoff + u];
                    self.z_sign[u] ^= zx & zz;
                    self.fz_z[aoff + u] = zz ^ zx;
                }
            }
            GateKind::Sdg => {
                for u in 0..nw {
                    let xx = self.fx_x[aoff + u];
                    let xz = self.fx_z[aoff + u];
                    self.x_sign[u] ^= xx & !xz;
                    self.fx_z[aoff + u] = xz ^ xx;

                    let zx = self.fz_x[aoff + u];
                    let zz = self.fz_z[aoff + u];
                    self.z_sign[u] ^= zx & !zz;
                    self.fz_z[aoff + u] = zz ^ zx;
                }
            }
            GateKind::X => {
                for u in 0..nw {
                    self.x_sign[u] ^= self.fx_z[aoff + u];
                    self.z_sign[u] ^= self.fz_z[aoff + u];
                }
            }
            GateKind::Z => {
                for u in 0..nw {
                    self.x_sign[u] ^= self.fx_x[aoff + u];
                    self.z_sign[u] ^= self.fz_x[aoff + u];
                }
            }
            GateKind::Y => {
                for u in 0..nw {
                    self.x_sign[u] ^= self.fx_x[aoff + u] ^ self.fx_z[aoff + u];
                    self.z_sign[u] ^= self.fz_x[aoff + u] ^ self.fz_z[aoff + u];
                }
            }
            GateKind::CX => {
                let boff = b * nw;
                for u in 0..nw {
                    let xa = self.fx_x[aoff + u];
                    let za = self.fx_z[aoff + u];
                    let xb = self.fx_x[boff + u];
                    let zb = self.fx_z[boff + u];
                    self.x_sign[u] ^= xa & zb & !(xb ^ za);
                    self.fx_x[boff + u] = xb ^ xa;
                    self.fx_z[aoff + u] = za ^ zb;

                    let xa = self.fz_x[aoff + u];
                    let za = self.fz_z[aoff + u];
                    let xb = self.fz_x[boff + u];
                    let zb = self.fz_z[boff + u];
                    self.z_sign[u] ^= xa & zb & !(xb ^ za);
                    self.fz_x[boff + u] = xb ^ xa;
                    self.fz_z[aoff + u] = za ^ zb;
                }
            }
            GateKind::CZ => {
                let boff = b * nw;
                for u in 0..nw {
                    let xa = self.fx_x[aoff + u];
                    let za = self.fx_z[aoff + u];
                    let xb = self.fx_x[boff + u];
                    let zb = self.fx_z[boff + u];
                    self.x_sign[u] ^= xa & xb & (za ^ zb);
                    self.fx_z[aoff + u] = za ^ xb;
                    self.fx_z[boff + u] = zb ^ xa;

                    let xa = self.fz_x[aoff + u];
                    let za = self.fz_z[aoff + u];
                    let xb = self.fz_x[boff + u];
                    let zb = self.fz_z[boff + u];
                    self.z_sign[u] ^= xa & xb & (za ^ zb);
                    self.fz_z[aoff + u] = za ^ xb;
                    self.fz_z[boff + u] = zb ^ xa;
                }
            }
            _ => unreachable!(),
        }
    }

    pub fn left_gates(&mut self, gs: &[CliffGate]) {
        for &g in gs {
            self.left_gate(g);
        }
    }

    /// Compute the accumulated `Pauli::phase` of `U (X^{qx} Z^{qz}) U^\dagger` directly in
    /// column-major order in O(n * nw) with zero allocations.
    #[inline]
    fn forward_phase_slices(&self, qx: &[u64], qz: &[u64]) -> u8 {
        let n = self.n;
        let nw = self.nw;
        let mut s_in = 0u32;
        for u in 0..nw {
            s_in = s_in.wrapping_add((self.x_sign[u] & qx[u]).count_ones());
            s_in = s_in.wrapping_add((self.z_sign[u] & qz[u]).count_ones());
        }
        let mut swap_acc = 0u64;
        let mut sum_y = 0u32;
        for w in 0..n {
            let off = w * nw;
            let mut running_z_par = 0u64;
            for u in 0..nw {
                let m = qx[u];
                if m != 0 {
                    let xu = self.fx_x[off + u] & m;
                    let zu = self.fx_z[off + u] & m;
                    swap_acc ^= (prefix_xor_strict(zu) ^ running_z_par) & xu;
                    if (zu.count_ones() & 1) != 0 {
                        running_z_par = !running_z_par;
                    }
                    sum_y = sum_y.wrapping_add((xu & zu).count_ones());
                }
            }
            for u in 0..nw {
                let m = qz[u];
                if m != 0 {
                    let xu = self.fz_x[off + u] & m;
                    let zu = self.fz_z[off + u] & m;
                    swap_acc ^= (prefix_xor_strict(zu) ^ running_z_par) & xu;
                    if (zu.count_ones() & 1) != 0 {
                        running_z_par = !running_z_par;
                    }
                    sum_y = sum_y.wrapping_add((xu & zu).count_ones());
                }
            }
        }
        let swap_par = swap_acc.count_ones() & 1;
        (((s_in.wrapping_add(swap_par)) << 1).wrapping_add(sum_y) & 3) as u8
    }

    /// Forward image `U P U^\dagger` directly in column-major order in O(n * nw).
    pub fn forward_image(&self, p: &Pauli) -> Pauli {
        debug_assert_eq!(p.n, self.n);
        let n = self.n;
        let nw = self.nw;
        let mut out = Pauli::identity(n);
        let mut s_in = 0u32;
        for u in 0..nw {
            s_in = s_in.wrapping_add((self.x_sign[u] & p.x[u]).count_ones());
            s_in = s_in.wrapping_add((self.z_sign[u] & p.z[u]).count_ones());
        }
        let mut swap_acc = 0u64;
        let mut sum_y = 0u32;
        for w in 0..n {
            let off = w * nw;
            let mut running_z_par = 0u64;
            let mut wx = 0u32;
            let mut wz = 0u32;
            for u in 0..nw {
                let m = p.x[u];
                if m != 0 {
                    let xu = self.fx_x[off + u] & m;
                    let zu = self.fx_z[off + u] & m;
                    swap_acc ^= (prefix_xor_strict(zu) ^ running_z_par) & xu;
                    if (zu.count_ones() & 1) != 0 {
                        running_z_par = !running_z_par;
                    }
                    wx ^= xu.count_ones();
                    wz ^= zu.count_ones();
                    sum_y = sum_y.wrapping_add((xu & zu).count_ones());
                }
            }
            for u in 0..nw {
                let m = p.z[u];
                if m != 0 {
                    let xu = self.fz_x[off + u] & m;
                    let zu = self.fz_z[off + u] & m;
                    swap_acc ^= (prefix_xor_strict(zu) ^ running_z_par) & xu;
                    if (zu.count_ones() & 1) != 0 {
                        running_z_par = !running_z_par;
                    }
                    wx ^= xu.count_ones();
                    wz ^= zu.count_ones();
                    sum_y = sum_y.wrapping_add((xu & zu).count_ones());
                }
            }
            if (wx & 1) != 0 {
                out.x[w >> 6] |= 1u64 << (w & 63);
            }
            if (wz & 1) != 0 {
                out.z[w >> 6] |= 1u64 << (w & 63);
            }
        }
        let swap_par = swap_acc.count_ones() & 1;
        let img_phase = (((s_in.wrapping_add(swap_par)) << 1).wrapping_add(sum_y) & 3) as u8;
        out.phase = (p.phase.wrapping_add(img_phase)) & 3;
        out
    }

    /// Pullback `U^\dagger T U` directly from the column-major symplectic matrices
    /// (symplectic bits in O(wt(T) * nw), phase via `forward_phase_slices` in O(n * nw)).
    pub fn dual_image(&self, t: &Pauli) -> Pauli {
        debug_assert_eq!(t.n, self.n);
        let nw = self.nw;
        let mut q = Pauli::identity(self.n);
        for (wi, &bits) in t.x.iter().enumerate() {
            let mut m = bits;
            let base = wi << 6;
            while m != 0 {
                let wire = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let off = wire * nw;
                for u in 0..nw {
                    q.x[u] ^= self.fz_z[off + u];
                    q.z[u] ^= self.fx_z[off + u];
                }
            }
        }
        for (wi, &bits) in t.z.iter().enumerate() {
            let mut m = bits;
            let base = wi << 6;
            while m != 0 {
                let wire = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let off = wire * nw;
                for u in 0..nw {
                    q.x[u] ^= self.fz_x[off + u];
                    q.z[u] ^= self.fx_x[off + u];
                }
            }
        }
        let img_phase = self.forward_phase_slices(&q.x, &q.z);
        q.phase = t.phase.wrapping_sub(img_phase) & 3;
        q
    }

    /// Build or refresh the cached inverse signs (`inv_signs`) in O(n^2 * nw) (only needed after
    /// `from_rows` or `collapse_measurement_pivot`; `identity` and `left_gate` keep it live).
    pub fn ensure_dual(&mut self) {
        if self.inv_signs.is_some() {
            return;
        }
        let n = self.n;
        let nw = self.nw;
        let mut xi_s = vec![0u64; nw];
        let mut zi_s = vec![0u64; nw];
        for q in 0..n {
            let off = q * nw;
            let ph_x = self.forward_phase_slices(
                &self.fz_z[off..off + nw],
                &self.fx_z[off..off + nw],
            );
            let want_x = 0u8.wrapping_sub(ph_x) & 3;
            let mut yx = 0u32;
            for u in 0..nw {
                yx += (self.fz_z[off + u] & self.fx_z[off + u]).count_ones();
            }
            if (((want_x.wrapping_sub(yx as u8)) >> 1) & 1) != 0 {
                xi_s[q >> 6] |= 1u64 << (q & 63);
            }

            let ph_z = self.forward_phase_slices(
                &self.fz_x[off..off + nw],
                &self.fx_x[off..off + nw],
            );
            let want_z = 0u8.wrapping_sub(ph_z) & 3;
            let mut yz = 0u32;
            for u in 0..nw {
                yz += (self.fz_x[off + u] & self.fx_x[off + u]).count_ones();
            }
            if (((want_z.wrapping_sub(yz as u8)) >> 1) & 1) != 0 {
                zi_s[q >> 6] |= 1u64 << (q & 63);
            }
        }
        self.inv_signs = Some((xi_s, zi_s));
    }

    /// Multiply `acc` in-place by inverse row `(row_x, row_z, herm_sign)`.
    #[inline(always)]
    fn mul_acc_by_inv_row(acc: &mut Pauli, rx: &[u64], rz: &[u64], r_sign: u64) {
        let mut swap = 0u64;
        let mut y_r = 0u32;
        for u in 0..rx.len() {
            let ru_x = rx[u];
            let ru_z = rz[u];
            swap ^= acc.z[u] & ru_x;
            y_r = y_r.wrapping_add((ru_x & ru_z).count_ones());
            acc.x[u] ^= ru_x;
            acc.z[u] ^= ru_z;
        }
        let r_phase = (((r_sign as u8) << 1).wrapping_add(y_r as u8)) & 3;
        acc.phase = (acc.phase + r_phase + (((swap.count_ones() & 1) as u8) << 1)) & 3;
    }

    /// Pullback `U^\dagger P U` in O(wt(P) * nw) using cached `inv_signs` (or `dual_image` fallback).
    pub fn pullback(&self, p: &Pauli) -> Pauli {
        if let Some((ref xi_s, ref zi_s)) = self.inv_signs {
            let nw = self.nw;
            let mut acc = Pauli::identity(self.n);
            acc.phase = p.phase & 3;
            for (wi, &bits) in p.x.iter().enumerate() {
                let mut m = bits;
                let base = wi << 6;
                while m != 0 {
                    let q = base + m.trailing_zeros() as usize;
                    m &= m - 1;
                    let off = q * nw;
                    let s = (xi_s[q >> 6] >> (q & 63)) & 1;
                    Self::mul_acc_by_inv_row(
                        &mut acc,
                        &self.fz_z[off..off + nw],
                        &self.fx_z[off..off + nw],
                        s,
                    );
                }
            }
            for (wi, &bits) in p.z.iter().enumerate() {
                let mut m = bits;
                let base = wi << 6;
                while m != 0 {
                    let q = base + m.trailing_zeros() as usize;
                    m &= m - 1;
                    let off = q * nw;
                    let s = (zi_s[q >> 6] >> (q & 63)) & 1;
                    Self::mul_acc_by_inv_row(
                        &mut acc,
                        &self.fz_x[off..off + nw],
                        &self.fx_x[off..off + nw],
                        s,
                    );
                }
            }
            acc
        } else {
            self.dual_image(p)
        }
    }

    /// Pullback `U^\dagger P_q U` for a single-qubit lab Pauli on wire `q` in O(nw).
    pub fn pullback_single(&self, basis: PauliBasis, q: usize) -> Pauli {
        let nw = self.nw;
        let off = q * nw;
        if let Some((ref xi_s, ref zi_s)) = self.inv_signs {
            match basis {
                PauliBasis::X => {
                    let x = self.fz_z[off..off + nw].to_vec();
                    let z = self.fx_z[off..off + nw].to_vec();
                    let s = (xi_s[q >> 6] >> (q & 63)) & 1;
                    let phase = herm_sign_to_phase(s, &x, &z);
                    Pauli { n: self.n, phase, x, z }
                }
                PauliBasis::Z => {
                    let x = self.fz_x[off..off + nw].to_vec();
                    let z = self.fx_x[off..off + nw].to_vec();
                    let s = (zi_s[q >> 6] >> (q & 63)) & 1;
                    let phase = herm_sign_to_phase(s, &x, &z);
                    Pauli { n: self.n, phase, x, z }
                }
                PauliBasis::Y => {
                    let mut x = vec![0u64; nw];
                    let mut z = vec![0u64; nw];
                    let mut swap = 0u64;
                    let mut y_x = 0u32;
                    let mut y_z = 0u32;
                    for u in 0..nw {
                        let xx = self.fz_z[off + u];
                        let xz = self.fx_z[off + u];
                        let zx = self.fz_x[off + u];
                        let zz = self.fx_x[off + u];
                        swap ^= xz & zx;
                        y_x += (xx & xz).count_ones();
                        y_z += (zx & zz).count_ones();
                        x[u] = xx ^ zx;
                        z[u] = xz ^ zz;
                    }
                    let sx = (xi_s[q >> 6] >> (q & 63)) & 1;
                    let sz = (zi_s[q >> 6] >> (q & 63)) & 1;
                    let phase = 1u8
                        .wrapping_add(((sx as u8) << 1).wrapping_add(y_x as u8))
                        .wrapping_add(((sz as u8) << 1).wrapping_add(y_z as u8))
                        .wrapping_add(((swap.count_ones() & 1) as u8) << 1)
                        & 3;
                    Pauli { n: self.n, phase, x, z }
                }
            }
        } else {
            let mut out = Pauli::identity(self.n);
            match basis {
                PauliBasis::X => {
                    out.x.copy_from_slice(&self.fz_z[off..off + nw]);
                    out.z.copy_from_slice(&self.fx_z[off..off + nw]);
                }
                PauliBasis::Z => {
                    out.x.copy_from_slice(&self.fz_x[off..off + nw]);
                    out.z.copy_from_slice(&self.fx_x[off..off + nw]);
                }
                PauliBasis::Y => {
                    for u in 0..nw {
                        out.x[u] = self.fz_z[off + u] ^ self.fz_x[off + u];
                        out.z[u] = self.fx_z[off + u] ^ self.fx_x[off + u];
                    }
                }
            }
            let img_phase = self.forward_phase_slices(&out.x, &out.z);
            let t_phase = if matches!(basis, PauliBasis::Y) { 1u8 } else { 0u8 };
            out.phase = t_phase.wrapping_sub(img_phase) & 3;
            out
        }
    }

    /// Direct O(|qs| * nw) pullback of a pure-Z product `prod_{q in qs} Z_q` with zero intermediate `Pauli`s.
    #[inline]
    pub fn pullback_z_prod(&self, qs: &[usize]) -> Pauli {
        if let Some((_, ref zi_s)) = self.inv_signs {
            let nw = self.nw;
            let mut acc = Pauli::identity(self.n);
            for &q in qs {
                let off = q * nw;
                let s = (zi_s[q >> 6] >> (q & 63)) & 1;
                Self::mul_acc_by_inv_row(
                    &mut acc,
                    &self.fz_x[off..off + nw],
                    &self.fx_x[off..off + nw],
                    s,
                );
            }
            acc
        } else {
            let mut p = Pauli::identity(self.n);
            for &q in qs {
                p.set_z(q);
            }
            self.dual_image(&p)
        }
    }

    /// Tensor `k` fresh identity qubits at columns `n..n+k`.
    pub fn grow_identity_qubits(&mut self, k: usize) {
        if k == 0 {
            return;
        }
        let old_n = self.n;
        let old_nw = self.nw;
        let new_n = old_n + k;
        let new_nw = words_for(new_n);

        let resize_mat = |old: &[u64]| -> Vec<u64> {
            let mut out = vec![0u64; new_n * new_nw];
            if old_nw == new_nw {
                out[..old_n * old_nw].copy_from_slice(old);
            } else {
                for q in 0..old_n {
                    out[q * new_nw..q * new_nw + old_nw]
                        .copy_from_slice(&old[q * old_nw..(q + 1) * old_nw]);
                }
            }
            out
        };
        self.fx_x = resize_mat(&self.fx_x);
        self.fx_z = resize_mat(&self.fx_z);
        self.fz_x = resize_mat(&self.fz_x);
        self.fz_z = resize_mat(&self.fz_z);
        for q in old_n..new_n {
            let idx = q * new_nw + (q >> 6);
            let bit = 1u64 << (q & 63);
            self.fx_x[idx] = bit;
            self.fz_z[idx] = bit;
        }
        self.x_sign.resize(new_nw, 0);
        self.z_sign.resize(new_nw, 0);
        if let Some((ref mut xi_s, ref mut zi_s)) = self.inv_signs {
            xi_s.resize(new_nw, 0);
            zi_s.resize(new_nw, 0);
        }
        self.n = new_n;
        self.nw = new_nw;
    }

    /// Tensor product `self \otimes other` on `self.n + other.n` qubits.
    pub fn tensor(&self, other: &CliffordTableau) -> CliffordTableau {
        let n1 = self.n;
        let n2 = other.n;
        let n = n1 + n2;
        let nw1 = self.nw;
        let nw2 = other.nw;
        let nw = words_for(n);

        let merge_mat = |m1: &[u64], m2: &[u64]| -> Vec<u64> {
            let mut out = vec![0u64; n * nw];
            for q in 0..n1 {
                out[q * nw..q * nw + nw1].copy_from_slice(&m1[q * nw1..(q + 1) * nw1]);
            }
            for q2 in 0..n2 {
                let q = n1 + q2;
                copy_shifted_bits(&mut out[q * nw..(q + 1) * nw], &m2[q2 * nw2..(q2 + 1) * nw2], n1);
            }
            out
        };
        let merge_sign = |s1: &[u64], s2: &[u64]| -> Vec<u64> {
            let mut out = vec![0u64; nw];
            out[..nw1].copy_from_slice(s1);
            copy_shifted_bits(&mut out, s2, n1);
            out
        };

        let inv_signs = match (&self.inv_signs, &other.inv_signs) {
            (Some((x1, z1)), Some((x2, z2))) => Some((merge_sign(x1, x2), merge_sign(z1, z2))),
            _ => None,
        };

        CliffordTableau {
            n,
            nw,
            fx_x: merge_mat(&self.fx_x, &other.fx_x),
            fx_z: merge_mat(&self.fx_z, &other.fx_z),
            fz_x: merge_mat(&self.fz_x, &other.fz_x),
            fz_z: merge_mat(&self.fz_z, &other.fz_z),
            x_sign: merge_sign(&self.x_sign, &other.x_sign),
            z_sign: merge_sign(&self.z_sign, &other.z_sign),
            inv_signs,
        }
    }

    /// Conjugate by the diagonal Clifford `D = X^v * (prod CZ_{c,t}) * (prod_q S^{a_q})`
    /// (applied S-powers, then CZ, then X^v), keeping `inv_signs` live via O(nw) column-major gates.
    pub fn conjugate_by_diag_clifford(&mut self, a: &[u8], cz: &[(usize, usize)], v: &[u8]) {
        let n = self.n;
        if n == 0 {
            return;
        }
        for (q, &aq) in a.iter().enumerate().take(n) {
            match aq & 3 {
                1 => self.left_gate(CliffGate::g1(GateKind::S, q)),
                2 => self.left_gate(CliffGate::g1(GateKind::Z, q)),
                3 => self.left_gate(CliffGate::g1(GateKind::Sdg, q)),
                _ => {}
            }
        }
        for &(c, t) in cz {
            self.left_gate(CliffGate::g2(GateKind::CZ, c, t));
        }
        for (q, &vq) in v.iter().enumerate().take(n) {
            if vq != 0 {
                self.left_gate(CliffGate::g1(GateKind::X, q));
            }
        }
    }

    /// Batch pullback `U^\dagger T_k U`.
    pub fn batch_dual_images(&self, targets: &[Pauli]) -> Vec<Pauli> {
        targets.iter().map(|t| self.pullback(t)).collect()
    }

    /// Batch pullback `U^\dagger P_k U` for single-qubit lab Paulis `(basis, wire)`.
    pub fn batch_pullback_singles(&self, reads: &[(PauliBasis, usize)]) -> Vec<Pauli> {
        reads
            .iter()
            .map(|&(b, q)| self.pullback_single(b, q))
            .collect()
    }

    /// Compute the exact affine support `{ b ^ sum_j t_j r_j }` of `|psi> = U|0...0>` directly
    /// from `self`'s Z stabilizers via GF(2) RREF (zero `AffineState`).
    pub fn affine_support(&self) -> AffineSupport {
        let zr = self.z_rows();
        Self::affine_support_from_z_rows(self.n, &zr)
    }

    /// Compute the exact affine support directly from an `n`-generator commuting stabilizer slice.
    pub fn affine_support_from_z_rows(n: usize, z_row: &[Pauli]) -> AffineSupport {
        let nw = words_for(n);
        let mut g = z_row.to_vec();

        // Step 1: X-RREF on signed commuting stabilizers (products preserve +1 eigenvalue on U|0>).
        let mut pivots = Vec::new();
        let mut rank = 0usize;
        for q in 0..n {
            if rank == n {
                break;
            }
            let Some(sel) = (rank..n).find(|&i| g[i].xbit(q)) else {
                continue;
            };
            g.swap(rank, sel);
            for i in 0..n {
                if i != rank && g[i].xbit(q) {
                    mul_row_in_slice(&mut g, i, rank);
                }
            }
            pivots.push(q);
            rank += 1;
        }

        let basis: Vec<Vec<u64>> = g[..rank].iter().map(|p| p.x.clone()).collect();

        // Step 2: Z-RREF on the remaining `n - rank` pure-Z stabilizers to extract a base point `b`.
        let mut z_rows: Vec<(Vec<u64>, bool)> = g[rank..]
            .iter()
            .map(|p| {
                debug_assert!(p.x.iter().all(|&w| w == 0));
                debug_assert!(p.phase == 0 || p.phase == 2);
                (p.z.clone(), p.phase == 2)
            })
            .collect();
        let mut z_pivots = Vec::with_capacity(z_rows.len());
        let mut z_rank = 0usize;
        for q in 0..n {
            if z_rank == z_rows.len() {
                break;
            }
            let Some(sel) = (z_rank..z_rows.len())
                .find(|&i| ((z_rows[i].0[q >> 6] >> (q & 63)) & 1) != 0)
            else {
                continue;
            };
            z_rows.swap(z_rank, sel);
            let piv_s = z_rows[z_rank].1;
            for i in 0..z_rows.len() {
                if i != z_rank && ((z_rows[i].0[q >> 6] >> (q & 63)) & 1) != 0 {
                    let (dst, src) = if i < z_rank {
                        let (lo, hi) = z_rows.split_at_mut(z_rank);
                        (&mut lo[i].0, &hi[0].0)
                    } else {
                        let (lo, hi) = z_rows.split_at_mut(i);
                        (&mut hi[0].0, &lo[z_rank].0)
                    };
                    for w in 0..nw {
                        dst[w] ^= src[w];
                    }
                    z_rows[i].1 ^= piv_s;
                }
            }
            z_pivots.push(q);
            z_rank += 1;
        }
        debug_assert_eq!(z_rank, n - rank);

        let mut b = vec![0u64; nw];
        for (idx, &q) in z_pivots.iter().enumerate() {
            if z_rows[idx].1 {
                b[q >> 6] |= 1u64 << (q & 63);
            }
        }

        AffineSupport {
            n,
            d: rank,
            basis,
            pivots,
            b,
        }
    }
}

/// Sparse stabilizer disentangler (`stab_disentangle.cpp::disentangle_from_generators_sparse`):
/// given `n` independent, mutually commuting Hermitian Pauli generators on `n` qubits, returns
/// Clifford gates `G` (applied `[0]` first) such that `G * g_a * G^\dagger = +Z_{\pi(a)}`.
pub fn disentangle_generators_sparse(rows: Vec<SparsePauli>) -> Result<Vec<CliffGate>> {
    let n = rows.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    for s in &rows {
        if s.n != n {
            return Err(XtimError::InvalidArg(
                "disentangle_generators_sparse: row qubit count differs from generator count".into(),
            ));
        }
    }

    struct Dyn {
        id: usize,
        p: Pauli,
        cx: usize,
        cz: usize,
        done: bool,
    }

    let mut row_at: Vec<usize> = (0..n).collect();
    let mut pos_of: Vec<usize> = (0..n).collect();
    let mut lone_row_at: Vec<Option<usize>> = vec![None; n];
    let mut lone_phase: Vec<u8> = vec![0; n];

    let mut dyn_rows: Vec<Dyn> = Vec::new();
    let mut colx: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut colz: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (i, s) in rows.into_iter().enumerate() {
        if s.x.is_empty() && s.z.len() == 1 && (s.phase & 1) == 0 {
            let c = s.z[0] as usize;
            if lone_row_at[c].is_some() {
                return Err(XtimError::InvalidArg(
                    "disentangle_generators_sparse: dependent lone Z rows".into(),
                ));
            }
            lone_row_at[c] = Some(i);
            lone_phase[c] = s.phase & 3;
        } else {
            let di = dyn_rows.len();
            for &q in &s.x {
                colx[q as usize].push(di);
            }
            for &q in &s.z {
                colz[q as usize].push(di);
            }
            let cx = s.x.len();
            let cz = s.z.len();
            let p = s.to_dense();
            dyn_rows.push(Dyn {
                id: i,
                p,
                cx,
                cz,
                done: false,
            });
        }
    }

    let mut gates: Vec<CliffGate> = Vec::new();
    let mut stamp: Vec<u32> = vec![0; dyn_rows.len()];
    let mut epoch: u32 = 0;
    let mut hit: Vec<usize> = Vec::new();

    let gather = |q: usize,
                  want_x: bool,
                  want_z: bool,
                  dyn_rows: &[Dyn],
                  colx: &[Vec<usize>],
                  colz: &[Vec<usize>],
                  stamp: &mut [u32],
                  epoch: &mut u32,
                  hit: &mut Vec<usize>| {
        hit.clear();
        *epoch += 1;
        let ep = *epoch;
        if want_x {
            for &d in &colx[q] {
                if !dyn_rows[d].done && dyn_rows[d].p.xbit(q) && stamp[d] != ep {
                    stamp[d] = ep;
                    hit.push(d);
                }
            }
        }
        if want_z {
            for &d in &colz[q] {
                if !dyn_rows[d].done && dyn_rows[d].p.zbit(q) && stamp[d] != ep {
                    stamp[d] = ep;
                    hit.push(d);
                }
            }
        }
    };

    let conj_row = |di: usize,
                    g: CliffGate,
                    is_two: bool,
                    dyn_rows: &mut [Dyn],
                    colx: &mut [Vec<usize>],
                    colz: &mut [Vec<usize>]| {
        let d = &mut dyn_rows[di];
        let xa0 = d.p.xbit(g.a);
        let za0 = d.p.zbit(g.a);
        let xb0 = is_two && d.p.xbit(g.b);
        let zb0 = is_two && d.p.zbit(g.b);
        d.p.conj_clifford(g.kind, g.a, g.b);
        let xa1 = d.p.xbit(g.a);
        let za1 = d.p.zbit(g.a);
        let xb1 = is_two && d.p.xbit(g.b);
        let zb1 = is_two && d.p.zbit(g.b);
        d.cx = (d.cx as isize + xa1 as isize - xa0 as isize + xb1 as isize - xb0 as isize) as usize;
        d.cz = (d.cz as isize + za1 as isize - za0 as isize + zb1 as isize - zb0 as isize) as usize;
        if xa1 && !xa0 {
            colx[g.a].push(di);
        }
        if za1 && !za0 {
            colz[g.a].push(di);
        }
        if is_two {
            if xb1 && !xb0 {
                colx[g.b].push(di);
            }
            if zb1 && !zb0 {
                colz[g.b].push(di);
            }
        }
    };

    let swap_pos = |q: usize, id: usize, row_at: &mut [usize], pos_of: &mut [usize]| {
        let p = pos_of[id];
        if p == q {
            return;
        }
        let other = row_at[q];
        row_at[q] = id;
        pos_of[id] = q;
        row_at[p] = other;
        pos_of[other] = p;
    };

    let mut supp: Vec<usize> = Vec::new();
    let collect_support = |p: &Pauli, is_z: bool, supp: &mut Vec<usize>| {
        supp.clear();
        let words = if is_z { &p.z } else { &p.x };
        for (w, &bits) in words.iter().enumerate() {
            let mut m = bits;
            while m != 0 {
                supp.push(w * 64 + m.trailing_zeros() as usize);
                m &= m - 1;
            }
        }
    };

    for q in 0..n {
        // Fast path: row already equal to +/- Z_q.
        let mut zid: Option<usize> = None;
        let mut zd: Option<usize> = None;
        let mut zphase = 0u8;
        if let Some(id) = lone_row_at[q] {
            zid = Some(id);
            zphase = lone_phase[q];
        }
        gather(
            q,
            false,
            true,
            &dyn_rows,
            &colx,
            &colz,
            &mut stamp,
            &mut epoch,
            &mut hit,
        );
        for &d in &hit {
            let dr = &dyn_rows[d];
            if dr.cx == 0 && dr.cz == 1 && (dr.p.phase & 1) == 0 {
                if zid.is_some() {
                    return Err(XtimError::InvalidArg(
                        "disentangle_generators_sparse: dependent +/-Z rows".into(),
                    ));
                }
                zid = Some(dr.id);
                zd = Some(d);
                zphase = dr.p.phase & 3;
            }
        }
        if let Some(id) = zid {
            swap_pos(q, id, &mut row_at, &mut pos_of);
            if zphase == 2 {
                let g = CliffGate::g1(GateKind::X, q);
                gather(
                    q,
                    false,
                    true,
                    &dyn_rows,
                    &colx,
                    &colz,
                    &mut stamp,
                    &mut epoch,
                    &mut hit,
                );
                for &d in &hit {
                    conj_row(d, g, false, &mut dyn_rows, &mut colx, &mut colz);
                }
                gates.push(g);
            }
            if let Some(d) = zd {
                dyn_rows[d].done = true;
            }
            lone_row_at[q] = None;
            gather(
                q,
                false,
                true,
                &dyn_rows,
                &colx,
                &colz,
                &mut stamp,
                &mut epoch,
                &mut hit,
            );
            for &d in &hit {
                dyn_rows[d].p.flip_z(q);
                dyn_rows[d].cz -= 1;
            }
            continue;
        }

        // Pivot: earliest live row by position with X at q, else Z at q (after H).
        let mut piv: Option<usize> = None;
        let mut best = n + 1;
        gather(
            q,
            true,
            false,
            &dyn_rows,
            &colx,
            &colz,
            &mut stamp,
            &mut epoch,
            &mut hit,
        );
        for &d in &hit {
            let pos = pos_of[dyn_rows[d].id];
            if pos < best {
                best = pos;
                piv = Some(d);
            }
        }
        if piv.is_none() {
            gather(
                q,
                false,
                true,
                &dyn_rows,
                &colx,
                &colz,
                &mut stamp,
                &mut epoch,
                &mut hit,
            );
            for &d in &hit {
                let pos = pos_of[dyn_rows[d].id];
                if pos < best {
                    best = pos;
                    piv = Some(d);
                }
            }
            if piv.is_none() {
                return Err(XtimError::InvalidArg(format!(
                    "disentangle_generators_sparse: no generator touches qubit {q}"
                )));
            }
            let g = CliffGate::g1(GateKind::H, q);
            gather(
                q,
                true,
                true,
                &dyn_rows,
                &colx,
                &colz,
                &mut stamp,
                &mut epoch,
                &mut hit,
            );
            for &d in &hit {
                conj_row(d, g, false, &mut dyn_rows, &mut colx, &mut colz);
            }
            gates.push(g);
        }
        let piv = piv.unwrap();
        swap_pos(q, dyn_rows[piv].id, &mut row_at, &mut pos_of);

        // Clear X off-pivot with CX(q, r).
        collect_support(&dyn_rows[piv].p, false, &mut supp);
        for &r in &supp {
            if r != q && dyn_rows[piv].p.xbit(r) {
                if lone_row_at[r].is_some() {
                    return Err(XtimError::InvalidArg(
                        "disentangle_generators_sparse: anticommuting generators".into(),
                    ));
                }
                let g = CliffGate::g2(GateKind::CX, q, r);
                gather(
                    q,
                    true,
                    false,
                    &dyn_rows,
                    &colx,
                    &colz,
                    &mut stamp,
                    &mut epoch,
                    &mut hit,
                );
                let ep = epoch;
                for &d in &colz[r] {
                    if !dyn_rows[d].done && dyn_rows[d].p.zbit(r) && stamp[d] != ep {
                        stamp[d] = ep;
                        hit.push(d);
                    }
                }
                for &d in &hit {
                    conj_row(d, g, true, &mut dyn_rows, &mut colx, &mut colz);
                }
                gates.push(g);
            }
        }

        // Y_q -> +/- X_q with S(q).
        if dyn_rows[piv].p.zbit(q) {
            let g = CliffGate::g1(GateKind::S, q);
            gather(
                q,
                true,
                false,
                &dyn_rows,
                &colx,
                &colz,
                &mut stamp,
                &mut epoch,
                &mut hit,
            );
            for &d in &hit {
                conj_row(d, g, false, &mut dyn_rows, &mut colx, &mut colz);
            }
            gates.push(g);
        }

        // Clear Z off-pivot with CZ(q, r).
        collect_support(&dyn_rows[piv].p, true, &mut supp);
        for &r in &supp {
            if r != q && dyn_rows[piv].p.zbit(r) {
                let g = CliffGate::g2(GateKind::CZ, q, r);
                gather(
                    q,
                    true,
                    false,
                    &dyn_rows,
                    &colx,
                    &colz,
                    &mut stamp,
                    &mut epoch,
                    &mut hit,
                );
                let ep = epoch;
                for &d in &colx[r] {
                    if !dyn_rows[d].done && dyn_rows[d].p.xbit(r) && stamp[d] != ep {
                        stamp[d] = ep;
                        hit.push(d);
                    }
                }
                for &d in &hit {
                    conj_row(d, g, true, &mut dyn_rows, &mut colx, &mut colz);
                }
                gates.push(g);
            }
        }

        // +/- X_q -> +/- Z_q with H(q).
        {
            let g = CliffGate::g1(GateKind::H, q);
            gather(
                q,
                true,
                true,
                &dyn_rows,
                &colx,
                &colz,
                &mut stamp,
                &mut epoch,
                &mut hit,
            );
            for &d in &hit {
                conj_row(d, g, false, &mut dyn_rows, &mut colx, &mut colz);
            }
            gates.push(g);
        }

        // -Z_q -> +Z_q with X(q).
        if dyn_rows[piv].p.phase == 2 {
            let g = CliffGate::g1(GateKind::X, q);
            gather(
                q,
                false,
                true,
                &dyn_rows,
                &colx,
                &colz,
                &mut stamp,
                &mut epoch,
                &mut hit,
            );
            for &d in &hit {
                conj_row(d, g, false, &mut dyn_rows, &mut colx, &mut colz);
            }
            gates.push(g);
        }

        {
            let dr = &dyn_rows[piv];
            if dr.p.phase != 0 || !dr.p.zbit(q) || dr.cx != 0 || dr.cz != 1 {
                return Err(XtimError::Internal(
                    "disentangle_generators_sparse: row reduction failed".into(),
                ));
            }
        }
        dyn_rows[piv].done = true;

        // Multiply out +Z_q from all remaining dynamic rows.
        gather(
            q,
            false,
            true,
            &dyn_rows,
            &colx,
            &colz,
            &mut stamp,
            &mut epoch,
            &mut hit,
        );
        for &d in &hit {
            if d == piv {
                continue;
            }
            dyn_rows[d].p.flip_z(q);
            dyn_rows[d].cz -= 1;
        }
    }

    Ok(gates)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tableau_forward_dual_and_disentangle_roundtrip() {
        let mut tab = CliffordTableau::identity(4);
        let circuit = [
            CliffGate::g1(GateKind::H, 0),
            CliffGate::g1(GateKind::S, 0),
            CliffGate::g2(GateKind::CX, 0, 1),
            CliffGate::g2(GateKind::CZ, 1, 2),
            CliffGate::g1(GateKind::H, 2),
            CliffGate::g2(GateKind::CX, 2, 3),
            CliffGate::g1(GateKind::X, 3),
            CliffGate::g1(GateKind::Y, 1),
        ];
        tab.left_gates(&circuit);
        tab.validate_symplectic().unwrap();

        // Check dual_image and cached pullback are exact inverses of forward_image.
        let mut tab_dual = tab.clone();
        tab_dual.ensure_dual();
        for q in 0..4 {
            for b in [PauliBasis::X, PauliBasis::Y, PauliBasis::Z] {
                let p = Pauli::single(4, b, q);
                let fwd = tab.forward_image(&p);
                let back1 = tab.dual_image(&fwd);
                let back2 = tab_dual.pullback(&fwd);
                assert_eq!(back1, p);
                assert_eq!(back2, p);
            }
        }

        // Disentangle z_row: G * z_row[a] * G^\dagger must be a pure +Z_k.
        let sparse: Vec<SparsePauli> = (0..tab.n).map(|a| tab.z_row_sparse(a, false)).collect();
        let g_gates = disentangle_generators_sparse(sparse).unwrap();
        let mut check = tab.clone();
        check.left_gates(&g_gates);
        for z in &check.z_rows() {
            assert!(z.x.iter().all(|&w| w == 0));
            assert_eq!(z.phase, 0);
        }

        // Verify `apply_row_cnot_batch` matches sequential `apply_row_cnot` + `ensure_dual` exactness.
        let mut tab_seq = tab.clone();
        let mut tab_bat = tab.clone();
        let mut mask = vec![0u64; words_for(tab.n)];
        for b in [1usize, 3] {
            tab_seq.apply_row_cnot(0, b);
            mask[b >> 6] |= 1u64 << (b & 63);
        }
        tab_bat.apply_row_cnot_batch(0, &mask);
        assert_eq!(tab_seq.x_rows(), tab_bat.x_rows());
        assert_eq!(tab_seq.z_rows(), tab_bat.z_rows());
        for q in 0..4 {
            for b in [PauliBasis::X, PauliBasis::Y, PauliBasis::Z] {
                assert_eq!(tab_seq.pullback_single(b, q), tab_bat.pullback_single(b, q));
                let p = Pauli::single(4, b, q);
                assert_eq!(tab_bat.forward_image(&tab_bat.pullback(&p)), p);
            }
        }

        // Affine support roundtrip: every basis vector and base point satisfies all pure-Z stabilizers.
        let sup = tab.affine_support();
        for j in 0..sup.d {
            let mut col = vec![0u64; 1];
            col[0] = 1u64 << j;
            let (zm, off) = sup.z_string(&col);
            let (col2, off2) = sup.restrict_z(&zm);
            assert_eq!(col2[0], col[0]);
            assert_eq!(off2, off);
        }
    }
}
