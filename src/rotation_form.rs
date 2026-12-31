//! Algebraic Pauli-rotation normal form (`U = global_phase * C * T`), simultaneous commuting
//! Pauli diagonalization, FastTODD T-count reduction with symbolic mod-8 even-residue recovery,
//! and zero-bare-state `ParityForm` (replacing C++'s `pauli_rotation_form`, `pauli_diagonalize`,
//! `parity_support`, `residue_projection`, `fast_todd`, and `normal_form::build_parity_form`).

use std::collections::BTreeMap;
use std::f64::consts::PI;

use crate::bits::words_for;
use crate::error::{Result, XtimError};
use crate::pauli::{Pauli, PauliBasis};
use crate::rng::MixHashMap;
use crate::stim::{Circuit, GateKind, InstrKind};
use crate::tableau::{
    dagger_cliff_list, disentangle_generators_sparse, AffineSupport, CliffGate, CliffordTableau,
    SparsePauli,
};

#[inline]
pub(crate) fn mod_pos(v: i32, m: i32) -> i32 {
    ((v % m) + m) % m
}

/// Complex number `(re, im)` (zero external dependency).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline]
    pub fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn polar(r: f64, theta: f64) -> Self {
        Self {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    #[inline]
    pub fn mul(self, o: Self) -> Self {
        Self {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }

    #[inline]
    pub fn add(self, o: Self) -> Self {
        Self {
            re: self.re + o.re,
            im: self.im + o.im,
        }
    }

    #[inline]
    pub fn sub(self, o: Self) -> Self {
        Self {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    #[inline]
    pub fn mul_i_pow(self, k: u8) -> Self {
        match k & 3 {
            0 => self,
            1 => Self {
                re: -self.im,
                im: self.re,
            },
            2 => Self {
                re: -self.re,
                im: -self.im,
            },
            _ => Self {
                re: self.im,
                im: -self.re,
            },
        }
    }
}

// ============================================================================
// Residue Projector & Symbolic Mod-8 Even-Residue Recovery
// ============================================================================

#[inline]
pub(crate) fn row_zero(r: &[u64]) -> bool {
    r.iter().all(|&w| w == 0)
}

#[inline]
pub(crate) fn row_bit(r: &[u64], i: usize) -> bool {
    ((r[i >> 6] >> (i & 63)) & 1) != 0
}

#[inline]
pub(crate) fn row_flip(r: &mut [u64], i: usize) {
    r[i >> 6] ^= 1u64 << (i & 63);
}

#[inline]
pub(crate) fn row_xor(a: &mut [u64], b: &[u64]) {
    let k = a.len().min(b.len());
    for i in 0..k {
        a[i] ^= b[i];
    }
}

#[inline]
pub(crate) fn row_first_bit(r: &[u64]) -> Option<usize> {
    for (w, &v) in r.iter().enumerate() {
        if v != 0 {
            return Some(w * 64 + v.trailing_zeros() as usize);
        }
    }
    None
}

#[inline]
pub(crate) fn row_popcount(r: &[u64]) -> usize {
    r.iter().map(|w| w.count_ones() as usize).sum()
}

/// RREF GF(2) subspace projector mapping wide `d`-bit parity columns into compact `r`-bit residue coordinates.
#[derive(Debug, Clone)]
pub struct Projector {
    pub words: usize,
    pub basis: Vec<Vec<u64>>,
    pub pivot: Vec<usize>,
}

impl Projector {
    pub fn new(words: usize) -> Self {
        Self {
            words: words.max(1),
            basis: Vec::new(),
            pivot: Vec::new(),
        }
    }

    pub fn rank(&self) -> usize {
        self.basis.len()
    }

    pub fn extend(&mut self, mut p: Vec<u64>) -> bool {
        if p.len() < self.words {
            p.resize(self.words, 0);
        }
        for i in 0..self.basis.len() {
            if row_bit(&p, self.pivot[i]) {
                row_xor(&mut p, &self.basis[i]);
            }
        }
        let Some(pb) = row_first_bit(&p) else {
            return false;
        };
        for row in &mut self.basis {
            if row_bit(row, pb) {
                row_xor(row, &p);
            }
        }
        self.basis.push(p);
        self.pivot.push(pb);
        true
    }

    pub fn project_u32(&self, mut p: Vec<u64>) -> Result<u32> {
        if p.len() < self.words {
            p.resize(self.words, 0);
        }
        let mut m = 0u32;
        for i in 0..self.basis.len() {
            if row_bit(&p, self.pivot[i]) {
                row_xor(&mut p, &self.basis[i]);
                m |= 1u32 << i;
            }
        }
        if !row_zero(&p) {
            return Err(XtimError::Internal(
                "Projector::project_u32: row outside projection span".into(),
            ));
        }
        Ok(m)
    }

    pub fn project_wide(&self, mut p: Vec<u64>) -> Result<Vec<u64>> {
        if p.len() < self.words {
            p.resize(self.words, 0);
        }
        let rw = words_for(self.basis.len()).max(1);
        let mut m = vec![0u64; rw];
        for i in 0..self.basis.len() {
            if row_bit(&p, self.pivot[i]) {
                row_xor(&mut p, &self.basis[i]);
                row_flip(&mut m, i);
            }
        }
        if !row_zero(&p) {
            return Err(XtimError::Internal(
                "Projector::project_wide: row outside projection span".into(),
            ));
        }
        Ok(m)
    }

    pub fn reconstruct_bits(&self, on: &[usize]) -> Vec<u64> {
        let mut p = vec![0u64; self.words];
        for &i in on {
            row_xor(&mut p, &self.basis[i]);
        }
        p
    }
}

#[derive(Debug, Clone)]
pub struct ResidueColumn {
    pub on: Vec<usize>,
    pub c8: i32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EvenMonomial {
    pub hi: usize,
    pub lo: Option<usize>,
    pub a: i32,
}

#[derive(Debug, Clone)]
pub struct EvenResidue {
    pub ok: bool,
    pub mono: Vec<EvenMonomial>,
    pub bad_deg: usize,
    pub bad_coeff: i32,
    pub bad_on: Vec<usize>,
}

/// Exact symbolic mod-8 multilinear expansion of `g = f - f'` using
/// `p_m(x) = sum_{empty != S subset m, |S|<=3} (-2)^{|S|-1} prod_{i in S} x_i (mod 8)`.
pub fn even_residue_symbolic(
    r: usize,
    f_cols: &[ResidueColumn],
    fp_cols: &[ResidueColumn],
) -> EvenResidue {
    let mut d1 = vec![0u8; r];
    let mut d2 = vec![0u8; r * r];
    let mut d3: MixHashMap<u64, u8> = MixHashMap::default();
    let key3 = |a: usize, b: usize, c: usize| -> u64 {
        (a as u64) | ((b as u64) << 21) | ((c as u64) << 42)
    };

    let mut add = |cols: &[ResidueColumn], sign: i32| {
        for col in cols {
            let c8 = mod_pos(sign * col.c8, 8) as u8;
            if c8 == 0 {
                continue;
            }
            let c2 = ((8u16 - ((2 * c8 as u16) & 7)) & 7) as u8;
            let c3 = ((4 * c8 as u16) & 7) as u8;
            let on = &col.on;
            let w = on.len();
            for x in 0..w {
                d1[on[x]] = (d1[on[x]] + c8) & 7;
                if c2 == 0 && c3 == 0 {
                    continue;
                }
                for y in (x + 1)..w {
                    let e = &mut d2[on[x] * r + on[y]];
                    *e = (*e + c2) & 7;
                    if c3 == 0 {
                        continue;
                    }
                    for z in (y + 1)..w {
                        let t = d3.entry(key3(on[x], on[y], on[z])).or_insert(0);
                        *t = (*t + c3) & 7;
                    }
                }
            }
        }
    };
    add(f_cols, 1);
    add(fp_cols, -1);

    let mut bad: Option<(Vec<usize>, usize, i32)> = None;
    let mut consider_bad = |desc: Vec<usize>, deg: usize, a: i32| {
        if bad.as_ref().is_none_or(|b| desc < b.0) {
            bad = Some((desc, deg, a));
        }
    };
    for i in 0..r {
        if (d1[i] & 1) != 0 {
            consider_bad(vec![i], 1, d1[i] as i32);
        }
    }
    for i in 0..r {
        for j in (i + 1)..r {
            let a = d2[i * r + j];
            if (a & 3) != 0 {
                consider_bad(vec![j, i], 2, a as i32);
            }
        }
    }
    for (&k, &v) in &d3 {
        if v != 0 {
            let a = (k & 0x1f_ffff) as usize;
            let b = ((k >> 21) & 0x1f_ffff) as usize;
            let c = (k >> 42) as usize;
            consider_bad(vec![c, b, a], 3, v as i32);
        }
    }
    if let Some((desc, deg, a)) = bad {
        let mut on = desc;
        on.reverse();
        return EvenResidue {
            ok: false,
            mono: Vec::new(),
            bad_deg: deg,
            bad_coeff: a,
            bad_on: on,
        };
    }

    let mut mono = Vec::new();
    for hi in 0..r {
        if d1[hi] != 0 {
            mono.push(EvenMonomial {
                hi,
                lo: None,
                a: d1[hi] as i32,
            });
        }
        for lo in 0..hi {
            let a = d2[lo * r + hi];
            if a != 0 {
                mono.push(EvenMonomial {
                    hi,
                    lo: Some(lo),
                    a: a as i32,
                });
            }
        }
    }
    EvenResidue {
        ok: true,
        mono,
        bad_deg: 0,
        bad_coeff: 0,
        bad_on: Vec::new(),
    }
}

// ============================================================================
// FastTODD (Vandaele, arXiv:2407.08695) — generic over u32 and wide Vec<u64>
// ============================================================================

trait ToddCol: Clone + Eq + std::hash::Hash {
    fn bit(&self, i: usize) -> bool;
    fn is_zero(&self) -> bool;
    fn zero_like(&self) -> Self;
    fn xor_into(&mut self, other: &Self);
    fn xor_val(&self, other: &Self) -> Self {
        let mut c = self.clone();
        c.xor_into(other);
        c
    }
    fn numeric_less(&self, other: &Self) -> bool;
}

impl ToddCol for u32 {
    #[inline]
    fn bit(&self, i: usize) -> bool {
        ((*self >> i) & 1) != 0
    }
    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }
    #[inline]
    fn zero_like(&self) -> Self {
        0
    }
    #[inline]
    fn xor_into(&mut self, other: &Self) {
        *self ^= *other;
    }
    #[inline]
    fn numeric_less(&self, other: &Self) -> bool {
        *self < *other
    }
}

impl ToddCol for Vec<u64> {
    #[inline]
    fn bit(&self, i: usize) -> bool {
        row_bit(self, i)
    }
    #[inline]
    fn is_zero(&self) -> bool {
        row_zero(self)
    }
    #[inline]
    fn zero_like(&self) -> Self {
        vec![0u64; self.len()]
    }
    #[inline]
    fn xor_into(&mut self, other: &Self) {
        row_xor(self, other);
    }
    #[inline]
    fn numeric_less(&self, other: &Self) -> bool {
        for i in (0..self.len()).rev() {
            if self[i] != other[i] {
                return self[i] < other[i];
            }
        }
        false
    }
}

#[inline]
fn todd_words(nbits: usize) -> usize {
    nbits / 64 + 1
}

#[inline]
fn pair_l(r: usize, a: usize, b: usize) -> usize {
    (r - 1) * r / 2 - a * (a + 1) / 2 + b
}

fn extend_column<C: ToddCol>(col: &C, r: usize, ext_words: usize) -> Vec<u64> {
    let mut e = vec![0u64; ext_words];
    let mut on = Vec::new();
    for q in 0..r {
        if col.bit(q) {
            row_flip(&mut e, q);
            on.push(q);
        }
    }
    for x in 1..on.len() {
        for y in 0..x {
            row_flip(&mut e, r + pair_l(r, on[x], on[y]));
        }
    }
    e
}

fn proper_cols<C: ToddCol>(table: Vec<C>) -> Vec<C> {
    let mut map: MixHashMap<C, usize> = MixHashMap::default();
    let mut keep = vec![true; table.len()];
    for (i, col) in table.iter().enumerate() {
        if col.is_zero() {
            keep[i] = false;
        } else if let Some(prev) = map.remove(col) {
            keep[prev] = false;
            keep[i] = false;
        } else {
            map.insert(col.clone(), i);
        }
    }
    table
        .into_iter()
        .enumerate()
        .filter_map(|(i, c)| if keep[i] { Some(c) } else { None })
        .collect()
}

fn to_remove_cols<C: ToddCol>(table: &[C]) -> Vec<usize> {
    let mut map: MixHashMap<&C, usize> = MixHashMap::default();
    let mut rm = Vec::new();
    for (i, col) in table.iter().enumerate() {
        if col.is_zero() {
            rm.push(i);
        } else if let Some(prev) = map.remove(col) {
            rm.push(prev);
            rm.push(i);
        } else {
            map.insert(col, i);
        }
    }
    rm
}

#[inline]
fn xor_row_pair(rows: &mut [Vec<u64>], dst: usize, src: usize) {
    debug_assert_ne!(dst, src);
    if dst < src {
        let (lo, hi) = rows.split_at_mut(src);
        row_xor(&mut lo[dst], &hi[0]);
    } else {
        let (lo, hi) = rows.split_at_mut(dst);
        row_xor(&mut hi[0], &lo[src]);
    }
}

fn todd_kernel(
    matrix: &mut [Vec<u64>],
    augmented: &mut [Vec<u64>],
    pivots: &mut [i32],
) -> Option<Vec<u64>> {
    let m = matrix.len();
    for i in 0..m {
        if pivots[i] >= 0 {
            continue;
        }
        for pr in 0..m {
            let pb = pivots[pr];
            if pb >= 0 && row_bit(&matrix[i], pb as usize) {
                xor_row_pair(matrix, i, pr);
                xor_row_pair(augmented, i, pr);
            }
        }
        if let Some(index) = row_first_bit(&matrix[i]) {
            for pr in 0..m {
                if pivots[pr] >= 0 && row_bit(&matrix[pr], index) {
                    xor_row_pair(matrix, pr, i);
                    xor_row_pair(augmented, pr, i);
                }
            }
            pivots[i] = index as i32;
        } else {
            return Some(augmented[i].clone());
        }
    }
    None
}

fn clear_column(
    i: usize,
    matrix: &mut [Vec<u64>],
    augmented: &mut [Vec<u64>],
    pivots: &mut [i32],
) {
    let val = pivots[i];
    if val < 0 {
        return;
    }
    pivots[i] = -1;
    if !row_bit(&augmented[i], i) {
        if let Some(j) = (0..matrix.len()).find(|&j| row_bit(&augmented[j], i)) {
            pivots[j] = val;
            matrix.swap(j, i);
            augmented.swap(j, i);
        }
    }
    for j in 0..matrix.len() {
        if j != i && row_bit(&augmented[j], i) {
            xor_row_pair(matrix, j, i);
            xor_row_pair(augmented, j, i);
        }
    }
}

fn tohpe<C: ToddCol>(
    mut table: Vec<C>,
    r: usize,
    ext_words: usize,
) -> (Vec<C>, Vec<Vec<u64>>, Vec<Vec<u64>>, Vec<i32>, bool) {
    let mut matrix: Vec<Vec<u64>> = table
        .iter()
        .map(|c| extend_column(c, r, ext_words))
        .collect();
    let mut pivots: Vec<i32> = vec![-1i32; table.len()];
    let mut augmented: Vec<Vec<u64>> = (0..table.len())
        .map(|i| {
            let mut a = vec![0u64; todd_words(table.len())];
            row_flip(&mut a, i);
            a
        })
        .collect();
    let mut finished_rref = false;

    loop {
        let Some(y) = todd_kernel(&mut matrix, &mut augmented, &mut pivots) else {
            finished_rref = true;
            break;
        };
        let mut score: MixHashMap<C, i32> = MixHashMap::default();
        let parity = (row_popcount(&y) & 1) == 1;
        for (i, ci) in table.iter().enumerate() {
            if (parity && !row_bit(&y, i)) || (!parity && row_bit(&y, i)) {
                score.insert(ci.clone(), 1);
            }
        }
        for (i, ci) in table.iter().enumerate() {
            if !row_bit(&y, i) {
                continue;
            }
            for (j, cj) in table.iter().enumerate() {
                if row_bit(&y, j) {
                    continue;
                }
                *score.entry(ci.xor_val(cj)).or_insert(0) += 2;
            }
        }
        let mut max_cost = 0i32;
        let mut best: Option<C> = None;
        for (col, sc) in score {
            if sc > max_cost
                || (sc == max_cost && best.as_ref().is_some_and(|b| col.numeric_less(b)))
            {
                max_cost = sc;
                best = Some(col);
            }
        }
        if max_cost <= 0 {
            break;
        }
        let z = best.unwrap();
        let mut to_update: Vec<bool> = (0..table.len()).map(|i| row_bit(&y, i)).collect();
        if parity {
            table.push(z.zero_like());
            matrix.push(vec![0u64; ext_words]);
            pivots.push(-1);
            let nw = todd_words(table.len());
            for a in &mut augmented {
                if a.len() < nw {
                    a.resize(nw, 0);
                }
            }
            let mut bv = vec![0u64; nw];
            row_flip(&mut bv, augmented.len());
            augmented.push(bv);
            to_update.push(true);
        }
        for i in 0..table.len() {
            if to_update[i] {
                table[i].xor_into(&z);
            }
        }
        let mut rm = to_remove_cols(&table);
        rm.sort_unstable_by(|a, b| b.cmp(a));
        for i in rm {
            clear_column(i, &mut matrix, &mut augmented, &mut pivots);
            let last = table.len() - 1;
            table.swap_remove(i);
            matrix.swap_remove(i);
            augmented.swap_remove(i);
            to_update.swap_remove(i);
            pivots.swap_remove(i);
            for a in &mut augmented {
                let bi = row_bit(a, i);
                let bl = row_bit(a, last);
                if bi != bl {
                    row_flip(a, i);
                }
                if bl {
                    row_flip(a, last);
                }
            }
        }
        let sz = todd_words(table.len());
        for a in &mut augmented {
            a.truncate(sz);
        }
        for i in 0..table.len() {
            if to_update[i] {
                clear_column(i, &mut matrix, &mut augmented, &mut pivots);
                matrix[i] = extend_column(&table[i], r, ext_words);
                let mut bv = vec![0u64; todd_words(table.len())];
                row_flip(&mut bv, i);
                augmented[i] = bv;
            }
        }
    }
    (table, matrix, augmented, pivots, finished_rref)
}

fn fast_todd_reduce_impl<C: ToddCol>(mut table: Vec<C>, nb_qubits: usize) -> Vec<C> {
    let r = nb_qubits;
    if r == 0 {
        return Vec::new();
    }
    let ext_bits = r + r * (r - 1) / 2;
    let ext_words = todd_words(ext_bits);
    table = proper_cols(table);

    let mut r_mat: Vec<Vec<u64>> = (0..(r + 1)).map(|_| vec![0u64; ext_words]).collect();
    let mut aug_r: Vec<Vec<u64>> = Vec::new();
    let mut piv_inv: Vec<i32> = vec![-1i32; ext_bits];
    let mut zon: Vec<usize> = Vec::with_capacity(r);

    loop {
        let (t, mut matrix, mut augmented, mut pivots, finished_rref) = tohpe(table, r, ext_words);
        table = t;
        if table.is_empty() {
            break;
        }
        let m = table.len();
        let aw = todd_words(m);
        if !finished_rref {
            let _ = todd_kernel(&mut matrix, &mut augmented, &mut pivots);
        }
        piv_inv.fill(-1);
        for (row, &bit) in pivots.iter().enumerate() {
            if bit >= 0 {
                piv_inv[bit as usize] = row as i32;
            }
        }
        let colmap: MixHashMap<&C, usize> = table.iter().enumerate().map(|(i, c)| (c, i)).collect();

        // Deduplicate `z = table[i] ^ table[j]` across all pairs, preserving first-seen order.
        let mut z_idx: MixHashMap<C, usize> = MixHashMap::default();
        let mut z_groups: Vec<(C, Vec<(usize, usize)>)> = Vec::new();
        for i in 0..m {
            for j in (i + 1)..m {
                let z = table[i].xor_val(&table[j]);
                if let Some(&gi) = z_idx.get(&z) {
                    z_groups[gi].1.push((i, j));
                } else {
                    let gi = z_groups.len();
                    z_idx.insert(z.clone(), gi);
                    z_groups.push((z, vec![(i, j)]));
                }
            }
        }

        if aug_r.len() != r + 1 {
            aug_r = (0..(r + 1)).map(|_| vec![0u64; aw]).collect();
        } else {
            for row in &mut aug_r {
                row.resize(aw, 0);
            }
        }

        let fold = |col: &mut [u64], acol: &mut [u64], e: usize| {
            row_flip(col, e);
            let pr = piv_inv[e];
            if pr >= 0 {
                let pru = pr as usize;
                row_xor(col, &matrix[pru]);
                row_xor(acol, &augmented[pru]);
            }
        };

        let mut max_score = 0i32;
        let mut best: Option<(C, Vec<u64>)> = None;

        for (z, pairs) in &z_groups {
            zon.clear();
            for q in 0..r {
                if z.bit(q) {
                    zon.push(q);
                }
            }
            for k in 0..r {
                let col = &mut r_mat[k];
                let acol = &mut aug_r[k];
                col.fill(0);
                acol.fill(0);
                for &q in &zon {
                    if q < k {
                        fold(col, acol, r + pair_l(r, k, q));
                    } else if q > k {
                        fold(col, acol, r + pair_l(r, q, k));
                    }
                }
            }
            {
                let col = &mut r_mat[r];
                let acol = &mut aug_r[r];
                col.fill(0);
                acol.fill(0);
                for x in 1..zon.len() {
                    for y in 0..x {
                        fold(col, acol, r + pair_l(r, zon[x], zon[y]));
                    }
                }
                for &q in &zon {
                    fold(col, acol, q);
                }
            }
            for k in 0..(r + 1) {
                if let Some(index) = row_first_bit(&r_mat[k]) {
                    for l in (k + 1)..(r + 1) {
                        if row_bit(&r_mat[l], index) {
                            xor_row_pair(&mut r_mat, l, k);
                            xor_row_pair(&mut aug_r, l, k);
                        }
                    }
                } else {
                    let y = &aug_r[k];
                    if pairs.iter().any(|&(i, j)| row_bit(y, i) ^ row_bit(y, j)) {
                        let mut sc = 0i32;
                        for (w, &bits) in y.iter().enumerate() {
                            let mut bm = bits;
                            let base = w << 6;
                            while bm != 0 {
                                let l = base + bm.trailing_zeros() as usize;
                                bm &= bm - 1;
                                if l < m {
                                    let cand = table[l].xor_val(z);
                                    if let Some(&idx) = colmap.get(&cand) {
                                        if !row_bit(y, idx) {
                                            sc += 2;
                                        }
                                    }
                                }
                            }
                        }
                        if (row_popcount(y) & 1) != 0 {
                            sc += if colmap.contains_key(z) { 1 } else { -1 };
                        }
                        if sc > max_score {
                            max_score = sc;
                            best = Some((z.clone(), y.clone()));
                        }
                    }
                }
            }
        }
        let Some((max_z, max_y)) = best else {
            break;
        };
        if max_score <= 0 {
            break;
        }
        for l in 0..m {
            if row_bit(&max_y, l) {
                table[l].xor_into(&max_z);
            }
        }
        if (row_popcount(&max_y) & 1) != 0 {
            table.push(max_z);
        }
        table = proper_cols(table);
    }
    proper_cols(table)
}

pub fn fast_todd_reduce_u32(table: Vec<u32>, nb_qubits: usize) -> Vec<u32> {
    assert!(nb_qubits <= 32, "fast_todd_reduce_u32: nb_qubits ({nb_qubits}) > 32");
    fast_todd_reduce_impl(table, nb_qubits)
}

pub fn fast_todd_reduce_wide(table: Vec<Vec<u64>>, nb_qubits: usize) -> Vec<Vec<u64>> {
    fast_todd_reduce_impl(table, nb_qubits)
}

// ============================================================================
// SparseInverseFrame & PauliRotationForm
// ============================================================================

#[derive(Debug, Clone)]
enum InvRow {
    Sparse(SparsePauli),
    Dense(Pauli),
}

impl InvRow {
    fn mul_into_dense(&self, acc: &mut Pauli) {
        match self {
            InvRow::Sparse(s) => s.mul_into_dense(acc),
            InvRow::Dense(d) => acc.mul_assign(d),
        }
    }
}

/// Incremental sparse/dense inverse Clifford frame computing `phi_C(Q) = C^{-1} Q C`.
struct SparseInverseFrame {
    n: usize,
    w: usize,
    rows: Vec<InvRow>, // 2*q = phi(X_q), 2*q + 1 = phi(Z_q)
    applied: usize,
}

impl SparseInverseFrame {
    fn new(n: usize) -> Self {
        Self {
            n,
            w: words_for(n),
            rows: Vec::new(),
            applied: 0,
        }
    }

    fn ensure_init(&mut self) {
        if !self.rows.is_empty() || self.n == 0 {
            return;
        }
        self.rows.reserve(2 * self.n);
        for q in 0..self.n {
            self.rows.push(InvRow::Sparse(SparsePauli {
                n: self.n,
                phase: 0,
                x: vec![q as u32],
                z: Vec::new(),
            }));
            self.rows.push(InvRow::Sparse(SparsePauli {
                n: self.n,
                phase: 0,
                x: Vec::new(),
                z: vec![q as u32],
            }));
        }
    }

    fn store_sparse(&self, s: SparsePauli) -> InvRow {
        if 4 * s.weight() > 16 * self.w {
            InvRow::Dense(s.to_dense())
        } else {
            InvRow::Sparse(s)
        }
    }

    fn store_dense(&self, d: Pauli) -> InvRow {
        let wt: usize = d
            .x
            .iter()
            .chain(d.z.iter())
            .map(|w| w.count_ones() as usize)
            .sum();
        if 4 * wt > 16 * self.w {
            InvRow::Dense(d)
        } else {
            InvRow::Sparse(SparsePauli::from_dense(&d))
        }
    }

    fn multiply_rows(&self, init_phase: u8, idxs: &[usize]) -> InvRow {
        let any_dense = idxs.iter().any(|&i| matches!(self.rows[i], InvRow::Dense(_)));
        if !any_dense {
            let mut acc = SparsePauli {
                n: self.n,
                phase: init_phase & 3,
                x: Vec::new(),
                z: Vec::new(),
            };
            for &i in idxs {
                if let InvRow::Sparse(ref s) = self.rows[i] {
                    acc = acc.multiply(s);
                }
            }
            self.store_sparse(acc)
        } else {
            let mut acc = Pauli::identity(self.n);
            acc.phase = init_phase & 3;
            for &i in idxs {
                self.rows[i].mul_into_dense(&mut acc);
            }
            self.store_dense(acc)
        }
    }

    fn append(&mut self, g: CliffGate) {
        let a = g.a;
        let b = g.b;
        let xa = 2 * a;
        let za = 2 * a + 1;
        let xb = 2 * b;
        let zb = 2 * b + 1;
        // phi_{C * g}(P) = phi_C(g^{-1} P g).
        match g.kind {
            GateKind::H => {
                self.rows.swap(xa, za);
            }
            GateKind::X => {
                // X Z X = -Z
                match &mut self.rows[za] {
                    InvRow::Sparse(s) => s.phase = (s.phase + 2) & 3,
                    InvRow::Dense(d) => d.phase = (d.phase + 2) & 3,
                }
            }
            GateKind::Z => {
                // Z X Z = -X
                match &mut self.rows[xa] {
                    InvRow::Sparse(s) => s.phase = (s.phase + 2) & 3,
                    InvRow::Dense(d) => d.phase = (d.phase + 2) & 3,
                }
            }
            GateKind::Y => {
                for idx in [xa, za] {
                    match &mut self.rows[idx] {
                        InvRow::Sparse(s) => s.phase = (s.phase + 2) & 3,
                        InvRow::Dense(d) => d.phase = (d.phase + 2) & 3,
                    }
                }
            }
            GateKind::S => {
                // S^\dagger X S = -Y = i^3 X Z
                let nxa = self.multiply_rows(3, &[xa, za]);
                self.rows[xa] = nxa;
            }
            GateKind::Sdg => {
                // S X S^\dagger = +Y = i X Z
                let nxa = self.multiply_rows(1, &[xa, za]);
                self.rows[xa] = nxa;
            }
            GateKind::CX => {
                // CX X_a CX = X_a X_b, CX Z_b CX = Z_a Z_b
                let nxa = self.multiply_rows(0, &[xa, xb]);
                let nzb = self.multiply_rows(0, &[za, zb]);
                self.rows[xa] = nxa;
                self.rows[zb] = nzb;
            }
            GateKind::CZ => {
                // CZ X_a CZ = X_a Z_b, CZ X_b CZ = X_b Z_a
                let nxa = self.multiply_rows(0, &[xa, zb]);
                let nxb = self.multiply_rows(0, &[za, xb]);
                self.rows[xa] = nxa;
                self.rows[xb] = nxb;
            }
            _ => panic!("SparseInverseFrame::append: non-Clifford gate {:?}", g.kind),
        }
    }

    fn sync(&mut self, cliffords: &[CliffGate]) {
        self.ensure_init();
        while self.applied < cliffords.len() {
            self.append(cliffords[self.applied]);
            self.applied += 1;
        }
    }

    fn image(&self, q: &Pauli) -> Pauli {
        let mut r = Pauli::identity(self.n);
        r.phase = q.phase & 3;
        for (w, (&xw, &zw)) in q.x.iter().zip(q.z.iter()).enumerate() {
            let mut m = xw | zw;
            while m != 0 {
                let qi = w * 64 + m.trailing_zeros() as usize;
                m &= m - 1;
                if q.xbit(qi) {
                    self.rows[2 * qi].mul_into_dense(&mut r);
                }
                if q.zbit(qi) {
                    self.rows[2 * qi + 1].mul_into_dense(&mut r);
                }
            }
        }
        r
    }
}

/// One rotation `exp(i * coeff * pi/8 * pauli)` (`coeff in 1..16`, `pauli` Hermitian rep with `phase in {0, 1}`).
#[derive(Debug, Clone)]
pub struct RotationEntry {
    pub pauli: Pauli,
    pub coeff: i32,
}

#[derive(Debug, Clone)]
pub struct PauliRotationForm {
    pub n: usize,
    pub terms: Vec<RotationEntry>,
    pub cliffords: Vec<CliffGate>,
    pub global_phase: C64,
    pub rejected: bool,
    pub reject_gate_index: Option<usize>,
    pub reject_reason: String,
    pub reject_terms: Vec<Pauli>,
}

fn fold_term(terms: &mut Vec<RotationEntry>, q_signed: &Pauli, c: i32) {
    let (q, sgn) = q_signed
        .split_hermitian_sign()
        .expect("fold_term: non-Hermitian Pauli");
    let cc = mod_pos(c * sgn as i32, 16);
    if cc == 0 {
        return;
    }
    let mut i = terms.len();
    while i > 0 {
        i -= 1;
        if terms[i].pauli.same_xz(&q) {
            let nc = mod_pos(terms[i].coeff + cc, 16);
            if nc == 0 {
                terms.remove(i);
            } else {
                terms[i].coeff = nc;
            }
            return;
        }
        if terms[i].pauli.commutes_with(&q) {
            continue;
        }
        terms.insert(i + 1, RotationEntry { pauli: q, coeff: cc });
        return;
    }
    terms.push(RotationEntry { pauli: q, coeff: cc });
}

/// Build the Pauli-rotation form `U = global_phase * C * T` of a deferred (Clifford + diagonal 3rd-level + CH) circuit.
pub fn build_pauli_rotation_form(circuit: &Circuit) -> PauliRotationForm {
    let n = circuit.n;
    let mut f = PauliRotationForm {
        n,
        terms: Vec::new(),
        cliffords: Vec::new(),
        global_phase: C64::ONE,
        rejected: false,
        reject_gate_index: None,
        reject_reason: String::new(),
        reject_terms: Vec::new(),
    };
    let mut frame = SparseInverseFrame::new(n);
    let e_i_pi8 = C64::polar(1.0, PI / 8.0);
    let e_mi_pi8 = C64::polar(1.0, -PI / 8.0);

    for ins in &circuit.stream {
        let InstrKind::Gate { gate, targets, .. } = ins else {
            continue;
        };
        let t0 = targets[0] as usize;
        let t1 = targets[1] as usize;
        let t2 = targets[2] as usize;
        match *gate {
            GateKind::X | GateKind::Y | GateKind::Z | GateKind::S | GateKind::Sdg | GateKind::H => {
                f.cliffords.push(CliffGate::g1(*gate, t0));
            }
            GateKind::CX | GateKind::CZ => {
                f.cliffords.push(CliffGate::g2(*gate, t0, t1));
            }
            GateKind::T => {
                f.global_phase = f.global_phase.mul(e_i_pi8);
                frame.sync(&f.cliffords);
                let p = frame.image(&Pauli::single(n, PauliBasis::Z, t0));
                fold_term(&mut f.terms, &p, -1);
            }
            GateKind::TDag => {
                f.global_phase = f.global_phase.mul(e_mi_pi8);
                frame.sync(&f.cliffords);
                let p = frame.image(&Pauli::single(n, PauliBasis::Z, t0));
                fold_term(&mut f.terms, &p, 1);
            }
            GateKind::CS | GateKind::CSDag => {
                let sgn = if *gate == GateKind::CS { 1 } else { -1 };
                f.global_phase = f.global_phase.mul(if sgn > 0 { e_i_pi8 } else { e_mi_pi8 });
                frame.sync(&f.cliffords);
                let (a, b) = (t0, t1);
                let za = Pauli::single(n, PauliBasis::Z, a);
                let zb = Pauli::single(n, PauliBasis::Z, b);
                let mut zab = Pauli::identity(n);
                zab.set_z(a);
                zab.set_z(b);
                fold_term(&mut f.terms, &frame.image(&za), -sgn);
                fold_term(&mut f.terms, &frame.image(&zb), -sgn);
                fold_term(&mut f.terms, &frame.image(&zab), sgn);
            }
            GateKind::CCZ => {
                f.global_phase = f.global_phase.mul(e_i_pi8);
                frame.sync(&f.cliffords);
                let (a, b, c) = (t0, t1, t2);
                let zstr = |qs: &[usize]| -> Pauli {
                    let mut p = Pauli::identity(n);
                    for &q in qs {
                        p.set_z(q);
                    }
                    p
                };
                let gens = [
                    (zstr(&[a]), -1),
                    (zstr(&[b]), -1),
                    (zstr(&[c]), -1),
                    (zstr(&[a, b]), 1),
                    (zstr(&[a, c]), 1),
                    (zstr(&[b, c]), 1),
                    (zstr(&[a, b, c]), -1),
                ];
                for (gp, coeff) in &gens {
                    fold_term(&mut f.terms, &frame.image(gp), *coeff);
                }
            }
            GateKind::CH => {
                let (c, tgt) = (t0, t1);
                let yt = Pauli::single(n, PauliBasis::Y, tgt);
                frame.sync(&f.cliffords);
                fold_term(&mut f.terms, &frame.image(&yt), 1);
                f.cliffords.push(CliffGate::g2(GateKind::CZ, c, tgt));
                frame.sync(&f.cliffords);
                fold_term(&mut f.terms, &frame.image(&yt), -1);
            }
        }
    }

    // Commutation check on odd axes after conceptually settling even entries rightward.
    let mut work: Vec<(Pauli, i32)> = f.terms.iter().map(|e| (e.pauli.clone(), e.coeff)).collect();
    loop {
        let Some(pos) = work.iter().position(|(_, c)| (c & 1) == 0) else {
            break;
        };
        let (e_pauli, c) = work.remove(pos);
        let t_odd = ((c / 2) & 1) != 0;
        if t_odd {
            for (rp, _) in &mut work[pos..] {
                if !e_pauli.commutes_with(rp) {
                    let mut prod = e_pauli.multiply(rp);
                    prod.phase = 0;
                    *rp = prod;
                }
            }
        }
    }
    'outer: for i in 0..work.len() {
        for j in (i + 1)..work.len() {
            if !work[i].0.commutes_with(&work[j].0) {
                f.rejected = true;
                f.reject_gate_index = None;
                f.reject_reason = format!(
                    "non-commuting magic: {} and {} anticommute",
                    work[i].0.to_label(false),
                    work[j].0.to_label(false)
                );
                f.reject_terms = vec![work[i].0.clone(), work[j].0.clone()];
                break 'outer;
            }
        }
    }
    f
}

// ============================================================================
// Commuting Layer Diagonalization (ker(X) Z-Lagrangian completion + sparse disentangle)
// ============================================================================

#[derive(Debug, Clone)]
pub struct ZTerm {
    pub zstring: Pauli,
    pub coeff: i32,
}

#[derive(Debug, Clone)]
pub struct DiagResult {
    pub cprime: Vec<CliffGate>,
    pub tz: Vec<ZTerm>,
}

/// Complete an independent commuting Pauli set `gens` to a Lagrangian of size `n` via
/// `L = V + (Z cap V^perp)` (minimizes X-rank / free variables).
pub fn complete_lagrangian_z(gens: &[Pauli], n: usize) -> Result<Vec<SparsePauli>> {
    let r = gens.len();
    let wn = words_for(n);
    let rw = wn + words_for(r);
    let mut l_out: Vec<SparsePauli> = Vec::with_capacity(n);
    for g in gens {
        l_out.push(SparsePauli::from_dense(g));
    }

    let mut mat = vec![vec![0u64; rw]; r];
    for k in 0..r {
        mat[k][..wn].copy_from_slice(&gens[k].x[..wn]);
        mat[k][wn + (k >> 6)] |= 1u64 << (k & 63);
    }
    let mut piv = Vec::new();
    let mut rank = 0usize;
    for col in 0..n {
        if rank == r {
            break;
        }
        let Some(sel) = (rank..r).find(|&i| row_bit(&mat[i], col)) else {
            continue;
        };
        mat.swap(rank, sel);
        let prow = mat[rank].clone();
        for i in 0..r {
            if i != rank && row_bit(&mat[i], col) {
                row_xor(&mut mat[i], &prow);
            }
        }
        piv.push(col);
        rank += 1;
    }

    let mut is_piv = vec![false; n];
    for &c in &piv {
        is_piv[c] = true;
    }

    let mut dep: Vec<Vec<u64>> = Vec::with_capacity(r - rank);
    for i in rank..r {
        let mut z = vec![0u64; wn];
        for k in 0..r {
            if ((mat[i][wn + (k >> 6)] >> (k & 63)) & 1) != 0 {
                row_xor(&mut z, &gens[k].z);
            }
        }
        for &c in &piv {
            z[c >> 6] &= !(1u64 << (c & 63));
        }
        dep.push(z);
    }

    let mut dropped = vec![false; n];
    let mut drank = 0usize;
    for col in 0..n {
        if drank == dep.len() {
            break;
        }
        if is_piv[col] {
            continue;
        }
        let Some(sel) = (drank..dep.len()).find(|&i| row_bit(&dep[i], col)) else {
            continue;
        };
        dep.swap(drank, sel);
        let prow = dep[drank].clone();
        for i in 0..dep.len() {
            if i != drank && row_bit(&dep[i], col) {
                row_xor(&mut dep[i], &prow);
            }
        }
        dropped[col] = true;
        drank += 1;
    }
    if drank != dep.len() {
        return Err(XtimError::Internal(
            "complete_lagrangian_z: dependent pure-Z combinations".into(),
        ));
    }

    for f in 0..n {
        if is_piv[f] || dropped[f] {
            continue;
        }
        let mut zs: Vec<u32> = Vec::new();
        for i in 0..rank {
            if row_bit(&mat[i], f) {
                zs.push(piv[i] as u32);
            }
        }
        zs.push(f as u32);
        zs.sort_unstable();
        l_out.push(SparsePauli {
            n,
            phase: 0,
            x: Vec::new(),
            z: zs,
        });
    }
    if l_out.len() != n {
        return Err(XtimError::Internal(format!(
            "complete_lagrangian_z: got {} generators for {n} qubits",
            l_out.len()
        )));
    }
    Ok(l_out)
}

/// Simultaneously diagonalize a mutually commuting Pauli rotation layer using `ker(X)` Z completion.
pub fn diagonalize_commuting_layer(terms: &[RotationEntry], n: usize) -> Result<DiagResult> {
    // 1. Maximal independent subset over 2n-bit symplectic vectors.
    let wn = words_for(n);
    let mut basis_rows: Vec<Vec<u64>> = Vec::new();
    let mut basis_lead: Vec<usize> = Vec::new();
    let mut gens: Vec<Pauli> = Vec::new();

    for entry in terms {
        let mut v = vec![0u64; 2 * wn];
        v[..wn].copy_from_slice(&entry.pauli.x[..wn]);
        v[wn..2 * wn].copy_from_slice(&entry.pauli.z[..wn]);
        for i in 0..basis_rows.len() {
            if row_bit(&v, basis_lead[i]) {
                row_xor(&mut v, &basis_rows[i]);
            }
        }
        if let Some(p) = row_first_bit(&v) {
            for r in &mut basis_rows {
                if row_bit(r, p) {
                    row_xor(r, &v);
                }
            }
            basis_rows.push(v);
            basis_lead.push(p);
            gens.push(entry.pauli.clone());
        }
    }

    // 2. Complete to Lagrangian and disentangle via sparse disentangler.
    let lag = complete_lagrangian_z(&gens, n)?;
    let g_gates = disentangle_generators_sparse(lag)?;
    let cprime = dagger_cliff_list(&g_gates);

    // 3. Conjugate each term forward through G -> pure-Z string + sign-folded coeff.
    let mut tz = Vec::with_capacity(terms.len());
    for entry in terms {
        let mut d = entry.pauli.clone();
        for &g in &g_gates {
            d.conj_clifford(g.kind, g.a, g.b);
        }
        if !row_zero(&d.x) {
            return Err(XtimError::Internal(
                "diagonalize_commuting_layer: residual X after diagonalization".into(),
            ));
        }
        let mut coeff = entry.coeff;
        if d.phase == 2 {
            coeff = mod_pos(-coeff, 16);
            d.phase = 0;
        }
        if d.phase != 0 {
            return Err(XtimError::Internal(
                "diagonalize_commuting_layer: non-real pure-Z phase".into(),
            ));
        }
        tz.push(ZTerm { zstring: d, coeff });
    }

    Ok(DiagResult { cprime, tz })
}

/// Settle even-coefficient (Clifford) entries out of `f.terms` into `f.cliffords`, sign-exactly.
/// Uses direct O(wt(P)) single-Pauli diagonalization and batches prepended Clifford chunks once.
pub fn settle_even_entries(f: &mut PauliRotationForm) -> Result<()> {
    let mut prepend_chunks: Vec<Vec<CliffGate>> = Vec::new();
    let mut prepend_len = 0usize;
    let mut p = f.terms.len();
    while p > 0 {
        p -= 1;
        if (f.terms[p].coeff & 1) != 0 {
            continue;
        }
        let e_pauli = f.terms[p].pauli.clone();
        let c = f.terms[p].coeff;
        let tm = (c / 2) & 3;
        for e in &mut f.terms[(p + 1)..] {
            if e_pauli.commutes_with(&e.pauli) || tm == 0 {
                continue;
            }
            if tm == 2 {
                e.coeff = mod_pos(-e.coeff, 16);
                continue;
            }
            let mut prod = e_pauli.multiply(&e.pauli);
            prod.phase = (prod.phase + if tm == 1 { 3 } else { 1 }) & 3;
            let (q, sgn) = prod
                .split_hermitian_sign()
                .ok_or_else(|| XtimError::Internal("settle_even_entries: non-Hermitian product".into()))?;
            e.pauli = q;
            e.coeff = mod_pos(e.coeff * sgn as i32, 16);
        }

        // Direct O(wt(P)) single-Pauli diagonalization: map X->Z via H and Y->Z via Sdg+H.
        let mut d = e_pauli;
        let mut g_gates: Vec<CliffGate> = Vec::new();
        let mut qs: Vec<usize> = Vec::new();
        for w in 0..d.x.len() {
            let mut m = d.x[w] | d.z[w];
            let base = w << 6;
            while m != 0 {
                let q = base + m.trailing_zeros() as usize;
                m &= m - 1;
                let xb = d.xbit(q);
                let zb = d.zbit(q);
                if xb && zb {
                    g_gates.push(CliffGate::g1(GateKind::Sdg, q));
                    d.conj_sdg(q);
                    g_gates.push(CliffGate::g1(GateKind::H, q));
                    d.conj_h(q);
                } else if xb {
                    g_gates.push(CliffGate::g1(GateKind::H, q));
                    d.conj_h(q);
                }
                qs.push(q);
            }
        }
        debug_assert!(row_zero(&d.x));
        let cd = if d.phase == 2 {
            mod_pos(-c, 16)
        } else if d.phase == 0 {
            mod_pos(c, 16)
        } else {
            return Err(XtimError::Internal(
                "settle_even_entries: non-real pure-Z phase".into(),
            ));
        };

        let cprime = dagger_cliff_list(&g_gates);
        let mut g = g_gates;
        if !qs.is_empty() && cd != 0 {
            let last = *qs.last().unwrap();
            for &q in &qs[..qs.len() - 1] {
                g.push(CliffGate::g2(GateKind::CX, q, last));
            }
            let td = (cd / 2) & 3;
            if td == 1 {
                g.push(CliffGate::g1(GateKind::Sdg, last));
            } else if td == 2 {
                g.push(CliffGate::g1(GateKind::Z, last));
            } else if td == 3 {
                g.push(CliffGate::g1(GateKind::S, last));
            }
            for &q in &qs[..qs.len() - 1] {
                g.push(CliffGate::g2(GateKind::CX, q, last));
            }
            f.global_phase = f.global_phase.mul(C64::polar(1.0, PI / 4.0 * (cd / 2) as f64));
        } else if qs.is_empty() {
            f.global_phase = f.global_phase.mul(C64::polar(1.0, PI / 8.0 * cd as f64));
        }
        g.extend_from_slice(&cprime);
        prepend_len += g.len();
        prepend_chunks.push(g);
        f.terms.remove(p);
    }
    if !prepend_chunks.is_empty() {
        let old = std::mem::take(&mut f.cliffords);
        let mut combined = Vec::with_capacity(prepend_len + old.len());
        for chunk in prepend_chunks.into_iter().rev() {
            combined.extend(chunk);
        }
        combined.extend(old);
        f.cliffords = combined;
    }
    Ok(())
}

// ============================================================================
// ParityForm (zero bare state, zero AffineState)
// ============================================================================

#[derive(Debug, Clone)]
pub struct ParityForm {
    pub rejected: bool,
    pub reject_gate_index: Option<usize>,
    pub reject_reason: String,
    pub reject_terms: Vec<Pauli>,
    pub cprime_dagger: Vec<CliffGate>,
    pub output_clifford: Vec<CliffGate>,
    pub support: AffineSupport,
    pub columns: Vec<Vec<u64>>,
    pub coeffs: Vec<i32>,
    pub global_phase_mult8: i32,
    pub global_phase: C64,
    /// Precomputed stabilizer generators `C'^\dagger Z_q C'` of `|psi> = C'^\dagger |0...0>`.
    pub(crate) psi_z_gens: Vec<Pauli>,
}

fn fast_todd_reduce_columns(
    d: usize,
    columns: &mut Vec<Vec<u64>>,
    coeffs: &mut Vec<i32>,
) -> Result<()> {
    let dw = words_for(d).max(1);
    if d == 0 || columns.is_empty() {
        return Ok(());
    }
    let mut comb: BTreeMap<Vec<u64>, i32> = BTreeMap::new();
    for (k, col) in columns.iter().enumerate() {
        let mut c = col.clone();
        if c.len() < dw {
            c.resize(dw, 0);
        }
        *comb.entry(c).or_insert(0) += coeffs[k];
    }
    let mut proj_sys = Projector::new(dw);
    let mut magic_coeff: BTreeMap<Vec<u64>, i32> = BTreeMap::new();
    for (col, &sum_c) in &comb {
        let c = mod_pos(sum_c, 16);
        if c == 0 || c == 8 || (c & 1) == 0 || row_zero(col) {
            continue;
        }
        proj_sys.extend(col.clone());
        magic_coeff.insert(col.clone(), c);
    }
    let r = proj_sys.rank();
    if r == 0 {
        return Ok(());
    }

    let mut f_cols = Vec::with_capacity(magic_coeff.len());
    let mut fp_cols = Vec::new();
    if r <= 30 {
        let mut proj = Vec::with_capacity(magic_coeff.len());
        for col in magic_coeff.keys() {
            proj.push(proj_sys.project_u32(col.clone())?);
        }
        let red = fast_todd_reduce_u32(proj.clone(), r);
        let on_of = |m: u32| -> Vec<usize> {
            (0..r).filter(|&i| ((m >> i) & 1) != 0).collect()
        };
        for ((_, &c), &pm) in magic_coeff.iter().zip(proj.iter()) {
            f_cols.push(ResidueColumn {
                on: on_of(pm),
                c8: -c,
            });
        }
        for m in red {
            if m != 0 {
                fp_cols.push(ResidueColumn {
                    on: on_of(m),
                    c8: 1,
                });
            }
        }
    } else {
        let mut proj = Vec::with_capacity(magic_coeff.len());
        for col in magic_coeff.keys() {
            proj.push(proj_sys.project_wide(col.clone())?);
        }
        let red = fast_todd_reduce_wide(proj.clone(), r);
        let on_of = |m: &[u64]| -> Vec<usize> {
            (0..r).filter(|&i| row_bit(m, i)).collect()
        };
        for ((_, &c), pm) in magic_coeff.iter().zip(proj.iter()) {
            f_cols.push(ResidueColumn {
                on: on_of(pm),
                c8: -c,
            });
        }
        for m in red {
            let on = on_of(&m);
            if !on.is_empty() {
                fp_cols.push(ResidueColumn { on, c8: 1 });
            }
        }
    }

    let g = even_residue_symbolic(r, &f_cols, &fp_cols);
    if !g.ok {
        return Err(XtimError::Internal(format!(
            "fast_todd_reduce_columns: recovered residue g is not even-graded (deg={}, coeff={})",
            g.bad_deg, g.bad_coeff
        )));
    }

    let mut new_cols = Vec::new();
    let mut new_coeffs = Vec::new();
    for m in &fp_cols {
        let dir = proj_sys.reconstruct_bits(&m.on);
        if !row_zero(&dir) {
            new_cols.push(dir);
            new_coeffs.push(7);
        }
    }
    let mut emit_even = |on: &[usize], a8: i32| {
        let a8 = mod_pos(a8, 8);
        if a8 == 0 {
            return;
        }
        let c16 = mod_pos(8 - a8, 8);
        let dir = proj_sys.reconstruct_bits(on);
        if !row_zero(&dir) {
            new_cols.push(dir);
            new_coeffs.push(c16);
        }
    };
    for mo in &g.mono {
        match mo.lo {
            None => emit_even(&[mo.hi], mo.a),
            Some(lo) => {
                emit_even(&[lo], 2);
                emit_even(&[mo.hi], 2);
                emit_even(&[lo, mo.hi], 6);
            }
        }
    }
    for (col, &sum_c) in &comb {
        let c = mod_pos(sum_c, 16);
        if c == 0 {
            continue;
        }
        if (c & 1) == 1 && !row_zero(col) && c != 8 {
            continue;
        }
        new_cols.push(col.clone());
        new_coeffs.push(c);
    }
    *columns = new_cols;
    *coeffs = new_coeffs;
    Ok(())
}

/// Build the reduced parity form of a deferred circuit (no bare state, no `AffineState`).
pub fn build_parity_form(deferred: &Circuit) -> Result<ParityForm> {
    let n = deferred.n;
    let empty_support = AffineSupport {
        n,
        d: 0,
        basis: Vec::new(),
        pivots: Vec::new(),
        b: vec![0u64; words_for(n)],
    };

    let mut f = build_pauli_rotation_form(deferred);
    if f.rejected {
        return Ok(ParityForm {
            rejected: true,
            reject_gate_index: f.reject_gate_index,
            reject_reason: f.reject_reason,
            reject_terms: f.reject_terms,
            cprime_dagger: Vec::new(),
            output_clifford: Vec::new(),
            support: empty_support,
            columns: Vec::new(),
            coeffs: Vec::new(),
            global_phase_mult8: 0,
            global_phase: C64::ONE,
            psi_z_gens: Vec::new(),
        });
    }

    // Even-Clifford ladder settle guard (one pass if any pair in f.terms anticommutes).
    let mut settled = false;
    loop {
        let mut bad_pair = false;
        'chk: for i in 0..f.terms.len() {
            for j in (i + 1)..f.terms.len() {
                if !f.terms[i].pauli.commutes_with(&f.terms[j].pauli) {
                    bad_pair = true;
                    break 'chk;
                }
            }
        }
        if !bad_pair {
            break;
        }
        if !settled {
            settle_even_entries(&mut f)?;
            settled = true;
        } else {
            return Ok(ParityForm {
                rejected: true,
                reject_gate_index: None,
                reject_reason: "rotation-form terms anticommute (even-Clifford ladder gap)".into(),
                reject_terms: Vec::new(),
                cprime_dagger: Vec::new(),
                output_clifford: Vec::new(),
                support: empty_support,
                columns: Vec::new(),
                coeffs: Vec::new(),
                global_phase_mult8: 0,
                global_phase: C64::ONE,
                psi_z_gens: Vec::new(),
            });
        }
    }

    let diag = if f.terms.is_empty() {
        DiagResult {
            cprime: Vec::new(),
            tz: Vec::new(),
        }
    } else {
        diagonalize_commuting_layer(&f.terms, n)?
    };
    let cprime_dagger = dagger_cliff_list(&diag.cprime);

    // Build |psi> = C'^\dagger |0...0> stabilizers directly (Z-rows only, skipping X-rows and
    // skipping affine_support RREF altogether when C'^\dagger is identity).
    let mut psi_z_gens: Vec<Pauli> = (0..n).map(|q| Pauli::single(n, PauliBasis::Z, q)).collect();
    let support = if cprime_dagger.is_empty() {
        empty_support
    } else {
        for &g in &cprime_dagger {
            for r in &mut psi_z_gens {
                r.conj_clifford(g.kind, g.a, g.b);
            }
        }
        CliffordTableau::affine_support_from_z_rows(n, &psi_z_gens)
    };

    let mut columns = Vec::new();
    let mut coeffs = Vec::new();
    let mut gphase = 0i32;
    for zt in &diag.tz {
        let (col, cbit) = support.restrict_z(&zt.zstring);
        let contrib = if cbit { -zt.coeff } else { zt.coeff };
        if row_zero(&col) {
            gphase = mod_pos(gphase + contrib, 16);
        } else {
            columns.push(col);
            coeffs.push(mod_pos(contrib, 16));
        }
    }

    fast_todd_reduce_columns(support.d, &mut columns, &mut coeffs)?;

    let mut output_clifford = diag.cprime;
    output_clifford.extend_from_slice(&f.cliffords);

    Ok(ParityForm {
        rejected: false,
        reject_gate_index: None,
        reject_reason: String::new(),
        reject_terms: Vec::new(),
        cprime_dagger,
        output_clifford,
        support,
        columns,
        coeffs,
        global_phase_mult8: gphase,
        global_phase: f.global_phase,
        psi_z_gens,
    })
}
