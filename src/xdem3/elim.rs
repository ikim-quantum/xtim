//! `SparseElim`: sequential sparse outcome-law engine with packed nonzero row windows.
//!
//! The outcome law of a composite `(flips, eta)` is `y = flips + Hi + Img^T s + h`: `Hi` is the
//! XOR of the images of the axes with `eta in {2, 3}`, `s` is uniform on the span of the odd
//! axes' gauge vectors and `h` is fixed by `phi.h = wt(g)/2 + eps.g (mod 2)` for every outcome
//! functional `phi` whose odd-axis pattern `g` has zero gauge sum. Outcome bits are decided one
//! column at a time: a column whose gauge vector is independent of the earlier ones is a free
//! coin (or takes a forced value), every other column follows from the earlier ones.
//!
//! Phase bookkeeping lives in the dual gauge space. Every axis image is a linear function of its
//! gauge vector (`ker K^T <= ker I^T`, §5.1), so each outcome column `j` has a dual vector
//! `lambda_j` with `img_a[j] = <lambda_j, K_a>` for all axes. For a combination `c` of dual
//! vectors, the odd-axis pattern is `g(c) = {a odd : <K_a, c> = 1}`, its gauge sum is
//! `M c` with `M = sum_odd K_a K_a^T`, and
//!
//! ```text
//! Q(c)       = wt(g(c)) mod 4,       E(c) = eps . g(c)   (linear in c)
//! Q(c1 + c2) = Q(c1) + Q(c2) + 2 <c1, M c2>   (mod 4)
//! ```
//!
//! An echelon row therefore stores `(M c, c, Q(c), E(c))`: the gauge vector `M c` it is pivoted
//! on, the dual combination `c`, and two scalars. Nothing scales with the number of odd axes.
//!
//! The gauge space is re-coordinatized so that the dual vectors are unit vectors (see
//! [`AxisIndex::build`]): the gauge vector of an axis becomes essentially its image, and the
//! elimination is a symmetric elimination of the Gram matrix of the odd axes in column order.
//! Rows are stored as packed word windows: a local gauge window starting at the pivot word, an
//! optional dense "hub" tail for the few coordinates shared by many columns, and the part of
//! the dual combination at or above the pivot word (the part below is provably never read
//! again). Memory and row traffic follow the nonzero extent only.
//!
//! Shared by the sparse sampler (batch `load`), `CausalShotV3` and scoring (incremental
//! `set_eta`).

use super::{Csr, FactoredXdem, NONE};
use crate::bits::words_for;
use crate::error::{Result, XtimError};
use crate::rng;

/// Source of sparse axis data for the elimination (model axes, optionally extended by
/// virtual axes such as the `K` strings of `Optimal` scoring).
pub trait AxisSrc {
    fn img(&self, a: usize) -> &[u32];
    fn k(&self, a: usize) -> &[(u32, u64)];
    fn sign(&self, a: usize) -> bool;
    /// Dual vector of outcome column `j` as `(word, mask)` pairs: `img_a[j] = <lam(j), k(a)>`.
    fn lam(&self, j: usize) -> &[(u32, u64)];
    /// One extra dual bit of column `j` (virtual gauge bits of extended axis sets).
    #[inline(always)]
    fn lam_extra(&self, _j: usize) -> Option<usize> {
        None
    }
    /// False when the axes violate `ker K^T <= ker I^T` (no dual vectors exist).
    fn lam_ok(&self) -> bool;
}

/// Sparse resolved views of the axes, built once per model.
#[derive(Clone, Debug, Default)]
pub struct AxisIndex {
    pub d: usize,
    pub o: usize,
    pub r: usize,
    /// Resolved image columns of every axis (derived axes expanded), ascending.
    pub img: Csr,
    /// Lowest image column (`NONE` when the image is empty).
    pub min_col: Vec<u32>,
    /// Gauge vector of each axis as `(word, mask)` pairs in outcome-adapted gauge coordinates
    /// (see [`AxisIndex::build`]).
    pub k_off: Vec<u32>,
    pub k_words: Vec<(u32, u64)>,
    pub sign: Vec<u8>,
    /// Words per gauge vector.
    pub aw: usize,
    /// Coordinate change: original gauge id -> adapted coordinates it toggles.
    pub gmap: Csr,
    /// First word of the hub tail: coordinates shared by many columns (observable columns and
    /// the completing raw bits) are numbered last and kept as one dense block per row.
    pub hub: usize,
    /// Dual vectors `lambda_j` of the outcome columns, `(word, mask)` pairs in the adapted
    /// coordinates (a single bit for every column of the independent set).
    pub lam_off: Vec<u32>,
    pub lam_words: Vec<(u32, u64)>,
    /// False when some axis image is not a linear function of the gauge vectors.
    pub lam_ok: bool,
}

impl AxisSrc for AxisIndex {
    #[inline(always)]
    fn img(&self, a: usize) -> &[u32] {
        self.img.row(a)
    }
    #[inline(always)]
    fn k(&self, a: usize) -> &[(u32, u64)] {
        &self.k_words[self.k_off[a] as usize..self.k_off[a + 1] as usize]
    }
    #[inline(always)]
    fn sign(&self, a: usize) -> bool {
        self.sign[a] != 0
    }
    #[inline(always)]
    fn lam(&self, j: usize) -> &[(u32, u64)] {
        &self.lam_words[self.lam_off[j] as usize..self.lam_off[j + 1] as usize]
    }
    #[inline(always)]
    fn lam_ok(&self) -> bool {
        self.lam_ok
    }
}

/// Largest hub tail (in coordinates) kept as a dense block per row.
const HUB_MAX_BITS: usize = 4096;

/// Per-thread diagnostic tuning of the outcome-law engines. Results never depend on it (every
/// setting samples the same law with the same coins); tests use it to exercise every layout on
/// small models.
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// Hub tails larger than this are not used (`0`: number every coordinate by first use).
    pub hub_max_bits: usize,
    /// Use `SparseElim` in the factored sampler even when a dense kernel applies.
    pub force_elim: bool,
}

impl Default for Tuning {
    fn default() -> Self {
        Tuning { hub_max_bits: HUB_MAX_BITS, force_elim: false }
    }
}

thread_local! {
    static TUNING: std::cell::Cell<Tuning> =
        const { std::cell::Cell::new(Tuning { hub_max_bits: HUB_MAX_BITS, force_elim: false }) };
}

/// Current tuning of this thread.
pub fn tuning() -> Tuning {
    TUNING.with(|t| t.get())
}

/// Run `f` with the tuning `t` on this thread (models and samplers built inside pick it up).
pub fn with_tuning<R>(t: Tuning, f: impl FnOnce() -> R) -> R {
    struct Restore(Tuning);
    impl Drop for Restore {
        fn drop(&mut self) {
            TUNING.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(TUNING.with(|c| c.replace(t)));
    f()
}

/// Dual vectors of the outcome columns: a pivot-reduced echelon basis `E_i = (K, img)` of the
/// primitive axes gives `img_a = sum_i K_a[p_i] E_i^img`, i.e. `lambda_j = {p_i : j in E_i^img}`.
/// Returns `(per-column sorted gauge bits, ok)`.
fn dual_vectors(f: &FactoredXdem, ax: &super::Axes, perm: &[u32], n: usize) -> (Vec<Vec<u32>>, bool) {
    use super::xor_sorted_into;
    let mut piv: Vec<u32> = vec![NONE; f.r];
    let mut basis: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
    let mut ok = true;
    let (mut k, mut img, mut tmp): (Vec<u32>, Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new(), Vec::new());
    for a in 0..f.num_axes() {
        if f.is_derived(a) {
            continue;
        }
        k.clear();
        k.extend(ax.g.row(a).iter().map(|&g| perm[g as usize]));
        k.sort_unstable();
        img.clear();
        img.extend_from_slice(ax.img.row(a));
        while let Some(&p) = k.first() {
            let b = piv[p as usize];
            if b == NONE {
                break;
            }
            let (bk, bi) = &basis[b as usize];
            tmp.clear();
            xor_sorted_into(&k, bk, &mut tmp);
            std::mem::swap(&mut k, &mut tmp);
            tmp.clear();
            xor_sorted_into(&img, bi, &mut tmp);
            std::mem::swap(&mut img, &mut tmp);
        }
        match k.first() {
            Some(&p) => {
                piv[p as usize] = basis.len() as u32;
                basis.push((k.clone(), img.clone()));
            }
            None => ok &= img.is_empty(),
        }
    }
    // Pivot-reduce: highest pivots first, so every row used for back-substitution is final.
    let mut order: Vec<u32> = (0..f.r as u32).filter(|&p| piv[p as usize] != NONE).collect();
    order.reverse();
    for &p in &order {
        let b = piv[p as usize] as usize;
        let (mut bk, mut bi) = std::mem::take(&mut basis[b]);
        let mut pos = 1usize;
        while pos < bk.len() {
            let q = bk[pos];
            let o = piv[q as usize];
            if o == NONE {
                pos += 1;
                continue;
            }
            let (ok_, oi) = &basis[o as usize];
            tmp.clear();
            xor_sorted_into(&bk, ok_, &mut tmp);
            std::mem::swap(&mut bk, &mut tmp);
            tmp.clear();
            xor_sorted_into(&bi, oi, &mut tmp);
            std::mem::swap(&mut bi, &mut tmp);
            // `q` is gone and nothing below it changed: continue at the same position.
        }
        basis[b] = (bk, bi);
    }
    let mut lam: Vec<Vec<u32>> = vec![Vec::new(); n];
    for p in 0..f.r as u32 {
        let b = piv[p as usize];
        if b != NONE {
            for &j in &basis[b as usize].1 {
                lam[j as usize].push(p);
            }
        }
    }
    (lam, ok)
}

fn pack_bits(bits: &[u32], out: &mut Vec<(u32, u64)>) {
    let mut i = 0usize;
    while i < bits.len() {
        let w = bits[i] >> 6;
        let mut m = 0u64;
        while i < bits.len() && bits[i] >> 6 == w {
            m |= 1u64 << (bits[i] & 63);
            i += 1;
        }
        out.push((w, m));
    }
}

impl AxisIndex {
    /// Resolve the axes and move the gauge space to outcome-adapted coordinates.
    ///
    /// The dual vectors `lambda_j` of the outcome columns are very sparse while the raw gauge
    /// vectors are not, so the gauge space is re-coordinatized by the functionals
    /// `{lambda_j : j in J} + {e_i : i in C}`: `J` is a maximal set of columns with independent
    /// dual vectors (greedy in column order) and `C` are the raw gauge coordinates completing
    /// them to a basis. In these coordinates the gauge vector of an axis is its image restricted
    /// to `J` plus its raw gauge bits in `C`, and every column of `J` has a unit dual vector.
    /// Detector coordinates keep the column order, so a row is pivoted close to the column that
    /// created it. Observable columns and the completing raw bits are shared by many columns:
    /// they are numbered last (the "hub" tail), which keeps them from becoming early pivots
    /// that every later column would have to eliminate. When the hub would be large, all
    /// coordinates are instead numbered by the first outcome column that can involve them.
    pub fn build(f: &FactoredXdem) -> Self {
        use super::xor_sorted_into;
        let ax = f.resolve_axes();
        let a_cnt = f.num_axes();
        let n = f.d + f.o;
        let r = f.r;
        let min_col: Vec<u32> = (0..a_cnt).map(|a| ax.img.row(a).first().copied().unwrap_or(NONE)).collect();
        // Raw gauge bits ordered by the first outcome column that can involve them.
        let mut first = vec![u32::MAX; r];
        for a in 0..a_cnt {
            let c = min_col[a];
            for &g in ax.g.row(a) {
                if c < first[g as usize] {
                    first[g as usize] = c;
                }
            }
        }
        let mut order: Vec<u32> = (0..r as u32).collect();
        order.sort_unstable_by_key(|&g| (first[g as usize], g));
        let mut perm = vec![0u32; r];
        for (i, &g) in order.iter().enumerate() {
            perm[g as usize] = i as u32;
        }
        let (lam, lam_ok) = dual_vectors(f, &ax, &perm, n);
        // Greedy independent set of dual vectors; dependent columns keep their combination.
        let mut piv: Vec<u32> = vec![NONE; r];
        let mut basis: Vec<(Vec<u32>, Vec<u32>)> = Vec::new();
        let mut in_j = vec![false; n];
        let mut dep: Vec<(u32, Vec<u32>)> = Vec::new();
        let (mut v, mut comb, mut tmp): (Vec<u32>, Vec<u32>, Vec<u32>) = (Vec::new(), Vec::new(), Vec::new());
        for j in 0..n {
            if lam[j].is_empty() {
                continue;
            }
            v.clear();
            v.extend_from_slice(&lam[j]);
            comb.clear();
            while let Some(&p) = v.first() {
                let b = piv[p as usize];
                if b == NONE {
                    break;
                }
                let (bv, bc) = &basis[b as usize];
                tmp.clear();
                xor_sorted_into(&v, bv, &mut tmp);
                std::mem::swap(&mut v, &mut tmp);
                tmp.clear();
                xor_sorted_into(&comb, bc, &mut tmp);
                std::mem::swap(&mut comb, &mut tmp);
            }
            match v.first() {
                Some(&p) => {
                    piv[p as usize] = basis.len() as u32;
                    comb.push(j as u32);
                    basis.push((v.clone(), comb.clone()));
                    in_j[j] = true;
                }
                None => dep.push((j as u32, comb.clone())),
            }
        }
        drop(basis);
        // Adapted coordinates: columns of J and the raw bits that are not pivots, by first column.
        let hub_bits = (0..r).filter(|&i| piv[i] == NONE).count() + (f.d..n).filter(|&j| in_j[j]).count();
        let tail = hub_bits <= tuning().hub_max_bits;
        let mut first_col: Vec<u32> = Vec::new();
        if !tail {
            first_col = (0..n as u32).collect();
            for a in 0..a_cnt {
                let c = min_col[a];
                for &j in ax.img.row(a) {
                    if c < first_col[j as usize] {
                        first_col[j as usize] = c;
                    }
                }
            }
        }
        let mut items: Vec<(u32, u8, u32)> = Vec::with_capacity(r);
        for j in 0..n {
            if in_j[j] {
                items.push((if tail || j < f.d { j as u32 } else { first_col[j] }, 0, j as u32));
            }
        }
        for i in 0..r {
            if piv[i] == NONE {
                items.push((if tail { u32::MAX } else { first[order[i] as usize] }, 1, i as u32));
            }
        }
        debug_assert_eq!(items.len(), r);
        items.sort_unstable();
        let aw = words_for(r).max(1);
        let hub = if tail {
            items.iter().position(|x| x.1 == 1 || x.2 as usize >= f.d).map_or(aw, |x| x / 64)
        } else {
            aw
        };
        let mut pos_col = vec![NONE; n];
        let mut pos_raw = vec![NONE; r];
        for (x, &(_, kind, id)) in items.iter().enumerate() {
            if kind == 0 {
                pos_col[id as usize] = x as u32;
            } else {
                pos_raw[id as usize] = x as u32;
            }
        }
        drop(items);
        // Gauge vectors.
        let mut k_off = Vec::with_capacity(a_cnt + 1);
        let mut k_words: Vec<(u32, u64)> = Vec::new();
        k_off.push(0);
        for a in 0..a_cnt {
            tmp.clear();
            tmp.extend(ax.img.row(a).iter().map(|&j| pos_col[j as usize]).filter(|&x| x != NONE));
            tmp.extend(ax.g.row(a).iter().map(|&g| pos_raw[perm[g as usize] as usize]).filter(|&x| x != NONE));
            tmp.sort_unstable();
            pack_bits(&tmp, &mut k_words);
            k_off.push(k_words.len() as u32);
        }
        // Dual vectors.
        let mut lam_off = Vec::with_capacity(n + 1);
        let mut lam_words: Vec<(u32, u64)> = Vec::new();
        lam_off.push(0);
        let mut dep_it = dep.iter().peekable();
        for j in 0..n {
            if in_j[j] {
                let x = pos_col[j];
                lam_words.push((x >> 6, 1u64 << (x & 63)));
            } else if dep_it.peek().map_or(false, |d| d.0 as usize == j) {
                let (_, c) = dep_it.next().unwrap();
                tmp.clear();
                tmp.extend(c.iter().map(|&jj| pos_col[jj as usize]));
                tmp.sort_unstable();
                pack_bits(&tmp, &mut lam_words);
            }
            lam_off.push(lam_words.len() as u32);
        }
        // Coordinate change of a raw gauge bit: the J columns whose dual vector contains it, plus
        // its own coordinate when it is not a pivot.
        let mut per: Vec<Vec<u32>> = vec![Vec::new(); r];
        for j in 0..n {
            if in_j[j] {
                for &i in &lam[j] {
                    per[i as usize].push(pos_col[j]);
                }
            }
        }
        let mut gmap = Csr::with_capacity(r, r);
        for g in 0..r {
            let i = perm[g] as usize;
            if pos_raw[i] != NONE {
                per[i].push(pos_raw[i]);
            }
            per[i].sort_unstable();
            gmap.idx.extend_from_slice(&per[i]);
            gmap.close_row();
        }
        AxisIndex {
            d: f.d,
            o: f.o,
            r,
            img: ax.img,
            min_col,
            k_off,
            k_words,
            sign: ax.sign,
            aw,
            gmap,
            hub,
            lam_off,
            lam_words,
            lam_ok,
        }
    }

    /// Adapted coordinates (unreduced, with multiplicity) of a raw gauge vector.
    pub fn map_gauge(&self, kappa: &[u32], out: &mut Vec<u32>) {
        for &g in kappa {
            out.extend_from_slice(self.gmap.row(g as usize));
        }
    }

    #[inline(always)]
    pub fn k(&self, a: usize) -> &[(u32, u64)] {
        &self.k_words[self.k_off[a] as usize..self.k_off[a + 1] as usize]
    }

    pub fn heap_bytes(&self) -> usize {
        self.img.heap_bytes()
            + self.min_col.len() * 4
            + self.k_off.len() * 4
            + self.k_words.len() * 16
            + self.sign.len()
            + self.lam_off.len() * 4
            + self.lam_words.len() * 16
            + self.gmap.heap_bytes()
    }
}

/// Buffered fair-coin source over the keyed SplitMix64 stream.
#[derive(Clone, Copy, Debug)]
pub struct Coins {
    pub pos: u64,
    word: u64,
    left: u32,
}

impl Coins {
    #[inline]
    pub fn new(pos: u64) -> Self {
        Coins { pos, word: 0, left: 0 }
    }
    #[inline(always)]
    pub fn bit(&mut self) -> bool {
        if self.left == 0 {
            self.word = rng::next_word(&mut self.pos);
            self.left = 64;
        }
        self.left -= 1;
        (self.word >> self.left) & 1 != 0
    }
    #[inline(always)]
    pub fn word(&mut self) -> u64 {
        rng::next_word(&mut self.pos)
    }
}

/// Compact 1-byte per-axis state: bits `0..2` = `eta mod 4`, bit `2` = pushed to
/// `touched_axes`, bit `3` = registered in `bucket`.
const AX_TOUCHED: u8 = 4;
const AX_REG: u8 = 8;

#[derive(Clone, Copy)]
struct Row {
    /// Arena offset: local gauge window (starting at the pivot word), then the hub tail when
    /// `tail`, then the dual window.
    off: u32,
    a_len: u32,
    c_lo: u32,
    c_len: u32,
    tail: bool,
    /// `Q(c) mod 4`.
    q: u8,
    /// `E(c)`.
    e: bool,
    v: bool,
}

/// Incremental column-reveal elimination state.
#[derive(Clone)]
pub struct SparseElim {
    ax: Vec<u8>,
    touched_axes: Vec<u32>,
    bucket_head: Vec<u32>,
    /// Linked-list entries `(next, (axis << 1) | sign)` for dynamic (non-frozen) mode.
    bucket: Vec<(u32, u32)>,
    touched_cols: Vec<u32>,
    piv_row: Vec<u32>,
    pm: Vec<u64>,
    row_piv: Vec<u32>,
    rows: Vec<Row>,
    arena: Vec<u64>,
    /// Gauge vector `M c` of the column being decided.
    cur_a: Vec<u64>,
    /// Its dual combination `c`.
    cur_c: Vec<u64>,
    /// First word of the hub tail (`== cur_a.len()` when there is none).
    hub: usize,
    /// Causal mode: caller folds `eta == 2` images directly into its `base` bitset, only odd
    /// axes are bucketed, `touched_cols` is not tracked, and `reset` clears `bucket_head` in bulk.
    fold_even2: bool,
    /// Batch mode (`load`): per-column count / end offset into `fz_ent`, whose entries are
    /// `axis << 1 | E(axis)` for the odd axes of each column.
    frozen: bool,
    fz_cnt: Vec<u32>,
    fz_end: Vec<u32>,
    fz_ent: Vec<u32>,
    /// Work counters: row XORs, gauge words, dual words, bucket entries, dependent columns,
    /// pivot columns.
    pub stats: [u64; 6],
}

impl SparseElim {
    pub fn new(ix: &AxisIndex) -> Self {
        Self::with_dims(ix.min_col.len(), ix.d + ix.o, ix.r, ix.hub)
    }

    /// Elimination configured for [`super::causal::CausalShotV3`]: folds `eta == 2` into the
    /// caller's `base` bitset, skips per-column `touched_cols` tracking, and clears `bucket_head`
    /// sequentially on `reset`.
    pub(crate) fn new_causal(ix: &AxisIndex) -> Self {
        let n_axes = ix.min_col.len();
        let n = ix.d + ix.o;
        let aw = words_for(ix.r).max(1);
        SparseElim {
            ax: vec![0; n_axes],
            touched_axes: Vec::new(),
            bucket_head: vec![NONE; n],
            bucket: Vec::new(),
            touched_cols: Vec::new(),
            piv_row: vec![NONE; aw * 64],
            pm: vec![0; aw],
            row_piv: Vec::new(),
            rows: Vec::new(),
            arena: Vec::new(),
            cur_a: vec![0; aw],
            cur_c: vec![0; aw],
            hub: ix.hub.min(aw),
            fold_even2: true,
            frozen: false,
            fz_cnt: Vec::new(),
            fz_end: Vec::new(),
            fz_ent: Vec::new(),
            stats: [0; 6],
        }
    }

    /// Elimination over `n_axes` axes, `n` outcome columns and `r` gauge coordinates of which
    /// the words from `hub` on form the hub tail.
    pub fn with_dims(n_axes: usize, n: usize, r: usize, hub: usize) -> Self {
        let aw = words_for(r).max(1);
        SparseElim {
            ax: vec![0; n_axes],
            touched_axes: Vec::new(),
            bucket_head: vec![NONE; n],
            bucket: Vec::new(),
            touched_cols: Vec::new(),
            piv_row: vec![NONE; aw * 64],
            pm: vec![0; aw],
            row_piv: Vec::new(),
            rows: Vec::new(),
            arena: Vec::new(),
            cur_a: vec![0; aw],
            cur_c: vec![0; aw],
            hub: hub.min(aw),
            fold_even2: false,
            frozen: false,
            fz_cnt: vec![0; n],
            fz_end: vec![0; n],
            fz_ent: Vec::new(),
            stats: [0; 6],
        }
    }

    #[inline(always)]
    pub fn eta(&self, a: usize) -> u8 {
        self.ax[a] & 3
    }

    /// Set the exponent of axis `a`. Registers its image columns once it has been nonzero.
    /// Callers that change an axis touching an already decided column must `clear_rows()` and
    /// replay those columns.
    #[inline]
    pub fn set_eta<S: AxisSrc>(&mut self, ix: &S, a: usize, new: u8) {
        debug_assert!(!self.frozen && !self.fold_even2, "set_eta in frozen/causal mode");
        let x = self.ax[a];
        if (x & 3) == new {
            return;
        }
        let mut nx = (x & !3) | new;
        if x & AX_REG == 0 {
            nx |= AX_TOUCHED | AX_REG;
            self.touched_axes.push(a as u32);
            let code = ((a as u32) << 1) | u32::from(ix.sign(a));
            for &j in ix.img(a) {
                let h = self.bucket_head[j as usize];
                if h == NONE {
                    self.touched_cols.push(j);
                }
                self.bucket.push((h, code));
                self.bucket_head[j as usize] = (self.bucket.len() - 1) as u32;
            }
        }
        self.ax[a] = nx;
    }

    /// Fresh-shot causal registration (`ax[a] == 0`, `new in {1, 2, 3}`): folds `new == 2`
    /// directly into `base` and registers odd axes without per-column `touched_cols` checks.
    #[inline(always)]
    pub(crate) fn set_eta_fresh_causal(&mut self, ix: &AxisIndex, a: usize, new: u8, base: &mut [u64]) {
        debug_assert!(self.fold_even2 && !self.frozen && self.ax[a] == 0 && new != 0);
        self.touched_axes.push(a as u32);
        let img = ix.img.row(a);
        if new == 2 {
            self.ax[a] = 2 | AX_TOUCHED;
            for &j in img {
                base[(j >> 6) as usize] ^= 1u64 << (j & 63);
            }
        } else {
            self.ax[a] = new | AX_TOUCHED | AX_REG;
            let code = ((a as u32) << 1) | u32::from(ix.sign[a] != 0);
            let base_id = self.bucket.len() as u32;
            let bh = &mut self.bucket_head;
            self.bucket.extend(img.iter().enumerate().map(|(k, &j)| {
                let slot = &mut bh[j as usize];
                let h = *slot;
                *slot = base_id + k as u32;
                (h, code)
            }));
        }
    }

    /// Incremental causal update: maintains `base` for `eta == 2` transitions and registers
    /// `a` in `bucket` the first time it takes an odd exponent.
    #[inline]
    pub(crate) fn set_eta_causal(&mut self, ix: &AxisIndex, a: usize, new: u8, base: &mut [u64]) {
        debug_assert!(self.fold_even2 && !self.frozen);
        let x = self.ax[a];
        let old = x & 3;
        if old == new {
            return;
        }
        let img = ix.img.row(a);
        if (old == 2) != (new == 2) {
            for &j in img {
                base[(j >> 6) as usize] ^= 1u64 << (j & 63);
            }
        }
        let mut nx = (x & !3) | new;
        if nx & AX_TOUCHED == 0 {
            nx |= AX_TOUCHED;
            self.touched_axes.push(a as u32);
        }
        if new & 1 != 0 && nx & AX_REG == 0 {
            nx |= AX_REG;
            let code = ((a as u32) << 1) | u32::from(ix.sign[a] != 0);
            let base_id = self.bucket.len() as u32;
            let bh = &mut self.bucket_head;
            self.bucket.extend(img.iter().enumerate().map(|(k, &j)| {
                let slot = &mut bh[j as usize];
                let h = *slot;
                *slot = base_id + k as u32;
                (h, code)
            }));
        }
        self.ax[a] = nx;
    }

    /// Batch registration of a whole composite (the engine must be freshly `reset`): the odd
    /// entries of `eta` are bucketed into contiguous per-column lists. Entries with an even
    /// exponent are ignored: a caller using `load` applies the full flips (`eta == 2`) itself.
    /// Afterwards `touched_cols()` is sorted and only `step` / `reset` may be used.
    pub fn load<S: AxisSrc>(&mut self, ix: &S, eta: &[(u32, u8)]) {
        debug_assert!(self.touched_cols.is_empty() && self.touched_axes.is_empty() && self.rows.is_empty());
        for &(a, e) in eta {
            if e & 1 != 0 {
                for &j in ix.img(a as usize) {
                    let c = &mut self.fz_cnt[j as usize];
                    if *c == 0 {
                        self.touched_cols.push(j);
                    }
                    *c += 1;
                }
            }
        }
        self.touched_cols.sort_unstable();
        let mut off = 0u32;
        for &j in &self.touched_cols {
            self.fz_end[j as usize] = off;
            off += self.fz_cnt[j as usize];
        }
        self.fz_ent.clear();
        self.fz_ent.resize(off as usize, 0);
        for &(a, e) in eta {
            if e & 1 != 0 {
                let code = a << 1 | u32::from((e == 3) != ix.sign(a as usize));
                for &j in ix.img(a as usize) {
                    let p = &mut self.fz_end[j as usize];
                    self.fz_ent[*p as usize] = code;
                    *p += 1;
                }
            }
        }
        self.frozen = true;
    }

    /// Columns that have at least one registered axis (in registration order; sorted after
    /// `load`).
    #[inline]
    pub fn touched_cols(&mut self) -> &mut Vec<u32> {
        &mut self.touched_cols
    }

    /// True iff column `j` involves no registered axis (its value is the base bit).
    #[inline(always)]
    pub fn col_is_plain(&self, j: usize) -> bool {
        if self.frozen {
            self.fz_cnt[j] == 0
        } else {
            self.bucket_head[j] == NONE
        }
    }

    /// Branchless dynamic-mode check (`!frozen`) for [`super::causal::CausalShotV3`].
    #[inline(always)]
    pub(crate) fn col_is_plain_dynamic(&self, j: usize) -> bool {
        debug_assert!(!self.frozen);
        self.bucket_head[j] == NONE
    }

    /// Number of echelon rows (free outcome bits so far).
    #[inline]
    pub fn rank(&self) -> usize {
        self.rows.len()
    }

    /// Drop the echelon rows (keeps exponents and registrations).
    pub fn clear_rows(&mut self) {
        for &p in &self.row_piv {
            self.piv_row[p as usize] = NONE;
            self.pm[(p >> 6) as usize] = 0;
        }
        self.row_piv.clear();
        self.rows.clear();
        self.arena.clear();
    }

    /// Roll back echelon rows appended since `n` (restores `piv_row`, `pm`, `row_piv`, `rows`, `arena`).
    pub(crate) fn truncate_rows(&mut self, n: usize) {
        if n >= self.rows.len() {
            return;
        }
        self.arena.truncate(self.rows[n].off as usize);
        for &p in &self.row_piv[n..] {
            self.piv_row[p as usize] = NONE;
            self.pm[(p >> 6) as usize] &= !(1u64 << (p & 63));
        }
        self.row_piv.truncate(n);
        self.rows.truncate(n);
    }

    /// Forget everything (start of a new composite).
    pub fn reset(&mut self) {
        self.clear_rows();
        for &a in &self.touched_axes {
            self.ax[a as usize] = 0;
        }
        self.touched_axes.clear();
        if self.frozen {
            for &j in &self.touched_cols {
                self.fz_cnt[j as usize] = 0;
            }
            self.touched_cols.clear();
            self.frozen = false;
        } else if self.fold_even2 {
            self.bucket_head.fill(NONE);
        } else {
            for &j in &self.touched_cols {
                self.bucket_head[j as usize] = NONE;
            }
            self.touched_cols.clear();
        }
        self.bucket.clear();
    }

    /// Decide outcome column `j` whose base (flip) bit is `v`. Returns `(free, value)`: a free
    /// bit takes `forced` or a coin; a determined bit returns the value implied by the earlier
    /// decisions (and ignores `forced`).
    pub fn step<S: AxisSrc>(
        &mut self,
        ix: &S,
        j: usize,
        mut v: bool,
        forced: Option<bool>,
        coins: &mut Coins,
    ) -> Result<(bool, bool)> {
        let hub = self.hub;
        let aw = self.cur_a.len();
        // Gauge vector M lambda_j, Q(lambda_j) = number of odd axes on the column, E(lambda_j).
        // Local words live in [alo, ahi); `tail` says the hub words may be nonzero.
        let (mut alo, mut ahi) = (usize::MAX, 0usize);
        let mut tail = false;
        let (mut q, mut sg) = (0u32, false);
        macro_rules! add_gauge {
            ($a:expr) => {
                for &(w, m) in ix.k($a) {
                    let w = w as usize;
                    self.cur_a[w] ^= m;
                    if w < hub {
                        alo = alo.min(w);
                        ahi = ahi.max(w + 1);
                    } else {
                        tail = true;
                    }
                }
            };
        }
        if self.frozen {
            let cnt = self.fz_cnt[j] as usize;
            if cnt == 0 {
                return Ok((false, v));
            }
            let end = self.fz_end[j] as usize;
            self.stats[3] += cnt as u64;
            q = cnt as u32;
            for i in end - cnt..end {
                let code = self.fz_ent[i];
                sg ^= code & 1 != 0;
                add_gauge!((code >> 1) as usize);
            }
        } else if self.fold_even2 {
            let mut e = self.bucket_head[j];
            if e == NONE {
                return Ok((false, v));
            }
            while e != NONE {
                let (next, code) = self.bucket[e as usize];
                e = next;
                self.stats[3] += 1;
                let a = (code >> 1) as usize;
                let eta = self.ax[a] & 3;
                if eta & 1 == 0 {
                    continue;
                }
                q += 1;
                sg ^= ((eta >> 1) ^ (code as u8)) & 1 != 0;
                add_gauge!(a);
            }
            if q == 0 {
                return Ok((false, v));
            }
        } else {
            let mut e = self.bucket_head[j];
            if e == NONE {
                return Ok((false, v));
            }
            while e != NONE {
                let (next, code) = self.bucket[e as usize];
                e = next;
                self.stats[3] += 1;
                let a = (code >> 1) as usize;
                let eta = self.ax[a] & 3;
                if eta & 1 == 0 {
                    v ^= eta == 2;
                    continue;
                }
                q += 1;
                sg ^= ((eta >> 1) ^ (code as u8)) & 1 != 0;
                add_gauge!(a);
            }
            if q == 0 {
                return Ok((false, v));
            }
        }
        let alo = alo.min(ahi);
        if !ix.lam_ok() {
            self.cur_a[alo..ahi].fill(0);
            self.cur_a[hub..].fill(0);
            return Err(XtimError::XdemFile(
                "xdem3: an axis image is not a linear function of the gauge vectors (ker K^T <= ker I^T fails); the outcome law is undefined"
                    .to_string(),
            ));
        }
        // Dual combination c = lambda_j.
        let (mut clo, mut chi) = (usize::MAX, 0usize);
        for &(w, m) in ix.lam(j) {
            let w = w as usize;
            self.cur_c[w] ^= m;
            clo = clo.min(w);
            chi = chi.max(w + 1);
        }
        if let Some(b) = ix.lam_extra(j) {
            let w = b >> 6;
            self.cur_c[w] ^= 1u64 << (b & 63);
            clo = clo.min(w);
            chi = chi.max(w + 1);
        }
        // Reduce: local words first, then the hub tail.
        let mut pivot = None;
        let mut in_tail = false;
        let (mut w, mut end) = (alo, ahi);
        'seg: loop {
            while w < end {
                loop {
                    let y = self.cur_a[w] & self.pm[w];
                    if y == 0 {
                        break;
                    }
                    let row = self.rows[self.piv_row[w * 64 + y.trailing_zeros() as usize] as usize];
                    let mut off = row.off as usize;
                    let al = row.a_len as usize;
                    // Q(c + c_R) = Q(c) + Q(c_R) + 2 <c, M c_R>; the row's gauge words are M c_R.
                    let mut ov = 0u64;
                    for ((x, &c), &r) in
                        self.cur_a[w..w + al].iter_mut().zip(&self.cur_c[w..w + al]).zip(&self.arena[off..off + al])
                    {
                        ov ^= c & r;
                        *x ^= r;
                    }
                    off += al;
                    if !in_tail {
                        end = end.max(w + al);
                    }
                    if row.tail {
                        let tw = aw - hub;
                        for ((x, &c), &r) in
                            self.cur_a[hub..].iter_mut().zip(&self.cur_c[hub..]).zip(&self.arena[off..off + tw])
                        {
                            ov ^= c & r;
                            *x ^= r;
                        }
                        off += tw;
                        tail = true;
                        self.stats[1] += tw as u64;
                    }
                    q += row.q as u32 + 2 * (ov.count_ones() & 1);
                    sg ^= row.e;
                    let (cs, cl) = (row.c_lo as usize, row.c_len as usize);
                    for (x, &r) in self.cur_c[cs..cs + cl].iter_mut().zip(&self.arena[off..off + cl]) {
                        *x ^= r;
                    }
                    if cl > 0 {
                        clo = clo.min(cs);
                        chi = chi.max(cs + cl);
                    }
                    v ^= row.v;
                    self.stats[0] += 1;
                    self.stats[1] += al as u64;
                    self.stats[2] += cl as u64;
                }
                if self.cur_a[w] != 0 {
                    pivot = Some(w * 64 + self.cur_a[w].trailing_zeros() as usize);
                    break 'seg;
                }
                w += 1;
            }
            if in_tail || !tail {
                break;
            }
            ahi = end;
            in_tail = true;
            w = hub;
            end = aw;
        }
        if !in_tail {
            ahi = end;
        }
        let clo = clo.min(chi);
        match pivot {
            None => {
                // Fully reduced: every gauge word is zero again.
                self.stats[4] += 1;
                self.cur_c[clo..chi].fill(0);
                if q & 1 != 0 {
                    return Err(XtimError::Internal(
                        "xdem3: odd phase on a dependent outcome (the model's gauge vectors admit an odd dependency)"
                            .to_string(),
                    ));
                }
                Ok((false, v ^ ((q >> 1) & 1 != 0) ^ sg))
            }
            Some(p) => {
                self.stats[5] += 1;
                let y = match forced {
                    Some(b) => b,
                    None => coins.bit(),
                };
                // Local window [w, ahi) when the pivot is local (empty otherwise).
                let (ls, mut le) = if in_tail { (ahi, ahi) } else { (w, ahi) };
                while le > ls + 1 && self.cur_a[le - 1] == 0 {
                    le -= 1;
                }
                let keep_tail = tail && self.cur_a[hub..].iter().any(|&x| x != 0);
                // The dual combination of a row is only ever paired with gauge words at or above
                // the row's pivot word (reduction scans upwards, and the hub tail is paired as a
                // whole), so the words below are never read again and are not stored.
                let ce0 = chi;
                let cs0 = clo.max(if in_tail { hub } else { w }).min(ce0);
                let (mut cs, mut ce) = (cs0, ce0);
                while ce > cs && self.cur_c[ce - 1] == 0 {
                    ce -= 1;
                }
                while cs < ce && self.cur_c[cs] == 0 {
                    cs += 1;
                }
                let off = self.arena.len();
                self.arena.extend_from_slice(&self.cur_a[ls..le]);
                if keep_tail {
                    self.arena.extend_from_slice(&self.cur_a[hub..]);
                }
                self.arena.extend_from_slice(&self.cur_c[cs..ce]);
                self.cur_a[ls..ahi.max(ls)].fill(0);
                if tail {
                    self.cur_a[hub..].fill(0);
                }
                self.cur_c[clo..chi].fill(0);
                self.rows.push(Row {
                    off: off as u32,
                    a_len: (le - ls) as u32,
                    c_lo: cs as u32,
                    c_len: (ce - cs) as u32,
                    tail: keep_tail,
                    q: (q & 3) as u8,
                    e: sg,
                    v: v ^ y,
                });
                self.row_piv.push(p as u32);
                self.piv_row[p] = (self.rows.len() - 1) as u32;
                self.pm[p >> 6] |= 1u64 << (p & 63);
                Ok((true, y))
            }
        }
    }

    /// Like [`Self::step`] with `forced = Some(false)`, additionally recording the exact linear
    /// dependence of column `j` on the earlier free columns `0..self.rank()`.
    ///
    /// `row_deps[r]` holds the sorted ascending list of free-column indices `k <= r` whose free
    /// variables XOR into `rows[r].v`. On return:
    /// * `Ok((true, false))`: column `j` is a new free column `r = self.rank() - 1`; `row_deps`
    ///   has had row `r`'s sorted dependence list pushed (ending in `r`), and `out_deps` is empty.
    /// * `Ok((false, val))`: column `j` is determined, equal to `val ^ XOR_{k in out_deps} y_k`
    ///   where `y_k` is the value of free column `k`; `out_deps` is sorted ascending.
    pub fn step_with_deps<S: AxisSrc>(
        &mut self,
        ix: &S,
        j: usize,
        mut v: bool,
        row_deps: &mut Vec<Vec<u32>>,
        out_deps: &mut Vec<u32>,
        tmp_deps: &mut Vec<u32>,
    ) -> Result<(bool, bool)> {
        out_deps.clear();
        let hub = self.hub;
        let aw = self.cur_a.len();
        let (mut alo, mut ahi) = (usize::MAX, 0usize);
        let mut tail = false;
        let (mut q, mut sg) = (0u32, false);
        macro_rules! add_gauge {
            ($a:expr) => {
                for &(w, m) in ix.k($a) {
                    let w = w as usize;
                    self.cur_a[w] ^= m;
                    if w < hub {
                        alo = alo.min(w);
                        ahi = ahi.max(w + 1);
                    } else {
                        tail = true;
                    }
                }
            };
        }
        if self.frozen {
            let cnt = self.fz_cnt[j] as usize;
            if cnt == 0 {
                return Ok((false, v));
            }
            let end = self.fz_end[j] as usize;
            q = cnt as u32;
            for i in end - cnt..end {
                let code = self.fz_ent[i];
                sg ^= code & 1 != 0;
                add_gauge!((code >> 1) as usize);
            }
        } else {
            let mut e = self.bucket_head[j];
            if e == NONE {
                return Ok((false, v));
            }
            while e != NONE {
                let (next, code) = self.bucket[e as usize];
                e = next;
                let a = (code >> 1) as usize;
                let eta = self.ax[a] & 3;
                if eta & 1 == 0 {
                    if !self.fold_even2 {
                        v ^= eta == 2;
                    }
                    continue;
                }
                q += 1;
                sg ^= ((eta >> 1) ^ (code as u8)) & 1 != 0;
                add_gauge!(a);
            }
            if q == 0 {
                return Ok((false, v));
            }
        }
        let alo = alo.min(ahi);
        if !ix.lam_ok() {
            self.cur_a[alo..ahi].fill(0);
            self.cur_a[hub..].fill(0);
            return Err(XtimError::XdemFile(
                "xdem3: an axis image is not a linear function of the gauge vectors (ker K^T <= ker I^T fails); the outcome law is undefined"
                    .to_string(),
            ));
        }
        let (mut clo, mut chi) = (usize::MAX, 0usize);
        for &(w, m) in ix.lam(j) {
            let w = w as usize;
            self.cur_c[w] ^= m;
            clo = clo.min(w);
            chi = chi.max(w + 1);
        }
        if let Some(b) = ix.lam_extra(j) {
            let w = b >> 6;
            self.cur_c[w] ^= 1u64 << (b & 63);
            clo = clo.min(w);
            chi = chi.max(w + 1);
        }
        let mut pivot = None;
        let mut in_tail = false;
        let (mut w, mut end) = (alo, ahi);
        'seg: loop {
            while w < end {
                loop {
                    let y = self.cur_a[w] & self.pm[w];
                    if y == 0 {
                        break;
                    }
                    let ri = self.piv_row[w * 64 + y.trailing_zeros() as usize] as usize;
                    let row = self.rows[ri];
                    let mut off = row.off as usize;
                    let al = row.a_len as usize;
                    let mut ov = 0u64;
                    for ((x, &c), &r) in
                        self.cur_a[w..w + al].iter_mut().zip(&self.cur_c[w..w + al]).zip(&self.arena[off..off + al])
                    {
                        ov ^= c & r;
                        *x ^= r;
                    }
                    off += al;
                    if !in_tail {
                        end = end.max(w + al);
                    }
                    if row.tail {
                        let tw = aw - hub;
                        for ((x, &c), &r) in
                            self.cur_a[hub..].iter_mut().zip(&self.cur_c[hub..]).zip(&self.arena[off..off + tw])
                        {
                            ov ^= c & r;
                            *x ^= r;
                        }
                        off += tw;
                        tail = true;
                    }
                    q += row.q as u32 + 2 * (ov.count_ones() & 1);
                    sg ^= row.e;
                    let (cs, cl) = (row.c_lo as usize, row.c_len as usize);
                    for (x, &r) in self.cur_c[cs..cs + cl].iter_mut().zip(&self.arena[off..off + cl]) {
                        *x ^= r;
                    }
                    if cl > 0 {
                        clo = clo.min(cs);
                        chi = chi.max(cs + cl);
                    }
                    v ^= row.v;
                    tmp_deps.clear();
                    super::xor_sorted_into(out_deps, &row_deps[ri], tmp_deps);
                    std::mem::swap(out_deps, tmp_deps);
                }
                if self.cur_a[w] != 0 {
                    pivot = Some(w * 64 + self.cur_a[w].trailing_zeros() as usize);
                    break 'seg;
                }
                w += 1;
            }
            if in_tail || !tail {
                break;
            }
            ahi = end;
            in_tail = true;
            w = hub;
            end = aw;
        }
        if !in_tail {
            ahi = end;
        }
        let clo = clo.min(chi);
        match pivot {
            None => {
                self.cur_c[clo..chi].fill(0);
                if q & 1 != 0 {
                    return Err(XtimError::Internal(
                        "xdem3: odd phase on a dependent outcome (the model's gauge vectors admit an odd dependency)"
                            .to_string(),
                    ));
                }
                Ok((false, v ^ ((q >> 1) & 1 != 0) ^ sg))
            }
            Some(p) => {
                let (ls, mut le) = if in_tail { (ahi, ahi) } else { (w, ahi) };
                while le > ls + 1 && self.cur_a[le - 1] == 0 {
                    le -= 1;
                }
                let keep_tail = tail && self.cur_a[hub..].iter().any(|&x| x != 0);
                let ce0 = chi;
                let cs0 = clo.max(if in_tail { hub } else { w }).min(ce0);
                let (mut cs, mut ce) = (cs0, ce0);
                while ce > cs && self.cur_c[ce - 1] == 0 {
                    ce -= 1;
                }
                while cs < ce && self.cur_c[cs] == 0 {
                    cs += 1;
                }
                let off = self.arena.len();
                self.arena.extend_from_slice(&self.cur_a[ls..le]);
                if keep_tail {
                    self.arena.extend_from_slice(&self.cur_a[hub..]);
                }
                self.arena.extend_from_slice(&self.cur_c[cs..ce]);
                self.cur_a[ls..ahi.max(ls)].fill(0);
                if tail {
                    self.cur_a[hub..].fill(0);
                }
                self.cur_c[clo..chi].fill(0);
                let r = self.rows.len() as u32;
                self.rows.push(Row {
                    off: off as u32,
                    a_len: (le - ls) as u32,
                    c_lo: cs as u32,
                    c_len: (ce - cs) as u32,
                    tail: keep_tail,
                    q: (q & 3) as u8,
                    e: sg,
                    v,
                });
                self.row_piv.push(p as u32);
                self.piv_row[p] = r;
                self.pm[p >> 6] |= 1u64 << (p & 63);
                out_deps.push(r);
                row_deps.push(std::mem::take(out_deps));
                Ok((true, false))
            }
        }
    }
}
