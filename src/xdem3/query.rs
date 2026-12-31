//! Fast sparse Rust query helpers over `FactoredXdem` for decoders (MWPM, Frontier, BP, heralded
//! charge decoding, and single-fault / hypothesis conditioning).
//!
//! Unlike full-graph reference helpers ([`FactoredXdem::compose_ref`], [`FactoredXdem::law_ref`]),
//! [`QueryV3`] / [`QueryRef`] propagate strictly within the reachable forward cone of the queried
//! lines and solve the outcome law purely sparsely via [`SparseElim`], never scanning unrelated
//! parts of spacetime or materializing dense `(D + O) x A` tables.

use std::sync::OnceLock;

use super::compile::GateRec;
use super::elim::{AxisIndex, SparseElim};
use super::fast_fwd::{FastFwd, FastShort};
use super::{Csr, FactoredXdem};
use crate::bits::{words_for, Bits};
use crate::error::{Result, XtimError};
use crate::xdem::Law;

/// Lazily materialized uncontracted forward graph used only by [`QueryRef::fwd_cone_axes`] and
/// [`QueryRef::fwd_cone_odd_cols`] (zero memory/build overhead when those methods are unused).
#[derive(Clone, Debug)]
pub(crate) struct RawFwdGraph {
    pub(crate) f_fan: Csr,
    pub(crate) rot_by_ctrl: Csr,
}

impl RawFwdGraph {
    pub(crate) fn build(f: &FactoredXdem) -> Self {
        let f_fan = super::fanout(&f.f_def);
        let rot_by_ctrl = {
            let mut cnt = vec![0u32; f.nf + 1];
            for &c in &f.rot_ctrl {
                cnt[c as usize + 1] += 1;
            }
            for i in 0..f.nf {
                cnt[i + 1] += cnt[i];
            }
            let off = cnt.clone();
            let mut idx = vec![0u32; f.num_rots()];
            for (r, &c) in f.rot_ctrl.iter().enumerate() {
                let p = &mut cnt[c as usize];
                idx[*p as usize] = r as u32;
                *p += 1;
            }
            Csr { off, idx }
        };
        RawFwdGraph { f_fan, rot_by_ctrl }
    }
}

/// Sparse composite of a line subset: sorted flipped detector/observable columns and sorted
/// nonzero `(axis_id, eta_mod_4)` rotation exponents (`eta in {1, 2, 3}`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseComposed {
    pub flips: Vec<u32>,
    pub eta: Vec<(u32, u8)>,
}

/// Exact sparse outcome law `offset + span(coins)` over `0..d+o`.
///
/// Every vector is strictly ascending. `coins[r]` has lowest set bit `p_r = coins[r][0]` with
/// `p_0 < p_1 < ...`, zero on every other coin's pivot `p_{r'}`, and `offset` is zero on every
/// pivot `p_r` (exact lowest-bit RREF).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SparseLaw {
    pub d: usize,
    pub o: usize,
    pub offset: Vec<u32>,
    pub coins: Vec<Vec<u32>>,
}

impl SparseLaw {
    #[inline]
    pub fn rank(&self) -> usize {
        self.coins.len()
    }

    /// True iff the sorted outcome bitset `cols` lies in `offset + span(coins)`.
    pub fn contains(&self, cols: &[u32]) -> bool {
        let mut cur = Vec::new();
        super::xor_sorted_into(cols, &self.offset, &mut cur);
        let mut tmp = Vec::new();
        for coin in &self.coins {
            if let Some(&p) = coin.first() {
                if cur.binary_search(&p).is_ok() {
                    tmp.clear();
                    super::xor_sorted_into(&cur, coin, &mut tmp);
                    std::mem::swap(&mut cur, &mut tmp);
                }
            }
        }
        cur.is_empty()
    }

    /// Convert to legacy dense [`Law`] in canonical highest-bit RREF (matches [`crate::xdem::law`]
    /// bit-for-bit).
    pub fn to_dense_law(&self) -> Law {
        let nw = words_for(self.d + self.o);
        let mut off = vec![0u64; nw];
        for &c in &self.offset {
            off[(c >> 6) as usize] |= 1u64 << (c & 63);
        }
        let mut basis: Vec<(usize, Vec<u64>)> = Vec::with_capacity(self.coins.len());
        let highest = |w: &[u64]| -> Option<usize> {
            (0..w.len())
                .rev()
                .find(|&i| w[i] != 0)
                .map(|i| i * 64 + 63 - w[i].leading_zeros() as usize)
        };
        for coin in &self.coins {
            let mut v = vec![0u64; nw];
            for &c in coin {
                v[(c >> 6) as usize] |= 1u64 << (c & 63);
            }
            for (p, b) in &basis {
                if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                    for w in 0..nw {
                        v[w] ^= b[w];
                    }
                }
            }
            if let Some(p) = highest(&v) {
                for (_, b) in &mut basis {
                    if (b[p >> 6] >> (p & 63)) & 1 != 0 {
                        for w in 0..nw {
                            b[w] ^= v[w];
                        }
                    }
                }
                basis.push((p, v));
            }
        }
        basis.sort_by(|a, b| b.0.cmp(&a.0));
        for (p, b) in &basis {
            if (off[p >> 6] >> (p & 63)) & 1 != 0 {
                for w in 0..nw {
                    off[w] ^= b[w];
                }
            }
        }
        let coins = basis.into_iter().map(|(_, w)| Bits { w }).collect();
        Law { offset: Bits { w: off }, coins }
    }
}

/// Per-thread reusable scratch buffers for [`QueryV3`] / [`QueryRef`] (zero steady-state
/// allocations).
pub struct QueryScratch {
    nv: Vec<u64>,
    raw_nv: Vec<u64>,
    short_nv: Vec<u64>,
    gate_pat: Vec<u8>,
    gate_touch: Vec<u32>,
    flip_bits: Vec<u64>,
    eacc: Vec<u8>,
    etouch: Vec<u32>,
    col_stamp: Vec<u32>,
    col_val: Vec<u8>,
    col_touch: Vec<u32>,
    tick: u32,
    elim: SparseElim,
    cols: Vec<u32>,
    row_deps: Vec<Vec<u32>>,
    cur_deps: Vec<u32>,
    tmp_deps: Vec<u32>,
    tmp_comp: SparseComposed,
}

impl QueryScratch {
    #[inline]
    fn next_tick(&mut self) -> u32 {
        self.tick = self.tick.wrapping_add(1);
        if self.tick == 0 {
            self.col_stamp.fill(0);
            self.tick = 1;
        }
        self.col_touch.clear();
        self.tick
    }

    #[inline(always)]
    fn toggle_col(&mut self, tick: u32, c: u32) {
        let cu = c as usize;
        if self.col_stamp[cu] != tick {
            self.col_stamp[cu] = tick;
            self.col_val[cu] = 1;
            self.col_touch.push(c);
        } else {
            self.col_val[cu] ^= 1;
        }
    }

    #[inline(always)]
    fn get_col(&self, tick: u32, c: u32) -> bool {
        let cu = c as usize;
        self.col_stamp[cu] == tick && self.col_val[cu] != 0
    }

    #[inline(always)]
    fn set_col(&mut self, tick: u32, c: u32, v: bool) {
        let cu = c as usize;
        if self.col_stamp[cu] != tick {
            if v {
                self.col_stamp[cu] = tick;
                self.col_val[cu] = 1;
                self.col_touch.push(c);
            }
        } else {
            self.col_val[cu] = u8::from(v);
        }
    }
}

/// Borrowed zero-copy view of a [`FactoredXdem`] plus its contracted forward propagator and axis
/// index.
#[derive(Clone, Copy)]
pub struct QueryRef<'a> {
    pub f: &'a FactoredXdem,
    pub ix: &'a AxisIndex,
    pub(crate) fast: &'a FastFwd,
    pub(crate) raw_fwd: &'a OnceLock<RawFwdGraph>,
    pub(crate) gates: &'a [GateRec],
    pub(crate) pure_ccz: bool,
    pub(crate) short_fwd: &'a OnceLock<FastShort>,
}

impl<'a> QueryRef<'a> {
    /// Allocate a reusable per-thread scratch workspace.
    pub fn scratch(&self) -> QueryScratch {
        let n = self.f.d + self.f.o;
        QueryScratch {
            nv: vec![0; self.fast.num_words()],
            raw_nv: Vec::new(),
            short_nv: Vec::new(),
            gate_pat: Vec::new(),
            gate_touch: Vec::new(),
            flip_bits: vec![0; words_for(n).max(1)],
            eacc: vec![0; self.ix.img.len()],
            etouch: Vec::new(),
            col_stamp: vec![0; n],
            col_val: vec![0; n],
            col_touch: Vec::new(),
            tick: 0,
            elim: SparseElim::new(self.ix),
            cols: Vec::new(),
            row_deps: Vec::new(),
            cur_deps: Vec::new(),
            tmp_deps: Vec::new(),
            tmp_comp: SparseComposed::default(),
        }
    }

    #[inline]
    pub fn num_detectors(&self) -> usize {
        self.f.d
    }
    #[inline]
    pub fn num_observables(&self) -> usize {
        self.f.o
    }
    #[inline]
    pub fn num_lines(&self) -> usize {
        self.f.num_lines()
    }
    #[inline]
    pub fn num_axes(&self) -> usize {
        self.ix.img.len()
    }
    #[inline]
    pub fn num_fwd(&self) -> usize {
        self.f.nf
    }
    #[inline]
    pub fn num_bwd(&self) -> usize {
        self.f.nb
    }
    #[inline]
    pub fn line_prob(&self, line: usize) -> f64 {
        self.f.line_p[line]
    }
    /// Sparse ascending detector/observable flips directly on error/input line `line`.
    #[inline]
    pub fn line_flips(&self, line: usize) -> &'a [u32] {
        self.f.l_flip.row(line)
    }
    /// Forward propagation nodes injected by `line`.
    #[inline]
    pub fn line_fwd(&self, line: usize) -> &'a [u32] {
        self.f.l_f.row(line)
    }
    /// Backward propagation nodes injected by `line`.
    #[inline]
    pub fn line_bwd(&self, line: usize) -> &'a [u32] {
        self.f.l_b.row(line)
    }
    /// True iff `line` triggers no non-Clifford rotations (pure Pauli flip line).
    #[inline]
    pub fn is_untwisted(&self, line: usize) -> bool {
        self.f.l_f.row(line).is_empty() && self.f.l_b.row(line).is_empty()
    }
    /// Sparse ascending detector/observable columns (`0..d` detectors, `d..d+o` observables)
    /// flipped by resolved axis `axis`.
    #[inline]
    pub fn axis_image(&self, axis: usize) -> &'a [u32] {
        self.ix.img.row(axis)
    }
    /// Lowest outcome column in `axis`'s image (`NONE` when empty).
    #[inline]
    pub fn axis_min_col(&self, axis: usize) -> u32 {
        self.ix.min_col[axis]
    }
    /// True iff resolved axis `axis` carries a negative phase sign.
    #[inline]
    pub fn axis_sign(&self, axis: usize) -> bool {
        self.ix.sign[axis] != 0
    }

    fn finish_eta(sc: &mut QueryScratch, eta_out: &mut Vec<(u32, u8)>) {
        sc.etouch.sort_unstable();
        for &a in &sc.etouch {
            let e = sc.eacc[a as usize] & 3;
            sc.eacc[a as usize] = 0;
            if e != 0 {
                eta_out.push((a, e));
            }
        }
        sc.etouch.clear();
    }

    fn propagate_raw_fwd(&self, sc: &mut QueryScratch, lo: usize, mut hi: usize, eta_out: &mut Vec<(u32, u8)>) {
        eta_out.clear();
        if lo == usize::MAX {
            return;
        }
        let raw = self.raw_fwd.get_or_init(|| RawFwdGraph::build(self.f));
        let mut w = lo;
        while w <= hi {
            while sc.raw_nv[w] != 0 {
                let x = sc.raw_nv[w];
                sc.raw_nv[w] = x & (x - 1);
                let k = w * 64 + x.trailing_zeros() as usize;
                for &c in raw.f_fan.row(k) {
                    let cw = (c >> 6) as usize;
                    sc.raw_nv[cw] ^= 1u64 << (c & 63);
                    if cw > hi {
                        hi = cw;
                    }
                }
                for &r in raw.rot_by_ctrl.row(k) {
                    let a = self.f.rot_axis[r as usize] as usize;
                    if sc.eacc[a] & 4 == 0 {
                        sc.eacc[a] |= 4;
                        sc.etouch.push(a as u32);
                    }
                    let c = if self.f.rot_neg[r as usize] != 0 { 3 } else { 1 };
                    sc.eacc[a] = 4 | ((sc.eacc[a] + c) & 3);
                }
            }
            w += 1;
        }
        Self::finish_eta(sc, eta_out);
    }

    #[inline]
    fn drain_flip_bits(flip_bits: &mut [u64], flo: usize, fhi: usize, out: &mut Vec<u32>) {
        if flo == usize::MAX {
            return;
        }
        for (idx, slot) in flip_bits[flo..=fhi].iter_mut().enumerate() {
            let mut x = *slot;
            if x != 0 {
                *slot = 0;
                let base = ((flo + idx) as u32) << 6;
                while x != 0 {
                    out.push(base | x.trailing_zeros());
                    x &= x - 1;
                }
            }
        }
    }

    #[inline]
    fn xor_line_flips(&self, lu: usize, flip_bits: &mut [u64], flo: &mut usize, fhi: &mut usize) {
        for &c in self.f.l_flip.row(lu) {
            let w = (c >> 6) as usize;
            flip_bits[w] ^= 1u64 << (c & 63);
            if w < *flo {
                *flo = w;
            }
            if w > *fhi {
                *fhi = w;
            }
        }
    }

    /// Sparse composition of `lines` into `out` (reusing `sc` and `out` buffers).
    /// Repeated line ids cancel modulo 2, matching [`FactoredXdem::compose_ref`].
    pub fn compose_sparse_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut SparseComposed) -> Result<()> {
        let nl = self.num_lines();
        out.flips.clear();
        out.eta.clear();
        if lines.is_empty() {
            return Ok(());
        }
        if lines.len() == 1 {
            let l = lines[0];
            let lu = l as usize;
            if lu >= nl {
                return Err(XtimError::InvalidArg(format!("xdem3 query: line {l} out of range (0..{nl})")));
            }
            // `f.l_flip.row(lu)` is already strictly ascending.
            out.flips.extend_from_slice(self.f.l_flip.row(lu));
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            self.fast.seed_line(lu, &mut sc.nv, &mut lo, &mut hi);
            if lo != usize::MAX {
                self.fast.propagate_fresh(&mut sc.nv, None, lo, hi, &mut sc.eacc, &mut sc.etouch);
                Self::finish_eta(sc, &mut out.eta);
            }
            return Ok(());
        }
        let (mut flo, mut fhi) = (usize::MAX, 0usize);
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &l in lines {
            let lu = l as usize;
            if lu >= nl {
                if flo != usize::MAX {
                    sc.flip_bits[flo..=fhi].fill(0);
                }
                if lo != usize::MAX {
                    sc.nv[lo..=hi].fill(0);
                }
                return Err(XtimError::InvalidArg(format!("xdem3 query: line {l} out of range (0..{nl})")));
            }
            self.xor_line_flips(lu, &mut sc.flip_bits, &mut flo, &mut fhi);
            self.fast.seed_line(lu, &mut sc.nv, &mut lo, &mut hi);
        }
        Self::drain_flip_bits(&mut sc.flip_bits, flo, fhi, &mut out.flips);
        if lo != usize::MAX {
            self.fast.propagate_fresh(&mut sc.nv, None, lo, hi, &mut sc.eacc, &mut sc.etouch);
            Self::finish_eta(sc, &mut out.eta);
        }
        Ok(())
    }

    /// Convenience wrapper returning a fresh [`SparseComposed`].
    pub fn compose_sparse(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseComposed> {
        let mut out = SparseComposed::default();
        self.compose_sparse_into(lines, sc, &mut out)?;
        Ok(out)
    }

    /// Sparse composition returning the 3-rotation Option-A short form for every `CCZ` gate whose
    /// axes are present in the model (exact same outcome law as [`Self::compose_sparse_into`]).
    ///
    /// Lazily builds a contracted propagator on first use; when no rewritable `CCZ` gates exist
    /// (or the model was not compiled from a Stim circuit), delegates directly to
    /// [`Self::compose_sparse_into`].
    pub fn compose_short_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut SparseComposed) -> Result<()> {
        if self.gates.is_empty() {
            return self.compose_sparse_into(lines, sc, out);
        }
        let short = self.short_fwd.get_or_init(|| FastShort::build(self.f, self.gates, self.pure_ccz));
        if short.is_empty() {
            return self.compose_sparse_into(lines, sc, out);
        }
        let nl = self.num_lines();
        out.flips.clear();
        out.eta.clear();
        if lines.is_empty() {
            return Ok(());
        }
        let need_w = short.num_words();
        if sc.short_nv.len() < need_w {
            sc.short_nv.resize(need_w, 0);
        }
        let need_g = short.num_rew_gates();
        if sc.gate_pat.len() < need_g {
            sc.gate_pat.resize(need_g, 0);
        }
        if lines.len() == 1 {
            let l = lines[0];
            let lu = l as usize;
            if lu >= nl {
                return Err(XtimError::InvalidArg(format!("xdem3 query: line {l} out of range (0..{nl})")));
            }
            out.flips.extend_from_slice(self.f.l_flip.row(lu));
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            short.seed_line(lu, &mut sc.short_nv, &mut lo, &mut hi);
            if lo != usize::MAX {
                short.propagate_short(
                    &mut sc.short_nv,
                    lo,
                    hi,
                    &mut sc.eacc,
                    &mut sc.etouch,
                    &mut sc.gate_pat,
                    &mut sc.gate_touch,
                );
                Self::finish_eta(sc, &mut out.eta);
            }
            return Ok(());
        }
        let (mut flo, mut fhi) = (usize::MAX, 0usize);
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &l in lines {
            let lu = l as usize;
            if lu >= nl {
                if flo != usize::MAX {
                    sc.flip_bits[flo..=fhi].fill(0);
                }
                if lo != usize::MAX {
                    sc.short_nv[lo..=hi].fill(0);
                }
                return Err(XtimError::InvalidArg(format!("xdem3 query: line {l} out of range (0..{nl})")));
            }
            self.xor_line_flips(lu, &mut sc.flip_bits, &mut flo, &mut fhi);
            short.seed_line(lu, &mut sc.short_nv, &mut lo, &mut hi);
        }
        Self::drain_flip_bits(&mut sc.flip_bits, flo, fhi, &mut out.flips);
        if lo != usize::MAX {
            short.propagate_short(
                &mut sc.short_nv,
                lo,
                hi,
                &mut sc.eacc,
                &mut sc.etouch,
                &mut sc.gate_pat,
                &mut sc.gate_touch,
            );
            Self::finish_eta(sc, &mut out.eta);
        }
        Ok(())
    }

    /// Number of reachable `CCZ` gates that the short form sums over directly, or `None` when the
    /// model does not admit a plain sum over `CCZ` gates (e.g. non-`CCZ` gates or dropped axes).
    pub fn short_gates(&self) -> Option<usize> {
        if self.gates.is_empty() {
            return None;
        }
        self.short_fwd
            .get_or_init(|| FastShort::build(self.f, self.gates, self.pure_ccz))
            .direct_gates()
    }

    /// Reachable `CCZ` gates hit by `lines` together with their 3-bit faulted-leg masks (bits
    /// `0..3`, nonzero).
    ///
    /// Leg masks combine by XOR across disjoint or overlapping line sets; summing
    /// [`Self::short_gate_eta`] modulo 4 over all emitted `(g, h)` equals the `eta` of
    /// [`Self::compose_short_into`]. Requires [`Self::short_gates`] to be `Some`.
    pub fn short_legs_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut Vec<(u32, u8)>) {
        out.clear();
        let short = self.short_fwd.get_or_init(|| FastShort::build(self.f, self.gates, self.pure_ccz));
        assert!(
            short.direct_gates().is_some(),
            "xdem3 query: short_legs_into requires short_gates().is_some()"
        );
        let need_w = short.num_words();
        if sc.short_nv.len() < need_w {
            sc.short_nv.resize(need_w, 0);
        }
        let need_g = short.num_rew_gates();
        if sc.gate_pat.len() < need_g {
            sc.gate_pat.resize(need_g, 0);
        }
        let nl = self.f.num_lines();
        for &l in lines {
            assert!((l as usize) < nl, "xdem3 query: line id {l} out of range (num_lines = {nl})");
        }
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &l in lines {
            short.seed_line(l as usize, &mut sc.short_nv, &mut lo, &mut hi);
        }
        if lo != usize::MAX {
            short.propagate_legs(&mut sc.short_nv, lo, hi, &mut sc.gate_pat, &mut sc.gate_touch);
            for g in sc.gate_touch.drain(..) {
                let h = std::mem::take(&mut sc.gate_pat[g as usize]) & 7;
                if h != 0 {
                    out.push((g, h));
                }
            }
        }
    }

    /// Invoke `add(axis, exponent mod 4)` for each rotation emitted by direct-mode `CCZ` gate `g`
    /// under faulted-leg mask `h` (`0..8`). Requires [`Self::short_gates`] to be `Some`.
    #[inline]
    pub fn short_gate_eta(&self, g: u32, h: u8, add: &mut dyn FnMut(u32, u8)) {
        let short = self.short_fwd.get_or_init(|| FastShort::build(self.f, self.gates, self.pure_ccz));
        assert!(
            short.direct_gates().is_some(),
            "xdem3 query: short_gate_eta requires short_gates().is_some()"
        );
        short.gate_eta(g as usize, h as usize, add);
    }

    /// Convenience wrapper returning a fresh short-form [`SparseComposed`].
    pub fn compose_short(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseComposed> {
        let mut out = SparseComposed::default();
        self.compose_short_into(lines, sc, &mut out)?;
        Ok(out)
    }

    /// Exact sparse outcome law `(offset, coins)` of a precomputed [`SparseComposed`].
    pub fn law_of_composed_into(&self, comp: &SparseComposed, sc: &mut QueryScratch, out: &mut SparseLaw) -> Result<()> {
        out.d = self.f.d;
        out.o = self.f.o;
        out.offset.clear();
        out.coins.clear();

        let tick = sc.next_tick();
        for &c in &comp.flips {
            sc.toggle_col(tick, c);
        }
        let mut has_odd = false;
        for &(a, e) in &comp.eta {
            if e == 2 {
                for &c in self.ix.img.row(a as usize) {
                    sc.toggle_col(tick, c);
                }
            } else if e & 1 != 0 {
                has_odd = true;
            }
        }

        if has_odd {
            sc.elim.reset();
            sc.row_deps.clear();
            sc.elim.load(self.ix, &comp.eta);
            sc.cols.clear();
            sc.cols.extend_from_slice(sc.elim.touched_cols());
            let mut err = None;
            for i in 0..sc.cols.len() {
                let j = sc.cols[i];
                let v = sc.get_col(tick, j);
                match sc.elim.step_with_deps(
                    self.ix,
                    j as usize,
                    v,
                    &mut sc.row_deps,
                    &mut sc.cur_deps,
                    &mut sc.tmp_deps,
                ) {
                    Ok((true, _)) => {
                        sc.set_col(tick, j, false);
                        out.coins.push(vec![j]);
                    }
                    Ok((false, y)) => {
                        sc.set_col(tick, j, y);
                        for &r in &sc.cur_deps {
                            out.coins[r as usize].push(j);
                        }
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            sc.elim.reset();
            sc.row_deps.clear();
            if let Some(e) = err {
                return Err(e);
            }
        }

        for &c in &sc.col_touch {
            if sc.col_val[c as usize] != 0 {
                out.offset.push(c);
            }
        }
        out.offset.sort_unstable();
        Ok(())
    }

    /// Exact sparse outcome law `(offset, coins)` of a fired line subset, reusing `sc` and `out`.
    pub fn law_sparse_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut SparseLaw) -> Result<()> {
        let mut comp = std::mem::take(&mut sc.tmp_comp);
        let res = self
            .compose_sparse_into(lines, sc, &mut comp)
            .and_then(|()| self.law_of_composed_into(&comp, sc, out));
        sc.tmp_comp = comp;
        res
    }

    /// Convenience wrapper returning a fresh [`SparseLaw`] for `lines`.
    pub fn law_sparse(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseLaw> {
        let mut out = SparseLaw::default();
        self.law_sparse_into(lines, sc, &mut out)?;
        Ok(out)
    }

    /// Exact `(axis_id, eta_mod_4)` pairs excited when forward propagation node `fwd_node` fires alone.
    pub fn fwd_cone_axes(&self, fwd_node: u32, sc: &mut QueryScratch, out: &mut Vec<(u32, u8)>) -> Result<()> {
        let k = fwd_node as usize;
        if k >= self.f.nf {
            return Err(XtimError::InvalidArg(format!(
                "xdem3 query: fwd node {fwd_node} out of range (0..{})",
                self.f.nf
            )));
        }
        let need = self.f.nf / 64 + 1;
        if sc.raw_nv.len() < need {
            sc.raw_nv.resize(need, 0);
        }
        let w = k >> 6;
        sc.raw_nv[w] ^= 1u64 << (k & 63);
        self.propagate_raw_fwd(sc, w, w, out);
        Ok(())
    }

    /// Sorted unique outcome columns (`0..d+o`) touched by any odd-excited (`eta in {1, 3}`) axis
    /// in the forward cone of `fwd_node`.
    pub fn fwd_cone_odd_cols(&self, fwd_node: u32, sc: &mut QueryScratch, out: &mut Vec<u32>) -> Result<()> {
        let mut comp = std::mem::take(&mut sc.tmp_comp);
        let res = self.fwd_cone_axes(fwd_node, sc, &mut comp.eta);
        out.clear();
        if res.is_ok() {
            let tick = sc.next_tick();
            for &(a, e) in &comp.eta {
                if e & 1 != 0 {
                    for &c in self.ix.img.row(a as usize) {
                        sc.set_col(tick, c, true);
                    }
                }
            }
            out.extend_from_slice(&sc.col_touch);
            out.sort_unstable();
        }
        sc.tmp_comp = comp;
        res
    }
}

/// Owned precomputed sparse query engine over a [`FactoredXdem`].
///
/// Build once per model (shared across threads via `&QueryV3`); each worker thread keeps its own
/// [`QueryScratch`] from [`QueryV3::scratch`].
#[derive(Clone, Debug)]
pub struct QueryV3 {
    pub f: FactoredXdem,
    pub ix: AxisIndex,
    pub(crate) fast: FastFwd,
    pub(crate) raw_fwd: OnceLock<RawFwdGraph>,
    pub gates: Vec<GateRec>,
    pub pure_ccz: bool,
    pub(crate) short_fwd: OnceLock<FastShort>,
}

impl QueryV3 {
    /// Build from an owned [`FactoredXdem`] (zero duplication of model buffers).
    pub fn new(f: FactoredXdem) -> Self {
        Self::with_gates_pure(f, Vec::new(), false)
    }

    /// Build from an owned [`FactoredXdem`] together with `CCZ` [`GateRec`] records for
    /// [`Self::compose_short_into`].
    pub fn with_gates(f: FactoredXdem, gates: Vec<GateRec>) -> Self {
        Self::with_gates_pure(f, gates, false)
    }

    /// Build from an owned [`FactoredXdem`], `CCZ` [`GateRec`] records, and the `pure_ccz` flag.
    pub fn with_gates_pure(f: FactoredXdem, gates: Vec<GateRec>, pure_ccz: bool) -> Self {
        let fast = FastFwd::build(&f);
        let ix = AxisIndex::build(&f);
        QueryV3 {
            f,
            ix,
            fast,
            raw_fwd: OnceLock::new(),
            gates,
            pure_ccz,
            short_fwd: OnceLock::new(),
        }
    }

    #[inline]
    pub fn as_ref(&self) -> QueryRef<'_> {
        QueryRef {
            f: &self.f,
            ix: &self.ix,
            fast: &self.fast,
            raw_fwd: &self.raw_fwd,
            gates: &self.gates,
            pure_ccz: self.pure_ccz,
            short_fwd: &self.short_fwd,
        }
    }

    #[inline]
    pub fn scratch(&self) -> QueryScratch {
        self.as_ref().scratch()
    }
    #[inline]
    pub fn num_detectors(&self) -> usize {
        self.f.d
    }
    #[inline]
    pub fn num_observables(&self) -> usize {
        self.f.o
    }
    #[inline]
    pub fn num_lines(&self) -> usize {
        self.f.num_lines()
    }
    #[inline]
    pub fn num_axes(&self) -> usize {
        self.ix.img.len()
    }
    #[inline]
    pub fn line_prob(&self, line: usize) -> f64 {
        self.f.line_p[line]
    }
    #[inline]
    pub fn line_flips(&self, line: usize) -> &[u32] {
        self.f.l_flip.row(line)
    }
    #[inline]
    pub fn line_fwd(&self, line: usize) -> &[u32] {
        self.f.l_f.row(line)
    }
    #[inline]
    pub fn line_bwd(&self, line: usize) -> &[u32] {
        self.f.l_b.row(line)
    }
    #[inline]
    pub fn is_untwisted(&self, line: usize) -> bool {
        self.as_ref().is_untwisted(line)
    }
    #[inline]
    pub fn axis_image(&self, axis: usize) -> &[u32] {
        self.ix.img.row(axis)
    }
    #[inline]
    pub fn compose_sparse_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut SparseComposed) -> Result<()> {
        self.as_ref().compose_sparse_into(lines, sc, out)
    }
    #[inline]
    pub fn compose_sparse(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseComposed> {
        self.as_ref().compose_sparse(lines, sc)
    }
    #[inline]
    pub fn compose_short_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut SparseComposed) -> Result<()> {
        self.as_ref().compose_short_into(lines, sc, out)
    }
    #[inline]
    pub fn compose_short(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseComposed> {
        self.as_ref().compose_short(lines, sc)
    }
    #[inline]
    pub fn short_gates(&self) -> Option<usize> {
        self.as_ref().short_gates()
    }
    #[inline]
    pub fn short_legs_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut Vec<(u32, u8)>) {
        self.as_ref().short_legs_into(lines, sc, out)
    }
    #[inline]
    pub fn short_gate_eta(&self, g: u32, h: u8, add: &mut dyn FnMut(u32, u8)) {
        self.as_ref().short_gate_eta(g, h, add)
    }
    #[inline]
    pub fn law_of_composed_into(&self, comp: &SparseComposed, sc: &mut QueryScratch, out: &mut SparseLaw) -> Result<()> {
        self.as_ref().law_of_composed_into(comp, sc, out)
    }
    #[inline]
    pub fn law_sparse_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut SparseLaw) -> Result<()> {
        self.as_ref().law_sparse_into(lines, sc, out)
    }
    #[inline]
    pub fn law_sparse(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseLaw> {
        self.as_ref().law_sparse(lines, sc)
    }
    #[inline]
    pub fn fwd_cone_axes(&self, fwd_node: u32, sc: &mut QueryScratch, out: &mut Vec<(u32, u8)>) -> Result<()> {
        self.as_ref().fwd_cone_axes(fwd_node, sc, out)
    }
    #[inline]
    pub fn fwd_cone_odd_cols(&self, fwd_node: u32, sc: &mut QueryScratch, out: &mut Vec<u32>) -> Result<()> {
        self.as_ref().fwd_cone_odd_cols(fwd_node, sc, out)
    }
}
