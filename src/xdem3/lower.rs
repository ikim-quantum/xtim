//! Per-line lowering of a `FactoredXdem` (spec §3.3, §4.1).
//!
//! For a single line `i` the factored model yields
//! * the active rot set `A_i = { r : reach_F(i, ctrl(r)) = 1 }`,
//! * per-side singleton exponents `E_i^<`, `E_i^>` (mod 4),
//! * the strict sign `T_i` (forward + backward anchors, XORed on derived axes).
//!
//! From these follow the lazy canonical normalisation (`B_i^s`, `f_i^compat`, odd `E~`), the
//! contract predicates, `FlatDense` lowering and `lower_to_v1()`.

use std::io::Write;

use super::{Axes, Csr, FactoredXdem, Graph, Propagator, NONE};
use crate::bits::{words_for, Bits};
use crate::error::{Result, XtimError};
use crate::xdem::{push_g17, Axis, Rot, XdemFile};

/// Lowered single line.
#[derive(Default, Clone, Debug)]
pub struct LineLow {
    /// Forward nodes whose value is 1 when only this line fires (ascending). A bulk `Lowerer`
    /// lists only the nodes that control a rot or anchor a strict sign.
    pub reach: Vec<u32>,
    /// Active rot ids (grouped by control, ascending within a control).
    pub rots: Vec<u32>,
    /// Nonzero early exponents `(axis, E^< mod 4)`, ascending axis.
    pub early: Vec<(u32, u8)>,
    /// Nonzero late exponents `(axis, E^> mod 4)`, ascending axis.
    pub late: Vec<(u32, u8)>,
    /// Axes with strict sign `T_ia = 1`, ascending.
    pub tau: Vec<u32>,
}

impl LineLow {
    /// True iff the line has an odd exponent on either side (`line_rotates`).
    #[inline]
    pub fn rotates(&self) -> bool {
        self.early.iter().any(|x| x.1 & 1 != 0) || self.late.iter().any(|x| x.1 & 1 != 0)
    }
}

/// Bit-sliced reach of up to 64 consecutive lines: one pass over the needed part of each XOR
/// network settles 64 lines at once, so chronological sweeps do not pay the full reach of
/// every line (prefix-parity chains make single-line reaches long).
struct Bulk {
    /// Needed defined nodes `[dst, a, b]`, ascending.
    f_prog: Vec<[u32; 3]>,
    b_prog: Vec<[u32; 3]>,
    f_need: Vec<bool>,
    b_need: Vec<bool>,
    /// Nodes that control a rot or anchor a strict sign, ascending.
    f_int: Vec<u32>,
    b_int: Vec<u32>,
    fw: Vec<u64>,
    bw: Vec<u64>,
    seeded: Vec<u32>,
    f_lists: Vec<Vec<u32>>,
    b_lists: Vec<Vec<u32>>,
    base: usize,
    len: usize,
    tau: bool,
}

/// Needed defined nodes of one network: those in `interesting` or feeding one.
fn needed_prog(def: &[[u32; 2]], interesting: &[u32]) -> (Vec<[u32; 3]>, Vec<bool>) {
    let mut need = vec![false; def.len()];
    for &k in interesting {
        need[k as usize] = true;
    }
    for k in (0..def.len()).rev() {
        if need[k] && def[k][0] != NONE {
            need[def[k][0] as usize] = true;
            need[def[k][1] as usize] = true;
        }
    }
    let prog = (0..def.len())
        .filter(|&k| need[k] && def[k][0] != NONE)
        .map(|k| [k as u32, def[k][0], def[k][1]])
        .collect();
    (prog, need)
}

/// Settle `lines` (at most 64) on one network and list, per line, the interesting nodes at 1.
#[allow(clippy::too_many_arguments)]
fn bulk_reach(
    seeds: &Csr,
    lines: std::ops::Range<usize>,
    prog: &[[u32; 3]],
    need: &[bool],
    interesting: &[u32],
    w: &mut [u64],
    seeded: &mut Vec<u32>,
    lists: &mut [Vec<u32>],
) {
    for (b, i) in lines.enumerate() {
        lists[b].clear();
        for &k in seeds.row(i) {
            if need[k as usize] {
                w[k as usize] ^= 1u64 << b;
                seeded.push(k);
            }
        }
    }
    let Some(&lo) = seeded.iter().min() else {
        return;
    };
    // Values only flow to larger ids: nothing below the smallest seed can change.
    let prog = &prog[prog.partition_point(|p| p[0] <= lo)..];
    for p in prog {
        w[p[0] as usize] ^= w[p[1] as usize] ^ w[p[2] as usize];
    }
    for &k in &interesting[interesting.partition_point(|&k| k < lo)..] {
        let mut x = w[k as usize];
        while x != 0 {
            lists[x.trailing_zeros() as usize].push(k);
            x &= x - 1;
        }
    }
    for &k in seeded.iter() {
        w[k as usize] = 0;
    }
    seeded.clear();
    for p in prog {
        w[p[0] as usize] = 0;
    }
}

/// Reusable per-line lowering engine.
pub struct Lowerer<'a> {
    pub f: &'a FactoredXdem,
    pub g: Graph,
    /// `F` node -> primitive axes anchored on it.
    xf_by: Csr,
    /// `B` node -> primitive axes anchored on it.
    xb_by: Csr,
    /// Primitive axis -> derived axes having it as a parent.
    der_by: Csr,
    pf: Propagator,
    pb: Propagator,
    bulk: Option<Box<Bulk>>,
    breach: Vec<u32>,
    acc_e: Vec<u8>,
    acc_l: Vec<u8>,
    seen: Vec<u8>,
    touched: Vec<u32>,
    tmark: Vec<u8>,
    ttouched: Vec<u32>,
    colmark: Vec<u8>,
}

impl<'a> Lowerer<'a> {
    pub fn new(f: &'a FactoredXdem) -> Self {
        let a_cnt = f.num_axes();
        let mut xf = Csr::with_capacity(a_cnt, a_cnt);
        let mut xb = Csr::with_capacity(a_cnt, a_cnt);
        let mut der = Csr::with_capacity(a_cnt, a_cnt);
        for a in 0..a_cnt {
            if !f.is_derived(a) {
                if f.ax_xf[a] != NONE {
                    xf.idx.push(f.ax_xf[a]);
                }
                if f.ax_xb[a] != NONE {
                    xb.idx.push(f.ax_xb[a]);
                }
            } else {
                der.idx.extend_from_slice(f.parents(a));
            }
            xf.close_row();
            xb.close_row();
            der.close_row();
        }
        Lowerer {
            f,
            g: f.graph(),
            xf_by: xf.transpose(f.nf),
            xb_by: xb.transpose(f.nb),
            der_by: der.transpose(a_cnt),
            pf: Propagator::new(f.nf),
            pb: Propagator::new(f.nb),
            bulk: None,
            breach: Vec::new(),
            acc_e: vec![0; a_cnt],
            acc_l: vec![0; a_cnt],
            seen: vec![0; a_cnt],
            touched: Vec::new(),
            tmark: vec![0; a_cnt],
            ttouched: Vec::new(),
            colmark: vec![0; f.d + f.o],
        }
    }

    /// A lowerer for chronological sweeps: lines are settled 64 at a time (see [`Bulk`]).
    /// Results are identical to [`Lowerer::new`] except that `LineLow::reach` is restricted to
    /// the nodes that matter.
    pub fn new_bulk(f: &'a FactoredXdem) -> Self {
        let mut lw = Lowerer::new(f);
        let mut f_int: Vec<u32> = f.rot_ctrl.clone();
        f_int.extend((0..f.nf as u32).filter(|&k| !lw.xf_by.row(k as usize).is_empty()));
        f_int.sort_unstable();
        f_int.dedup();
        let b_int: Vec<u32> = (0..f.nb as u32).filter(|&k| !lw.xb_by.row(k as usize).is_empty()).collect();
        let (f_prog, f_need) = needed_prog(&f.f_def, &f_int);
        let (b_prog, b_need) = needed_prog(&f.b_def, &b_int);
        lw.bulk = Some(Box::new(Bulk {
            f_prog,
            b_prog,
            f_need,
            b_need,
            f_int,
            b_int,
            fw: vec![0; f.nf],
            bw: vec![0; f.nb],
            seeded: Vec::new(),
            f_lists: vec![Vec::new(); 64],
            b_lists: vec![Vec::new(); 64],
            base: 0,
            len: 0,
            tau: false,
        }));
        lw
    }

    #[inline]
    fn tau_toggle(&mut self, a: u32) {
        let au = a as usize;
        if self.tmark[au] & 2 == 0 {
            self.tmark[au] |= 2;
            self.ttouched.push(a);
        }
        self.tmark[au] ^= 1;
    }

    /// Lower line `i`. `want_tau` also evaluates the strict-sign row (forward and backward).
    pub fn lower_line(&mut self, i: usize, want_tau: bool, out: &mut LineLow) {
        let f = self.f;
        let mut fr = std::mem::take(&mut out.reach);
        let mut br = std::mem::take(&mut self.breach);
        fr.clear();
        br.clear();
        if let Some(mut bk) = self.bulk.take() {
            if i < bk.base || i >= bk.base + bk.len || (want_tau && !bk.tau) {
                let lo = i & !63;
                let hi = (lo + 64).min(f.num_lines());
                let b = &mut *bk;
                bulk_reach(&f.l_f, lo..hi, &b.f_prog, &b.f_need, &b.f_int, &mut b.fw, &mut b.seeded, &mut b.f_lists);
                if want_tau {
                    bulk_reach(&f.l_b, lo..hi, &b.b_prog, &b.b_need, &b.b_int, &mut b.bw, &mut b.seeded, &mut b.b_lists);
                }
                b.base = lo;
                b.len = hi - lo;
                b.tau = want_tau;
            }
            fr.extend_from_slice(&bk.f_lists[i - bk.base]);
            if want_tau {
                br.extend_from_slice(&bk.b_lists[i - bk.base]);
            }
            self.bulk = Some(bk);
        } else {
            self.pf.reach(&self.g.f_fan, f.l_f.row(i), &mut fr);
            if want_tau {
                self.pb.reach(&self.g.b_fan, f.l_b.row(i), &mut br);
            }
        }
        self.finish_line(want_tau, &fr, &br, out);
        out.reach = fr;
        self.breach = br;
    }

    /// Exponents and strict signs from the forward / backward nodes at 1.
    fn finish_line(&mut self, want_tau: bool, fr: &[u32], br: &[u32], out: &mut LineLow) {
        let f = self.f;
        out.rots.clear();
        out.early.clear();
        out.late.clear();
        out.tau.clear();
        for &k in fr {
            for &r in self.g.rot_by_ctrl.row(k as usize) {
                out.rots.push(r);
                let a = f.rot_axis[r as usize] as usize;
                let c = if f.rot_neg[r as usize] != 0 { 3u8 } else { 1u8 };
                if self.seen[a] == 0 {
                    self.seen[a] = 1;
                    self.touched.push(a as u32);
                }
                if (r as usize) < f.rtc {
                    self.acc_e[a] = (self.acc_e[a] + c) & 3;
                } else {
                    self.acc_l[a] = (self.acc_l[a] + c) & 3;
                }
            }
        }
        self.touched.sort_unstable();
        for &a in &self.touched {
            let au = a as usize;
            if self.acc_e[au] != 0 {
                out.early.push((a, self.acc_e[au]));
            }
            if self.acc_l[au] != 0 {
                out.late.push((a, self.acc_l[au]));
            }
            self.acc_e[au] = 0;
            self.acc_l[au] = 0;
            self.seen[au] = 0;
        }
        self.touched.clear();
        if want_tau {
            for &k in fr {
                let k = k as usize;
                for j in self.xf_by.off[k] as usize..self.xf_by.off[k + 1] as usize {
                    let a = self.xf_by.idx[j];
                    self.tau_toggle(a);
                    for q in self.der_by.off[a as usize] as usize..self.der_by.off[a as usize + 1] as usize {
                        let dax = self.der_by.idx[q];
                        self.tau_toggle(dax);
                    }
                }
            }
            for &k in br {
                let k = k as usize;
                for j in self.xb_by.off[k] as usize..self.xb_by.off[k + 1] as usize {
                    let a = self.xb_by.idx[j];
                    self.tau_toggle(a);
                    for q in self.der_by.off[a as usize] as usize..self.der_by.off[a as usize + 1] as usize {
                        let dax = self.der_by.idx[q];
                        self.tau_toggle(dax);
                    }
                }
            }
            for &a in &self.ttouched {
                if self.tmark[a as usize] & 1 != 0 {
                    out.tau.push(a);
                }
                self.tmark[a as usize] = 0;
            }
            self.ttouched.clear();
            out.tau.sort_unstable();
        }
    }

    /// XOR of the resolved images of every axis with exponent 2 in `side` (`B_i^s`), toggled
    /// into the column scratch; call [`Self::take_cols`] to collect.
    pub fn fold_into(&mut self, side: &[(u32, u8)], ax: &Axes) {
        for &(a, e) in side {
            if e == 2 {
                for &c in ax.img.row(a as usize) {
                    self.colmark[c as usize] ^= 1;
                }
            }
        }
    }

    /// Toggle explicit columns into the column scratch.
    pub fn cols_into(&mut self, cols: &[u32]) {
        for &c in cols {
            self.colmark[c as usize] ^= 1;
        }
    }

    /// Collect (ascending) and clear the column scratch. `cand` lists every column that may be
    /// set; pass the union of the toggled lists (duplicates allowed).
    pub fn take_cols(&mut self, cand: &mut Vec<u32>, out: &mut Vec<u32>) {
        out.clear();
        for &c in cand.iter() {
            if self.colmark[c as usize] != 0 {
                self.colmark[c as usize] = 0;
                out.push(c);
            }
        }
        out.sort_unstable();
        cand.clear();
    }

    /// `f_i^compat = f_i ^ B_i^< ^ B_i^>` (ascending columns).
    pub fn compat_flips(&mut self, i: usize, low: &LineLow, ax: &Axes, out: &mut Vec<u32>) {
        let f = self.f;
        let mut cand: Vec<u32> = f.l_flip.row(i).to_vec();
        self.cols_into(f.l_flip.row(i));
        for side in [&low.early, &low.late] {
            for &(a, e) in side.iter() {
                if e == 2 {
                    cand.extend_from_slice(ax.img.row(a as usize));
                }
            }
            self.fold_into(side, ax);
        }
        self.take_cols(&mut cand, out);
    }
}

/// Global canonical-normalisation summary (spec §4.1 predicates). One full lowering pass.
#[derive(Clone, Debug, Default)]
pub struct Norm {
    /// Axes with an odd early exponent on some line.
    pub early_odd: Vec<u64>,
    /// Axes with an odd late exponent on some line (`late_axes`).
    pub late_odd: Vec<u64>,
    /// Lines with at least one odd exponent.
    pub rotates: Vec<u64>,
    pub num_rotating: usize,
    /// `r2b_available` predicates (1)-(3) of §4.1 and the reason when they fail.
    pub r2b: (bool, String),
}

fn bits_list(w: &[u64]) -> Vec<usize> {
    let mut out = Vec::new();
    for (i, &x) in w.iter().enumerate() {
        let mut x = x;
        while x != 0 {
            out.push(i * 64 + x.trailing_zeros() as usize);
            x &= x - 1;
        }
    }
    out
}

impl Norm {
    pub fn compute(f: &FactoredXdem) -> Norm {
        let ax = f.resolve_axes();
        Self::compute_with(f, &ax)
    }

    pub fn compute_with(f: &FactoredXdem, ax: &Axes) -> Norm {
        let a_cnt = f.num_axes();
        let m = f.num_lines();
        let mut n = Norm {
            early_odd: vec![0; words_for(a_cnt)],
            late_odd: vec![0; words_for(a_cnt)],
            rotates: vec![0; words_for(m)],
            num_rotating: 0,
            r2b: (true, String::new()),
        };
        let mut lw = Lowerer::new_bulk(f);
        let mut low = LineLow::default();
        let mut cf: Vec<u32> = Vec::new();
        for i in 0..m {
            lw.lower_line(i, false, &mut low);
            let mut rot = false;
            for &(a, e) in &low.early {
                if e & 1 != 0 {
                    n.early_odd[(a >> 6) as usize] |= 1u64 << (a & 63);
                    rot = true;
                }
            }
            for &(a, e) in &low.late {
                if e & 1 != 0 {
                    n.late_odd[(a >> 6) as usize] |= 1u64 << (a & 63);
                    rot = true;
                }
            }
            if rot {
                n.rotates[i >> 6] |= 1u64 << (i & 63);
                n.num_rotating += 1;
            }
            if i >= f.tc && n.r2b.0 {
                if rot {
                    n.r2b = (false, format!("line {i} (index >= tc) carries a rotation"));
                } else {
                    lw.compat_flips(i, &low, ax, &mut cf);
                    if let Some(&c) = cf.first() {
                        if (c as usize) < f.d {
                            n.r2b = (false, format!("line {i} (index >= tc) flips detector D{c}"));
                        }
                    }
                }
            }
        }
        if n.r2b.0 {
            for a in bits_list(&n.late_odd) {
                if let Some(&c) = ax.img.row(a).first() {
                    if (c as usize) < f.d {
                        n.r2b = (false, format!("late axis Q{a} has detector D{c} in its img"));
                        break;
                    }
                }
            }
        }
        n
    }

    /// `rotatable_axes()`: axes with an odd exponent on either side of some line.
    pub fn rotatable_axes(&self) -> Vec<usize> {
        let u: Vec<u64> = self.early_odd.iter().zip(&self.late_odd).map(|(a, b)| a | b).collect();
        bits_list(&u)
    }
    pub fn late_axes(&self) -> Vec<usize> {
        bits_list(&self.late_odd)
    }
    #[inline]
    pub fn line_rotates(&self, i: usize) -> bool {
        (self.rotates[i >> 6] >> (i & 63)) & 1 != 0
    }
    #[inline]
    pub fn is_late(&self, a: usize) -> bool {
        (self.late_odd[a >> 6] >> (a & 63)) & 1 != 0
    }

    /// `invisible_residues()`: `rank(img) - rank(img|_D)` over the early odd axes.
    pub fn invisible_residues(&self, f: &FactoredXdem, ax: &Axes) -> usize {
        if f.o == 0 {
            return 0;
        }
        let mut e = SparseGf2::new(f.d + f.o, f.d + f.o);
        let mut v: Vec<u32> = Vec::new();
        for a in bits_list(&self.early_odd) {
            v.clear();
            v.extend_from_slice(ax.img.row(a));
            e.reduce_or_insert(&mut v);
        }
        e.pivots().filter(|&p| p as usize >= f.d).count()
    }
}

impl FactoredXdem {
    /// Canonical-normalisation summary (one full lowering pass; cache the result).
    pub fn norm(&self) -> Norm {
        Norm::compute(self)
    }
    pub fn rotatable_axes(&self) -> Vec<usize> {
        self.norm().rotatable_axes()
    }
    pub fn late_axes(&self) -> Vec<usize> {
        self.norm().late_axes()
    }
    pub fn num_rotating(&self) -> usize {
        self.norm().num_rotating
    }
    pub fn invisible_residues(&self) -> usize {
        let ax = self.resolve_axes();
        Norm::compute_with(self, &ax).invisible_residues(self, &ax)
    }
    /// §4.1 `r2b_available` predicates (without the §5.3 cut-insertion certificate).
    pub fn r2b_predicates(&self) -> (bool, String) {
        self.norm().r2b
    }
    /// Full standalone `R2b` capability: §4.1 predicates plus §5.2 / §5.3 certification.
    pub fn r2b_available(&self) -> (bool, String) {
        match super::validate::validate_r2b(self) {
            Ok(()) => (true, String::new()),
            Err(e) => (false, e.to_string()),
        }
    }
    /// `open_port` `line_rotates` for one line.
    pub fn line_rotates(&self, i: usize) -> bool {
        let mut lw = Lowerer::new(self);
        let mut low = LineLow::default();
        lw.lower_line(i, false, &mut low);
        low.rotates()
    }
}

/// Sparse GF(2) eliminator with lowest-index pivots restricted to key columns `< key`.
/// Rows are ascending index lists; columns `>= key` ride along as payload.
pub struct SparseGf2 {
    key: u32,
    piv_row: Vec<u32>,
    rows: Vec<Vec<u32>>,
    tmp: Vec<u32>,
}

impl SparseGf2 {
    pub fn new(key: usize, _ncols: usize) -> Self {
        SparseGf2 { key: key as u32, piv_row: vec![NONE; key], rows: Vec::new(), tmp: Vec::new() }
    }
    /// Reduce `v` (ascending). Returns `true` when `v` became a new pivot row (moved out);
    /// otherwise `v` holds the payload residual (all entries `>= key`).
    pub fn reduce_or_insert(&mut self, v: &mut Vec<u32>) -> bool {
        loop {
            let Some(&p) = v.first() else {
                return false;
            };
            if p >= self.key {
                return false;
            }
            let r = self.piv_row[p as usize];
            if r == NONE {
                self.piv_row[p as usize] = self.rows.len() as u32;
                self.rows.push(std::mem::take(v));
                return true;
            }
            self.tmp.clear();
            super::xor_sorted_into(v, &self.rows[r as usize], &mut self.tmp);
            std::mem::swap(v, &mut self.tmp);
        }
    }
    pub fn rank(&self) -> usize {
        self.rows.len()
    }
    pub fn pivots(&self) -> impl Iterator<Item = u32> + '_ {
        self.rows.iter().map(|r| r[0])
    }
}

/// Result of `lower_to_v1()`.
#[derive(Clone, Debug)]
pub struct LoweredV1 {
    pub file: XdemFile,
    /// `ext_id -> v1 line id` (`NONE` for unused ids). v1 line ids equal `xdem 3` line ids.
    pub ext_to_line: Vec<u32>,
}

fn lowered_line(
    lw: &mut Lowerer,
    ax: &Axes,
    i: usize,
    low: &mut LineLow,
    flips: &mut Vec<u32>,
) {
    lw.lower_line(i, true, low);
    lw.compat_flips(i, low, ax, flips);
}

/// Lower to a flat `XdemFile` (`xdem 1`): chronological lines carrying `(f_i^compat, T_i,
/// odd E_i^<, odd E_i^>)` with per-line, per-side `e = 2` folding. `input` records become
/// `p = 0` lines. Refuses models that are not flat-lowerable (§5.2).
///
/// Validates §5.2 and lowers in a single reverse pass (~3x faster than separate sweeps).
pub fn lower_to_v1(f: &FactoredXdem) -> Result<LoweredV1> {
    super::validate::validate_and_lower_v1(f)
}

/// [`lower_to_v1`] without the §5.2 certificate (the caller has already run `validate_flat`).
pub fn lower_to_v1_unchecked(f: &FactoredXdem) -> Result<LoweredV1> {
    let ax = f.resolve_axes();
    let n = f.d + f.o;
    if n as i64 > crate::xdem::MAX_COLUMNS {
        return Err(XtimError::Capacity("xdem3: too many columns for xdem 1".into()));
    }
    let (nw, rw) = (words_for(n), words_for(f.r));
    let a_cnt = f.num_axes();
    let mut axes = Vec::with_capacity(a_cnt);
    for a in 0..a_cnt {
        let mut img = Bits { w: vec![0u64; nw] };
        for &c in ax.img.row(a) {
            img.w[(c >> 6) as usize] |= 1u64 << (c & 63);
        }
        let mut k = vec![0u64; rw];
        for &g in ax.g.row(a) {
            k[(g >> 6) as usize] |= 1u64 << (g & 63);
        }
        axes.push(Axis { img, k, hidden: ax.h.row(a).iter().map(|&h| h as i32).collect(), b: ax.sign[a] });
    }
    let m = f.num_lines();
    let mut file = XdemFile {
        extended: true,
        d: f.d,
        o: f.o,
        r: f.r,
        m: f.m,
        tc: f.tc,
        axes,
        p: f.line_p.clone(),
        flip_off: Vec::with_capacity(m + 1),
        flip_cols: Vec::new(),
        tau_off: Vec::with_capacity(m + 1),
        tau_ax: Vec::new(),
        rot_off: Vec::with_capacity(m + 1),
        rot: Vec::new(),
        late_off: Vec::with_capacity(m + 1),
        late: Vec::new(),
        src_line: Vec::with_capacity(m),
    };
    file.flip_off.push(0);
    file.tau_off.push(0);
    file.rot_off.push(0);
    file.late_off.push(0);
    let mut lw = Lowerer::new_bulk(f);
    let mut low = LineLow::default();
    let mut flips: Vec<u32> = Vec::new();
    for i in 0..m {
        lowered_line(&mut lw, &ax, i, &mut low, &mut flips);
        file.flip_cols.extend(flips.iter().map(|&c| c as i32));
        file.flip_off.push(file.flip_cols.len() as u64);
        file.tau_ax.extend(low.tau.iter().map(|&a| a as i32));
        file.tau_off.push(file.tau_ax.len() as u64);
        for &(a, e) in &low.early {
            if e & 1 != 0 {
                file.rot.push(Rot { axis: a as i32, e });
            }
        }
        file.rot_off.push(file.rot.len() as u64);
        for &(a, e) in &low.late {
            if e & 1 != 0 {
                file.late.push(Rot { axis: a as i32, e });
            }
        }
        file.late_off.push(file.late.len() as u64);
        file.src_line.push((a_cnt + 2 + i) as i32);
    }
    Ok(LoweredV1 { file, ext_to_line: f.input_lines() })
}

fn push_num(out: &mut Vec<u8>, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut n = 0;
    loop {
        buf[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
        if v == 0 {
            break;
        }
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n]);
    }
}

/// Streaming `lower_to_v1()`: writes canonical `xdem 1` text (byte-identical to
/// `xdem::emit(&lower_to_v1(f)?.file)`) without materialising dense axes or line tables.
/// Returns `(lines, axes)`. Refuses models that are not flat-lowerable (§5.2).
pub fn lower_to_v1_text<W: Write>(f: &FactoredXdem, w: &mut W) -> Result<(usize, usize)> {
    super::validate::validate_flat(f)?;
    lower_to_v1_text_unchecked(f, w)
}

/// [`lower_to_v1_text`] without the §5.2 certificate.
pub fn lower_to_v1_text_unchecked<W: Write>(f: &FactoredXdem, w: &mut W) -> Result<(usize, usize)> {
    let io = |e: std::io::Error| XtimError::InvalidArg(format!("xdem3: write failed: {e}"));
    let ax = f.resolve_axes();
    let d = f.d as u32;
    let mut out: Vec<u8> = Vec::with_capacity(1 << 16);
    out.extend_from_slice(
        format!(
            "xdem 1 detectors {} observables {} gauge {} hidden {} tc {}\n",
            f.d, f.o, f.r, f.m, f.tc
        )
        .as_bytes(),
    );
    let target = |out: &mut Vec<u8>, c: u32| {
        if c < d {
            out.extend_from_slice(b" D");
            push_num(out, c);
        } else {
            out.extend_from_slice(b" L");
            push_num(out, c - d);
        }
    };
    for a in 0..f.num_axes() {
        out.extend_from_slice(b"axis Q");
        push_num(&mut out, a as u32);
        if ax.sign[a] != 0 {
            out.extend_from_slice(b" sign -");
        }
        if !ax.img.row(a).is_empty() {
            out.extend_from_slice(b" img");
            for &c in ax.img.row(a) {
                target(&mut out, c);
            }
        }
        if !ax.g.row(a).is_empty() {
            out.extend_from_slice(b" gauge");
            for &g in ax.g.row(a) {
                out.extend_from_slice(b" g");
                push_num(&mut out, g);
            }
        }
        if !ax.h.row(a).is_empty() {
            out.extend_from_slice(b" hidden");
            for &h in ax.h.row(a) {
                out.extend_from_slice(b" h");
                push_num(&mut out, h);
            }
        }
        out.push(b'\n');
        if out.len() >= 1 << 16 {
            w.write_all(&out).map_err(io)?;
            out.clear();
        }
    }
    let mut lw = Lowerer::new_bulk(f);
    let mut low = LineLow::default();
    let mut flips: Vec<u32> = Vec::new();
    let mut ps = String::new();
    let mut last_p = f64::NAN;
    for i in 0..f.num_lines() {
        lowered_line(&mut lw, &ax, i, &mut low, &mut flips);
        out.extend_from_slice(b"error(");
        let p = f.line_p[i];
        if p.to_bits() != last_p.to_bits() {
            ps.clear();
            push_g17(&mut ps, p);
            last_p = p;
        }
        out.extend_from_slice(ps.as_bytes());
        out.push(b')');
        for &c in &flips {
            target(&mut out, c);
        }
        if !low.tau.is_empty() {
            out.extend_from_slice(b" x");
            for &a in &low.tau {
                out.extend_from_slice(b" Q");
                push_num(&mut out, a);
            }
        }
        for (kw, side) in [(&b" rot"[..], &low.early), (&b" late"[..], &low.late)] {
            let mut first = true;
            for &(a, e) in side.iter() {
                if e & 1 != 0 {
                    if first {
                        out.extend_from_slice(kw);
                        first = false;
                    }
                    out.extend_from_slice(if e == 1 { b" +Q" } else { b" -Q" });
                    push_num(&mut out, a);
                }
            }
        }
        out.push(b'\n');
        if out.len() >= 1 << 16 {
            w.write_all(&out).map_err(io)?;
            out.clear();
        }
    }
    w.write_all(&out).map_err(io)?;
    Ok((f.num_lines(), f.num_axes()))
}
