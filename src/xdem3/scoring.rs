//! Scoring on `FactoredXdem`: `Correction::None`, `R2b` and `Optimal` (spec §4.2, §4.3).
//!
//! * Uncorrected laws use raw flips and raw mod-4 `rot` exponents.
//! * `R2b`: lazy per-line, per-side `e = 2` normalisation (`B_i^s`, `f_i^compat`), normalised
//!   late correction `eta_K,compat`, applied-`K` laws by per-rot control selection
//!   (`truth[k] ^ hyp_pre[k]` on late rots) with the `B_H^>` offset fix on both corrected laws,
//!   and the complete `c` fallback rule.
//! * `Optimal`: `K` strings built from the hypothesis composite `(eta, tau_end)` with the full
//!   forward + backward strict sign, evaluated as a conditional law over the extended axis set.
//!
//! Every law is evaluated by [`SparseElim`] (sequential conditional reveal), so no dense
//! `A x r` or `A x n` table is ever built.

use super::compile::FastMap;
use super::elim::{AxisIndex, AxisSrc, Coins, SparseElim};
use super::lower::{LineLow, Lowerer, Norm};
use super::{xor_reduce, Csr, FactoredXdem, Propagator, NONE};
use crate::bits::words_for;
use crate::error::{Result, XtimError};
use crate::scoring::{Correction, LinesAction};

/// Result of scoring one `(truth, hyp, dets)` shot.
#[derive(Clone, Debug, PartialEq)]
pub struct ScoreOut {
    pub score: f64,
    pub action: LinesAction,
    /// Observable correction bits `c` (`None`/`R2b`) or the frame (`Optimal`), one byte each.
    pub c: Vec<u8>,
}

/// Exported normalised `R2b` correction of a hypothesis.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct R2bCorrection {
    /// `(axis, eta_K,compat)` nonzero, ascending axis.
    pub eta: Vec<(u32, u8)>,
    /// Late axes with `tau_K = 1`, ascending.
    pub tau: Vec<u32>,
}

/// One observable of the optimal correction.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KObsV3 {
    pub lossy: bool,
    pub p: Vec<u32>,
    pub s: Vec<u32>,
    pub y: u8,
    pub frame: u8,
}

#[derive(Clone, Debug, Default)]
struct LineNorm {
    /// Columns of `B_i^< ^ B_i^>`.
    b_all: Vec<u32>,
    /// Columns of `B_i^>`.
    b_late: Vec<u32>,
    /// Axes with `E_i^>(a) = 2`.
    e2_late: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
struct KRow {
    lossy: bool,
    p: Vec<u32>,
    s: Vec<u32>,
    y: u8,
    e0: u8,
    ts: u8,
}

#[derive(Clone, Debug, Default)]
struct KStr {
    img: Vec<u32>,
    k: Vec<(u32, u64)>,
    exp: u8,
    k_idx: i32,
}

struct ExtSrc<'a> {
    base: &'a AxisIndex,
    nb: usize,
    strs: &'a [KStr],
}

impl<'a> AxisSrc for ExtSrc<'a> {
    #[inline(always)]
    fn img(&self, a: usize) -> &[u32] {
        if a < self.nb {
            self.base.img.row(a)
        } else {
            &self.strs[a - self.nb].img
        }
    }
    #[inline(always)]
    fn k(&self, a: usize) -> &[(u32, u64)] {
        if a < self.nb {
            self.base.k(a)
        } else {
            &self.strs[a - self.nb].k
        }
    }
    #[inline(always)]
    fn sign(&self, a: usize) -> bool {
        a < self.nb && self.base.sign[a] != 0
    }
    #[inline(always)]
    fn lam(&self, j: usize) -> &[(u32, u64)] {
        self.base.lam(j)
    }
    /// Observable `k` owns the virtual gauge bit `r + k` (the `delta` part of the `K` strings):
    /// every string image is `Phi|_O`-linear in `[kappa | delta]` with this extra dual bit.
    #[inline(always)]
    fn lam_extra(&self, j: usize) -> Option<usize> {
        (j >= self.base.d).then(|| self.base.r + (j - self.base.d))
    }
    #[inline(always)]
    fn lam_ok(&self) -> bool {
        self.base.lam_ok
    }
}

struct Eval {
    in_det: bool,
    k: u32,
    obs_ok: bool,
}

/// Scorer over one factored model.
pub struct ScorerV3<'a> {
    pub f: &'a FactoredXdem,
    ix: std::sync::Arc<AxisIndex>,
    ax_g: Csr,
    ax_h: Csr,
    f_fan: Csr,
    b_fan: Csr,
    rot_by_ctrl: Csr,
    lw: Lowerer<'a>,
    cache: FastMap<u32, LineNorm>,
    norm: Option<Norm>,
    pf: Propagator,
    pb: Propagator,
    reach: Vec<u32>,
    fbits: Vec<u64>,
    bbits: Vec<u64>,
    fset: Vec<u32>,
    bset: Vec<u32>,
    eacc: Vec<u8>,
    etouch: Vec<u32>,
    elim: SparseElim,
    coins: Coins,
    colmark: Vec<u8>,
    cols: Vec<u32>,
    xo: Vec<u64>,
    free: Vec<u32>,
    nw: usize,
    wo: usize,
}

fn get(w: &[u64], j: usize) -> bool {
    (w[j >> 6] >> (j & 63)) & 1 != 0
}
fn flip(w: &mut [u64], j: usize) {
    w[j >> 6] ^= 1u64 << (j & 63);
}

impl<'a> ScorerV3<'a> {
    pub fn new(f: &'a FactoredXdem) -> Self {
        let ix = AxisIndex::build(f);
        let ax = f.resolve_axes();
        let g = f.graph();
        let n = f.d + f.o;
        let hub = ix.hub;
        ScorerV3 {
            f,
            ax_g: ax.g,
            ax_h: ax.h,
            f_fan: g.f_fan,
            b_fan: g.b_fan,
            rot_by_ctrl: g.rot_by_ctrl,
            lw: Lowerer::new(f),
            cache: FastMap::default(),
            norm: None,
            pf: Propagator::new(f.nf),
            pb: Propagator::new(f.nb),
            reach: Vec::new(),
            fbits: vec![0; f.nf / 64 + 1],
            bbits: vec![0; f.nb / 64 + 1],
            fset: Vec::new(),
            bset: Vec::new(),
            eacc: vec![0; f.num_axes()],
            etouch: Vec::new(),
            elim: SparseElim::with_dims(f.num_axes() + 3 * f.o + 1, n, f.r + f.o, hub),
            coins: Coins::new(0x5C0E),
            colmark: vec![0; n],
            cols: Vec::new(),
            xo: vec![0; words_for(f.o).max(1)],
            free: Vec::new(),
            nw: words_for(n).max(1),
            wo: words_for(f.o).max(1),
            ix: std::sync::Arc::new(ix),
        }
    }

    fn check(&self, ids: &[u32]) -> Result<Vec<u32>> {
        let m = self.f.num_lines();
        if let Some(&x) = ids.iter().find(|&&x| x as usize >= m) {
            return Err(XtimError::InvalidArg(format!("xdem3: line id {x} out of range (model has {m} lines)")));
        }
        let mut v = ids.to_vec();
        xor_reduce(&mut v);
        Ok(v)
    }

    /// Canonical-normalisation summary (cached).
    pub fn norm(&mut self) -> &Norm {
        if self.norm.is_none() {
            self.norm = Some(Norm::compute(self.f));
        }
        self.norm.as_ref().unwrap()
    }

    fn line_norm(&mut self, i: u32) -> &LineNorm {
        if !self.cache.contains_key(&i) {
            let mut low = LineLow::default();
            self.lw.lower_line(i as usize, false, &mut low);
            let mut ln = LineNorm::default();
            let mut cand: Vec<u32> = Vec::new();
            for (which, side) in [&low.early, &low.late].into_iter().enumerate() {
                for &(a, e) in side.iter() {
                    if e == 2 {
                        for &c in self.ix.img.row(a as usize) {
                            self.colmark[c as usize] ^= 1;
                            cand.push(c);
                        }
                        if which == 1 {
                            ln.e2_late.push(a);
                        }
                    }
                }
                if which == 1 {
                    // b_late: recompute from the late side only.
                    let mut late: Vec<u32> = Vec::new();
                    for &(a, e) in side.iter() {
                        if e == 2 {
                            late.extend_from_slice(self.ix.img.row(a as usize));
                        }
                    }
                    xor_reduce(&mut late);
                    ln.b_late = late;
                }
            }
            for &c in &cand {
                if self.colmark[c as usize] != 0 {
                    self.colmark[c as usize] = 0;
                    ln.b_all.push(c);
                }
            }
            ln.b_all.sort_unstable();
            self.cache.insert(i, ln);
        }
        &self.cache[&i]
    }

    /// Raw flips of a line set into a dense row.
    fn flips_row(&self, lines: &[u32], row: &mut [u64]) {
        for &l in lines {
            for &c in self.f.l_flip.row(l as usize) {
                flip(row, c as usize);
            }
        }
    }

    /// Accumulate `c_r [F_k]` of the forward values of `lines` over one side of `rtc`.
    fn acc_eta(&mut self, lines: &[u32], early: bool, late: bool) {
        let f = self.f;
        let mut seeds: Vec<u32> = Vec::new();
        for &l in lines {
            seeds.extend_from_slice(f.l_f.row(l as usize));
        }
        self.reach.clear();
        self.pf.reach(&self.f_fan, &seeds, &mut self.reach);
        for &k in &self.reach {
            for &r in self.rot_by_ctrl.row(k as usize) {
                let is_early = (r as usize) < f.rtc;
                if (is_early && !early) || (!is_early && !late) {
                    continue;
                }
                let a = f.rot_axis[r as usize] as usize;
                if self.eacc[a] & 4 == 0 {
                    self.eacc[a] |= 4;
                    self.etouch.push(a as u32);
                }
                let c = if f.rot_neg[r as usize] != 0 { 3 } else { 1 };
                self.eacc[a] = 4 | ((self.eacc[a] + c) & 3);
            }
        }
    }

    fn take_eta(&mut self, out: &mut Vec<(u32, u8)>) {
        out.clear();
        self.etouch.sort_unstable();
        for &a in &self.etouch {
            let e = self.eacc[a as usize] & 3;
            self.eacc[a as usize] = 0;
            if e != 0 {
                out.push((a, e));
            }
        }
        self.etouch.clear();
    }

    /// Raw composite exponents of a line set.
    fn eta_raw(&mut self, lines: &[u32], out: &mut Vec<(u32, u8)>) {
        self.acc_eta(lines, true, true);
        self.take_eta(out);
    }

    /// Applied-`K` exponents: early rots see `lines`, late rots see `lines ^ hyp_pre`.
    fn eta_corrected(&mut self, lines: &[u32], hyp_pre: &[u32], out: &mut Vec<(u32, u8)>) {
        self.acc_eta(lines, true, false);
        let mut x: Vec<u32> = lines.iter().chain(hyp_pre).copied().collect();
        xor_reduce(&mut x);
        self.acc_eta(&x, false, true);
        self.take_eta(out);
    }

    /// `eta_K,compat = eta^>(H_pre) + 2 b_H^>`.
    fn eta_k(&mut self, hyp_pre: &[u32], out: &mut Vec<(u32, u8)>) {
        self.acc_eta(hyp_pre, false, true);
        for &i in hyp_pre {
            let e2 = self.line_norm(i).e2_late.clone();
            for a in e2 {
                let au = a as usize;
                if self.eacc[au] & 4 == 0 {
                    self.eacc[au] |= 4;
                    self.etouch.push(a);
                }
                self.eacc[au] = 4 | ((self.eacc[au] + 2) & 3);
            }
        }
        self.take_eta(out);
    }

    /// Evaluate strict-sign node values of a line set into the bitsets (cleared by `clear_tau`).
    fn load_tau(&mut self, lines: &[u32]) {
        let f = self.f;
        let mut seeds: Vec<u32> = Vec::new();
        for &l in lines {
            seeds.extend_from_slice(f.l_f.row(l as usize));
        }
        self.fset.clear();
        self.pf.reach(&self.f_fan, &seeds, &mut self.fset);
        for &k in &self.fset {
            self.fbits[(k >> 6) as usize] |= 1u64 << (k & 63);
        }
        seeds.clear();
        for &l in lines {
            seeds.extend_from_slice(f.l_b.row(l as usize));
        }
        self.bset.clear();
        self.pb.reach(&self.b_fan, &seeds, &mut self.bset);
        for &k in &self.bset {
            self.bbits[(k >> 6) as usize] |= 1u64 << (k & 63);
        }
    }

    fn clear_tau(&mut self) {
        for &k in &self.fset {
            self.fbits[(k >> 6) as usize] = 0;
        }
        for &k in &self.bset {
            self.bbits[(k >> 6) as usize] = 0;
        }
    }

    /// `tau_end(Q_a)` of the loaded line set (full forward + backward strict sign).
    fn tau(&self, a: usize) -> bool {
        let f = self.f;
        let prim = |p: usize| -> bool {
            let mut t = false;
            if f.ax_xf[p] != NONE {
                t ^= get(&self.fbits, f.ax_xf[p] as usize);
            }
            if f.ax_xb[p] != NONE {
                t ^= get(&self.bbits, f.ax_xb[p] as usize);
            }
            t
        };
        let par = f.parents(a);
        if par.is_empty() {
            prim(a)
        } else {
            par.iter().fold(false, |t, &p| t ^ prim(p as usize))
        }
    }

    /// Sequential conditional evaluation of the law `(base, eta)` against detector outcomes and
    /// (optionally) forced observable values. Leaves the observable values in `self.xo` and the
    /// free observable columns in `self.free`.
    fn eval<S: AxisSrc>(
        &mut self,
        src: &S,
        base: &[u64],
        eta: &[(u32, u8)],
        dets: &[u64],
        forced_obs: Option<&[u64]>,
    ) -> Result<Eval> {
        let (d, o) = (self.f.d, self.f.o);
        self.elim.reset();
        for &(a, e) in eta {
            self.elim.set_eta(src, a as usize, e);
        }
        self.cols.clear();
        self.cols.extend_from_slice(self.elim.touched_cols());
        self.cols.sort_unstable();
        let mut ev = Eval { in_det: true, k: 0, obs_ok: true };
        // Detector part: plain columns must match the base exactly.
        let wd = words_for(d);
        let mut diff: Vec<u64> = (0..wd).map(|w| base[w] ^ dets[w]).collect();
        if d & 63 != 0 && wd > 0 {
            diff[wd - 1] &= (1u64 << (d & 63)) - 1;
        }
        self.free.clear();
        for w in 0..self.wo {
            self.xo[w] = 0;
        }
        for k in 0..o {
            if get(base, d + k) {
                flip(&mut self.xo, k);
            }
        }
        for idx in 0..self.cols.len() {
            let j = self.cols[idx] as usize;
            let v = get(base, j);
            if j < d {
                let want = get(dets, j);
                let (free, got) = self.elim.step(src, j, v, Some(want), &mut self.coins)?;
                if !free && got != want {
                    ev.in_det = false;
                }
                diff[j >> 6] &= !(1u64 << (j & 63));
            } else {
                let k = j - d;
                let want = forced_obs.map_or(false, |fo| get(fo, k));
                let (free, got) = self.elim.step(src, j, v, Some(want), &mut self.coins)?;
                if free {
                    ev.k += 1;
                    self.free.push(k as u32);
                }
                if got != get(&self.xo, k) {
                    flip(&mut self.xo, k);
                }
            }
        }
        if diff.iter().any(|&x| x != 0) {
            ev.in_det = false;
        }
        if let Some(fo) = forced_obs {
            for w in 0..self.wo {
                if self.xo[w] != fo[w] {
                    ev.obs_ok = false;
                }
            }
        }
        self.elim.reset();
        Ok(ev)
    }

    fn pad_dets(&self, dets: &[u64]) -> Result<Vec<u64>> {
        let need = words_for(self.f.d);
        if dets.len() < need {
            return Err(XtimError::InvalidArg(format!(
                "xdem3 scorer: dets needs at least {need} u64 words for {} detectors, got {}",
                self.f.d,
                dets.len()
            )));
        }
        let wd = need.max(1);
        let mut v = vec![0u64; wd];
        let n = dets.len().min(wd);
        v[..n].copy_from_slice(&dets[..n]);
        if self.f.d & 63 != 0 {
            v[wd - 1] &= (1u64 << (self.f.d & 63)) - 1;
        }
        if self.f.d == 0 {
            v[0] = 0;
        }
        Ok(v)
    }

    fn obs_of(&self, row: &[u64]) -> Vec<u64> {
        let mut x = vec![0u64; self.wo];
        for k in 0..self.f.o {
            if get(row, self.f.d + k) {
                flip(&mut x, k);
            }
        }
        x
    }

    fn c_bytes(&self, c: &[u64]) -> Vec<u8> {
        (0..self.f.o).map(|k| u8::from(get(c, k))).collect()
    }

    /// Score one shot. `dets` holds the `D` detector outcomes as packed words.
    pub fn score(&mut self, truth: &[u32], hyp: &[u32], dets: &[u64], corr: Correction) -> Result<ScoreOut> {
        let tv = self.check(truth)?;
        let hv = self.check(hyp)?;
        let dw = self.pad_dets(dets)?;
        if corr == Correction::Optimal {
            return self.score_optimal(&tv, &hv, &dw);
        }
        let ix = self.ix.clone();
        self.score_lines(&ix, &tv, &hv, &dw, corr == Correction::R2b)
    }

    fn score_lines(
        &mut self,
        ix: &AxisIndex,
        tv: &[u32],
        hv: &[u32],
        dw: &[u64],
        r2b: bool,
    ) -> Result<ScoreOut> {
        let f = self.f;
        let nw = self.nw;
        let nlt = hv.partition_point(|&i| (i as usize) < f.tc);
        let hpre = &hv[..nlt];
        let mut eta_k: Vec<(u32, u8)> = Vec::new();
        if r2b {
            self.eta_k(hpre, &mut eta_k);
        }
        // f_H^compat observable part (fallback c).
        let mut fh = vec![0u64; nw];
        self.flips_row(hv, &mut fh);
        let mut fhc = fh.clone();
        for &i in hv {
            let b = self.line_norm(i).b_all.clone();
            for c in b {
                flip(&mut fhc, c as usize);
            }
        }
        let fallback = self.obs_of(&fhc);
        // B_H^>.
        let mut bh = vec![0u64; nw];
        if r2b {
            for &i in hpre {
                let b = self.line_norm(i).b_late.clone();
                for c in b {
                    flip(&mut bh, c as usize);
                }
            }
        }
        let mut eta: Vec<(u32, u8)> = Vec::new();
        let mut c: Vec<u64>;
        let act;
        if eta_k.is_empty() {
            self.eta_raw(hv, &mut eta);
            let e0 = self.eval(ix, &fh, &eta, dw, None)?;
            c = if e0.k == 0 && e0.in_det { self.xo.clone() } else { fallback.clone() };
            act = LinesAction::None;
        } else {
            self.eta_corrected(hv, hpre, &mut eta);
            let r1: Vec<u64> = fh.iter().zip(&bh).map(|(a, b)| a ^ b).collect();
            let e1 = self.eval(ix, &r1, &eta, dw, None)?;
            if e1.k == 0 {
                act = LinesAction::Applied;
                c = if e1.in_det { self.xo.clone() } else { fallback.clone() };
            } else {
                self.eta_raw(hv, &mut eta);
                let e0 = self.eval(ix, &fh, &eta, dw, None)?;
                if e1.k <= e0.k {
                    act = LinesAction::Applied;
                    c = fallback.clone();
                } else {
                    act = LinesAction::Withheld;
                    c = if e0.k == 0 && e0.in_det { self.xo.clone() } else { fallback.clone() };
                }
            }
        }
        c.truncate(self.wo);
        // Truth law.
        let mut ft = vec![0u64; nw];
        self.flips_row(tv, &mut ft);
        if act == LinesAction::Applied {
            self.eta_corrected(tv, hpre, &mut eta);
            for w in 0..nw {
                ft[w] ^= bh[w];
            }
        } else {
            self.eta_raw(tv, &mut eta);
        }
        let et = self.eval(ix, &ft, &eta, dw, Some(&c))?;
        let score = if et.in_det && et.obs_ok { 0.5f64.powi(et.k as i32) } else { 0.0 };
        Ok(ScoreOut { score, action: act, c: self.c_bytes(&c) })
    }

    /// Observable part of `f_H^compat` (the fallback `c`), one byte per observable.
    pub fn compat_obs(&mut self, hyp: &[u32]) -> Result<Vec<u8>> {
        let hv = self.check(hyp)?;
        let mut fhc = vec![0u64; self.nw];
        self.flips_row(&hv, &mut fhc);
        for &i in &hv {
            let b = self.line_norm(i).b_all.clone();
            for c in b {
                flip(&mut fhc, c as usize);
            }
        }
        let x = self.obs_of(&fhc);
        Ok(self.c_bytes(&x))
    }

    /// Exported normalised `R2b` correction `K(H)` (spec §4.2 item 3).
    pub fn correction_r2b(&mut self, hyp: &[u32]) -> Result<R2bCorrection> {
        let hv = self.check(hyp)?;
        let nlt = hv.partition_point(|&i| (i as usize) < self.f.tc);
        let hpre = hv[..nlt].to_vec();
        let mut out = R2bCorrection::default();
        self.eta_k(&hpre, &mut out.eta);
        let late = self.norm().late_axes();
        self.load_tau(&hpre);
        for a in late {
            if self.tau(a) {
                out.tau.push(a as u32);
            }
        }
        self.clear_tau();
        Ok(out)
    }

    // -----------------------------------------------------------------------------------------
    // Optimal
    // -----------------------------------------------------------------------------------------

    /// Build the optimal correction rows and `K` strings of a hypothesis composite.
    fn k_build(&mut self, eta_h: &[(u32, u8)], hv: &[u32]) -> Result<(Vec<KRow>, Vec<KStr>)> {
        let f = self.f;
        let (d, o) = (f.d, f.o);
        let od: Vec<u32> = eta_h.iter().filter(|x| x.1 & 1 != 0).map(|x| x.0).collect();
        let mut rows = vec![KRow::default(); o];
        let mut strs: Vec<KStr> = Vec::new();
        // Image of the eta == 2 axes.
        let mut two: Vec<u32> = Vec::new();
        for &(a, e) in eta_h {
            if e == 2 {
                two.extend_from_slice(self.ix.img.row(a as usize));
            }
        }
        xor_reduce(&mut two);
        // Touched detectors and column -> odd-axis buckets.
        let mut tdet: Vec<u32> = Vec::new();
        let mut inc: Vec<(u32, u32)> = Vec::new();
        for (s, &a) in od.iter().enumerate() {
            for &c in self.ix.img.row(a as usize) {
                inc.push((c, s as u32));
                if (c as usize) < d {
                    tdet.push(c);
                }
            }
        }
        tdet.sort_unstable();
        tdet.dedup();
        inc.sort_unstable();
        let nl = tdet.len();
        let lw = words_for(nl).max(1);
        let local = |c: u32| tdet.binary_search(&c).unwrap();
        // Omega columns (local detector coordinates).
        let mut omega = vec![0u64; nl * lw];
        let mut bits = vec![0u64; lw];
        for &a in &od {
            bits.fill(0);
            let img = self.ix.img.row(a as usize);
            let nd = img.partition_point(|&c| (c as usize) < d);
            for &c in &img[..nd] {
                flip(&mut bits, local(c));
            }
            for &c in &img[..nd] {
                let j = local(c);
                for w in 0..lw {
                    omega[j * lw + w] ^= bits[w];
                }
            }
        }
        // Greedy lowest-index column basis with combination tracking.
        let mut piv_of: FastMap<u32, usize> = FastMap::default();
        let mut bvec: Vec<Vec<u64>> = Vec::new();
        let mut bcmb: Vec<Vec<u64>> = Vec::new();
        let reduce = |v: &mut Vec<u64>, cmb: &mut Vec<u64>, piv_of: &FastMap<u32, usize>, bvec: &Vec<Vec<u64>>, bcmb: &Vec<Vec<u64>>| -> Option<u32> {
            loop {
                let w = v.iter().position(|&x| x != 0)?;
                let p = (w * 64) as u32 + v[w].trailing_zeros();
                match piv_of.get(&p) {
                    None => return Some(p),
                    Some(&i) => {
                        for x in 0..v.len() {
                            v[x] ^= bvec[i][x];
                            cmb[x] ^= bcmb[i][x];
                        }
                    }
                }
            }
        };
        for j in 0..nl {
            let mut v = omega[j * lw..(j + 1) * lw].to_vec();
            let mut cmb = vec![0u64; lw];
            flip(&mut cmb, j);
            if let Some(p) = reduce(&mut v, &mut cmb, &piv_of, &bvec, &bcmb) {
                piv_of.insert(p, bvec.len());
                bvec.push(v);
                bcmb.push(cmb);
            }
        }
        // Strict signs of the hypothesis on its odd axes.
        self.load_tau(hv);
        let tau_od: Vec<bool> = od.iter().map(|&a| self.tau(a as usize)).collect();
        self.clear_tau();
        let eta_of: FastMap<u32, u8> = eta_h.iter().copied().collect();
        let mut par = vec![0u8; od.len()];
        let mut gk: Vec<u32> = Vec::new();
        let mut phi: Vec<u32> = Vec::new();
        let mut phis: Vec<Vec<u32>> = vec![Vec::new(); o];
        let mut phik: Vec<Vec<u32>> = vec![Vec::new(); o];
        let mut nonh: Vec<bool> = vec![false; o];
        for k in 0..o {
            let lk = (d + k) as u32;
            // t_k
            let mut v = vec![0u64; lw];
            let (lo, hi) = (inc.partition_point(|x| x.0 < lk), inc.partition_point(|x| x.0 <= lk));
            for &(_, s) in &inc[lo..hi] {
                let img = self.ix.img.row(od[s as usize] as usize);
                let nd = img.partition_point(|&c| (c as usize) < d);
                for &c in &img[..nd] {
                    flip(&mut v, local(c));
                }
            }
            let mut cmb = vec![0u64; lw];
            if reduce(&mut v, &mut cmb, &piv_of, &bvec, &bcmb).is_some() {
                rows[k].lossy = true;
                continue;
            }
            let mut p: Vec<u32> = Vec::new();
            for j in 0..nl {
                if get(&cmb, j) {
                    p.push(tdet[j]);
                }
            }
            gk.clear();
            gk.extend_from_slice(&p);
            gk.push(lk);
            // S_k via column buckets.
            let mut s_list: Vec<u32> = Vec::new();
            for &c in &gk {
                let (lo, hi) = (inc.partition_point(|x| x.0 < c), inc.partition_point(|x| x.0 <= c));
                for &(_, s) in &inc[lo..hi] {
                    par[s as usize] ^= 1;
                    s_list.push(s);
                }
            }
            s_list.sort_unstable();
            s_list.dedup();
            let mut sk: Vec<u32> = Vec::new();
            let (mut bs, mut ts, mut qs) = (0u8, 0u8, 0u32);
            phi.clear();
            let mut pk: Vec<u32> = Vec::new();
            let mut ph: Vec<u32> = Vec::new();
            for &s in &s_list {
                if par[s as usize] != 0 {
                    let a = od[s as usize];
                    sk.push(a);
                    phi.extend_from_slice(self.ix.img.row(a as usize));
                    pk.extend_from_slice(self.ax_g.row(a as usize));
                    ph.extend_from_slice(self.ax_h.row(a as usize));
                    bs ^= self.ix.sign[a as usize];
                    ts ^= u8::from(tau_od[s as usize]);
                    qs += eta_of[&a] as u32;
                }
                par[s as usize] = 0;
            }
            xor_reduce(&mut phi);
            xor_reduce(&mut pk);
            xor_reduce(&mut ph);
            if phi.first().map_or(false, |&c| (c as usize) < d) {
                return Err(XtimError::Internal("xdem3: optimal correction string has a detector image".into()));
            }
            let y = u8::from(phi.binary_search(&lk).is_ok());
            // n2 = <Two, g_k>
            let mut n2 = 0u8;
            for &c in &gk {
                n2 ^= u8::from(two.binary_search(&c).is_ok());
            }
            let q = (qs + y as u32) & 3;
            if q & 1 != 0 {
                return Err(XtimError::Internal("xdem3: odd phase in the optimal correction".into()));
            }
            rows[k] = KRow { lossy: false, p, s: sk, y, e0: n2 ^ bs ^ ts ^ ((q >> 1) as u8), ts };
            nonh[k] = !ph.is_empty();
            phis[k] = phi.clone();
            phik[k] = pk;
        }
        // Strings.
        for k in 0..o {
            if rows[k].lossy {
                continue;
            }
            let lk = (d + k) as u32;
            let in_r = |ob: usize| ob != k && (rows[ob].lossy || ob > k);
            let a_k: Vec<u32> = phis[k].iter().copied().filter(|&c| in_r(c as usize - d)).collect();
            let nonempty = !a_k.is_empty() || !phik[k].is_empty() || nonh[k];
            let e_l = (3 * (rows[k].y as u32 + u32::from(nonempty))) & 3;
            let gauge = |kappa: &[u32], delta: &[u32]| -> Vec<(u32, u64)> {
                let mut g: Vec<u32> = Vec::new();
                self.ix.map_gauge(kappa, &mut g);
                g.extend(delta.iter().map(|&x| (f.r + x as usize) as u32));
                xor_reduce(&mut g);
                let mut out: Vec<(u32, u64)> = Vec::new();
                for x in g {
                    match out.last_mut() {
                        Some(l) if l.0 == x >> 6 => l.1 |= 1u64 << (x & 63),
                        _ => out.push((x >> 6, 1u64 << (x & 63))),
                    }
                }
                out
            };
            if e_l != 0 {
                strs.push(KStr { img: vec![lk], k: gauge(&[], &[k as u32]), exp: e_l as u8, k_idx: -1 });
            }
            if nonempty {
                // delta(ii) = Phi_k|_O outside R_k.
                let delta: Vec<u32> =
                    phis[k].iter().map(|&c| c - d as u32).filter(|&ob| !in_r(ob as usize)).collect();
                strs.push(KStr { img: a_k.clone(), k: gauge(&phik[k], &delta), exp: 3, k_idx: k as i32 });
                let mut img3 = a_k.clone();
                img3.push(lk);
                xor_reduce(&mut img3);
                let mut d3 = delta.clone();
                d3.push(k as u32);
                xor_reduce(&mut d3);
                strs.push(KStr { img: img3, k: gauge(&phik[k], &d3), exp: 1, k_idx: k as i32 });
            }
        }
        Ok((rows, strs))
    }

    /// Extended exponent list: file axes plus the effective exponents of the `K` strings.
    fn ext_eta(&self, eta: &[(u32, u8)], strs: &[KStr], sg: &[u8]) -> Vec<(u32, u8)> {
        let mut out = eta.to_vec();
        let a_cnt = self.f.num_axes();
        for (x, s) in strs.iter().enumerate() {
            let e = if s.k_idx < 0 || sg[s.k_idx as usize] == 0 { s.exp } else { (4 - s.exp) & 3 };
            if e != 0 {
                out.push(((a_cnt + x) as u32, e));
            }
        }
        out
    }

    fn optimal_frames(
        &mut self,
        ix: &AxisIndex,
        hv: &[u32],
        dw: &[u64],
    ) -> Result<(Vec<KRow>, Vec<KStr>, Vec<u64>)> {
        let f = self.f;
        let (d, o) = (f.d, f.o);
        let mut eta_h: Vec<(u32, u8)> = Vec::new();
        self.eta_raw(hv, &mut eta_h);
        let (rows, strs) = self.k_build(&eta_h, hv)?;
        let mut fh = vec![0u64; self.nw];
        self.flips_row(hv, &mut fh);
        let mut frame = vec![0u64; self.wo];
        let mut any_lossy = false;
        for k in 0..o {
            let rk = &rows[k];
            if rk.lossy {
                any_lossy = true;
                continue;
            }
            let mut b = rk.e0 ^ rk.y ^ u8::from(get(&fh, d + k));
            for &j in &rk.p {
                b ^= u8::from(get(&fh, j as usize)) ^ u8::from(get(dw, j as usize));
            }
            if b != 0 {
                flip(&mut frame, k);
            }
        }
        if any_lossy {
            let sg: Vec<u8> = rows.iter().map(|r| r.ts).collect();
            let ee = self.ext_eta(&eta_h, &strs, &sg);
            let src = ExtSrc { base: ix, nb: f.num_axes(), strs: &strs };
            let e0 = self.eval(&src, &fh, &ee, dw, None)?;
            if e0.in_det {
                let u0 = self.xo.clone();
                let free = self.free.clone();
                let mut lam: Vec<(Vec<u64>, usize)> = Vec::new();
                let lossy = |k: usize| rows[k].lossy;
                let mask = |v: &mut Vec<u64>| {
                    for k in 0..o {
                        if !lossy(k) && get(v, k) {
                            flip(v, k);
                        }
                    }
                };
                let reduce = |v: &mut Vec<u64>, lam: &Vec<(Vec<u64>, usize)>| {
                    for (row, p) in lam {
                        if get(v, *p) {
                            for w in 0..v.len() {
                                v[w] ^= row[w];
                            }
                        }
                    }
                };
                for &fk in &free {
                    let mut fo = vec![0u64; self.wo];
                    flip(&mut fo, fk as usize);
                    self.eval(&src, &fh, &ee, dw, Some(&fo))?;
                    let mut cvec: Vec<u64> = self.xo.iter().zip(&u0).map(|(a, b)| a ^ b).collect();
                    mask(&mut cvec);
                    reduce(&mut cvec, &lam);
                    if let Some(w) = cvec.iter().position(|&x| x != 0) {
                        let p = w * 64 + cvec[w].trailing_zeros() as usize;
                        // Keep the basis fully reduced (lowest-bit RREF).
                        for (row, _) in lam.iter_mut() {
                            if get(row, p) {
                                for x in 0..row.len() {
                                    row[x] ^= cvec[x];
                                }
                            }
                        }
                        lam.push((cvec, p));
                    }
                }
                // The lossy representative is taken relative to the normalised flips f_H^compat
                // (the law itself is representation independent).
                let mut fhc = fh.clone();
                for &i in hv {
                    let b = self.line_norm(i).b_all.clone();
                    for c in b {
                        flip(&mut fhc, c as usize);
                    }
                }
                let fho = self.obs_of(&fhc);
                let mut y: Vec<u64> = u0.iter().zip(&fho).map(|(a, b)| a ^ b).collect();
                mask(&mut y);
                reduce(&mut y, &lam);
                for k in 0..o {
                    if lossy(k) && (get(&fho, k) ^ get(&y, k)) {
                        flip(&mut frame, k);
                    }
                }
            }
        }
        Ok((rows, strs, frame))
    }

    fn score_optimal(&mut self, tv: &[u32], hv: &[u32], dw: &[u64]) -> Result<ScoreOut> {
        let f = self.f;
        if tv.is_empty() && hv.is_empty() {
            let ok = dw.iter().all(|&x| x == 0);
            return Ok(ScoreOut { score: if ok { 1.0 } else { 0.0 }, action: LinesAction::None, c: vec![0; f.o] });
        }
        let ix = self.ix.clone();
        let res = (|| -> Result<ScoreOut> {
            let (rows, strs, frame) = self.optimal_frames(&ix, hv, dw)?;
            // sg_T[k] = sum_{a in S_k} tau_T[a].
            self.load_tau(tv);
            let sg: Vec<u8> = rows
                .iter()
                .map(|r| r.s.iter().fold(0u8, |t, &a| t ^ u8::from(self.tau(a as usize))))
                .collect();
            self.clear_tau();
            let mut eta_t: Vec<(u32, u8)> = Vec::new();
            self.eta_raw(tv, &mut eta_t);
            let ee = self.ext_eta(&eta_t, &strs, &sg);
            let mut ft = vec![0u64; self.nw];
            self.flips_row(tv, &mut ft);
            let src = ExtSrc { base: &ix, nb: f.num_axes(), strs: &strs };
            let ev = self.eval(&src, &ft, &ee, dw, Some(&frame))?;
            let score = if ev.in_det && ev.obs_ok { 0.5f64.powi(ev.k as i32) } else { 0.0 };
            Ok(ScoreOut { score, action: LinesAction::None, c: self.c_bytes(&frame) })
        })();
        res
    }

    /// Optimal correction `K` of a hypothesis for one shot (per observable).
    pub fn k_optimal(&mut self, hyp: &[u32], dets: &[u64]) -> Result<Vec<KObsV3>> {
        let hv = self.check(hyp)?;
        let dw = self.pad_dets(dets)?;
        let ix = self.ix.clone();
        let (rows, _, frame) = self.optimal_frames(&ix, &hv, &dw)?;
        Ok(rows
            .into_iter()
            .enumerate()
            .map(|(k, r)| KObsV3 { lossy: r.lossy, p: r.p, s: r.s, y: r.y, frame: u8::from(get(&frame, k)) })
            .collect())
    }
}
