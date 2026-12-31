//! Decoupled 2D runtime sampler for `FactoredXdem` (spec §6).
//!
//! Error composition and outcome-law evaluation are chosen independently at plan-build time:
//!
//! | composer            | what it does                                                        |
//! |---------------------|---------------------------------------------------------------------|
//! | `FlatDense`         | chronological lowering to `xdem 1` + the legacy SIMD `XdemSampler`  |
//! | `FactoredBitsliced` | 64-shot word-parallel `F` sweep + branchless mod-4 `rot` planes     |
//! | `FactoredSparse`    | per-shot dirty-bitmap topological `F` propagation + net `eta`       |
//!
//! | law backend   | when                                                                    |
//! |---------------|-------------------------------------------------------------------------|
//! | `law_kernel1` | `r <= 64`  (image coordinates + completed gauge coordinates in one word) |
//! | `law_kernel128` | `r <= 128`                                                            |
//! | `SparseElim`  | larger `r` (symmetric elimination in outcome coordinates, packed rows)  |
//!
//! Shots are produced in blocks with independent keyed RNG streams (1024 shots; 64 for the
//! `SparseElim` law, whose shots are slow enough that short runs should still use every
//! thread), so results depend only on `(seed, shots, backend)` and never on the thread count.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::elim::{AxisIndex, Coins, SparseElim};
use super::{Csr, FactoredXdem, NONE};
use crate::bits::{law_kernel1, law_kernel128, words_for};
use crate::error::{Result, XtimError};
use crate::rng;
use crate::sampler::{XdemSampler, XdemSpanTest, DEFAULT_CACHE_CAP};

/// Shots per independently seeded block (the unit of work handed to a thread).
pub const BLOCK_SHOTS: usize = 1024;
/// Block size of the sparse-elimination law: its shots are slow enough that one 64-shot batch
/// per block lets even short runs use every thread.
pub const ELIM_BLOCK_SHOTS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Flat,
    Bitsliced,
    Sparse,
}

impl Backend {
    pub fn parse(s: &str) -> Option<Backend> {
        Some(match s {
            "auto" => Backend::Auto,
            "flat" => Backend::Flat,
            "bitsliced" => Backend::Bitsliced,
            "sparse" => Backend::Sparse,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            Backend::Auto => "auto",
            Backend::Flat => "flat",
            Backend::Bitsliced => "bitsliced",
            Backend::Sparse => "sparse",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LawKind {
    Kernel64,
    Kernel128,
    Elim,
}

impl LawKind {
    pub fn name(self) -> &'static str {
        match self {
            LawKind::Kernel64 => "law_kernel1",
            LawKind::Kernel128 => "law_kernel128",
            LawKind::Elim => "sparse_elim",
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Noise plan: probability-binned geometric skipping over a (line, shot) grid.
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Bin {
    start: u32,
    len: u32,
    lp: f64,
    inv_lp: f64,
    uniform: bool,
    always: bool,
}

#[derive(Clone, Debug, Default)]
pub struct NoisePlan {
    bins: Vec<Bin>,
    lines: Vec<u32>,
    ratio: Vec<f64>,
    /// Expected fired lines per shot.
    pub mean_fires: f64,
}

impl NoisePlan {
    pub fn build(p: &[f64]) -> NoisePlan {
        let mut keyed: Vec<(i64, u32)> = Vec::new();
        let mut mean = 0.0;
        for (i, &pi) in p.iter().enumerate() {
            if pi > 0.0 {
                mean += pi;
                let key = if pi >= 1.0 { -1 } else { (-8.0 * pi.log2()).floor() as i64 };
                keyed.push((key, i as u32));
            }
        }
        keyed.sort_unstable();
        let mut plan = NoisePlan { mean_fires: mean, ..Default::default() };
        let mut i = 0usize;
        while i < keyed.len() {
            let mut j = i;
            let (mut pmax, mut pmin) = (0.0f64, 1.0f64);
            while j < keyed.len() && keyed[j].0 == keyed[i].0 {
                let pj = p[keyed[j].1 as usize];
                pmax = pmax.max(pj);
                pmin = pmin.min(pj);
                j += 1;
            }
            let lp = (-pmax).ln_1p();
            plan.bins.push(Bin {
                start: i as u32,
                len: (j - i) as u32,
                lp,
                inv_lp: 1.0 / lp,
                uniform: pmax == pmin,
                always: pmax >= 1.0,
            });
            for q in i..j {
                plan.lines.push(keyed[q].1);
                plan.ratio.push(p[keyed[q].1 as usize] / pmax);
            }
            i = j;
        }
        plan
    }

    /// Draw the fired lines of a single shot (ascending within each probability bin).
    pub fn draw_one(&self, pos: &mut u64, fires: &mut Vec<u32>) {
        fires.clear();
        for b in &self.bins {
            let total = b.len as u64;
            let start = b.start as usize;
            if b.always {
                fires.extend_from_slice(&self.lines[start..start + b.len as usize]);
                continue;
            }
            let mut c = 0u64;
            loop {
                let u = rng::next_u01_open0(pos);
                let g = rng::fast_geom_skip(u, b.inv_lp, b.lp, (total - c) as f64);
                if g >= (total - c) as f64 {
                    break;
                }
                c += g as u64;
                let q = start + c as usize;
                if b.uniform || rng::next_u01_open0(pos) <= self.ratio[q] {
                    fires.push(self.lines[q]);
                }
                c += 1;
                if c >= total {
                    break;
                }
            }
        }
    }

    /// Draw the fired `(line, shot)` cells of one 64-shot batch.
    #[inline]
    fn draw(&self, pos: &mut u64, nshots: u32, fires: &mut Vec<(u32, u32)>) {
        fires.clear();
        for b in &self.bins {
            let total = (b.len as u64) << 6;
            let start = b.start as usize;
            if b.always {
                for q in 0..b.len as usize {
                    for s in 0..nshots {
                        fires.push((self.lines[start + q], s));
                    }
                }
                continue;
            }
            let mut c = 0u64;
            loop {
                let u = rng::next_u01_open0(pos);
                let g = rng::fast_geom_skip(u, b.inv_lp, b.lp, (total - c) as f64);
                if g >= (total - c) as f64 {
                    break;
                }
                c += g as u64;
                let q = start + (c >> 6) as usize;
                let s = (c & 63) as u32;
                let ok = b.uniform || rng::next_u01_open0(pos) <= self.ratio[q];
                if ok && s < nshots {
                    fires.push((self.lines[q], s));
                }
                c += 1;
                if c >= total {
                    break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dense kernel law (image coordinates beta, completed gauge coordinates).
// ---------------------------------------------------------------------------------------------

/// Per-axis coordinates feeding `law_kernel1` / `law_kernel128`:
/// `t_a` = image in the `beta` basis (`rho` bits), `k_a` = `t_a | completion << rho` (`r` bits).
#[derive(Clone, Debug)]
pub struct DenseLaw {
    pub rho: usize,
    t: Vec<u128>,
    k: Vec<u128>,
    sign: Vec<u8>,
    /// `rho` basis rows of `nw` words.
    beta: Vec<u64>,
    beta_rng: Vec<(u32, u32)>,
    nw: usize,
}

fn low_bit(x: u128) -> usize {
    x.trailing_zeros() as usize
}

impl DenseLaw {
    /// Build the coordinates; `None` when `r > 128`.
    pub fn build(f: &FactoredXdem, ix: &AxisIndex, gauge: &Csr) -> Result<Option<DenseLaw>> {
        if f.r > 128 {
            return Ok(None);
        }
        let a_cnt = f.num_axes();
        let n = f.d + f.o;
        let nw = words_for(n).max(1);
        // 1. beta basis of the image span.
        let mut beta: Vec<u64> = Vec::new();
        let mut piv: Vec<u32> = Vec::new();
        let mut t = vec![0u128; a_cnt];
        let mut v = vec![0u64; nw];
        for a in 0..a_cnt {
            let img = ix.img.row(a);
            if img.is_empty() {
                continue;
            }
            for &c in img {
                v[(c >> 6) as usize] ^= 1u64 << (c & 63);
            }
            let mut c = 0u128;
            for (i, &p) in piv.iter().enumerate() {
                if (v[(p >> 6) as usize] >> (p & 63)) & 1 != 0 {
                    for w in 0..nw {
                        v[w] ^= beta[i * nw + w];
                    }
                    c ^= 1u128 << i;
                }
            }
            if let Some(w) = v.iter().position(|&x| x != 0) {
                if piv.len() >= 128 {
                    return Ok(None);
                }
                c ^= 1u128 << piv.len();
                piv.push((w * 64) as u32 + v[w].trailing_zeros());
                beta.extend_from_slice(&v);
                v.fill(0);
            }
            t[a] = c;
        }
        let rho = piv.len();
        // 2. L' columns from an RREF of [K | t].
        let kvec = |a: usize| -> u128 {
            let mut x = 0u128;
            for &g in gauge.row(a) {
                x |= 1u128 << g;
            }
            x
        };
        let mut rows: Vec<(u128, u128, usize)> = Vec::new();
        for a in 0..a_cnt {
            let (mut kk, mut tt) = (kvec(a), t[a]);
            for &(rk, rt, p) in &rows {
                if (kk >> p) & 1 != 0 {
                    kk ^= rk;
                    tt ^= rt;
                }
            }
            if kk == 0 {
                if tt != 0 {
                    return Err(XtimError::XdemFile(format!(
                        "xdem3: axis Q{a} has zero gauge sum against earlier axes but a nonzero image (rank[img | gauge] != rank gauge)"
                    )));
                }
                continue;
            }
            let p = low_bit(kk);
            for row in rows.iter_mut() {
                if (row.0 >> p) & 1 != 0 {
                    row.0 ^= kk;
                    row.1 ^= tt;
                }
            }
            rows.push((kk, tt, p));
        }
        let mut lcol = vec![0u128; f.r];
        for &(_, rt, p) in &rows {
            lcol[p] = rt;
        }
        // 3. Completion coordinates: gauge bits outside a pivot set of the rows of L'.
        let mut lrow = vec![0u128; rho];
        for (g, &c) in lcol.iter().enumerate() {
            let mut x = c;
            while x != 0 {
                lrow[low_bit(x)] |= 1u128 << g;
                x &= x - 1;
            }
        }
        let mut pivmask = 0u128;
        let mut red: Vec<(u128, usize)> = Vec::new();
        for j in 0..rho {
            let mut x = lrow[j];
            for &(rv, p) in &red {
                if (x >> p) & 1 != 0 {
                    x ^= rv;
                }
            }
            if x == 0 {
                return Err(XtimError::Internal("xdem3: image coordinates are not a function of the gauge".into()));
            }
            let p = low_bit(x);
            pivmask |= 1u128 << p;
            red.push((x, p));
        }
        let comp: Vec<usize> = (0..f.r).filter(|&g| (pivmask >> g) & 1 == 0).collect();
        debug_assert_eq!(comp.len() + rho, f.r);
        let mut k = vec![0u128; a_cnt];
        for a in 0..a_cnt {
            let kk = kvec(a);
            let mut x = t[a];
            for (i, &g) in comp.iter().enumerate() {
                if (kk >> g) & 1 != 0 {
                    x |= 1u128 << (rho + i);
                }
            }
            k[a] = x;
        }
        let mut beta_rng = Vec::with_capacity(rho);
        for j in 0..rho {
            let row = &beta[j * nw..(j + 1) * nw];
            let lo = row.iter().position(|&x| x != 0).unwrap_or(0);
            let hi = row.iter().rposition(|&x| x != 0).map_or(0, |x| x + 1);
            beta_rng.push((lo as u32, hi as u32));
        }
        Ok(Some(DenseLaw { rho, t, k, sign: ix.sign.clone(), beta, beta_rng, nw }))
    }

    #[inline(always)]
    fn xor_beta(&self, row: &mut [u64], mut z: u128) {
        while z != 0 {
            let j = low_bit(z);
            z &= z - 1;
            let (lo, hi) = self.beta_rng[j];
            let b = &self.beta[j * self.nw..(j + 1) * self.nw];
            for w in lo as usize..hi as usize {
                row[w] ^= b[w];
            }
        }
    }

    /// One-word path (`r <= 64`).
    #[inline]
    fn apply64(&self, eta: &[(u32, u8)], row: &mut [u64], coins: &mut Coins) {
        let mut col = [0u64; 64];
        let (mut d0, mut d1, mut lin, mut zhi) = (0u64, 0u64, 0u64, 0u64);
        let mut any = false;
        for &(a, e) in eta {
            let a = a as usize;
            let tv = self.t[a] as u64;
            if e >= 2 {
                zhi ^= tv;
            }
            if e & 1 != 0 {
                any = true;
                let kv = self.k[a] as u64;
                let mut tt = tv;
                while tt != 0 {
                    col[tt.trailing_zeros() as usize] ^= kv;
                    tt &= tt - 1;
                }
                d1 ^= d0 & tv;
                d0 ^= tv;
                lin ^= 0u64.wrapping_sub(self.sign[a] as u64) & tv;
            }
        }
        let mut z = zhi;
        if any {
            let lw = law_kernel1(&col, self.rho, self.rho, d1, lin);
            let mut dep = 0u64;
            for n in 0..lw.nker {
                dep |= 1u64 << lw.depj[n];
            }
            let full = if self.rho >= 64 { !0u64 } else { (1u64 << self.rho) - 1 };
            let zp = coins.word() & full & !dep;
            let mut acc = 0u64;
            let mut x = zp;
            while x != 0 {
                acc ^= lw.kt[x.trailing_zeros() as usize];
                x &= x - 1;
            }
            z ^= zp ^ lw.omega;
            while acc != 0 {
                z ^= 1u64 << lw.depj[acc.trailing_zeros() as usize];
                acc &= acc - 1;
            }
        }
        self.xor_beta(row, z as u128);
    }

    /// Two-word path (`r <= 128`).
    #[inline]
    fn apply128(&self, eta: &[(u32, u8)], row: &mut [u64], coins: &mut Coins, s: &mut K128) {
        let rho = self.rho;
        s.col[..rho].fill(0);
        let (mut d0, mut d1, mut lin, mut zhi) = (0u128, 0u128, 0u128, 0u128);
        let mut any = false;
        for &(a, e) in eta {
            let a = a as usize;
            let tv = self.t[a];
            if e >= 2 {
                zhi ^= tv;
            }
            if e & 1 != 0 {
                any = true;
                let kv = self.k[a];
                let mut tt = tv;
                while tt != 0 {
                    s.col[low_bit(tt)] ^= kv;
                    tt &= tt - 1;
                }
                d1 ^= d0 & tv;
                d0 ^= tv;
                if self.sign[a] != 0 {
                    lin ^= tv;
                }
            }
        }
        let mut z = zhi;
        if any {
            let mut om = 0u128;
            let (npv, nker) =
                law_kernel128(rho, false, &s.col[..rho], d1, lin, &mut s.kt, &mut s.depj, &mut s.pcol, &mut om);
            let mut pm = 0u128;
            for i in 0..npv {
                pm |= 1u128 << s.pcol[i];
            }
            let rw = (coins.word() as u128) | ((coins.word() as u128) << 64);
            let zp = rw & pm;
            let mut acc = 0u128;
            let mut x = zp;
            while x != 0 {
                acc ^= s.kt[low_bit(x)];
                x &= x - 1;
            }
            z ^= zp ^ om;
            debug_assert!(nker <= 128);
            while acc != 0 {
                z ^= 1u128 << s.depj[low_bit(acc)];
                acc &= acc - 1;
            }
        }
        self.xor_beta(row, z);
    }
}

struct K128 {
    col: Vec<u128>,
    kt: Box<[u128; 128]>,
    depj: Box<[i32; 128]>,
    pcol: Box<[i32; 128]>,
}

impl Default for K128 {
    fn default() -> Self {
        K128 { col: vec![0; 128], kt: Box::new([0; 128]), depj: Box::new([0; 128]), pcol: Box::new([0; 128]) }
    }
}

// ---------------------------------------------------------------------------------------------
// Factored plan.
// ---------------------------------------------------------------------------------------------

/// Immutable execution plan of the factored backends.
pub struct Plan {
    pub d: usize,
    pub o: usize,
    nw: usize,
    nf: usize,
    a_cnt: usize,
    noise: NoisePlan,
    l_flip: Csr,
    /// Line -> needed forward toggles.
    l_f: Csr,
    /// Needed defined nodes `(dst, a, b)` in index order.
    prog: Vec<[u32; 3]>,
    /// Fan-out restricted to needed nodes.
    fan: Csr,
    rot_by_ctrl: Csr,
    rot_ctrl: Vec<u32>,
    rot_axis: Vec<u32>,
    rot_neg: Vec<u8>,
    ix: AxisIndex,
    dense: Option<DenseLaw>,
    pub law: LawKind,
    /// Shots per block; a function of the model only, so results never depend on threads.
    block_shots: usize,
    pub sparse: bool,
    /// Average forward reach (nodes) of a fired line, estimated at plan time.
    pub mean_reach: f64,
}

struct Scratch {
    fires: Vec<(u32, u32)>,
    fw: Vec<u64>,
    lo: Vec<u64>,
    hi: Vec<u64>,
    lists: Vec<Vec<(u32, u8)>>,
    shot_fires: Vec<Vec<u32>>,
    nv: Vec<u64>,
    eacc: Vec<u8>,
    etouch: Vec<u32>,
    elim: Option<SparseElim>,
    k128: K128,
    cols: Vec<u32>,
    prof: [u64; 2],
    timing: bool,
    tns: [u64; 4],
}

impl Plan {
    pub fn build(f: &FactoredXdem, sparse: Option<bool>) -> Result<Plan> {
        super::validate::validate_structure(f)?;
        let nf = f.nf;
        // Needed nodes: control a rot, or feed a needed node.
        let mut needed = vec![false; nf];
        for &c in &f.rot_ctrl {
            needed[c as usize] = true;
        }
        for k in (0..nf).rev() {
            if needed[k] {
                let d = f.f_def[k];
                if d[0] != NONE {
                    needed[d[0] as usize] = true;
                    needed[d[1] as usize] = true;
                }
            }
        }
        let mut prog = Vec::new();
        for k in 0..nf {
            let d = f.f_def[k];
            if needed[k] && d[0] != NONE {
                prog.push([k as u32, d[0], d[1]]);
            }
        }
        let mut l_f = Csr::with_capacity(f.num_lines(), f.l_f.nnz());
        for i in 0..f.num_lines() {
            for &k in f.l_f.row(i) {
                if needed[k as usize] {
                    l_f.idx.push(k);
                }
            }
            l_f.close_row();
        }
        // Fan-out among needed nodes.
        let mut cnt = vec![0u32; nf + 1];
        for p in &prog {
            cnt[p[1] as usize + 1] += 1;
            cnt[p[2] as usize + 1] += 1;
        }
        for i in 0..nf {
            cnt[i + 1] += cnt[i];
        }
        let off = cnt.clone();
        let mut idx = vec![0u32; off[nf] as usize];
        for p in &prog {
            for s in [p[1], p[2]] {
                let c = &mut cnt[s as usize];
                idx[*c as usize] = p[0];
                *c += 1;
            }
        }
        let fan = Csr { off, idx };
        let g = f.graph();
        let ix = AxisIndex::build(f);
        let ax = f.resolve_axes();
        let dense = if super::elim::tuning().force_elim { None } else { DenseLaw::build(f, &ix, &ax.g)? };
        drop(ax);
        let law = match &dense {
            Some(_) if f.r <= 64 => LawKind::Kernel64,
            Some(_) => LawKind::Kernel128,
            None => LawKind::Elim,
        };
        let noise = NoisePlan::build(&f.line_p);
        let mut plan = Plan {
            d: f.d,
            o: f.o,
            nw: words_for(f.d + f.o).max(1),
            nf,
            a_cnt: f.num_axes(),
            noise,
            l_flip: f.l_flip.clone(),
            l_f,
            prog,
            fan,
            rot_by_ctrl: g.rot_by_ctrl,
            rot_ctrl: f.rot_ctrl.clone(),
            rot_axis: f.rot_axis.clone(),
            rot_neg: f.rot_neg.clone(),
            ix,
            dense,
            law,
            block_shots: if law == LawKind::Elim { ELIM_BLOCK_SHOTS } else { BLOCK_SHOTS },
            sparse: false,
            mean_reach: 0.0,
        };
        plan.mean_reach = plan.estimate_reach(f);
        plan.sparse = match sparse {
            Some(s) => s,
            None => {
                // Per-shot cost model: dirty propagation vs. one word of every program step.
                let sparse_cost = plan.noise.mean_fires * (plan.mean_reach * 3.0 + 8.0);
                let dense_cost = (plan.prog.len() as f64 * 1.0 + f.num_rots() as f64 * 2.0 + nf as f64 * 0.25
                    + f.num_axes() as f64 * 0.5)
                    / 64.0
                    + plan.noise.mean_fires * 4.0;
                sparse_cost < dense_cost
            }
        };
        Ok(plan)
    }

    /// Probability-weighted mean forward reach of a fired line (sampled deterministically).
    fn estimate_reach(&self, f: &FactoredXdem) -> f64 {
        let m = f.num_lines();
        if m == 0 || self.noise.mean_fires <= 0.0 {
            return 0.0;
        }
        let mut prop = super::Propagator::new(self.nf);
        let mut out: Vec<u32> = Vec::new();
        let (mut wsum, mut rsum) = (0.0f64, 0.0f64);
        let step = (m / 256).max(1);
        let mut i = 0usize;
        while i < m {
            let p = f.line_p[i];
            if p > 0.0 {
                out.clear();
                prop.reach(&self.fan, self.l_f.row(i), &mut out);
                wsum += p;
                rsum += p * out.len() as f64;
            }
            i += step;
        }
        if wsum > 0.0 {
            rsum / wsum
        } else {
            0.0
        }
    }

    fn scratch(&self) -> Scratch {
        Scratch {
            fires: Vec::new(),
            fw: if self.sparse { Vec::new() } else { vec![0; self.nf] },
            lo: if self.sparse { Vec::new() } else { vec![0; self.a_cnt] },
            hi: if self.sparse { Vec::new() } else { vec![0; self.a_cnt] },
            lists: (0..64).map(|_| Vec::new()).collect(),
            shot_fires: (0..64).map(|_| Vec::new()).collect(),
            nv: vec![0; self.nf / 64 + 1],
            eacc: vec![0; self.a_cnt],
            etouch: Vec::new(),
            elim: (self.law == LawKind::Elim).then(|| SparseElim::new(&self.ix)),
            k128: K128::default(),
            cols: Vec::new(),
            prof: [0; 2],
            timing: false,
            tns: [0; 4],
        }
    }

    /// Build the exact early-rejection detector span test over all axes for post-selection.
    /// Packs only words containing at least one flagged detector and skips axes missing the mask.
    fn build_span_test(&self, flags: &[u8]) -> XdemSpanTest {
        let wd = words_for(self.d);
        if wd == 0 {
            return XdemSpanTest::default();
        }
        let mut fmask = vec![0u64; wd];
        let mut any_flag = false;
        for (det, &fl) in flags.iter().enumerate().take(self.d) {
            if fl != 0 {
                fmask[det >> 6] |= 1u64 << (det & 63);
                any_flag = true;
            }
        }
        if !any_flag {
            return XdemSpanTest::default();
        }
        // Only copy axes whose detector image hits at least one flagged detector.
        let mut active_axes = Vec::new();
        for a in 0..self.a_cnt {
            for &c in self.ix.img.row(a) {
                let cu = c as usize;
                if cu < self.d && (fmask[cu >> 6] >> (cu & 63)) & 1 != 0 {
                    active_axes.push(a);
                    break;
                }
            }
        }
        let mut flat = vec![0u64; active_axes.len() * wd];
        for (idx, &a) in active_axes.iter().enumerate() {
            let base = idx * wd;
            for &c in self.ix.img.row(a) {
                let cu = c as usize;
                if cu < self.d {
                    flat[base + (cu >> 6)] |= 1u64 << (cu & 63);
                }
            }
        }
        XdemSpanTest::new(self.d, flags, &flat, active_axes.len(), wd)
    }

    /// Sparse forward propagation only (when line flips were already applied to `row`).
    fn compose_fwd_sparse(&self, s: &mut Scratch, lines: &[u32], out: &mut Vec<(u32, u8)>) {
        out.clear();
        if self.nf == 0 {
            return;
        }
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &l in lines {
            for &k in self.l_f.row(l as usize) {
                let w = (k >> 6) as usize;
                s.nv[w] ^= 1u64 << (k & 63);
                lo = lo.min(w);
                hi = hi.max(w);
            }
        }
        if lo == usize::MAX {
            return;
        }
        let mut w = lo;
        while w <= hi {
            while s.nv[w] != 0 {
                let x = s.nv[w];
                s.nv[w] = x & (x - 1);
                let k = w * 64 + x.trailing_zeros() as usize;
                for &c in self.fan.row(k) {
                    let cw = (c >> 6) as usize;
                    s.nv[cw] ^= 1u64 << (c & 63);
                    if cw > hi {
                        hi = cw;
                    }
                }
                for &r in self.rot_by_ctrl.row(k) {
                    let a = self.rot_axis[r as usize] as usize;
                    if s.eacc[a] & 4 == 0 {
                        s.eacc[a] |= 4;
                        s.etouch.push(a as u32);
                    }
                    let c = if self.rot_neg[r as usize] != 0 { 3 } else { 1 };
                    s.eacc[a] = 4 | ((s.eacc[a] + c) & 3);
                }
            }
            w += 1;
        }
        for &a in &s.etouch {
            let e = s.eacc[a as usize] & 3;
            s.eacc[a as usize] = 0;
            if e != 0 {
                out.push((a, e));
            }
        }
        s.etouch.clear();
    }

    /// Sparse composition of an explicit fired-line list into `(row ^= flips, eta list)`.
    fn compose_sparse(&self, s: &mut Scratch, lines: &[u32], row: &mut [u64], out: &mut Vec<(u32, u8)>) {
        out.clear();
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &l in lines {
            let l = l as usize;
            for &c in self.l_flip.row(l) {
                row[(c >> 6) as usize] ^= 1u64 << (c & 63);
            }
            for &k in self.l_f.row(l) {
                let w = (k >> 6) as usize;
                s.nv[w] ^= 1u64 << (k & 63);
                lo = lo.min(w);
                hi = hi.max(w);
            }
        }
        if lo == usize::MAX {
            return;
        }
        let mut w = lo;
        while w <= hi {
            while s.nv[w] != 0 {
                let x = s.nv[w];
                s.nv[w] = x & (x - 1);
                let k = w * 64 + x.trailing_zeros() as usize;
                for &c in self.fan.row(k) {
                    let cw = (c >> 6) as usize;
                    s.nv[cw] ^= 1u64 << (c & 63);
                    if cw > hi {
                        hi = cw;
                    }
                }
                for &r in self.rot_by_ctrl.row(k) {
                    let a = self.rot_axis[r as usize] as usize;
                    if s.eacc[a] & 4 == 0 {
                        s.eacc[a] |= 4;
                        s.etouch.push(a as u32);
                    }
                    let c = if self.rot_neg[r as usize] != 0 { 3 } else { 1 };
                    s.eacc[a] = 4 | ((s.eacc[a] + c) & 3);
                }
            }
            w += 1;
        }
        for &a in &s.etouch {
            let e = s.eacc[a as usize] & 3;
            s.eacc[a as usize] = 0;
            if e != 0 {
                out.push((a, e));
            }
        }
        s.etouch.clear();
    }

    /// Apply the outcome law of `eta` to `row` (which holds the flips).
    #[inline]
    fn apply_law(&self, s: &mut Scratch, eta: &[(u32, u8)], row: &mut [u64], coins: &mut Coins) -> Result<()> {
        if eta.is_empty() {
            return Ok(());
        }
        s.prof[0] += eta.len() as u64;
        match self.law {
            LawKind::Kernel64 => self.dense.as_ref().unwrap().apply64(eta, row, coins),
            LawKind::Kernel128 => self.dense.as_ref().unwrap().apply128(eta, row, coins, &mut s.k128),
            LawKind::Elim => {
                let el = s.elim.as_mut().unwrap();
                let t0 = s.timing.then(std::time::Instant::now);
                for &(a, e) in eta {
                    if e == 2 {
                        // A full flip of the axis image: no gauge involvement, apply it directly.
                        for &c in self.ix.img.row(a as usize) {
                            row[(c >> 6) as usize] ^= 1u64 << (c & 63);
                        }
                    }
                }
                let t1 = s.timing.then(std::time::Instant::now);
                el.load(&self.ix, eta);
                s.cols.clear();
                s.cols.extend_from_slice(el.touched_cols());
                s.prof[1] += s.cols.len() as u64;
                let t2 = s.timing.then(std::time::Instant::now);
                for &j in &s.cols {
                    let ju = j as usize;
                    let v = (row[ju >> 6] >> (ju & 63)) & 1 != 0;
                    let (_, y) = el.step(&self.ix, ju, v, None, coins)?;
                    if y != v {
                        row[ju >> 6] ^= 1u64 << (ju & 63);
                    }
                }
                let t3 = s.timing.then(std::time::Instant::now);
                el.reset();
                if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
                    s.tns[0] += (t1 - t0).as_nanos() as u64;
                    s.tns[1] += (t2 - t1).as_nanos() as u64;
                    s.tns[2] += (t3 - t2).as_nanos() as u64;
                    s.tns[3] += t3.elapsed().as_nanos() as u64;
                }
            }
        }
        Ok(())
    }

    /// One batch of up to 64 shots into `rows` (`nshots * nw` words, zeroed here).
    fn batch(&self, s: &mut Scratch, nshots: usize, npos: &mut u64, coins: &mut Coins, rows: &mut [u64]) -> Result<()> {
        let nw = self.nw;
        rows[..nshots * nw].fill(0);
        let mut fires = std::mem::take(&mut s.fires);
        self.noise.draw(npos, nshots as u32, &mut fires);
        let mut lists = std::mem::take(&mut s.lists);
        if self.sparse {
            let mut sf = std::mem::take(&mut s.shot_fires);
            for &(l, sh) in &fires {
                sf[sh as usize].push(l);
            }
            for sh in 0..nshots {
                let row = &mut rows[sh * nw..(sh + 1) * nw];
                let mut list = std::mem::take(&mut lists[sh]);
                self.compose_sparse(s, &sf[sh], row, &mut list);
                sf[sh].clear();
                lists[sh] = list;
            }
            s.shot_fires = sf;
        } else {
            for &(l, sh) in &fires {
                let l = l as usize;
                let row = &mut rows[sh as usize * nw..(sh as usize + 1) * nw];
                for &c in self.l_flip.row(l) {
                    row[(c >> 6) as usize] ^= 1u64 << (c & 63);
                }
                let bit = 1u64 << sh;
                for &k in self.l_f.row(l) {
                    s.fw[k as usize] ^= bit;
                }
            }
            let fw = &mut s.fw[..];
            for p in &self.prog {
                // SAFETY: indices are validated node ids `< nf == fw.len()`.
                unsafe {
                    let v = *fw.get_unchecked(p[1] as usize) ^ *fw.get_unchecked(p[2] as usize);
                    *fw.get_unchecked_mut(p[0] as usize) ^= v;
                }
            }
            for r in 0..self.rot_ctrl.len() {
                // SAFETY: rot tables hold validated ids.
                unsafe {
                    let w = *fw.get_unchecked(*self.rot_ctrl.get_unchecked(r) as usize);
                    let a = *self.rot_axis.get_unchecked(r) as usize;
                    let lo = s.lo.get_unchecked_mut(a);
                    let hi = s.hi.get_unchecked_mut(a);
                    if *self.rot_neg.get_unchecked(r) != 0 {
                        *lo ^= w;
                        *hi ^= *lo & w;
                    } else {
                        *hi ^= *lo & w;
                        *lo ^= w;
                    }
                }
            }
            fw.fill(0);
            for a in 0..self.a_cnt {
                let (lo, hi) = (s.lo[a], s.hi[a]);
                let mut nz = lo | hi;
                if nz == 0 {
                    continue;
                }
                s.lo[a] = 0;
                s.hi[a] = 0;
                while nz != 0 {
                    let sh = nz.trailing_zeros() as usize;
                    nz &= nz - 1;
                    let e = ((lo >> sh) & 1) as u8 | ((((hi >> sh) & 1) as u8) << 1);
                    lists[sh].push((a as u32, e));
                }
            }
        }
        for sh in 0..nshots {
            let row = &mut rows[sh * nw..(sh + 1) * nw];
            let list = std::mem::take(&mut lists[sh]);
            let res = self.apply_law(s, &list, row, coins);
            lists[sh] = list;
            lists[sh].clear();
            res?;
        }
        for l in lists.iter_mut().skip(nshots) {
            l.clear();
        }
        s.lists = lists;
        s.fires = fires;
        Ok(())
    }

    /// Diagnostic work profile of one block (per-shot averages).
    pub fn profile(&self, seed: u64) -> String {
        let mut s = self.scratch();
        s.timing = true;
        let mut rows = vec![0u64; BLOCK_SHOTS * self.nw];
        let t = std::time::Instant::now();
        let _ = self.block(&mut s, seed, 0, BLOCK_SHOTS, &mut rows);
        let us = t.elapsed().as_secs_f64() * 1e6 / BLOCK_SHOTS as f64;
        let n = BLOCK_SHOTS as f64;
        let st = s.elim.as_ref().map(|e| e.stats).unwrap_or([0; 6]);
        format!(
            "us_per_shot={us:.2} mean_fires={:.1} mean_reach={:.1} prog={} rots={} row_xors={:.1} gauge_words={:.1} dual_words={:.1} bucket_entries={:.1} eta_nonzero={:.1} cols={:.1} dependent={:.1} pivots={:.1} us[flips,load,step,reset]={:?}",
            self.noise.mean_fires,
            self.mean_reach,
            self.prog.len(),
            self.rot_ctrl.len(),
            st[0] as f64 / n,
            st[1] as f64 / n,
            st[2] as f64 / n,
            st[3] as f64 / n,
            s.prof[0] as f64 / n,
            s.prof[1] as f64 / n,
            st[4] as f64 / n,
            st[5] as f64 / n,
            s.tns.map(|x| (x as f64 / n / 1e3).round()),
        )
    }

    /// One 1024-shot block (or the final partial block).
    fn block(&self, s: &mut Scratch, seed: u64, block: u64, nshots: usize, rows: &mut [u64]) -> Result<()> {
        let mut npos = rng::block_pos(seed, rng::TAG_NOISE, block);
        let mut coins = Coins::new(rng::block_pos(seed, rng::TAG_COIN, block));
        let mut done = 0usize;
        while done < nshots {
            let n = (nshots - done).min(64);
            self.batch(s, n, &mut npos, &mut coins, &mut rows[done * self.nw..(done + n) * self.nw])?;
            done += n;
        }
        Ok(())
    }

    /// One mini-batch of up to 64 shots with exact early-reject post-selection.
    #[allow(clippy::too_many_arguments)]
    fn batch_ps(
        &self,
        s: &mut Scratch,
        nshots: usize,
        npos: &mut u64,
        coins: &mut Coins,
        ps: &XdemSpanTest,
        span_scratch: &mut [u64],
        rows: &mut [u64],
        out_dets: &mut Vec<u8>,
        out_obs: &mut Vec<u8>,
        passed: &mut u64,
        early: &mut u64,
    ) -> Result<()> {
        let nw = self.nw;
        let db = self.d.div_ceil(8);
        let ob = self.o.div_ceil(8);
        rows[..nshots * nw].fill(0);
        let mut fires = std::mem::take(&mut s.fires);
        self.noise.draw(npos, nshots as u32, &mut fires);

        for &(l, sh) in &fires {
            let row = &mut rows[sh as usize * nw..(sh as usize + 1) * nw];
            for &c in self.l_flip.row(l as usize) {
                row[(c >> 6) as usize] ^= 1u64 << (c & 63);
            }
        }

        let mut alive = if nshots == 64 { !0u64 } else { (1u64 << nshots) - 1 };
        let selects = ps.selects();
        if selects {
            for sh in 0..nshots {
                let row = &rows[sh * nw..(sh + 1) * nw];
                if !ps.zero(row) && !ps.in_span(row, span_scratch) {
                    alive &= !(1u64 << sh);
                    *early += 1;
                }
            }
        }
        if alive == 0 {
            s.fires = fires;
            return Ok(());
        }

        let n_alive = alive.count_ones() as usize;
        if self.nf == 0 {
            let mut m = alive;
            while m != 0 {
                let sh = m.trailing_zeros() as usize;
                m &= m - 1;
                let row = &rows[sh * nw..(sh + 1) * nw];
                if !selects || ps.zero(row) {
                    let d0 = out_dets.len();
                    let o0 = out_obs.len();
                    out_dets.resize(d0 + db, 0);
                    out_obs.resize(o0 + ob, 0);
                    row_to_bytes(row, self.d, self.o, &mut out_dets[d0..d0 + db], &mut out_obs[o0..o0 + ob]);
                    *passed += 1;
                }
            }
            s.fires = fires;
            return Ok(());
        }

        let use_sparse = self.sparse || n_alive <= 4;
        let mut lists = std::mem::take(&mut s.lists);
        if use_sparse {
            let mut sf = std::mem::take(&mut s.shot_fires);
            for &(l, sh) in &fires {
                if (alive >> sh) & 1 != 0 {
                    sf[sh as usize].push(l);
                }
            }
            let mut m = alive;
            while m != 0 {
                let sh = m.trailing_zeros() as usize;
                m &= m - 1;
                let row = &mut rows[sh * nw..(sh + 1) * nw];
                let mut list = std::mem::take(&mut lists[sh]);
                self.compose_fwd_sparse(s, &sf[sh], &mut list);
                sf[sh].clear();
                let res = self.apply_law(s, &list, row, coins);
                list.clear();
                lists[sh] = list;
                res?;
                if !selects || ps.zero(row) {
                    let d0 = out_dets.len();
                    let o0 = out_obs.len();
                    out_dets.resize(d0 + db, 0);
                    out_obs.resize(o0 + ob, 0);
                    row_to_bytes(row, self.d, self.o, &mut out_dets[d0..d0 + db], &mut out_obs[o0..o0 + ob]);
                    *passed += 1;
                }
            }
            s.shot_fires = sf;
        } else {
            for &(l, sh) in &fires {
                if (alive >> sh) & 1 != 0 {
                    let bit = 1u64 << sh;
                    for &k in self.l_f.row(l as usize) {
                        s.fw[k as usize] ^= bit;
                    }
                }
            }
            let fw = &mut s.fw[..];
            for p in &self.prog {
                // SAFETY: indices are validated node ids `< nf == fw.len()`.
                unsafe {
                    let v = *fw.get_unchecked(p[1] as usize) ^ *fw.get_unchecked(p[2] as usize);
                    *fw.get_unchecked_mut(p[0] as usize) ^= v;
                }
            }
            for r in 0..self.rot_ctrl.len() {
                // SAFETY: rot tables hold validated ids.
                unsafe {
                    let w = *fw.get_unchecked(*self.rot_ctrl.get_unchecked(r) as usize);
                    let a = *self.rot_axis.get_unchecked(r) as usize;
                    let lo = s.lo.get_unchecked_mut(a);
                    let hi = s.hi.get_unchecked_mut(a);
                    if *self.rot_neg.get_unchecked(r) != 0 {
                        *lo ^= w;
                        *hi ^= *lo & w;
                    } else {
                        *hi ^= *lo & w;
                        *lo ^= w;
                    }
                }
            }
            fw.fill(0);
            for a in 0..self.a_cnt {
                let (lo, hi) = (s.lo[a], s.hi[a]);
                let mut nz = lo | hi;
                if nz == 0 {
                    continue;
                }
                s.lo[a] = 0;
                s.hi[a] = 0;
                while nz != 0 {
                    let sh = nz.trailing_zeros() as usize;
                    nz &= nz - 1;
                    let e = ((lo >> sh) & 1) as u8 | ((((hi >> sh) & 1) as u8) << 1);
                    lists[sh].push((a as u32, e));
                }
            }
            let mut m = alive;
            while m != 0 {
                let sh = m.trailing_zeros() as usize;
                m &= m - 1;
                let row = &mut rows[sh * nw..(sh + 1) * nw];
                let list = std::mem::take(&mut lists[sh]);
                let res = self.apply_law(s, &list, row, coins);
                lists[sh] = list;
                lists[sh].clear();
                res?;
                if !selects || ps.zero(row) {
                    let d0 = out_dets.len();
                    let o0 = out_obs.len();
                    out_dets.resize(d0 + db, 0);
                    out_obs.resize(o0 + ob, 0);
                    row_to_bytes(row, self.d, self.o, &mut out_dets[d0..d0 + db], &mut out_obs[o0..o0 + ob]);
                    *passed += 1;
                }
            }
        }
        s.lists = lists;
        s.fires = fires;
        Ok(())
    }

    /// One post-selected block into caller-owned survivor buffers.
    #[allow(clippy::too_many_arguments)]
    fn block_ps(
        &self,
        s: &mut Scratch,
        seed: u64,
        block: u64,
        nshots: usize,
        ps: &XdemSpanTest,
        span_scratch: &mut [u64],
        rows: &mut [u64],
        out_dets: &mut Vec<u8>,
        out_obs: &mut Vec<u8>,
        passed: &mut u64,
        early: &mut u64,
    ) -> Result<()> {
        let mut npos = rng::block_pos(seed, rng::TAG_NOISE, block);
        let mut coins = Coins::new(rng::block_pos(seed, rng::TAG_COIN, block));
        let mut done = 0usize;
        while done < nshots {
            let n = (nshots - done).min(64);
            self.batch_ps(
                s,
                n,
                &mut npos,
                &mut coins,
                ps,
                span_scratch,
                &mut rows[..n * self.nw],
                out_dets,
                out_obs,
                passed,
                early,
            )?;
            done += n;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Public sampler.
// ---------------------------------------------------------------------------------------------

enum Core {
    Flat(Box<XdemSampler>),
    Factored(Box<Plan>),
}

/// Owned packed samples: `shots * det_bytes` and `shots * obs_bytes` (bit `j` of a shot is
/// bit `j & 7` of byte `j >> 3`).
#[derive(Clone, Debug, Default)]
pub struct SampleV3Out {
    pub dets: Vec<u8>,
    pub obs: Vec<u8>,
    pub det_bytes: usize,
    pub obs_bytes: usize,
}

/// Owned packed post-selected samples: only surviving shots (`passed` rows) are returned.
#[derive(Clone, Debug, Default)]
pub struct SampleV3PsOut {
    pub dets: Vec<u8>,
    pub obs: Vec<u8>,
    pub det_bytes: usize,
    pub obs_bytes: usize,
    pub attempts: u64,
    pub passed: u64,
    pub early: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleStats {
    pub det_ones: u64,
    pub obs_ones: u64,
    pub hash: u64,
}

pub struct SamplerV3 {
    core: Core,
    pub backend: Backend,
    pub d: usize,
    pub o: usize,
    ps_flags: Vec<u8>,
    ps: Option<XdemSpanTest>,
}

#[inline]
fn shot_hash(idx: u64, dets: &[u8], obs: &[u8]) -> u64 {
    let mut h = rng::mix(idx.wrapping_add(0x5851_F42D_4C95_7F2D));
    for part in [dets, obs] {
        let mut it = part.chunks_exact(8);
        for c in &mut it {
            h = rng::mix(h ^ u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rem = it.remainder();
        if !rem.is_empty() {
            let mut b = [0u8; 8];
            b[..rem.len()].copy_from_slice(rem);
            h = rng::mix(h ^ u64::from_le_bytes(b));
        }
        h = rng::mix(h ^ 0xA5A5_5A5A_0F0F_F0F0);
    }
    h
}

/// Split a row (`d + o` bits) into packed detector and observable bytes.
#[inline]
fn row_to_bytes(row: &[u64], d: usize, o: usize, dets: &mut [u8], obs: &mut [u8]) {
    for (i, b) in dets.iter_mut().enumerate() {
        let bit = i * 8;
        let mut x = (row[bit >> 6] >> (bit & 63)) as u8;
        if bit + 8 > d {
            x &= (1u16 << (d - bit)) as u8 - 1;
        }
        *b = x;
    }
    for (i, b) in obs.iter_mut().enumerate() {
        let bit = d + i * 8;
        let (w, s) = (bit >> 6, bit & 63);
        let mut x = row[w] >> s;
        if s > 56 && w + 1 < row.len() {
            x |= row[w + 1] << (64 - s);
        }
        let mut x = x as u8;
        if i * 8 + 8 > o {
            x &= (1u16 << (o - i * 8)) as u8 - 1;
        }
        *b = x;
    }
}

impl SamplerV3 {
    /// Build a sampler. `Backend::Auto` picks the regime (spec §6):
    /// small flat-lowerable models go to `FlatDense`; otherwise the cheaper of the bitsliced and
    /// sparse composers by a per-shot cost model.
    pub fn new(f: &FactoredXdem, backend: Backend) -> Result<SamplerV3> {
        Self::with_shots(f, backend, 0)
    }

    /// [`SamplerV3::new`] with the number of shots the caller intends to draw. `Backend::Auto`
    /// then also moves to `FlatDense` when the run is long enough to amortize the dense
    /// lowering (two shots per line) and the dense tables stay moderate. The choice is a
    /// function of the model and `shots` only, so a run is reproducible; the sample stream of a
    /// given seed is specific to the backend that was picked.
    pub fn with_shots(f: &FactoredXdem, backend: Backend, shots: u64) -> Result<SamplerV3> {
        super::validate::validate_structure(f)?;
        let m = f.num_lines();
        let a = f.num_axes();
        let ma = (m as u64) * (a as u64).max(1);
        let try_flat = match backend {
            Backend::Flat => true,
            Backend::Auto => {
                let small = a <= 128 && f.r <= 64 && ma <= 4_000_000;
                let amortized = if f.r <= 128 {
                    ma <= 200_000_000 && shots >= (ma / 2_000).max(4_000)
                } else {
                    f.r <= 600 && ma <= 600_000_000 && shots >= (ma / 70_000).max(4_000)
                };
                small || amortized
            }
            _ => false,
        };
        if try_flat {
            match super::validate::validate_and_lower_v1(f) {
                Ok(low) => {
                    let s = XdemSampler::new_sampler_only(low.file, DEFAULT_CACHE_CAP)?;
                    return Ok(SamplerV3 {
                        core: Core::Flat(Box::new(s)),
                        backend: Backend::Flat,
                        d: f.d,
                        o: f.o,
                        ps_flags: Vec::new(),
                        ps: None,
                    });
                }
                Err(e) if backend == Backend::Flat => return Err(e),
                Err(_) => {}
            }
        }
        let sparse = match backend {
            Backend::Bitsliced => Some(false),
            Backend::Sparse => Some(true),
            _ => None,
        };
        let plan = Plan::build(f, sparse)?;
        let b = if plan.sparse { Backend::Sparse } else { Backend::Bitsliced };
        Ok(SamplerV3 {
            core: Core::Factored(Box::new(plan)),
            backend: b,
            d: f.d,
            o: f.o,
            ps_flags: Vec::new(),
            ps: None,
        })
    }

    pub fn backend_name(&self) -> &'static str {
        self.backend.name()
    }

    /// Outcome-law backend name (`legacy` for `FlatDense`).
    pub fn law_name(&self) -> &'static str {
        match &self.core {
            Core::Flat(_) => "legacy",
            Core::Factored(p) => p.law.name(),
        }
    }

    /// Diagnostic work profile (factored backends).
    pub fn profile(&self, seed: u64) -> String {
        match &self.core {
            Core::Flat(_) => "flat".to_string(),
            Core::Factored(p) => p.profile(seed),
        }
    }

    pub fn det_bytes(&self) -> usize {
        (self.d + 7) / 8
    }
    pub fn obs_bytes(&self) -> usize {
        (self.o + 7) / 8
    }

    /// Sample one shot with an explicit fired-line list (factored backends only): composition is
    /// deterministic, the law coins come from `seed`. Returns the packed `d + o` bit row.
    pub fn sample_fired(&self, lines: &[u32], seed: u64) -> Result<Vec<u64>> {
        let Core::Factored(plan) = &self.core else {
            return Err(XtimError::InvalidArg("xdem3: sample_fired needs a factored backend".into()));
        };
        let nl = plan.l_flip.len();
        for &l in lines {
            if (l as usize) >= nl {
                return Err(XtimError::InvalidArg(format!(
                    "xdem3: sample_fired line id {l} out of range (num_lines = {nl})"
                )));
            }
        }
        let mut s = plan.scratch();
        let mut row = vec![0u64; plan.nw];
        let mut list = Vec::new();
        let mut ids = lines.to_vec();
        super::xor_reduce(&mut ids);
        plan.compose_sparse(&mut s, &ids, &mut row, &mut list);
        let mut coins = Coins::new(rng::block_pos(seed, rng::TAG_COIN, 0));
        plan.apply_law(&mut s, &list, &mut row, &mut coins)?;
        Ok(row)
    }

    fn clamp_threads(threads: usize, nblocks: usize) -> usize {
        let max_t = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        threads.max(1).min(max_t).min(nblocks.max(1))
    }

    fn run_factored<T: Send>(
        plan: &Plan,
        shots: usize,
        seed: u64,
        threads: usize,
        init: impl Fn() -> T + Sync,
        sink: impl Fn(&mut T, usize, usize, &[u64]) + Sync,
    ) -> Result<Vec<T>> {
        let bs = plan.block_shots;
        let nblocks = shots.div_ceil(bs);
        let threads = Self::clamp_threads(threads, nblocks);
        let next = AtomicUsize::new(0);
        let work = |_: usize| -> Result<T> {
            let mut s = plan.scratch();
            let mut rows = vec![0u64; bs * plan.nw];
            let mut acc = init();
            loop {
                let b = next.fetch_add(1, Ordering::Relaxed);
                if b >= nblocks {
                    break;
                }
                let first = b * bs;
                let n = (shots - first).min(bs);
                plan.block(&mut s, seed, b as u64, n, &mut rows)?;
                sink(&mut acc, first, n, &rows[..n * plan.nw]);
            }
            Ok(acc)
        };
        if threads == 1 {
            return Ok(vec![work(0)?]);
        }
        let res: Vec<Result<T>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..threads).map(|t| sc.spawn(move || work(t))).collect();
            hs.into_iter().map(|h| h.join().expect("sampler thread panicked")).collect()
        });
        res.into_iter().collect()
    }

    /// Sample `shots` shots and return packed outcomes.
    pub fn sample(&mut self, shots: usize, seed: u64, threads: usize) -> Result<SampleV3Out> {
        let (db, ob) = (self.det_bytes(), self.obs_bytes());
        let det_len = shots
            .checked_mul(db)
            .ok_or_else(|| XtimError::Capacity("SamplerV3.sample: dets size overflow".into()))?;
        let obs_len = shots
            .checked_mul(ob)
            .ok_or_else(|| XtimError::Capacity("SamplerV3.sample: obs size overflow".into()))?;
        let nt = Self::clamp_threads(threads, shots.div_ceil(BLOCK_SHOTS));
        match &mut self.core {
            Core::Flat(s) => {
                let out = s.sample(shots, seed, nt, 0, false)?;
                Ok(SampleV3Out { dets: out.dets, obs: out.obs, det_bytes: db, obs_bytes: ob })
            }
            Core::Factored(plan) => {
                let (d, o, nw) = (plan.d, plan.o, plan.nw);
                let mut dets = Vec::<u8>::new();
                dets.try_reserve_exact(det_len)
                    .map_err(|_| XtimError::Capacity("SamplerV3.sample: dets allocation failed".into()))?;
                dets.resize(det_len, 0);
                let mut obs = Vec::<u8>::new();
                obs.try_reserve_exact(obs_len)
                    .map_err(|_| XtimError::Capacity("SamplerV3.sample: obs allocation failed".into()))?;
                obs.resize(obs_len, 0);
                struct Ptrs(*mut u8, *mut u8);
                // SAFETY: every block writes a disjoint shot range of both buffers; det_len == shots * db
                // and obs_len == shots * ob were checked for overflow above.
                unsafe impl Sync for Ptrs {}
                let ptrs = Ptrs(dets.as_mut_ptr(), obs.as_mut_ptr());
                let pr = &ptrs;
                Self::run_factored(
                    plan,
                    shots,
                    seed,
                    threads,
                    || (),
                    |_, first, n, rows| {
                        for i in 0..n {
                            // SAFETY: shot `first + i < shots`; ranges are disjoint across blocks.
                            let (dsl, osl) = unsafe {
                                (
                                    std::slice::from_raw_parts_mut(pr.0.add((first + i) * db), db),
                                    std::slice::from_raw_parts_mut(pr.1.add((first + i) * ob), ob),
                                )
                            };
                            row_to_bytes(&rows[i * nw..(i + 1) * nw], d, o, dsl, osl);
                        }
                    },
                )?;
                Ok(SampleV3Out { dets, obs, det_bytes: db, obs_bytes: ob })
            }
        }
    }

    /// Sample `shots` attempted shots with post-selection on detectors where `flags[j] != 0`.
    /// Returns only the surviving shots (where every selected detector outcome is `0`).
    /// Results depend only on `(seed, shots, flags, backend)` and never on `threads`.
    pub fn sample_ps(
        &mut self,
        shots: usize,
        seed: u64,
        threads: usize,
        flags: &[u8],
    ) -> Result<SampleV3PsOut> {
        if flags.len() != self.d {
            return Err(XtimError::InvalidArg(format!(
                "SamplerV3.sample_ps: mask needs {} entries (got {})",
                self.d,
                flags.len()
            )));
        }
        let (db, ob) = (self.det_bytes(), self.obs_bytes());
        match &mut self.core {
            Core::Flat(s) => {
                // Chunk by bounded windows so memory scales with survivors, not attempts.
                let chunk = 64 * BLOCK_SHOTS;
                let nt = Self::clamp_threads(threads, shots.div_ceil(BLOCK_SHOTS));
                if shots <= chunk {
                    let out = s.sample_ps(shots, seed, nt, flags, 0, false)?;
                    return Ok(SampleV3PsOut {
                        dets: out.dets,
                        obs: out.obs,
                        det_bytes: db,
                        obs_bytes: ob,
                        attempts: out.counts.attempts,
                        passed: out.counts.passed,
                        early: out.counts.early,
                    });
                }
                let mut dets = Vec::new();
                let mut obs = Vec::new();
                let (mut passed, mut early) = (0u64, 0u64);
                let mut done = 0usize;
                while done < shots {
                    let n = (shots - done).min(chunk);
                    let first_block = (done / BLOCK_SHOTS) as u64;
                    let out = s.sample_ps(n, seed, nt, flags, first_block, false)?;
                    dets.extend_from_slice(&out.dets);
                    obs.extend_from_slice(&out.obs);
                    passed += out.counts.passed;
                    early += out.counts.early;
                    done += n;
                }
                Ok(SampleV3PsOut {
                    dets,
                    obs,
                    det_bytes: db,
                    obs_bytes: ob,
                    attempts: shots as u64,
                    passed,
                    early,
                })
            }
            Core::Factored(plan) => {
                let same = self.ps.is_some()
                    && self.ps_flags.len() == self.d
                    && self.ps_flags.iter().zip(flags.iter()).all(|(&a, &b)| (a != 0) == (b != 0));
                if !same {
                    self.ps_flags = flags.iter().map(|&x| u8::from(x != 0)).collect();
                    self.ps = Some(plan.build_span_test(&self.ps_flags));
                }
                let ps = self.ps.as_ref().unwrap();
                let bs = plan.block_shots;
                let nblocks = shots.div_ceil(bs);
                let nt = Self::clamp_threads(threads, nblocks);
                if nt == 1 {
                    let mut s = plan.scratch();
                    let mut rows = vec![0u64; 64 * plan.nw];
                    let mut span_scratch = vec![0u64; ps.words().max(1)];
                    let mut dets = Vec::new();
                    let mut obs = Vec::new();
                    let (mut passed, mut early) = (0u64, 0u64);
                    for b in 0..nblocks {
                        let first = b * bs;
                        let n = (shots - first).min(bs);
                        plan.block_ps(
                            &mut s,
                            seed,
                            b as u64,
                            n,
                            ps,
                            &mut span_scratch,
                            &mut rows,
                            &mut dets,
                            &mut obs,
                            &mut passed,
                            &mut early,
                        )?;
                    }
                    return Ok(SampleV3PsOut {
                        dets,
                        obs,
                        det_bytes: db,
                        obs_bytes: ob,
                        attempts: shots as u64,
                        passed,
                        early,
                    });
                }
                // Bounded block windows so transient metadata is O(win) regardless of attempts.
                let win = (64 * nt).max(64);
                let plan_ref: &Plan = plan;
                let mut dets = Vec::new();
                let mut obs = Vec::new();
                let (mut passed, mut early) = (0u64, 0u64);
                let mut b0 = 0usize;
                while b0 < nblocks {
                    let b1 = (b0 + win).min(nblocks);
                    let next = AtomicUsize::new(b0);
                    let parts: Vec<Result<Vec<(usize, Vec<u8>, Vec<u8>, u64, u64)>>> =
                        std::thread::scope(|sc| {
                            let hs: Vec<_> = (0..nt)
                                .map(|_| {
                                    sc.spawn(|| {
                                        let mut s = plan_ref.scratch();
                                        let mut rows = vec![0u64; 64 * plan_ref.nw];
                                        let mut span_scratch = vec![0u64; ps.words().max(1)];
                                        let mut local = Vec::new();
                                        loop {
                                            let b = next.fetch_add(1, Ordering::Relaxed);
                                            if b >= b1 {
                                                break;
                                            }
                                            let first = b * bs;
                                            let n = (shots - first).min(bs);
                                            let mut bd = Vec::new();
                                            let mut bo = Vec::new();
                                            let (mut bp, mut be) = (0u64, 0u64);
                                            plan_ref.block_ps(
                                                &mut s,
                                                seed,
                                                b as u64,
                                                n,
                                                ps,
                                                &mut span_scratch,
                                                &mut rows,
                                                &mut bd,
                                                &mut bo,
                                                &mut bp,
                                                &mut be,
                                            )?;
                                            local.push((b, bd, bo, bp, be));
                                        }
                                        Ok(local)
                                    })
                                })
                                .collect();
                            hs.into_iter()
                                .map(|h| h.join().expect("sample_ps thread panicked"))
                                .collect()
                        });
                    let mut blocks = Vec::with_capacity(b1 - b0);
                    for p in parts {
                        blocks.extend(p?);
                    }
                    blocks.sort_unstable_by_key(|x| x.0);
                    for (_, bd, bo, bp, be) in blocks {
                        dets.extend_from_slice(&bd);
                        obs.extend_from_slice(&bo);
                        passed += bp;
                        early += be;
                    }
                    b0 = b1;
                }
                Ok(SampleV3PsOut {
                    dets,
                    obs,
                    det_bytes: db,
                    obs_bytes: ob,
                    attempts: shots as u64,
                    passed,
                    early,
                })
            }
        }
    }

    /// Sample `shots` shots keeping only counts and an order-independent hash (constant memory).
    pub fn sample_stats(&mut self, shots: usize, seed: u64, threads: usize) -> Result<SampleStats> {
        let (db, ob) = (self.det_bytes(), self.obs_bytes());
        let fold = |st: &mut SampleStats, idx: u64, dets: &[u8], obs: &[u8]| {
            st.det_ones += dets.iter().map(|b| b.count_ones() as u64).sum::<u64>();
            st.obs_ones += obs.iter().map(|b| b.count_ones() as u64).sum::<u64>();
            st.hash = st.hash.wrapping_add(shot_hash(idx, dets, obs));
        };
        let fold_range = |base_idx: u64, n_rows: usize, dets: &[u8], obs: &[u8]| -> SampleStats {
            let mut st = SampleStats::default();
            if db <= 8 && ob <= 8 {
                for i in 0..n_rows {
                    let ds = &dets[i * db..(i + 1) * db];
                    let os = &obs[i * ob..(i + 1) * ob];
                    let mut dw = 0u64;
                    if !ds.is_empty() {
                        let mut b = [0u8; 8];
                        b[..db].copy_from_slice(ds);
                        dw = u64::from_le_bytes(b);
                        st.det_ones += dw.count_ones() as u64;
                    }
                    let mut ow = 0u64;
                    if !os.is_empty() {
                        let mut b = [0u8; 8];
                        b[..ob].copy_from_slice(os);
                        ow = u64::from_le_bytes(b);
                        st.obs_ones += ow.count_ones() as u64;
                    }
                    let mut h = rng::mix((base_idx + i as u64).wrapping_add(0x5851_F42D_4C95_7F2D));
                    if !ds.is_empty() {
                        h = rng::mix(h ^ dw);
                    }
                    h = rng::mix(h ^ 0xA5A5_5A5A_0F0F_F0F0);
                    if !os.is_empty() {
                        h = rng::mix(h ^ ow);
                    }
                    h = rng::mix(h ^ 0xA5A5_5A5A_0F0F_F0F0);
                    st.hash = st.hash.wrapping_add(h);
                }
            } else {
                for i in 0..n_rows {
                    let ds = &dets[i * db..(i + 1) * db];
                    let os = &obs[i * ob..(i + 1) * ob];
                    fold(&mut st, base_idx + i as u64, ds, os);
                }
            }
            st
        };
        match &mut self.core {
            Core::Flat(s) => {
                let mut st = SampleStats::default();
                let nt = threads.max(1);
                let chunk = 64 * BLOCK_SHOTS;
                let mut done = 0usize;
                while done < shots {
                    let n = (shots - done).min(chunk);
                    let out = s.sample(n, seed, nt, (done / BLOCK_SHOTS) as u64, false)?;
                    if nt == 1 || n < 4096 {
                        let p = fold_range(done as u64, n, &out.dets, &out.obs);
                        st.det_ones += p.det_ones;
                        st.obs_ones += p.obs_ones;
                        st.hash = st.hash.wrapping_add(p.hash);
                    } else {
                        let per = n.div_ceil(nt);
                        let parts: Vec<SampleStats> = std::thread::scope(|sc| {
                            let mut hs = Vec::with_capacity(nt);
                            for t in 0..nt {
                                let lo = (t * per).min(n);
                                let hi = ((t + 1) * per).min(n);
                                if lo >= hi {
                                    continue;
                                }
                                let dets = &out.dets[lo * db..hi * db];
                                let obs = &out.obs[lo * ob..hi * ob];
                                let base = (done + lo) as u64;
                                hs.push(sc.spawn(move || fold_range(base, hi - lo, dets, obs)));
                            }
                            hs.into_iter().map(|h| h.join().expect("fold thread panicked")).collect()
                        });
                        for p in parts {
                            st.det_ones += p.det_ones;
                            st.obs_ones += p.obs_ones;
                            st.hash = st.hash.wrapping_add(p.hash);
                        }
                    }
                    done += n;
                }
                Ok(st)
            }
            Core::Factored(plan) => {
                let (d, o, nw) = (plan.d, plan.o, plan.nw);
                let parts = Self::run_factored(
                    plan,
                    shots,
                    seed,
                    threads,
                    || (SampleStats::default(), vec![0u8; db], vec![0u8; ob]),
                    |acc, first, n, rows| {
                        let (st, dsl, osl) = acc;
                        for i in 0..n {
                            row_to_bytes(&rows[i * nw..(i + 1) * nw], d, o, dsl, osl);
                            fold(st, (first + i) as u64, dsl, osl);
                        }
                    },
                )?;
                let mut st = SampleStats::default();
                for (p, _, _) in parts {
                    st.det_ones += p.det_ones;
                    st.obs_ones += p.obs_ones;
                    st.hash = st.hash.wrapping_add(p.hash);
                }
                Ok(st)
            }
        }
    }
}
