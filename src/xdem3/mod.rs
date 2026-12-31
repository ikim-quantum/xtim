//! `xdem 3`: purely Clifford `rot`-only factored error-model IR (`FactoredXdem`).
//!
//! Five record types: `axis`, `F`/`B` XOR equations, `rot`, `input`, `error`.
//!
//! Semantics for a fired line subset (spec §3.1):
//! 1. raw flips `f = XOR f_i`;
//! 2. forward bits `F_k = toggle_k ^ F_i(k) ^ F_j(k)` in index order (likewise `B`);
//! 3. `eta_a = sum_{rot r on a} c_r [F_k(r)] mod 4`;
//! 4. `E = P_end * prod_a exp(i pi/4 eta_a Q_a)`;
//! 5. strict sign `tau_end(Q_a) = F_x(a) ^ B_x(a)` (XOR of parents for derived axes).

pub mod bin;
pub mod causal;
pub mod cli;
pub mod compile;
pub mod elim;
pub(crate) mod fast_fwd;
pub mod frontier;
pub mod law;
pub mod lower;
pub mod query;
pub mod sampler;
pub mod scoring;
pub mod text;
pub mod validate;

use crate::error::{Result, XtimError};

pub use causal::{CausalModelV3, CausalShotV3};
pub use compile::{compile_stim_to_xdem3, CompileV3Options, CompiledV3, GateRec, TracedFaultV3};
pub use query::{QueryRef, QueryScratch, QueryV3, SparseComposed, SparseLaw};
pub use sampler::{Backend, SampleStats, SampleV3Out, SampleV3PsOut, SamplerV3};
pub use scoring::{ScoreOut, ScorerV3};

/// Absent index marker.
pub const NONE: u32 = u32::MAX;

/// Compressed sparse rows of `u32` indices.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Csr {
    pub off: Vec<u32>,
    pub idx: Vec<u32>,
}

impl Default for Csr {
    fn default() -> Self {
        Csr::new()
    }
}

impl Csr {
    #[inline]
    pub fn new() -> Self {
        Csr { off: vec![0], idx: Vec::new() }
    }
    #[inline]
    pub fn with_capacity(rows: usize, nnz: usize) -> Self {
        let mut off = Vec::with_capacity(rows + 1);
        off.push(0);
        Csr { off, idx: Vec::with_capacity(nnz) }
    }
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.off.len() - 1
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.off.len() <= 1
    }
    #[inline(always)]
    pub fn row(&self, i: usize) -> &[u32] {
        &self.idx[self.off[i] as usize..self.off[i + 1] as usize]
    }
    #[inline]
    pub fn push_row(&mut self, row: &[u32]) {
        self.idx.extend_from_slice(row);
        self.off.push(self.idx.len() as u32);
    }
    /// Close the row currently being appended to `idx`.
    #[inline]
    pub fn close_row(&mut self) {
        self.off.push(self.idx.len() as u32);
    }
    #[inline]
    pub fn nnz(&self) -> usize {
        self.idx.len()
    }
    /// Transpose: `ncols` rows, row `c` lists the source rows containing `c` (ascending).
    pub fn transpose(&self, ncols: usize) -> Csr {
        let mut cnt = vec![0u32; ncols + 1];
        for &c in &self.idx {
            cnt[c as usize + 1] += 1;
        }
        for i in 0..ncols {
            cnt[i + 1] += cnt[i];
        }
        let off = cnt.clone();
        let mut idx = vec![0u32; self.idx.len()];
        for r in 0..self.len() {
            for &c in self.row(r) {
                let p = &mut cnt[c as usize];
                idx[*p as usize] = r as u32;
                *p += 1;
            }
        }
        Csr { off, idx }
    }
    pub fn heap_bytes(&self) -> usize {
        (self.off.capacity() + self.idx.capacity()) * 4
    }
}

/// Symmetric difference of two ascending lists, appended to `out`.
#[inline]
pub fn xor_sorted_into(a: &[u32], b: &[u32], out: &mut Vec<u32>) {
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (x, y) = (a[i], b[j]);
        if x < y {
            out.push(x);
            i += 1;
        } else if y < x {
            out.push(y);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
}

/// Sort and cancel pairs (XOR multiset reduction) in place.
#[inline]
pub fn xor_reduce(v: &mut Vec<u32>) {
    if v.len() < 2 {
        return;
    }
    v.sort_unstable();
    let mut w = 0usize;
    let mut i = 0usize;
    while i < v.len() {
        let mut j = i + 1;
        while j < v.len() && v[j] == v[i] {
            j += 1;
        }
        if (j - i) & 1 == 1 {
            v[w] = v[i];
            w += 1;
        }
        i = j;
    }
    v.truncate(w);
}

/// The factored `xdem 3` model.
///
/// Image columns: detector `j` is column `j`, observable `k` is column `d + k`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FactoredXdem {
    pub d: usize,
    pub o: usize,
    pub r: usize,
    pub m: usize,
    /// Line cut: lines `< tc` are pre-cut.
    pub tc: usize,
    /// Rot cut: rots `< rtc` are early.
    pub rtc: usize,
    pub nf: usize,
    pub nb: usize,

    /// Parents of a derived axis (ascending, third `NONE` for a 2-product); all `NONE` = primitive.
    pub ax_par: Vec<[u32; 3]>,
    /// `sign -` flag (primitives only; 0 on derived axes).
    pub ax_sign: Vec<u8>,
    /// `x F<p>` anchor (primitives), `NONE` if absent.
    pub ax_xf: Vec<u32>,
    /// `x B<q>` anchor (primitives), `NONE` if absent.
    pub ax_xb: Vec<u32>,
    /// Primitive image / gauge / hidden lists (empty rows for derived axes).
    pub ax_img: Csr,
    pub ax_g: Csr,
    pub ax_h: Csr,

    /// `F<k> = F<a> ^ F<b>`; `[NONE, NONE]` = source bit.
    pub f_def: Vec<[u32; 2]>,
    pub b_def: Vec<[u32; 2]>,

    pub rot_axis: Vec<u32>,
    pub rot_ctrl: Vec<u32>,
    /// 1 = `rot -Q`.
    pub rot_neg: Vec<u8>,

    /// Line probability (`0.0` for `input` lines).
    pub line_p: Vec<f64>,
    /// `ext_id` for `input` lines, `NONE` for `error` lines.
    pub line_ext: Vec<u32>,
    pub l_flip: Csr,
    pub l_f: Csr,
    pub l_b: Csr,
}

impl FactoredXdem {
    #[inline(always)]
    pub fn num_axes(&self) -> usize {
        self.ax_par.len()
    }
    #[inline(always)]
    pub fn num_lines(&self) -> usize {
        self.line_p.len()
    }
    #[inline(always)]
    pub fn num_rots(&self) -> usize {
        self.rot_axis.len()
    }
    #[inline(always)]
    pub fn is_derived(&self, a: usize) -> bool {
        self.ax_par[a][0] != NONE
    }
    #[inline]
    pub fn parents(&self, a: usize) -> &[u32] {
        let p = &self.ax_par[a];
        let n = if p[0] == NONE {
            0
        } else if p[2] == NONE {
            2
        } else {
            3
        };
        &p[..n]
    }
    pub fn num_primitive(&self) -> usize {
        self.ax_par.iter().filter(|p| p[0] == NONE).count()
    }
    pub fn num_inputs(&self) -> usize {
        self.line_ext.iter().filter(|&&e| e != NONE).count()
    }
    #[inline(always)]
    pub fn is_input(&self, i: usize) -> bool {
        self.line_ext[i] != NONE
    }
    /// `ext_id -> line id` map (dense over `0..=max ext`, `NONE` for unused ids).
    pub fn input_lines(&self) -> Vec<u32> {
        let mut mx = 0usize;
        for &e in &self.line_ext {
            if e != NONE {
                mx = mx.max(e as usize + 1);
            }
        }
        let mut out = vec![NONE; mx];
        for (i, &e) in self.line_ext.iter().enumerate() {
            if e != NONE {
                out[e as usize] = i as u32;
            }
        }
        out
    }

    pub fn heap_bytes(&self) -> usize {
        self.ax_par.capacity() * 12
            + self.ax_sign.capacity()
            + (self.ax_xf.capacity() + self.ax_xb.capacity()) * 4
            + self.ax_img.heap_bytes()
            + self.ax_g.heap_bytes()
            + self.ax_h.heap_bytes()
            + (self.f_def.capacity() + self.b_def.capacity()) * 8
            + (self.rot_axis.capacity() + self.rot_ctrl.capacity()) * 4
            + self.rot_neg.capacity()
            + self.line_p.capacity() * 8
            + self.line_ext.capacity() * 4
            + self.l_flip.heap_bytes()
            + self.l_f.heap_bytes()
            + self.l_b.heap_bytes()
    }

    /// Resolve derived axes into explicit `(img, K, H, sign, x)` rows.
    pub fn resolve_axes(&self) -> Axes {
        let a_cnt = self.num_axes();
        let mut ax = Axes {
            img: Csr::with_capacity(a_cnt, self.ax_img.nnz() * 2),
            g: Csr::with_capacity(a_cnt, self.ax_g.nnz() * 2),
            h: Csr::with_capacity(a_cnt, self.ax_h.nnz() * 2),
            xf: Csr::with_capacity(a_cnt, a_cnt),
            xb: Csr::with_capacity(a_cnt, a_cnt),
            sign: Vec::with_capacity(a_cnt),
        };
        let mut t0: Vec<u32> = Vec::new();
        let mut t1: Vec<u32> = Vec::new();
        for a in 0..a_cnt {
            let par = self.parents(a);
            if par.is_empty() {
                ax.img.push_row(self.ax_img.row(a));
                ax.g.push_row(self.ax_g.row(a));
                ax.h.push_row(self.ax_h.row(a));
                if self.ax_xf[a] != NONE {
                    ax.xf.idx.push(self.ax_xf[a]);
                }
                ax.xf.close_row();
                if self.ax_xb[a] != NONE {
                    ax.xb.idx.push(self.ax_xb[a]);
                }
                ax.xb.close_row();
                ax.sign.push(self.ax_sign[a]);
            } else {
                for (which, src) in [&self.ax_img, &self.ax_g, &self.ax_h].into_iter().enumerate() {
                    t0.clear();
                    for &p in par {
                        t1.clear();
                        xor_sorted_into(&t0, src.row(p as usize), &mut t1);
                        std::mem::swap(&mut t0, &mut t1);
                    }
                    match which {
                        0 => ax.img.push_row(&t0),
                        1 => ax.g.push_row(&t0),
                        _ => ax.h.push_row(&t0),
                    }
                }
                let mut s = 0u8;
                t0.clear();
                t1.clear();
                for &p in par {
                    s ^= self.ax_sign[p as usize];
                    if self.ax_xf[p as usize] != NONE {
                        t0.push(self.ax_xf[p as usize]);
                    }
                    if self.ax_xb[p as usize] != NONE {
                        t1.push(self.ax_xb[p as usize]);
                    }
                }
                xor_reduce(&mut t0);
                xor_reduce(&mut t1);
                ax.xf.push_row(&t0);
                ax.xb.push_row(&t1);
                ax.sign.push(s);
            }
        }
        ax
    }

    /// Forward fan-out graph and rot / anchor incidence used by all sparse evaluators.
    pub fn graph(&self) -> Graph {
        Graph::build(self)
    }

    /// Reference composite of a fired line multiset (pairs cancel): dense evaluation of the
    /// normative semantics. `O(Nf + Nb + R)` per call; meant for tests, validation and scoring.
    pub fn compose_ref(&self, ids: &[u32]) -> Result<ComposedV3> {
        let m = self.num_lines();
        let mut cnt: Vec<u32> = ids.to_vec();
        for &i in &cnt {
            if i as usize >= m {
                return Err(XtimError::InvalidArg(format!(
                    "xdem3: line id {i} out of range (model has {m} lines)"
                )));
            }
        }
        xor_reduce(&mut cnt);
        let mut flips: Vec<u32> = Vec::new();
        let mut fv = vec![0u8; self.nf];
        let mut bv = vec![0u8; self.nb];
        for &i in &cnt {
            flips.extend_from_slice(self.l_flip.row(i as usize));
            for &k in self.l_f.row(i as usize) {
                fv[k as usize] ^= 1;
            }
            for &k in self.l_b.row(i as usize) {
                bv[k as usize] ^= 1;
            }
        }
        xor_reduce(&mut flips);
        for k in 0..self.nf {
            let d = self.f_def[k];
            if d[0] != NONE {
                fv[k] ^= fv[d[0] as usize] ^ fv[d[1] as usize];
            }
        }
        for k in 0..self.nb {
            let d = self.b_def[k];
            if d[0] != NONE {
                bv[k] ^= bv[d[0] as usize] ^ bv[d[1] as usize];
            }
        }
        let a_cnt = self.num_axes();
        let mut eta = vec![0u8; a_cnt];
        let mut eta_early = vec![0u8; a_cnt];
        for r in 0..self.num_rots() {
            if fv[self.rot_ctrl[r] as usize] != 0 {
                let a = self.rot_axis[r] as usize;
                let c = if self.rot_neg[r] != 0 { 3 } else { 1 };
                eta[a] = (eta[a] + c) & 3;
                if r < self.rtc {
                    eta_early[a] = (eta_early[a] + c) & 3;
                }
            }
        }
        let mut tau = vec![0u8; a_cnt];
        for a in 0..a_cnt {
            let par = self.parents(a);
            if par.is_empty() {
                let mut t = 0u8;
                if self.ax_xf[a] != NONE {
                    t ^= fv[self.ax_xf[a] as usize];
                }
                if self.ax_xb[a] != NONE {
                    t ^= bv[self.ax_xb[a] as usize];
                }
                tau[a] = t;
            }
        }
        for a in 0..a_cnt {
            let par = self.parents(a);
            if !par.is_empty() {
                let mut t = 0u8;
                for &p in par {
                    t ^= tau[p as usize];
                }
                tau[a] = t;
            }
        }
        Ok(ComposedV3 { flips, eta, eta_early, tau, fv })
    }
}

/// Reference composite (dense over axes).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComposedV3 {
    /// Raw flipped columns, ascending.
    pub flips: Vec<u32>,
    /// Total `eta_a mod 4`.
    pub eta: Vec<u8>,
    /// Early (`r < rtc`) part of `eta`.
    pub eta_early: Vec<u8>,
    /// Strict sign `tau_end(Q_a)`.
    pub tau: Vec<u8>,
    /// Forward bit values.
    pub fv: Vec<u8>,
}

/// Fully resolved axis table (derived axes expanded).
#[derive(Clone, Debug, Default)]
pub struct Axes {
    pub img: Csr,
    pub g: Csr,
    pub h: Csr,
    /// Forward anchors whose XOR is the forward part of the strict sign.
    pub xf: Csr,
    pub xb: Csr,
    pub sign: Vec<u8>,
}

/// Fan-out structure of the forward / backward networks.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    /// `F` node -> defined `F` nodes consuming it.
    pub f_fan: Csr,
    /// `B` node -> defined `B` nodes consuming it.
    pub b_fan: Csr,
    /// `F` node -> rot ids it controls (ascending).
    pub rot_by_ctrl: Csr,
}

impl Graph {
    pub fn build(f: &FactoredXdem) -> Graph {
        Graph {
            f_fan: fanout(&f.f_def),
            b_fan: fanout(&f.b_def),
            rot_by_ctrl: {
                let mut c = Csr::with_capacity(f.num_rots(), f.num_rots());
                for r in 0..f.num_rots() {
                    c.idx.push(f.rot_ctrl[r]);
                    c.close_row();
                }
                c.transpose(f.nf)
            },
        }
    }
}

pub(crate) fn fanout(defs: &[[u32; 2]]) -> Csr {
    let n = defs.len();
    let mut cnt = vec![0u32; n + 1];
    for d in defs {
        if d[0] != NONE {
            cnt[d[0] as usize + 1] += 1;
            cnt[d[1] as usize + 1] += 1;
        }
    }
    for i in 0..n {
        cnt[i + 1] += cnt[i];
    }
    let off = cnt.clone();
    let mut idx = vec![0u32; off[n] as usize];
    for (k, d) in defs.iter().enumerate() {
        if d[0] != NONE {
            for &s in d {
                let p = &mut cnt[s as usize];
                idx[*p as usize] = k as u32;
                *p += 1;
            }
        }
    }
    Csr { off, idx }
}

/// Sparse topological XOR propagator over one network: a dirty bitmap swept in index order
/// (nodes are topologically numbered, so every node is settled once per call and reconvergent
/// diamonds never blow up).
#[derive(Clone, Debug, Default)]
pub struct Propagator {
    v: Vec<u64>,
    /// Summary level: bit `w` set when word `w` of `v` may be nonzero, so sparse reaches skip
    /// the empty stretches between far-apart nodes.
    s: Vec<u64>,
}

impl Propagator {
    pub fn new(n: usize) -> Self {
        let nw = n / 64 + 1;
        Propagator { v: vec![0; nw], s: vec![0; nw / 64 + 1] }
    }
    /// Toggle `seeds`, propagate through `fan`, append every node whose value is 1 to `out`
    /// (ascending), and reset the scratch state.
    pub fn reach(&mut self, fan: &Csr, seeds: &[u32], out: &mut Vec<u32>) {
        if seeds.is_empty() {
            return;
        }
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &s in seeds {
            let w = (s >> 6) as usize;
            self.v[w] ^= 1u64 << (s & 63);
            self.s[w >> 6] |= 1u64 << (w & 63);
            lo = lo.min(w >> 6);
            hi = hi.max(w >> 6);
        }
        let mut sw = lo;
        while sw <= hi {
            // Consumers have larger ids than their sources, so settling a word can only mark
            // this summary word (at or above the current bit) or later ones.
            while self.s[sw] != 0 {
                let b = self.s[sw].trailing_zeros() as usize;
                let w = sw << 6 | b;
                while self.v[w] != 0 {
                    let x = self.v[w];
                    self.v[w] = x & (x - 1);
                    let k = (w as u32) << 6 | x.trailing_zeros();
                    out.push(k);
                    for &c in fan.row(k as usize) {
                        let cw = (c >> 6) as usize;
                        self.v[cw] ^= 1u64 << (c & 63);
                        self.s[cw >> 6] |= 1u64 << (cw & 63);
                        if cw >> 6 > hi {
                            hi = cw >> 6;
                        }
                    }
                }
                self.s[sw] &= !(1u64 << b);
            }
            sw += 1;
        }
    }
}

/// Peak resident set size of this process in MiB.
pub fn peak_rss_mb() -> f64 {
    #[repr(C)]
    #[derive(Default)]
    struct Rusage {
        ru_utime: [i64; 2],
        ru_stime: [i64; 2],
        ru_maxrss: i64,
        rest: [i64; 13],
    }
    extern "C" {
        fn getrusage(who: i32, usage: *mut Rusage) -> i32;
    }
    let mut ru = Rusage::default();
    // SAFETY: `Rusage` is layout-compatible with `struct rusage` on 64-bit macOS / Linux.
    let rc = unsafe { getrusage(0, &mut ru) };
    if rc != 0 {
        return 0.0;
    }
    if cfg!(target_os = "macos") {
        ru.ru_maxrss as f64 / (1024.0 * 1024.0)
    } else {
        ru.ru_maxrss as f64 / 1024.0
    }
}
