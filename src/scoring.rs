//! Hypothesis-line scoring (`none`, `r2b`, `optimal`), `k_optimal`, and physical correction export.

use crate::bits::{
    any_word, bit_at, echelon_insert, gauge_completion, hash_words, highest, law_kernel1,
    law_kernelw, parity64, parity_and, reduce_low, reduce_low1, words_for, GaugeSelect,
};
use crate::error::{Result, XtimError};
use crate::sampler::{to_file_bits, SamplerData, ThreadState, WorkerPool, XdemSampler};
use crate::xdem::{law_into, pow2_neg, Axis, AxisView, Composed, LawScratch};

#[inline(always)]
fn reduce_low_dispatch(
    v: &mut [u64],
    c: Option<&mut [u64]>,
    nw: usize,
    pm: &[u64],
    pidx: &[i32],
    pv: &[u64],
    pc: Option<&[u64]>,
) {
    match nw {
        1 => reduce_low::<1>(v, c, 1, pm, pidx, pv, pc),
        2 => reduce_low::<2>(v, c, 2, pm, pidx, pv, pc),
        3 => reduce_low::<3>(v, c, 3, pm, pidx, pv, pc),
        4 => reduce_low::<4>(v, c, 4, pm, pidx, pv, pc),
        5 => reduce_low::<5>(v, c, 5, pm, pidx, pv, pc),
        6 => reduce_low::<6>(v, c, 6, pm, pidx, pv, pc),
        7 => reduce_low::<7>(v, c, 7, pm, pidx, pv, pc),
        8 => reduce_low::<8>(v, c, 8, pm, pidx, pv, pc),
        _ => reduce_low::<0>(v, c, nw, pm, pidx, pv, pc),
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn law_kernelw_dispatch(
    nw: usize,
    r: usize,
    ret_k: bool,
    col: &[u64],
    d1: &[u64],
    lin: &[u64],
    v: &mut [u64],
    c: &mut [u64],
    pm: &mut [u64],
    pv: &mut [u64],
    pc: &mut [u64],
    pidx: &mut [i32],
    sw: &mut [i32],
    kt: &mut [u64],
    dep: &mut [i32],
    pcol: &mut [i32],
    om: &mut [u64],
) {
    match nw {
        1 => law_kernelw::<1>(1, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        2 => law_kernelw::<2>(2, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        3 => law_kernelw::<3>(3, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        4 => law_kernelw::<4>(4, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        5 => law_kernelw::<5>(5, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        6 => law_kernelw::<6>(6, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        7 => law_kernelw::<7>(7, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        8 => law_kernelw::<8>(8, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
        _ => law_kernelw::<0>(nw, r, ret_k, col, d1, lin, v, c, pm, pv, pc, pidx, sw, kt, dep, pcol, om),
    };
}

/// Flat open-addressed key arena for fixed-width `&[u64]` memo keys (zero per-insert `Vec` allocs).
#[derive(Default)]
struct KeyTable {
    kw: usize,
    keys: Vec<u64>,
    hashes: Vec<u64>,
    buckets: Vec<u32>,
}

impl KeyTable {
    #[inline]
    fn get(&self, key: &[u64]) -> Option<usize> {
        if self.hashes.is_empty() {
            return None;
        }
        let h = hash_words(key);
        let mask = self.buckets.len() - 1;
        let kw = self.kw;
        let mut slot = (h as usize) & mask;
        loop {
            let cur = self.buckets[slot];
            if cur == u32::MAX {
                return None;
            }
            let id = cur as usize;
            if self.hashes[id] == h && &self.keys[id * kw..(id + 1) * kw] == key {
                return Some(id);
            }
            slot = (slot + 1) & mask;
        }
    }

    fn grow(&mut self) {
        let new_cap = (self.buckets.len() * 2).max(64);
        let mask = new_cap - 1;
        let mut nb = vec![u32::MAX; new_cap];
        for (id, &h) in self.hashes.iter().enumerate() {
            let mut slot = (h as usize) & mask;
            while nb[slot] != u32::MAX {
                slot = (slot + 1) & mask;
            }
            nb[slot] = id as u32;
        }
        self.buckets = nb;
    }

    #[inline]
    fn insert(&mut self, key: &[u64], id: usize) {
        if self.hashes.is_empty() {
            self.kw = key.len();
        }
        debug_assert_eq!(self.kw, key.len());
        debug_assert_eq!(self.hashes.len(), id);
        if self.buckets.is_empty() || (self.hashes.len() + 1) * 10 >= self.buckets.len() * 7 {
            self.grow();
        }
        let h = hash_words(key);
        let mask = self.buckets.len() - 1;
        let mut slot = (h as usize) & mask;
        while self.buckets[slot] != u32::MAX {
            slot = (slot + 1) & mask;
        }
        self.buckets[slot] = id as u32;
        self.hashes.push(h);
        self.keys.extend_from_slice(key);
    }

    fn clear(&mut self) {
        self.keys.clear();
        self.hashes.clear();
        self.buckets.fill(u32::MAX);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Correction {
    None,
    R2b,
    Optimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i8)]
pub enum LinesAction {
    None = 0,
    Applied = 1,
    Withheld = 2,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KObs {
    pub lossy: bool,
    pub p: Vec<i32>,
    pub s: Vec<i32>,
    pub y: u8,
    pub frame: u8,
}

#[derive(Debug, Clone, Default)]
pub struct CorrectionOut {
    // Optimal
    pub axes_off: Vec<i64>,
    pub axes: Vec<i32>,
    pub piv_off: Vec<i64>,
    pub piv: Vec<i32>,
    pub y: Vec<u8>,
    pub frame: Vec<u8>,
    pub lossy: Vec<u8>,
    // R2b
    pub late_off: Vec<i64>,
    pub late_axis: Vec<i32>,
    pub late_eta: Vec<i8>,
    pub tau_off: Vec<i64>,
    pub tau_axis: Vec<i32>,
    pub applied: Vec<u8>,
    pub c: Vec<u8>,
}

const LAW_MEMO_SLOTS: usize = 8192;
const LAW_MEMO_CAP: usize = 4096;
const LAW_MEMO_PROBE: u64 = 4096;
const LAW_MEMO_MIN_HITS: u64 = 1024;

#[derive(Default)]
struct XLaw {
    q: Vec<u64>,
    coins: Vec<u64>,
    piv: Vec<usize>,
    kdim: usize,
    e_d: Vec<u64>,
    e_p: Vec<usize>,
    fast: bool,
    fw: Vec<u64>, // 1-word: Kt (rho'), lv (nl), llow (nl); cw > 0: Kt (rho'*cw), lv (nl*cw)
    nl: usize,
    cw: usize,
    lp: Vec<usize>,
}

#[derive(Default, Clone, Copy)]
struct KRow {
    lossy: u8,
    y: u8,
    e0: u8,
    ts: u8,
    p0: u32,
    p1: u32,
    s0: u32,
    s1: u32,
    w0: u32,
    w1: u32,
}

#[derive(Default)]
pub(crate) struct KEntry {
    rows: Vec<KRow>,
    p: Vec<i32>,
    s: Vec<i32>,
    sw: Vec<u64>,
    lossy: bool,
    ximg: Vec<u64>,
    xkap: Vec<u64>,
    xhid: Vec<u64>,
    xdl: Vec<u64>,
    xe: Vec<u8>,
    xk: Vec<i32>,
    xax_built: bool,
    xfast_built: bool,
    xax: Vec<Axis>,
    x_t: Vec<u64>,
    x_k: Vec<u64>,
    eta: Vec<(usize, u8)>,
    sup_built: bool,
    g_d: Vec<u64>,
    e_d: Vec<u64>,
    e_p: Vec<usize>,
    same_built: bool,
    same: XLaw,
    lmask: Vec<u64>,
    lf_built: bool,
    lfq: Vec<u64>,
    lf_d: Vec<u64>,
    lf_l: Vec<u64>,
    lf_dp: Vec<usize>,
    lf_lp: Vec<usize>,
}

#[derive(Default)]
struct KScratch {
    eta: Vec<u8>,
    colpos: Vec<i32>,
    lead_pos: Vec<i32>,
    od: Vec<usize>,
    two: Vec<usize>,
    two_img: Vec<u64>,
    cols: Vec<usize>,
    elead: Vec<usize>,
    colv: Vec<u64>,
    ev: Vec<u64>,
    ec: Vec<u64>,
    v: Vec<u64>,
    cmb: Vec<u64>,
    pm: Vec<u64>,
    phi_i: Vec<u64>,
    phi_k: Vec<u64>,
    phi_h: Vec<u64>,
    aimg: Vec<u64>,
    zl: Vec<u64>,
    tk: Vec<u64>,
    lkoff: Vec<usize>,
    lk: Vec<usize>,
    lkpos: Vec<usize>,
    ax_k: Vec<u64>,
    ax_h: Vec<u64>,
    ax_b: Vec<u8>,
}

#[derive(Default)]
struct KFast {
    ok: bool,
    built: bool,
    rho_x: usize,
    nn: usize,
    ecoord: Vec<u64>,
    nv: Vec<u64>,
    nv_i: Vec<u64>,
    np: Vec<usize>,
    nobs: Vec<usize>,
    cw: usize,
    ec_w: Vec<u64>,
    tc_b: Vec<u64>,
    kc_b: Vec<u64>,
    s_comp: Vec<usize>,
    kc1: Vec<u64>,
}

#[derive(Default)]
pub(crate) struct KMemo {
    index: KeyTable,
    pub(crate) entries: Vec<KEntry>,
    lawidx: KeyTable,
    laws: Vec<XLaw>,
    pub(crate) clears: u64,
    pub(crate) law_clears: u64,
    pub(crate) fast_laws: u64,
    ks: KScratch,
    kf: KFast,
    hbuf: Vec<i32>,
    tbuf: Vec<i32>,
    fh: Vec<u64>,
    row: Vec<u64>,
    fobs: Vec<u64>,
    lkey: Vec<u64>,
    hkey: Vec<u64>,
    tkey: Vec<u64>,
    acc: Vec<u64>,
    sg: Vec<u8>,
    lfu: Vec<u64>,
}

fn check_lines_csr(
    who: &str,
    what: &str,
    shots: usize,
    off: &[i64],
    ids: &[i32],
    num_lines: usize,
) -> Result<()> {
    if off.len() < shots + 1 {
        return Err(XtimError::InvalidArg(format!(
            "{who}: {what} offsets too short (need {}, got {})",
            shots + 1,
            off.len()
        )));
    }
    if off[0] != 0 {
        return Err(XtimError::InvalidArg(format!(
            "{who}: {what} offsets must start at 0"
        )));
    }
    for s in 0..shots {
        if off[s + 1] < off[s] {
            return Err(XtimError::InvalidArg(format!(
                "{who}: {what} offsets decrease at shot {s}"
            )));
        }
    }
    if off[shots] as u64 != ids.len() as u64 {
        return Err(XtimError::InvalidArg(format!(
            "{who}: {what} offsets end at {} but there are {} ids",
            off[shots],
            ids.len()
        )));
    }
    for s in 0..shots {
        for &id in &ids[off[s] as usize..off[s + 1] as usize] {
            if id < 0 || id as usize >= num_lines {
                return Err(XtimError::InvalidArg(format!(
                    "{who}: {what} line id {id} at shot {s} is outside [0, num_lines = {num_lines})"
                )));
            }
        }
    }
    Ok(())
}

fn canon_view<'a>(ids: &'a [i32], buf: &'a mut Vec<i32>) -> &'a [i32] {
    if ids.windows(2).all(|w| w[0] < w[1]) {
        return ids;
    }
    buf.clear();
    buf.extend_from_slice(ids);
    buf.sort_unstable();
    let mut k = 0usize;
    for i in 0..buf.len() {
        let id = buf[i];
        if k > 0 && buf[k - 1] == id {
            k -= 1;
        } else {
            buf[k] = id;
            k += 1;
        }
    }
    buf.truncate(k);
    &buf[..]
}

fn same_ext(a: &[i32], b: &[i32], xo_of: &[u32]) -> bool {
    let mut i = 0usize;
    let mut j = 0usize;
    loop {
        while i < a.len() && xo_of[a[i] as usize] == 0 {
            i += 1;
        }
        while j < b.len() && xo_of[b[j] as usize] == 0 {
            j += 1;
        }
        if i == a.len() || j == b.len() {
            return i == a.len() && j == b.len();
        }
        if a[i] != b[j] {
            return false;
        }
        i += 1;
        j += 1;
    }
}

fn file_to_internal(src: &[u64], d: usize, wd: usize, out: &mut [u64]) {
    out.fill(0);
    for (wi, &word) in src.iter().enumerate() {
        let mut x = word;
        while x != 0 {
            let j = wi * 64 + x.trailing_zeros() as usize;
            x &= x - 1;
            let k = if j < d { j } else { 64 * wd + (j - d) };
            out[k >> 6] |= 1u64 << (k & 63);
        }
    }
}

impl SamplerData {
    fn flips_into(&self, ids: &[i32], row: &mut [u64]) {
        row[..self.wf].fill(0);
        for &id in ids {
            let iu = id as usize;
            for ent in &self.lent[self.loff[iu] as usize..self.loff[iu + 1] as usize] {
                row[ent.word as usize] ^= ent.mask;
            }
        }
    }

    fn beta_d_coords(&self, t: &mut ThreadState, off: &[u64], d: &[u64]) -> (u64, bool) {
        if t.ld.len() < self.wd + 1 {
            t.ld.resize(self.wd + 1, 0);
        }
        for w in 0..self.wd {
            t.ld[w] = off[w] ^ d[w];
        }
        let mut s_d = 0u64;
        let r_d = self.rho - self.rho_l;
        for j in 0..r_d {
            let p = self.p_d[j];
            if bit_at(&t.ld, p) {
                let b = &self.b_dd[j * self.wd..(j + 1) * self.wd];
                for w in 0..self.wd {
                    t.ld[w] ^= b[w];
                }
                s_d |= 1u64 << j;
            }
        }
        (s_d, !any_word(&t.ld[..self.wd]))
    }

    /// Writes detector coordinates `s_d` into `t.lrw[(2*r_max + 3)*cw .. (2*r_max + 4)*cw]`
    /// and returns whether `off[..wd] ^ d[..wd]` lies in `span(beta_d)`.
    fn beta_d_coords_w(&self, t: &mut ThreadState, off: &[u64], d: &[u64]) -> bool {
        let cw = self.cw;
        let r_max = self.rho.max(1);
        let sd_off = (2 * r_max + 3) * cw;
        let dd_off = (2 * r_max + 6) * cw;
        let (lo, hi) = t.lrw.split_at_mut(dd_off);
        let s_d = &mut lo[sd_off..sd_off + cw];
        let dd = &mut hi[..self.wd];
        for w in 0..self.wd {
            dd[w] = off[w] ^ d[w];
        }
        s_d.fill(0);
        let r_d = self.rho - self.rho_l;
        for j in 0..r_d {
            let p = self.p_d[j];
            if bit_at(dd, p) {
                let b = &self.b_dd[j * self.wd..(j + 1) * self.wd];
                for w in 0..self.wd {
                    dd[w] ^= b[w];
                }
                s_d[j >> 6] |= 1u64 << (j & 63);
            }
        }
        !any_word(dd)
    }

    fn law_given(
        &self,
        t: &mut ThreadState,
        kind: i32,
        off: &[u64],
        d: &[u64],
        o: &mut [u64],
        need_o: bool,
    ) -> bool {
        if kind == 0 {
            let ok = (0..self.wd).all(|w| off[w] == d[w]);
            if need_o {
                o[..self.wo].copy_from_slice(&off[self.wd..self.wf]);
            }
            return ok;
        }
        if kind == 1 {
            let (s_d, ok) = self.beta_d_coords(t, off, d);
            if !ok {
                return false;
            }
            let mut r0 = 0u64;
            let mut x = s_d;
            while x != 0 {
                r0 ^= t.lkt[x.trailing_zeros() as usize];
                x &= x - 1;
            }
            let mut s_l = 0u64;
            if r0 != 0 {
                if !t.l_ech_ok {
                    // Build cached L-echelon (both pv and pc) once per distinct law / memo entry.
                    let mut pmask = 0u64;
                    let mut np = 0usize;
                    let r_d = self.rho - self.rho_l;
                    for j in r_d..self.rho {
                        let mut v = t.lkt[j];
                        let mut c = 1u64 << j;
                        reduce_low1(&mut v, &mut c, pmask, &t.l_ech_pidx, &t.l_ech_pv, &t.l_ech_pc);
                        if v == 0 {
                            continue;
                        }
                        t.l_ech_pv[np] = v;
                        t.l_ech_pc[np] = c;
                        t.l_ech_pidx[v.trailing_zeros() as usize] = np as i32;
                        pmask |= v & v.wrapping_neg();
                        np += 1;
                    }
                    t.l_ech_pmask = pmask;
                    t.l_ech_ok = true;
                    if t.l_memo_id >= 0 {
                        let eu = t.l_memo_id as usize;
                        if eu < t.m_lech_ok.len() && t.m_lech_ok[eu] == 0 {
                            let off = t.m_lech_pv.len();
                            t.m_lech_off[eu] = off;
                            t.m_lech_np[eu] = np as u8;
                            t.m_lech_pmask[eu] = pmask;
                            t.m_lech_pv.extend_from_slice(&t.l_ech_pv[..np]);
                            t.m_lech_pc.extend_from_slice(&t.l_ech_pc[..np]);
                            t.m_lech_ok[eu] = 1;
                        }
                    }
                }
                if need_o {
                    reduce_low1(
                        &mut r0,
                        &mut s_l,
                        t.l_ech_pmask,
                        &t.l_ech_pidx,
                        &t.l_ech_pv,
                        &t.l_ech_pc,
                    );
                } else {
                    let pmask = t.l_ech_pmask;
                    loop {
                        let h = r0 & pmask;
                        if h == 0 {
                            break;
                        }
                        r0 ^= t.l_ech_pv[t.l_ech_pidx[h.trailing_zeros() as usize] as usize];
                    }
                }
                if r0 != 0 {
                    return false;
                }
            }
            if need_o {
                o[..self.wo].copy_from_slice(&off[self.wd..self.wf]);
                let mut x = s_d | s_l;
                while x != 0 {
                    let j = x.trailing_zeros() as usize;
                    x &= x - 1;
                    let b = &self.beta_o[j * self.wo..(j + 1) * self.wo];
                    for w in 0..self.wo {
                        o[w] ^= b[w];
                    }
                }
            }
            return true;
        }
        // kind == 3 (multi-word fast path, zero heap allocs via t.lrw scratch)
        let cw = self.cw;
        let r_dim = self.rho;
        let r_max = r_dim.max(1);
        let r_d = self.rho - self.rho_l;
        if !self.beta_d_coords_w(t, off, d) {
            return false;
        }
        let lrw = &mut t.lrw;
        let (pm, rest) = lrw.split_at_mut(cw);
        let (tv, rest) = rest.split_at_mut(cw);
        let (tc, rest) = rest.split_at_mut(cw);
        let (lv, rest) = rest.split_at_mut(r_max * cw);
        let (lc, rest) = rest.split_at_mut(r_max * cw);
        let (s_d, rest) = rest.split_at_mut(cw);
        let (r0, rest) = rest.split_at_mut(cw);
        let (s_l, _) = rest.split_at_mut(cw);
        r0.fill(0);
        for u in 0..cw {
            let mut x = s_d[u];
            while x != 0 {
                let j = u * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                let k = &t.lkt_w[j * cw..(j + 1) * cw];
                for q in 0..cw {
                    r0[q] ^= k[q];
                }
            }
        }
        let mut has_sl = false;
        if any_word(r0) {
            if !(t.l_ech_w_valid && (!need_o || t.l_ech_w_has_pc)) {
                let mut np = 0usize;
                pm.fill(0);
                for j in r_d..r_dim {
                    tv.copy_from_slice(&t.lkt_w[j * cw..(j + 1) * cw]);
                    tc.fill(0);
                    tc[j >> 6] = 1u64 << (j & 63);
                    reduce_low_dispatch(tv, Some(tc), cw, pm, &t.lrp, lv, Some(lc));
                    let mut p_opt = None;
                    for u in 0..cw {
                        if tv[u] != 0 {
                            p_opt = Some(u * 64 + tv[u].trailing_zeros() as usize);
                            break;
                        }
                    }
                    let Some(p) = p_opt else {
                        continue;
                    };
                    lv[np * cw..(np + 1) * cw].copy_from_slice(tv);
                    lc[np * cw..(np + 1) * cw].copy_from_slice(tc);
                    t.lrp[p] = np as i32;
                    pm[p >> 6] |= 1u64 << (p & 63);
                    np += 1;
                }
                t.l_ech_w_valid = true;
                t.l_ech_w_has_pc = true;
            }
            if need_o {
                s_l.fill(0);
                has_sl = true;
                reduce_low_dispatch(r0, Some(s_l), cw, pm, &t.lrp, lv, Some(lc));
            } else {
                reduce_low_dispatch(r0, None, cw, pm, &t.lrp, lv, None);
            }
            if any_word(r0) {
                return false;
            }
        }
        if need_o {
            o[..self.wo].copy_from_slice(&off[self.wd..self.wf]);
            for u in 0..cw {
                let mut x = if has_sl { s_d[u] | s_l[u] } else { s_d[u] };
                while x != 0 {
                    let j = u * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    let b = &self.beta_o[j * self.wo..(j + 1) * self.wo];
                    for w in 0..self.wo {
                        o[w] ^= b[w];
                    }
                }
            }
        }
        true
    }

    fn law_has(
        &self,
        t: &mut ThreadState,
        kind: i32,
        off: &[u64],
        d: &[u64],
        c: &[u64],
    ) -> bool {
        if kind == 0 {
            return (0..self.wd).all(|w| off[w] == d[w])
                && (0..self.wo).all(|w| off[self.wd + w] == c[w]);
        }
        if t.lx.len() < self.wo + 1 {
            t.lx.resize(self.wo + 1, 0);
        }
        if kind == 1 {
            let (s_d, ok) = self.beta_d_coords(t, off, d);
            if !ok {
                return false;
            }
            let x = &mut t.lx[..self.wo];
            for w in 0..self.wo {
                x[w] = c[w] ^ off[self.wd + w];
            }
            let mut r = 0u64;
            let mut z = s_d;
            while z != 0 {
                let j = z.trailing_zeros() as usize;
                z &= z - 1;
                let b = &self.beta_o[j * self.wo..(j + 1) * self.wo];
                for w in 0..self.wo {
                    x[w] ^= b[w];
                }
                r ^= t.lkt[j];
            }
            let r_d = self.rho - self.rho_l;
            for j in 0..self.rho_l {
                if bit_at(x, self.p_l[j]) {
                    let b = &self.b_lo[j * self.wo..(j + 1) * self.wo];
                    for w in 0..self.wo {
                        x[w] ^= b[w];
                    }
                    r ^= t.lkt[r_d + j];
                }
            }
            return !any_word(x) && r == 0;
        }
        // kind == 3 (zero heap allocs via t.lrw scratch)
        let cw = self.cw;
        let r_max = self.rho.max(1);
        let r_d = self.rho - self.rho_l;
        if !self.beta_d_coords_w(t, off, d) {
            return false;
        }
        let sd_off = (2 * r_max + 3) * cw;
        let r0_off = (2 * r_max + 4) * cw;
        let (lo, hi) = t.lrw.split_at_mut(r0_off);
        let s_d = &lo[sd_off..sd_off + cw];
        let r = &mut hi[..cw];
        r.fill(0);
        let x = &mut t.lx[..self.wo];
        for w in 0..self.wo {
            x[w] = c[w] ^ off[self.wd + w];
        }
        for u in 0..cw {
            let mut z = s_d[u];
            while z != 0 {
                let j = u * 64 + z.trailing_zeros() as usize;
                z &= z - 1;
                let b = &self.beta_o[j * self.wo..(j + 1) * self.wo];
                for w in 0..self.wo {
                    x[w] ^= b[w];
                }
                let k = &t.lkt_w[j * cw..(j + 1) * cw];
                for q in 0..cw {
                    r[q] ^= k[q];
                }
            }
        }
        for j in 0..self.rho_l {
            if bit_at(x, self.p_l[j]) {
                let b = &self.b_lo[j * self.wo..(j + 1) * self.wo];
                for w in 0..self.wo {
                    x[w] ^= b[w];
                }
                let k = &t.lkt_w[(r_d + j) * cw..(r_d + j + 1) * cw];
                for q in 0..cw {
                    r[q] ^= k[q];
                }
            }
        }
        !any_word(x) && !any_word(r)
    }

    fn law_list(
        &self,
        t: &mut ThreadState,
        ids: &[i32],
        at: usize,
        k_e: &[u64],
        row: &mut [u64],
    ) -> Result<i32> {
        let mut any = false;
        let mut prev_xo: Option<usize> = None;
        let n_k = k_e.len() / 3;

        let flush = |prev_xo: &mut Option<usize>, sg: &mut [u64]| {
            if let Some(px) = prev_xo.take() {
                self.xa_xor_tau(px, sg);
            }
        };

        let add = |g: &[u64],
                   ng: usize,
                   lo: &mut [u64],
                   hi: &mut [u64],
                   dm: &mut [u64],
                   sg: &[u64],
                   any: &mut bool| {
            for k in 0..ng {
                let w = g[3 * k] as usize;
                let e0 = g[3 * k + 1];
                let e1 = g[3 * k + 2] ^ (e0 & sg[w]);
                let c = lo[w] & e0;
                lo[w] ^= e0;
                hi[w] ^= e1 ^ c;
                dm[w >> 6] |= 1u64 << (w & 63);
            }
            *any = true;
        };

        for j in 0..=ids.len() {
            if j == at && n_k > 0 {
                flush(&mut prev_xo, t.sgn.as_mut_slice());
                add(
                    k_e,
                    n_k,
                    t.plo.as_mut_slice(),
                    t.phi.as_mut_slice(),
                    t.pdirty.as_mut_slice(),
                    t.sgn.as_slice(),
                    &mut any,
                );
            }
            if j == ids.len() {
                break;
            }
            let xo = self.xo_of[ids[j] as usize] as usize;
            if xo == 0 {
                continue;
            }
            flush(&mut prev_xo, t.sgn.as_mut_slice());
            self.xa_add_e(
                xo,
                t.plo.as_mut_slice(),
                t.phi.as_mut_slice(),
                t.pdirty.as_mut_slice(),
                t.sgn.as_slice(),
            );
            any = true;
            prev_xo = Some(xo);
        }
        // Clear sign register.
        if self.xa_dense_vn != 0 {
            t.sgn[..self.wa].fill(0);
        } else {
            for &id in ids {
                let xo = self.xo_of[id as usize] as usize;
                if xo == 0 {
                    continue;
                }
                self.xa_clear_tau(xo, t.sgn.as_mut_slice());
            }
        }
        if !any {
            return Ok(0);
        }
        if t.mbypass {
            t.l_memo_id = -1;
            t.l_ech_ok = false;
            t.l_ech_w_valid = false;
            return self.law_row(t, row);
        }
        let wa = self.wa;
        let wf = self.wf;
        let r_words = if self.cw != 0 {
            self.rho * self.cw
        } else {
            self.rho
        };
        let wk = 2 * wa;
        if t.mhits + t.mmiss == LAW_MEMO_PROBE && t.mhits < LAW_MEMO_MIN_HITS {
            t.mbypass = true;
            t.l_memo_id = -1;
            t.l_ech_ok = false;
            t.l_ech_w_valid = false;
            return self.law_row(t, row);
        }
        if t.mtab.is_empty() {
            t.mtab = vec![-1i32; LAW_MEMO_SLOTS];
            t.mmask = LAW_MEMO_SLOTS - 1;
        }
        t.mtmp.resize(wk + wf, 0);
        t.mtmp[..wa].copy_from_slice(&t.plo[..wa]);
        t.mtmp[wa..wk].copy_from_slice(&t.phi[..wa]);
        let mut h = (hash_words(&t.mtmp[..wk]) as usize) & t.mmask;
        loop {
            let e = t.mtab[h];
            if e < 0 {
                break;
            }
            let eu = e as usize;
            if t.mkey[eu * wk..(eu + 1) * wk] == t.mtmp[..wk] {
                t.mhits += 1;
                let mut di = 0usize;
                while di * 64 < wa {
                    let mut z = t.pdirty[di];
                    while z != 0 {
                        let w = di * 64 + z.trailing_zeros() as usize;
                        z &= z - 1;
                        t.plo[w] = 0;
                        t.phi[w] = 0;
                    }
                    t.pdirty[di] = 0;
                    di += 1;
                }
                let g = &t.mg[eu * wf..(eu + 1) * wf];
                for w in 0..wf {
                    row[w] ^= g[w];
                }
                if t.l_memo_id != eu as i32 {
                    if self.cw == 0 {
                        t.lkt[..r_words].copy_from_slice(&t.mkt[eu * r_words..(eu + 1) * r_words]);
                        if eu < t.m_lech_ok.len() && t.m_lech_ok[eu] != 0 {
                            let off = t.m_lech_off[eu];
                            let np = t.m_lech_np[eu] as usize;
                            t.l_ech_pmask = t.m_lech_pmask[eu];
                            t.l_ech_pv[..np].copy_from_slice(&t.m_lech_pv[off..off + np]);
                            t.l_ech_pc[..np].copy_from_slice(&t.m_lech_pc[off..off + np]);
                            for k in 0..np {
                                t.l_ech_pidx[t.l_ech_pv[k].trailing_zeros() as usize] = k as i32;
                            }
                            t.l_ech_ok = true;
                        } else {
                            t.l_ech_ok = false;
                        }
                    } else if t.mkind[eu] == 3 {
                        let kw = t.mkw[eu] as usize;
                        let cw = self.cw;
                        let src_off = t.mko[eu];
                        for j in 0..self.rho {
                            t.lkt_w[j * cw..j * cw + kw]
                                .copy_from_slice(&t.mkt[src_off + j * kw..src_off + (j + 1) * kw]);
                            t.lkt_w[j * cw + kw..(j + 1) * cw].fill(0);
                        }
                        t.l_ech_w_valid = false;
                    }
                    t.l_memo_id = eu as i32;
                }
                t.lnpv = t.mnpv[eu] as usize;
                t.lnpv_d = t.mnpv_d[eu] as usize;
                return Ok(t.mkind[eu] as i32);
            }
            h = (h + 1) & t.mmask;
        }
        t.mmiss += 1;
        if t.mkind.len() >= LAW_MEMO_CAP {
            t.mtab.fill(-1);
            t.mkey.clear();
            t.mg.clear();
            t.mkt.clear();
            t.mko.clear();
            t.mkw.clear();
            t.mnpv.clear();
            t.mnpv_d.clear();
            t.mkind.clear();
            t.m_lech_ok.clear();
            t.m_lech_pmask.clear();
            t.m_lech_off.clear();
            t.m_lech_np.clear();
            t.m_lech_pv.clear();
            t.m_lech_pc.clear();
            t.l_memo_id = -1;
            t.l_ech_ok = false;
            t.l_ech_w_valid = false;
            h = (hash_words(&t.mtmp[..wk]) as usize) & t.mmask;
        }
        t.mtmp[wk..wk + wf].copy_from_slice(&row[..wf]);
        t.l_ech_ok = false;
        t.l_ech_w_valid = false;
        let kind = self.law_row(t, row)?;
        let e = t.mkind.len();
        t.mkey.extend_from_slice(&t.mtmp[..wk]);
        for w in 0..wf {
            t.mg.push(t.mtmp[wk + w] ^ row[w]);
        }
        if self.cw == 0 {
            t.mkt.extend_from_slice(&t.lkt[..r_words]);
            t.m_lech_ok.push(0);
            t.m_lech_pmask.push(0);
            t.m_lech_off.push(0);
            t.m_lech_np.push(0);
        } else {
            let kw = if kind == 3 { words_for(t.lnk) } else { 0 };
            let cw = self.cw;
            t.mko.push(t.mkt.len());
            t.mkw.push(kw as i32);
            if kw > 0 {
                for j in 0..self.rho {
                    t.mkt.extend_from_slice(&t.lkt_w[j * cw..j * cw + kw]);
                }
            }
        }
        t.mnpv.push(t.lnpv as i32);
        t.mnpv_d.push(t.lnpv_d as i32);
        t.mkind.push(kind as i8);
        t.mtab[h] = e as i32;
        t.l_memo_id = e as i32;
        Ok(kind)
    }

    fn k_key(&self, ids: &[i32], key: &mut [u64]) {
        let wa = self.wa;
        key[..3 * wa].fill(0);
        let (lo, rest) = key.split_at_mut(wa);
        let (hi, tau) = rest.split_at_mut(wa);
        for &id in ids {
            let xo = self.xo_of[id as usize] as usize;
            if xo == 0 {
                continue;
            }
            self.xa_apply_both(xo, lo, hi, tau);
        }
    }

    fn k_build(
        &self,
        key: &[u64],
        e: &mut KEntry,
        x: &mut KScratch,
        use_ax_cache: bool,
    ) -> Result<()> {
        let d = self.d;
        let o = self.o;
        let wd = self.wd;
        let wf = self.wf;
        let a_cnt = self.a_cnt;
        let nw_k = words_for(self.r);
        let nw_h = words_for(self.m);
        let wa = self.wa;

        if x.eta.len() != a_cnt {
            x.eta.resize(a_cnt, 0);
        }
        if x.colpos.len() != d {
            x.colpos.resize(d, -1);
        }
        if x.lead_pos.len() != d {
            x.lead_pos.resize(d, -1);
        } else {
            for &el in &x.elead {
                x.lead_pos[el] = -1;
            }
        }
        if use_ax_cache && x.ax_b.len() != a_cnt {
            x.ax_k = vec![0u64; a_cnt * nw_k];
            x.ax_h = vec![0u64; a_cnt * nw_h];
            x.ax_b = vec![0u8; a_cnt];
            for a in 0..a_cnt {
                let ax = &self.axes[a];
                let ncopy = ax.k.len().min(nw_k);
                x.ax_k[a * nw_k..a * nw_k + ncopy].copy_from_slice(&ax.k[..ncopy]);
                for &h in &ax.hidden {
                    let hu = h as usize;
                    x.ax_h[a * nw_h + (hu >> 6)] ^= 1u64 << (hu & 63);
                }
                x.ax_b[a] = ax.b;
            }
        }
        x.v.resize(wd + 1, 0);
        x.cmb.resize(wd + 1, 0);
        x.pm.resize(wd + 1, 0);

        let tau = &key[2 * wa..3 * wa];
        e.eta.clear();
        x.od.clear();
        x.two.clear();
        for w in 0..wa {
            let mut y = key[w] | key[wa + w];
            while y != 0 {
                let b = y.trailing_zeros() as usize;
                y &= y - 1;
                let a = w * 64 + b;
                let exp = (((key[w] >> b) & 1) | (((key[wa + w] >> b) & 1) << 1)) as u8;
                x.eta[a] = exp;
                e.eta.push((a, exp));
                if (exp & 1) != 0 {
                    x.od.push(a);
                } else {
                    x.two.push(a);
                }
            }
        }

        // Step 2: Omega = sum_{a in Od} iota_a iota_a^T, greedy pivots in detector order.
        x.cols.clear();
        x.colv.clear();
        for &a in &x.od {
            let io = &self.img[a * wf..a * wf + wd];
            for w in 0..wd {
                let mut y = io[w];
                while y != 0 {
                    let j = w * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    if x.colpos[j] < 0 {
                        x.colpos[j] = x.cols.len() as i32;
                        x.cols.push(j);
                        x.colv.resize(x.colv.len() + wd, 0);
                    }
                    let c0 = (x.colpos[j] as usize) * wd;
                    for u in 0..wd {
                        x.colv[c0 + u] ^= io[u];
                    }
                }
            }
        }
        x.cols.sort_unstable();
        x.ev.clear();
        x.ec.clear();
        x.elead.clear();

        let reduce_v = |v: &mut [u64],
                        cmb: &mut [u64],
                        ev: &[u64],
                        ec: &[u64],
                        lead_pos: &[i32]|
         -> bool {
            loop {
                let Some(hb) = highest(&v[..wd]) else {
                    return true;
                };
                let ri = lead_pos[hb];
                if ri < 0 {
                    return false;
                }
                let i = ri as usize;
                for w in 0..wd {
                    v[w] ^= ev[i * wd + w];
                    cmb[w] ^= ec[i * wd + w];
                }
            }
        };

        for idx in 0..x.cols.len() {
            let j = x.cols[idx];
            let cp = x.colpos[j] as usize;
            x.v[..wd].copy_from_slice(&x.colv[cp * wd..(cp + 1) * wd]);
            x.cmb[..wd].fill(0);
            x.cmb[j >> 6] |= 1u64 << (j & 63);
            x.colpos[j] = -1;
            if reduce_v(&mut x.v, &mut x.cmb, &x.ev, &x.ec, &x.lead_pos) {
                continue;
            }
            let hb = highest(&x.v[..wd]).unwrap();
            x.lead_pos[hb] = x.elead.len() as i32;
            x.ev.extend_from_slice(&x.v[..wd]);
            x.ec.extend_from_slice(&x.cmb[..wd]);
            x.elead.push(hb);
        }

        // Step 3: per observable k.
        e.rows.clear();
        e.rows.resize(o, KRow::default());
        e.p.clear();
        e.s.clear();
        e.sw.clear();
        e.lossy = false;
        e.lmask.clear();
        e.lf_built = false;
        x.phi_i.clear();
        x.phi_i.resize(o * wf, 0);
        x.phi_k.clear();
        x.phi_k.resize(o * nw_k, 0);
        x.phi_h.clear();
        x.phi_h.resize(o * nw_h, 0);
        x.tk.clear();
        x.tk.resize(o * wd + 1, 0);
        x.lkoff.clear();
        x.lkoff.resize(o + 1, 0);
        for &a in &x.od {
            let ia = &self.img[a * wf..(a + 1) * wf];
            for w in wd..wf {
                let mut y = ia[w];
                while y != 0 {
                    let k = (w - wd) * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    x.lkoff[k + 1] += 1;
                }
            }
        }
        for k in 0..o {
            x.lkoff[k + 1] += x.lkoff[k];
        }
        x.lk.resize(x.lkoff[o], 0);
        x.lkpos.clear();
        x.lkpos.extend_from_slice(&x.lkoff[..o]);
        for &a in &x.od {
            let ia = &self.img[a * wf..(a + 1) * wf];
            for w in wd..wf {
                let mut y = ia[w];
                while y != 0 {
                    let k = (w - wd) * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    let pos = x.lkpos[k];
                    x.lk[pos] = a;
                    x.lkpos[k] = pos + 1;
                    for u in 0..wd {
                        x.tk[k * wd + u] ^= ia[u];
                    }
                }
            }
        }

        // Pre-XOR all `Two` axis images once (GF(2)-linearity collapses O(o * |Two| * wd) -> O(|Two| * wf + o * wd)).
        let has_two = !x.two.is_empty();
        if has_two {
            x.two_img.resize(wf, 0);
            x.two_img[..wf].fill(0);
            for &a in &x.two {
                let ia = &self.img[a * wf..(a + 1) * wf];
                for w in 0..wf {
                    x.two_img[w] ^= ia[w];
                }
            }
        }

        for k in 0..o {
            let p0 = e.p.len() as u32;
            let s0 = e.s.len() as u32;
            let w0 = e.sw.len() as u32;
            let l_bit = 64 * wd + k;
            x.v[..wd].copy_from_slice(&x.tk[k * wd..(k + 1) * wd]);
            x.cmb[..wd].fill(0);
            if !reduce_v(&mut x.v, &mut x.cmb, &x.ev, &x.ec, &x.lead_pos) {
                e.rows[k] = KRow {
                    lossy: 1,
                    p0,
                    p1: p0,
                    s0,
                    s1: s0,
                    w0,
                    w1: w0,
                    ..Default::default()
                };
                e.lossy = true;
                if e.lmask.is_empty() {
                    e.lmask.resize(self.wo + 1, 0);
                }
                e.lmask[k >> 6] |= 1u64 << (k & 63);
                continue;
            }
            x.pm[..wd].copy_from_slice(&x.cmb[..wd]);
            for w in 0..wd {
                let mut y = x.pm[w];
                while y != 0 {
                    e.p.push((w * 64 + y.trailing_zeros() as usize) as i32);
                    y &= y - 1;
                }
            }
            let p1 = e.p.len() as u32;
            let no_p = p1 == p0;
            let mut b_s = 0u8;
            let mut t_s = 0u8;
            let mut qs = 0u32;

            let candidates: &[usize] = if no_p {
                &x.lk[x.lkoff[k]..x.lkoff[k + 1]]
            } else {
                &x.od
            };
            for &a in candidates {
                let ia = &self.img[a * wf..(a + 1) * wf];
                if !no_p {
                    let in_g = u32::from(bit_at(ia, l_bit)) ^ parity_and(&ia[..wd], &x.pm[..wd]);
                    if in_g == 0 {
                        continue;
                    }
                }
                e.s.push(a as i32);
                let aw = (a >> 6) as u64;
                if e.sw.len() == w0 as usize || e.sw[e.sw.len() - 2] != aw {
                    e.sw.push(aw);
                    e.sw.push(0);
                }
                *e.sw.last_mut().unwrap() |= 1u64 << (a & 63);
                for w in 0..wf {
                    x.phi_i[k * wf + w] ^= ia[w];
                }
                if use_ax_cache {
                    for w in 0..nw_k {
                        x.phi_k[k * nw_k + w] ^= x.ax_k[a * nw_k + w];
                    }
                    for w in 0..nw_h {
                        x.phi_h[k * nw_h + w] ^= x.ax_h[a * nw_h + w];
                    }
                    b_s ^= x.ax_b[a];
                } else {
                    let ax = &self.axes[a];
                    let ncopy = ax.k.len().min(nw_k);
                    for w in 0..ncopy {
                        x.phi_k[k * nw_k + w] ^= ax.k[w];
                    }
                    for &h in &ax.hidden {
                        let hu = h as usize;
                        x.phi_h[k * nw_h + (hu >> 6)] ^= 1u64 << (hu & 63);
                    }
                    b_s ^= ax.b;
                }
                t_s ^= u8::from(bit_at(tau, a));
                qs += x.eta[a] as u32;
            }
            let s1 = e.s.len() as u32;
            let w1 = e.sw.len() as u32;
            if any_word(&x.phi_i[k * wf..k * wf + wd]) {
                for &(a, _) in &e.eta {
                    x.eta[a] = 0;
                }
                return Err(XtimError::Internal(
                    "xdem optimal: rotated readout with a Z on a detector in the non-lossy case"
                        .to_string(),
                ));
            }
            let y_k = u8::from(bit_at(&x.phi_i[k * wf..(k + 1) * wf], l_bit));
            let n2 = if has_two {
                (u32::from(bit_at(&x.two_img, l_bit)) ^ parity_and(&x.two_img[..wd], &x.pm[..wd]))
                    as u8
            } else {
                0
            };
            let q = (qs + y_k as u32) & 3;
            if (q & 1) != 0 {
                for &(a, _) in &e.eta {
                    x.eta[a] = 0;
                }
                return Err(XtimError::Internal(
                    "xdem optimal: q = sum_S eta + y is odd".to_string(),
                ));
            }
            let e0 = (n2 ^ b_s ^ t_s ^ ((q >> 1) as u8)) & 1;
            e.rows[k] = KRow {
                lossy: 0,
                y: y_k,
                e0,
                ts: t_s,
                p0,
                p1,
                s0,
                s1,
                w0,
                w1,
            };
        }
        for &(a, _) in &e.eta {
            x.eta[a] = 0;
        }

        // Step 4: K_diag strings with ERRATA E2 (kappa' = [kappa | delta]) and E3 (b = 0).
        e.ximg.clear();
        e.xkap.clear();
        e.xhid.clear();
        e.xdl.clear();
        e.xe.clear();
        e.xk.clear();
        e.xax_built = false;
        e.xfast_built = false;
        x.aimg.resize(wf, 0);
        x.zl.resize(wf, 0);

        let push = |e: &mut KEntry,
                    img_i: &[u64],
                    lmk: Option<&[u64]>,
                    kap: Option<&[u64]>,
                    hid: Option<&[u64]>,
                    exp: u8,
                    k_idx: i32|
         -> Result<()> {
            for w in 0..wd {
                let lw = lmk.map_or(0, |s| s[w]);
                if (img_i[w] ^ lw) != 0 {
                    return Err(XtimError::Internal(
                        "xdem optimal: K string readout leaves gauge image on a detector"
                            .to_string(),
                    ));
                }
            }
            e.ximg.extend_from_slice(&img_i[..wf]);
            for w in wd..wf {
                let lw = lmk.map_or(0, |s| s[w]);
                e.xdl.push(img_i[w] ^ lw);
            }
            if let Some(k) = kap {
                e.xkap.extend_from_slice(&k[..nw_k]);
            } else {
                e.xkap.resize(e.xkap.len() + nw_k, 0);
            }
            if let Some(h) = hid {
                e.xhid.extend_from_slice(&h[..nw_h]);
            } else {
                e.xhid.resize(e.xhid.len() + nw_h, 0);
            }
            e.xe.push(exp);
            e.xk.push(k_idx);
            Ok(())
        };

        for k in 0..o {
            let rk = e.rows[k];
            if rk.lossy != 0 {
                continue;
            }
            let l_bit = 64 * wd + k;
            let pi = &x.phi_i[k * wf..(k + 1) * wf];
            let pk = &x.phi_k[k * nw_k..(k + 1) * nw_k];
            let ph = &x.phi_h[k * nw_h..(k + 1) * nw_h];
            x.aimg[..wf].copy_from_slice(pi);
            x.aimg[l_bit >> 6] &= !(1u64 << (l_bit & 63));
            for w in wd..wf {
                let mut y = pi[w];
                while y != 0 {
                    let ob = (w - wd) * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    if ob == k || e.rows[ob].lossy != 0 {
                        continue;
                    }
                    if !bit_at(&x.phi_i[ob * wf..(ob + 1) * wf], l_bit) {
                        return Err(XtimError::Internal(format!(
                            "xdem optimal: observable coupling not symmetric (L_{ob} vs L_{k})"
                        )));
                    }
                    if ob < k {
                        x.aimg[w] &= !(1u64 << (ob & 63));
                    }
                }
            }
            let nonempty = any_word(&x.aimg[..wf]) || any_word(pk) || any_word(ph);
            let e_l = ((3 * rk.y as u32 + 3 * u32::from(nonempty)) & 3) as u8;
            if e_l != 0 {
                x.zl[..wf].fill(0);
                x.zl[l_bit >> 6] = 1u64 << (l_bit & 63);
                push(e, &x.zl, None, None, None, e_l, -1)?;
            }
            if nonempty {
                push(e, &x.aimg, Some(pi), Some(pk), Some(ph), 3, k as i32)?;
                x.aimg[l_bit >> 6] ^= 1u64 << (l_bit & 63);
                push(e, &x.aimg, Some(pi), Some(pk), Some(ph), 1, k as i32)?;
            }
        }
        Ok(())
    }

    fn k_support(&self, t: &mut ThreadState, e: &mut KEntry) -> Result<()> {
        for &(a, exp) in &e.eta {
            let w = a >> 6;
            t.plo[w] |= ((exp & 1) as u64) << (a & 63);
            t.phi[w] |= (((exp >> 1) & 1) as u64) << (a & 63);
            t.pdirty[w >> 6] |= 1u64 << (w & 63);
        }
        let mut row = vec![0u64; self.w + 1];
        let mut rows = Vec::new();
        self.law_coins(t, &mut row, &mut rows)?;
        e.g_d = row[..self.wd].to_vec();
        e.e_d.clear();
        e.e_p.clear();
        let mut x = vec![0u64; self.wd + 1];
        if self.wf > 0 {
            for chunk in rows.chunks_exact(self.wf) {
                x[..self.wd].copy_from_slice(&chunk[..self.wd]);
                echelon_insert(&mut e.e_d, &mut e.e_p, &mut x, self.wd);
            }
        }
        e.sup_built = true;
        Ok(())
    }

    fn k_frames(&self, e: &KEntry, fh: &[u64], d: &[u64], fobs: &mut [u64]) {
        fobs[..self.wo].fill(0);
        for k in 0..self.o {
            let rk = e.rows[k];
            if rk.lossy != 0 {
                continue;
            }
            let mut f = rk.e0 ^ rk.y ^ u8::from(bit_at(fh, 64 * self.wd + k));
            for &det in &e.p[rk.p0 as usize..rk.p1 as usize] {
                let du = det as usize;
                f ^= u8::from(bit_at(d, du)) ^ u8::from(bit_at(fh, du));
            }
            if f != 0 {
                fobs[k >> 6] |= 1u64 << (k & 63);
            }
        }
    }

    fn k_hi_images(&self, key: &[u64], row: &mut [u64]) {
        for w in 0..self.wa {
            let mut y = key[self.wa + w];
            while y != 0 {
                let a = w * 64 + y.trailing_zeros() as usize;
                y &= y - 1;
                let im = &self.img[a * self.wf..(a + 1) * self.wf];
                for u in 0..self.wf {
                    row[u] ^= im[u];
                }
            }
        }
    }

    fn k_strings(&self, e: &KEntry, sg: &[u8], row: &mut [u64]) {
        for x in 0..e.xe.len() {
            let exp = e.xe[x];
            let sgn = if e.xk[x] >= 0 { sg[e.xk[x] as usize] } else { 0 };
            let eff = (if sgn != 0 { 4 - exp } else { exp }) & 3;
            if (eff & 2) != 0 {
                let im = &e.ximg[x * self.wf..(x + 1) * self.wf];
                for u in 0..self.wf {
                    row[u] ^= im[u];
                }
            }
        }
    }

    fn k_xax(&self, e: &mut KEntry) {
        if e.xax_built {
            return;
        }
        let nx = e.xe.len();
        let nw_k = words_for(self.r);
        let nw_h = words_for(self.m);
        let nw_k2 = words_for(self.r + self.o);
        e.xax.clear();
        e.xax.reserve(nx);
        for x in 0..nx {
            let img = to_file_bits(
                &e.ximg[x * self.wf..(x + 1) * self.wf],
                self.d,
                self.o,
                self.wd,
                self.wf,
            );
            let mut k_vec = vec![0u64; nw_k2];
            k_vec[..nw_k].copy_from_slice(&e.xkap[x * nw_k..(x + 1) * nw_k]);
            for w in 0..self.wo {
                let mut y = e.xdl[x * self.wo + w];
                while y != 0 {
                    let t = self.r + w * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    k_vec[t >> 6] |= 1u64 << (t & 63);
                }
            }
            let mut hidden = Vec::new();
            for w in 0..nw_h {
                let mut y = e.xhid[x * nw_h + w];
                while y != 0 {
                    hidden.push((w * 64 + y.trailing_zeros() as usize) as i32);
                    y &= y - 1;
                }
            }
            e.xax.push(Axis {
                img,
                k: k_vec,
                hidden,
                b: 0,
            });
        }
        e.xax_built = true;
    }

    fn k_law_generic(&self, e: &mut KEntry, odd: &[u64], x_out: &mut XLaw, ls: &mut LawScratch) -> Result<()> {
        self.k_xax(e);
        let nw_f = words_for(self.d + self.o);
        let mut c = Composed {
            flip: crate::bits::Bits::zeros(self.d + self.o),
            tau: Vec::new(),
            eta: Vec::new(),
        };
        for w in 0..self.wa {
            let mut y = odd[w];
            while y != 0 {
                c.eta.push((w * 64 + y.trailing_zeros() as usize, 1));
                y &= y - 1;
            }
        }
        for x in 0..e.xe.len() {
            if (e.xe[x] & 1) != 0 {
                c.eta.push((self.a_cnt + x, 1));
            }
        }
        let av = AxisView {
            base: &self.axes,
            extra: &e.xax,
        };
        law_into(self.d, self.o, self.r + self.o, &av, &c, ls)?;
        x_out.fast = false;
        x_out.q = vec![0u64; self.wf + 1];
        file_to_internal(&ls.off[..nw_f], self.d, self.wd, &mut x_out.q[..self.wf]);
        x_out.coins = vec![0u64; ls.rank * self.wf];
        x_out.piv = vec![0usize; ls.rank];
        x_out.e_d.clear();
        x_out.e_p.clear();
        let mut dx = vec![0u64; self.wd + 1];
        for i in 0..ls.rank {
            let ci = &mut x_out.coins[i * self.wf..(i + 1) * self.wf];
            file_to_internal(&ls.coins[i * nw_f..(i + 1) * nw_f], self.d, self.wd, ci);
            x_out.piv[i] = highest(ci).unwrap();
            dx[..self.wd].copy_from_slice(&ci[..self.wd]);
            echelon_insert(&mut x_out.e_d, &mut x_out.e_p, &mut dx, self.wd);
        }
        x_out.kdim = ls.rank - x_out.e_p.len();
        Ok(())
    }

    fn k_fast_setup(&self) -> Result<KFast> {
        let mut f = KFast {
            built: true,
            ..Default::default()
        };
        if self.a_cnt == 0 {
            return Ok(f);
        }
        if self.fast1 && self.r + self.o <= 64 {
            if let Some(f1) = self.k_fast_setup1() {
                return Ok(f1);
            }
        }
        let r_d = self.rho - self.rho_l;
        let wo = self.wo;
        let wd = self.wd;
        let r_dim = self.rho;
        let mut v = vec![0u64; wo + 1];
        let mut eb: Vec<Vec<usize>> = vec![Vec::new(); self.o];
        for ob in 0..self.o {
            v[..wo].fill(0);
            v[ob >> 6] = 1u64 << (ob & 63);
            for i in 0..self.rho_l {
                if bit_at(&v, self.p_l[i]) {
                    for w in 0..wo {
                        v[w] ^= self.b_lo[i * wo + w];
                    }
                    eb[ob].push(r_d + i);
                }
            }
            for t in 0..f.nn {
                if bit_at(&v, f.np[t]) {
                    for w in 0..wo {
                        v[w] ^= f.nv[t * wo + w];
                    }
                    eb[ob].push(r_dim + t);
                }
            }
            if any_word(&v[..wo]) {
                f.np.push(highest(&v[..wo]).unwrap());
                f.nobs.push(ob);
                f.nv.extend_from_slice(&v[..wo]);
                let base = f.nv_i.len();
                f.nv_i.resize(base + self.wf, 0);
                f.nv_i[base + wd..base + wd + wo].copy_from_slice(&v[..wo]);
                eb[ob].push(r_dim + f.nn);
                f.nn += 1;
            }
        }
        f.rho_x = r_dim + f.nn;
        f.cw = words_for(f.rho_x.max(self.r + self.o)).max(1);
        let c = f.cw;
        f.ec_w = vec![0u64; self.o * c];
        for ob in 0..self.o {
            for &j in &eb[ob] {
                f.ec_w[ob * c + (j >> 6)] ^= 1u64 << (j & 63);
            }
        }
        f.tc_b = vec![0u64; self.a_cnt * c];
        let mut dd = vec![0u64; wd + 1];
        let mut ob_buf = vec![0u64; wo + 1];
        for a in 0..self.a_cnt {
            let im = &self.img[a * self.wf..(a + 1) * self.wf];
            let t = &mut f.tc_b[a * c..(a + 1) * c];
            dd[..wd].copy_from_slice(&im[..wd]);
            ob_buf[..wo].copy_from_slice(&im[wd..self.wf]);
            for j in 0..r_d {
                if bit_at(&dd, self.p_d[j]) {
                    for w in 0..wd {
                        dd[w] ^= self.b_dd[j * wd + w];
                    }
                    for w in 0..wo {
                        ob_buf[w] ^= self.beta_o[j * wo + w];
                    }
                    t[j >> 6] ^= 1u64 << (j & 63);
                }
            }
            for i in 0..self.rho_l {
                if bit_at(&ob_buf, self.p_l[i]) {
                    for w in 0..wo {
                        ob_buf[w] ^= self.b_lo[i * wo + w];
                    }
                    t[(r_d + i) >> 6] ^= 1u64 << ((r_d + i) & 63);
                }
            }
            if any_word(&dd[..wd]) || any_word(&ob_buf[..wo]) {
                return Err(XtimError::Internal(
                    "xdem optimal: axis image outside span(beta)".to_string(),
                ));
            }
        }
        let tc_b_copy = f.tc_b.clone();
        let ec_w_copy = f.ec_w.clone();
        self.k_fast_rebase(&mut f, &tc_b_copy, &ec_w_copy, c);
        f.ok = true;
        Ok(f)
    }

    fn k_fast_setup1(&self) -> Option<KFast> {
        let mut f = KFast {
            built: true,
            ..Default::default()
        };
        let r_d = self.rho - self.rho_l;
        let wo = self.wo;
        f.ecoord = vec![0u64; self.o];
        let mut v = vec![0u64; wo + 1];
        for ob in 0..self.o {
            v[..wo].fill(0);
            v[ob >> 6] = 1u64 << (ob & 63);
            let mut c = 0u64;
            for i in 0..self.rho_l {
                if bit_at(&v, self.p_l[i]) {
                    for w in 0..wo {
                        v[w] ^= self.b_lo[i * wo + w];
                    }
                    c |= 1u64 << (r_d + i);
                }
            }
            for t in 0..f.nn {
                if bit_at(&v, f.np[t]) {
                    for w in 0..wo {
                        v[w] ^= f.nv[t * wo + w];
                    }
                    c |= 1u64 << (self.rho + t);
                }
            }
            if any_word(&v[..wo]) {
                if self.rho + f.nn >= 64 {
                    return None;
                }
                f.np.push(highest(&v[..wo]).unwrap());
                f.nobs.push(ob);
                f.nv.extend_from_slice(&v[..wo]);
                let base = f.nv_i.len();
                f.nv_i.resize(base + self.wf, 0);
                f.nv_i[base + self.wd..base + self.wd + wo].copy_from_slice(&v[..wo]);
                c |= 1u64 << (self.rho + f.nn);
                f.nn += 1;
            }
            f.ecoord[ob] = c;
        }
        f.rho_x = self.rho + f.nn;
        let ec_copy = f.ecoord.clone();
        self.k_fast_rebase(&mut f, &self.tc_c, &ec_copy, 1);
        f.ok = true;
        Some(f)
    }

    fn k_fast_rebase(&self, f: &mut KFast, tb: &[u64], eo: &[u64], w: usize) {
        let r_dim = f.rho_x;
        let nk = self.r + self.o;
        let kw = words_for(nk);
        let rw = words_for(self.r);
        let mut tg = vec![0u64; (self.a_cnt + self.o) * w];
        tg[..self.a_cnt * w].copy_from_slice(&tb[..self.a_cnt * w]);
        tg[self.a_cnt * w..].copy_from_slice(&eo[..self.o * w]);
        let mut creator = self.creator.clone();
        for &ob in &f.nobs {
            creator.push(self.a_cnt + ob);
        }
        f.s_comp = gauge_completion(
            self.a_cnt + self.o,
            &tg,
            w,
            kw,
            &creator,
            nk.saturating_sub(r_dim),
            |g, x| {
                if g >= self.a_cnt {
                    let b = self.r + (g - self.a_cnt);
                    x[b >> 6] ^= 1u64 << (b & 63);
                } else {
                    let k = &self.axes[g].k;
                    for u in 0..rw.min(k.len()) {
                        x[u] ^= k[u];
                    }
                }
            },
        );
        let sel = GaugeSelect::new(&f.s_comp, kw, r_dim);
        let out = if w > 1 || f.cw != 0 {
            f.kc_b = vec![0u64; self.a_cnt * w];
            &mut f.kc_b
        } else {
            f.kc1 = vec![0u64; self.a_cnt * w];
            &mut f.kc1
        };
        for a in 0..self.a_cnt {
            sel.apply(
                &tb[a * w..(a + 1) * w],
                &self.axes[a].k,
                &mut out[a * w..(a + 1) * w],
            );
        }
    }

    fn k_xor_beta_x(&self, f: &KFast, z: &[u64], row: &mut [u64]) {
        let c = f.cw;
        let r_dim = self.rho;
        if self.cw != 0 {
            let cw = self.cw;
            let mut g_stack = [0u64; 16];
            let mut g_heap = Vec::new();
            let g: &mut [u64] = if cw <= 16 {
                &mut g_stack[..cw]
            } else {
                g_heap.resize(cw, 0);
                &mut g_heap[..cw]
            };
            let n_words = words_for(r_dim).min(z.len());
            for u in 0..n_words {
                let mut y = z[u];
                if u + 1 == n_words && (r_dim & 63) != 0 {
                    y &= (1u64 << (r_dim & 63)) - 1;
                }
                while y != 0 {
                    let j = u * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    let gb = &self.gb_w[j * cw..(j + 1) * cw];
                    for q in 0..cw {
                        g[q] ^= gb[q];
                    }
                }
            }
            self.xor_gamma(row, g);
        } else {
            let mask = if r_dim >= 64 {
                !0u64
            } else {
                (1u64 << r_dim) - 1
            };
            self.xor_beta(row, z[0] & mask);
        }
        for t in 0..f.nn {
            let j = r_dim + t;
            if j < 64 * c && bit_at(z, j) {
                let nvi = &f.nv_i[t * self.wf..(t + 1) * self.wf];
                for u in 0..self.wf {
                    row[u] ^= nvi[u];
                }
            }
        }
    }

    fn k_lossy_setup(&self, e: &mut KEntry, x: &XLaw, kf: &KFast) {
        let wd = self.wd;
        let wo = self.wo;
        let wf = self.wf;
        e.lfq = x.q[..wf].to_vec();
        e.lfq.push(0);
        let mut rows = Vec::<u64>::new();
        let mut piv = Vec::<usize>::new();
        let mut v = vec![0u64; wf + 1];
        if !x.fast {
            for i in 0..x.piv.len() {
                v[..wf].copy_from_slice(&x.coins[i * wf..(i + 1) * wf]);
                echelon_insert(&mut rows, &mut piv, &mut v, wf);
            }
        } else if x.cw != 0 {
            let r_dim = kf.rho_x;
            let c = x.cw;
            let mut pv = Vec::<u64>::with_capacity(r_dim * c);
            let mut pc = Vec::<u64>::with_capacity(r_dim * c);
            let mut pm = vec![0u64; c];
            let mut pidx = vec![0i32; 64 * c];
            let mut np = 0usize;
            let mut a = vec![0u64; c];
            let mut cm = vec![0u64; c];
            for j in 0..r_dim {
                a.copy_from_slice(&x.fw[j * c..(j + 1) * c]);
                cm.fill(0);
                cm[j >> 6] = 1u64 << (j & 63);
                reduce_low_dispatch(&mut a, Some(&mut cm), c, &pm, &pidx, &pv, Some(&pc));
                let mut p_opt = None;
                for u in 0..c {
                    if a[u] != 0 {
                        p_opt = Some(u * 64 + a[u].trailing_zeros() as usize);
                        break;
                    }
                }
                if let Some(p) = p_opt {
                    pv.extend_from_slice(&a);
                    pc.extend_from_slice(&cm);
                    pidx[p] = np as i32;
                    pm[p >> 6] |= 1u64 << (p & 63);
                    np += 1;
                    continue;
                }
                v[..wf].fill(0);
                self.k_xor_beta_x(kf, &cm, &mut v[..wf]);
                echelon_insert(&mut rows, &mut piv, &mut v, wf);
            }
        } else {
            let r_dim = kf.rho_x;
            let mut pv = [0u64; 64];
            let mut pc = [0u64; 64];
            let mut pl = [0u64; 64];
            let mut np = 0usize;
            for j in 0..r_dim {
                let mut a = x.fw[j];
                let mut cm = 1u64 << j;
                for q in 0..np {
                    if (a & pl[q]) != 0 {
                        a ^= pv[q];
                        cm ^= pc[q];
                    }
                }
                if a != 0 {
                    pv[np] = a;
                    pc[np] = cm;
                    pl[np] = a & a.wrapping_neg();
                    np += 1;
                    continue;
                }
                v[..wf].fill(0);
                let mask = if self.rho >= 64 {
                    !0u64
                } else {
                    (1u64 << self.rho) - 1
                };
                self.xor_beta(&mut v[..wf], cm & mask);
                for t in 0..kf.nn {
                    if ((cm >> (self.rho + t)) & 1) != 0 {
                        let nvi = &kf.nv_i[t * wf..(t + 1) * wf];
                        for u in 0..wf {
                            v[u] ^= nvi[u];
                        }
                    }
                }
                echelon_insert(&mut rows, &mut piv, &mut v, wf);
            }
        }
        e.lf_d.clear();
        e.lf_dp.clear();
        e.lf_l.clear();
        e.lf_lp.clear();
        let mut o_buf = vec![0u64; wo + 1];
        for (i, &p) in piv.iter().enumerate() {
            let r = &rows[i * wf..(i + 1) * wf];
            if p < 64 * wd {
                e.lf_d.extend_from_slice(r);
                e.lf_dp.push(p);
            } else {
                for w in 0..wo {
                    o_buf[w] = r[wd + w] & e.lmask[w];
                }
                echelon_insert(&mut e.lf_l, &mut e.lf_lp, &mut o_buf, wo);
            }
        }
        e.lf_built = true;
    }

    fn k_lossy_frames(
        &self,
        e: &KEntry,
        fh: &[u64],
        d: &[u64],
        fobs: &mut [u64],
        u: &mut [u64],
    ) {
        let wd = self.wd;
        let wo = self.wo;
        let wf = self.wf;
        for w in 0..wf {
            u[w] = e.lfq[w] ^ fh[w];
        }
        for w in 0..wd {
            u[w] ^= d[w];
        }
        for (i, &p) in e.lf_dp.iter().enumerate() {
            if bit_at(&u[..wf], p) {
                let r = &e.lf_d[i * wf..(i + 1) * wf];
                for w in 0..wf {
                    u[w] ^= r[w];
                }
            }
        }
        if any_word(&u[..wd]) {
            for w in 0..wo {
                fobs[w] &= !e.lmask[w];
            }
            return;
        }
        let (u_lo, y) = u.split_at_mut(wf);
        for w in 0..wo {
            y[w] = (u_lo[wd + w] ^ fh[wd + w]) & e.lmask[w];
        }
        for (i, &p) in e.lf_lp.iter().enumerate() {
            if bit_at(&y[..wo], p) {
                let r = &e.lf_l[i * wo..(i + 1) * wo];
                for w in 0..wo {
                    y[w] ^= r[w];
                }
            }
        }
        for w in 0..wo {
            let m = e.lmask[w];
            fobs[w] = (fobs[w] & !m) | ((fh[wd + w] & m) ^ y[w]);
        }
    }
}

#[derive(Default)]
struct R2bScratch {
    k_lo: Vec<u64>,
    k_hi: Vec<u64>,
    k_sg: Vec<u64>,
    k_dm: Vec<u64>,
}

struct SyncMutPtr<T>(*mut T);
impl<T> Copy for SyncMutPtr<T> {}
impl<T> Clone for SyncMutPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn get(&self) -> *mut T {
        self.0
    }
}

impl SamplerData {
    fn r2b_k(
        &self,
        h: &[i32],
        sc: &mut R2bScratch,
        eta_late: &mut Vec<(usize, u8)>,
        mut tau_k: Option<&mut Vec<u64>>,
    ) {
        eta_late.clear();
        let wa = self.wa;
        if sc.k_lo.len() != wa {
            sc.k_lo.resize(wa, 0);
            sc.k_hi.resize(wa, 0);
            sc.k_sg.resize(wa, 0);
            sc.k_dm.resize((wa + 63) / 64, 0);
        }
        let mut prev_xo: Option<usize> = None;
        for &id in h {
            let iu = id as usize;
            if let Some(px) = prev_xo.take() {
                self.xa_xor_tau(px, &mut sc.k_sg);
            }
            let ko = self.kl_of[iu] as usize;
            if ko != 0 {
                let ng = self.kl[ko] as usize;
                let mut g = ko + 1;
                for _ in 0..ng {
                    let w = self.kl[g] as usize;
                    let e0 = self.kl[g + 1];
                    let e1 = self.kl[g + 2] ^ (e0 & sc.k_sg[w]);
                    let c = sc.k_lo[w] & e0;
                    sc.k_lo[w] ^= e0;
                    sc.k_hi[w] ^= e1 ^ c;
                    sc.k_dm[w >> 6] |= 1u64 << (w & 63);
                    g += 3;
                }
            }
            let xo = self.xo_of[iu] as usize;
            if xo != 0 {
                prev_xo = Some(xo);
            }
        }
        if self.xa_dense_vn != 0 {
            sc.k_sg[..wa].fill(0);
        } else {
            for &id in &h[..h.len().saturating_sub(1)] {
                let xo = self.xo_of[id as usize] as usize;
                if xo == 0 {
                    continue;
                }
                self.xa_clear_tau(xo, &mut sc.k_sg);
            }
        }
        let mut di = 0usize;
        while di * 64 < wa {
            let mut z = sc.k_dm[di];
            while z != 0 {
                let w = di * 64 + z.trailing_zeros() as usize;
                z &= z - 1;
                let mut y = sc.k_lo[w] | sc.k_hi[w];
                while y != 0 {
                    let b = y.trailing_zeros() as usize;
                    y &= y - 1;
                    let e = (((sc.k_hi[w] >> b) & 1) << 1 | ((sc.k_lo[w] >> b) & 1)) as u8;
                    eta_late.push((w * 64 + b, e));
                }
                sc.k_lo[w] = 0;
                sc.k_hi[w] = 0;
            }
            sc.k_dm[di] = 0;
            di += 1;
        }
        if let Some(tk) = tau_k.as_deref_mut() {
            tk.clear();
            tk.resize(wa, 0);
            for &id in h {
                let iu = id as usize;
                for &ax in &self.tau_full
                    [self.tau_full_off[iu] as usize..self.tau_full_off[iu + 1] as usize]
                {
                    let au = ax as usize;
                    tk[au >> 6] ^= 1u64 << (au & 63);
                }
            }
            for w in 0..wa {
                tk[w] &= self.late_axes_mask[w];
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn score_lines_range(
        &self,
        ts: &mut ThreadState,
        s0: usize,
        s1: usize,
        dets: &[u8],
        foff: &[i64],
        fids: &[i32],
        hoff: &[i64],
        hids: &[i32],
        r2b: bool,
        mut out: Option<&mut [f64]>,
        mut action: Option<&mut [LinesAction]>,
        mut cbits: Option<&mut [u8]>,
        mut r2b_out: Option<&mut CorrectionOut>,
    ) -> Result<(u64, u64, u64, u64)> {
        ts.mhits = 0;
        ts.mmiss = 0;
        ts.mbypass = false;
        ts.l_memo_id = -1;
        ts.l_ech_ok = false;
        ts.l_ech_w_valid = false;

        let tc = self.tc as i32;
        let w = self.w;
        let wd = self.wd;
        let wo = self.wo;
        let wa = self.wa;
        let o_cnt = self.o;
        let nb_d = self.nb_d;
        let dlast = if (self.d & 63) != 0 {
            (1u64 << (self.d & 63)) - 1
        } else {
            !0u64
        };
        let blast = if (self.d & 7) != 0 {
            (1u8 << (self.d & 7)) - 1
        } else {
            0xff
        };

        let mut sc = R2bScratch::default();
        let mut rh = vec![0u64; w + 1];
        let mut r0 = vec![0u64; w + 1];
        let mut r1 = vec![0u64; w + 1];
        let mut ra = vec![0u64; w + 1];
        let mut dw = vec![0u64; wd + 1];
        let mut c = vec![0u64; wo + 1];
        let mut x = vec![0u64; wo + 1];
        let mut hbuf = Vec::<i32>::new();
        let mut tbuf = Vec::<i32>::new();
        let mut eta = Vec::<(usize, u8)>::new();
        let mut tauk = Vec::<u64>::new();
        let mut k_e = Vec::<u64>::new();
        let mut skt_w = Vec::<u64>::new();

        let mut n_app = 0u64;
        let mut n_wh = 0u64;
        let mut n_coin = 0u64;
        let mut n_out = 0u64;

        for s in s0..s1 {
            let ls = s - s0;
            if hoff[s + 1] == hoff[s] && foff[s + 1] == foff[s] {
                if let Some(out_sl) = out.as_deref_mut() {
                    let db = &dets[s * nb_d..(s + 1) * nb_d];
                    let mut acc = 0u8;
                    if nb_d > 0 {
                        for &b in &db[..nb_d - 1] {
                            acc |= b;
                        }
                        acc |= db[nb_d - 1] & blast;
                    }
                    out_sl[ls] = if acc != 0 { 0.0 } else { 1.0 };
                    n_out += u64::from(acc != 0);
                }
                if let Some(a) = action.as_deref_mut() {
                    a[ls] = LinesAction::None;
                }
                if let Some(cb) = cbits.as_deref_mut() {
                    cb[ls * o_cnt..(ls + 1) * o_cnt].fill(0);
                }
                if let Some(ro) = r2b_out.as_deref_mut() {
                    ro.late_off.push(ro.late_axis.len() as i64);
                    ro.tau_off.push(ro.tau_axis.len() as i64);
                }
                continue;
            }
            let hv = canon_view(&hids[hoff[s] as usize..hoff[s + 1] as usize], &mut hbuf);
            let tv = canon_view(&fids[foff[s] as usize..foff[s + 1] as usize], &mut tbuf);
            if nb_d > 0 {
                dw[..wd].fill(0);
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        dets.as_ptr().add(s * nb_d),
                        dw.as_mut_ptr() as *mut u8,
                        nb_d,
                    );
                }
                dw[wd - 1] &= dlast;
            }
            self.flips_into(hv, &mut rh);
            let h_has_rot = hv.iter().any(|&id| {
                let i = id as usize;
                self.xo_of[i] != 0
                    || self.late_off[i + 1] > self.late_off[i]
                    || self.early_off[i + 1] > self.early_off[i]
            });
            let t_has_ext = tv.iter().any(|&id| self.xo_of[id as usize] != 0);
            if !h_has_rot && !t_has_ext {
                if let Some(out_sl) = out.as_deref_mut() {
                    self.flips_into(tv, &mut ra);
                    let inh = (0..wd).all(|wi| rh[wi] == dw[wi]);
                    let ok = (0..wd).all(|wi| ra[wi] == dw[wi])
                        && (0..wo).all(|wi| ra[wd + wi] == rh[wd + wi]);
                    n_out += u64::from(!inh);
                    out_sl[ls] = if ok { 1.0 } else { 0.0 };
                }
                if let Some(a) = action.as_deref_mut() {
                    a[ls] = LinesAction::None;
                }
                if let Some(cb) = cbits.as_deref_mut() {
                    for oi in 0..o_cnt {
                        cb[ls * o_cnt + oi] = u8::from(bit_at(&rh[wd..wd + wo], oi));
                    }
                }
                if let Some(ro) = r2b_out.as_deref_mut() {
                    ro.late_off.push(ro.late_axis.len() as i64);
                    let nlt = hv.partition_point(|&id| id < tc);
                    tauk.clear();
                    tauk.resize(wa, 0);
                    for &id in &hv[..nlt] {
                        let iu = id as usize;
                        for &ax in &self.tau_full
                            [self.tau_full_off[iu] as usize..self.tau_full_off[iu + 1] as usize]
                        {
                            let au = ax as usize;
                            tauk[au >> 6] ^= 1u64 << (au & 63);
                        }
                    }
                    for wi in 0..wa {
                        let mut y = tauk[wi] & self.late_axes_mask[wi];
                        while y != 0 {
                            ro.tau_axis
                                .push((wi * 64 + y.trailing_zeros() as usize) as i32);
                            y &= y - 1;
                        }
                    }
                    ro.tau_off.push(ro.tau_axis.len() as i64);
                }
                continue;
            }

            let mut nlt = 0usize;
            eta.clear();
            if r2b {
                nlt = hv.partition_point(|&id| id < tc);
                let want_tau = r2b_out.is_some();
                self.r2b_k(&hv[..nlt], &mut sc, &mut eta, want_tau.then_some(&mut tauk));
                if let Some(ro) = r2b_out.as_deref_mut() {
                    for &(a, e) in &eta {
                        ro.late_axis.push(a as i32);
                        ro.late_eta.push(e as i8);
                    }
                    ro.late_off.push(ro.late_axis.len() as i64);
                    for (wi, &word) in tauk.iter().enumerate() {
                        let mut y = word;
                        while y != 0 {
                            ro.tau_axis
                                .push((wi * 64 + y.trailing_zeros() as usize) as i32);
                            y &= y - 1;
                        }
                    }
                    ro.tau_off.push(ro.tau_axis.len() as i64);
                }
            }

            let mut kind0 = 0i32;
            let mut k0 = 0usize;
            let mut kind1 = 0i32;
            let mut k1 = 0usize;
            let mut act = LinesAction::None;
            let live: i32;

            if eta.is_empty() {
                r0[..w].copy_from_slice(&rh[..w]);
                kind0 = self.law_list(ts, hv, hv.len(), &[], &mut r0)?;
                k0 = self.law_dim(ts, kind0);
                let in0 = self.law_given(ts, kind0, &r0, &dw, &mut x, k0 == 0);
                n_out += u64::from(!in0);
                if k0 == 0 && in0 {
                    c[..wo].copy_from_slice(&x[..wo]);
                } else {
                    c[..wo].copy_from_slice(&rh[wd..wd + wo]);
                }
                live = 0;
            } else {
                k_e.clear();
                for &(a, exp) in &eta {
                    let aw = (a >> 6) as u64;
                    if k_e.is_empty() || k_e[k_e.len() - 3] != aw {
                        k_e.extend_from_slice(&[aw, 0, 0]);
                    }
                    let len = k_e.len();
                    k_e[len - 2] |= ((exp & 1) as u64) << (a & 63);
                    k_e[len - 1] |= (((exp >> 1) & 1) as u64) << (a & 63);
                }
                r1[..w].copy_from_slice(&rh[..w]);
                kind1 = self.law_list(ts, hv, nlt, &k_e, &mut r1)?;
                k1 = self.law_dim(ts, kind1);
                let in1 = self.law_given(ts, kind1, &r1, &dw, &mut x, k1 == 0);
                n_out += u64::from(!in1);
                if k1 == 0 {
                    act = LinesAction::Applied;
                    if in1 {
                        c[..wo].copy_from_slice(&x[..wo]);
                    } else {
                        c[..wo].copy_from_slice(&rh[wd..wd + wo]);
                    }
                    live = 1;
                } else {
                    let mut skt = [0u64; 64];
                    let snpv = ts.lnpv;
                    let snpv_d = ts.lnpv_d;
                    if out.is_some() {
                        if kind1 == 1 {
                            skt[..self.rho].copy_from_slice(&ts.lkt[..self.rho]);
                        } else if kind1 == 3 {
                            skt_w.clear();
                            skt_w.extend_from_slice(&ts.lkt_w);
                        }
                    }
                    r0[..w].copy_from_slice(&rh[..w]);
                    kind0 = self.law_list(ts, hv, hv.len(), &[], &mut r0)?;
                    k0 = self.law_dim(ts, kind0);
                    if k1 <= k0 {
                        act = LinesAction::Applied;
                        c[..wo].copy_from_slice(&rh[wd..wd + wo]);
                        if out.is_some() {
                            if kind1 == 1 {
                                ts.lkt[..self.rho].copy_from_slice(&skt[..self.rho]);
                            } else if kind1 == 3 {
                                ts.lkt_w.copy_from_slice(&skt_w);
                            }
                            ts.lnpv = snpv;
                            ts.lnpv_d = snpv_d;
                            ts.l_memo_id = -1;
                            ts.l_ech_ok = false;
                            ts.l_ech_w_valid = false;
                        }
                        live = 1;
                    } else {
                        act = LinesAction::Withheld;
                        let in0 = if k0 == 0 {
                            self.law_given(ts, kind0, &r0, &dw, &mut x, true)
                        } else {
                            false
                        };
                        if k0 == 0 && in0 {
                            c[..wo].copy_from_slice(&x[..wo]);
                        } else {
                            c[..wo].copy_from_slice(&rh[wd..wd + wo]);
                        }
                        live = 0;
                    }
                }
            }

            if let Some(out_sl) = out.as_deref_mut() {
                let with_k = act == LinesAction::Applied;
                self.flips_into(tv, &mut ra);
                let (kinda, kc) = if live == i32::from(with_k) && same_ext(tv, hv, &self.xo_of) {
                    let lr = if live == 1 { &r1 } else { &r0 };
                    for wi in 0..w {
                        ra[wi] ^= lr[wi] ^ rh[wi];
                    }
                    if live == 1 {
                        (kind1, k1)
                    } else {
                        (kind0, k0)
                    }
                } else {
                    let at_t = if with_k {
                        tv.partition_point(|&id| id < tc)
                    } else {
                        tv.len()
                    };
                    let ke_slice: &[u64] = if with_k { &k_e } else { &[] };
                    let ka = self.law_list(ts, tv, at_t, ke_slice, &mut ra)?;
                    let kc_val = self.law_dim(ts, ka);
                    (ka, kc_val)
                };
                let in_law = self.law_has(ts, kinda, &ra, &dw, &c);
                out_sl[ls] = if in_law {
                    if kc != 0 {
                        pow2_neg(kc)
                    } else {
                        1.0
                    }
                } else {
                    0.0
                };
                n_coin += u64::from(kc > 0);
            }
            n_app += u64::from(act == LinesAction::Applied);
            n_wh += u64::from(act == LinesAction::Withheld);
            if let Some(a) = action.as_deref_mut() {
                a[ls] = act;
            }
            if let Some(cb) = cbits.as_deref_mut() {
                for oi in 0..o_cnt {
                    cb[ls * o_cnt + oi] = u8::from(bit_at(&c[..wo], oi));
                }
            }
        }
        Ok((n_app, n_wh, n_coin, n_out))
    }
}

impl XdemSampler {
    /// Score hypotheses (line-id CSR) against fired line CSR and detector outcomes (`none`, `r2b`, `optimal`).
    #[allow(clippy::too_many_arguments)]
    pub fn score_lines(
        &mut self,
        shots: usize,
        dets: &[u8],
        foff: &[i64],
        fids: &[i32],
        hoff: &[i64],
        hids: &[i32],
        corr: Correction,
        out: &mut [f64],
        action: Option<&mut [LinesAction]>,
        cbits: Option<&mut [u8]>,
    ) -> Result<()> {
        if self.d.sampler_only {
            return Err(XtimError::InvalidArg(
                "XdemSampler.score_lines: built in sampler-only mode; construct with XdemSampler::new"
                    .to_string(),
            ));
        }
        let det_need = shots
            .checked_mul(self.d.nb_d)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.score_lines: dets size overflow".into()))?;
        let cb_need = shots
            .checked_mul(self.d.o)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.score_lines: cbits size overflow".into()))?;
        if dets.len() < det_need
            || out.len() < shots
            || action.as_ref().is_some_and(|s| s.len() < shots)
            || cbits.as_ref().is_some_and(|s| s.len() < cb_need)
        {
            return Err(XtimError::InvalidArg(
                "XdemSampler.score_lines: output slice too small".to_string(),
            ));
        }
        self.score_lines_impl(
            shots,
            dets,
            foff,
            fids,
            hoff,
            hids,
            corr,
            Some(out),
            action,
            cbits,
            None,
            true,
        )
    }

    /// Multi-threaded hypothesis-line scoring (`threads == 0` uses all CPU cores) reusing the
    /// persistent `WorkerPool` and per-worker `ThreadState` / `KMemo` caches.
    /// Produces bit-for-bit identical `out`, `action`, `cbits`, and exact counters as `score_lines`.
    #[allow(clippy::too_many_arguments)]
    pub fn score_lines_mt(
        &mut self,
        shots: usize,
        dets: &[u8],
        foff: &[i64],
        fids: &[i32],
        hoff: &[i64],
        hids: &[i32],
        corr: Correction,
        threads: usize,
        out: &mut [f64],
        mut action: Option<&mut [LinesAction]>,
        mut cbits: Option<&mut [u8]>,
    ) -> Result<()> {
        if self.d.sampler_only {
            return Err(XtimError::InvalidArg(
                "XdemSampler.score_lines_mt: built in sampler-only mode; construct with XdemSampler::new"
                    .to_string(),
            ));
        }
        let det_need = shots
            .checked_mul(self.d.nb_d)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.score_lines_mt: dets size overflow".into()))?;
        let cb_need = shots
            .checked_mul(self.d.o)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.score_lines_mt: cbits size overflow".into()))?;
        if dets.len() < det_need
            || out.len() < shots
            || action.as_ref().is_some_and(|s| s.len() < shots)
            || cbits.as_ref().is_some_and(|s| s.len() < cb_need)
        {
            return Err(XtimError::InvalidArg(
                "XdemSampler.score_lines_mt: output slice too small".to_string(),
            ));
        }
        let nt = if threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            threads
        }
        .min((shots / 256).max(1));
        if nt <= 1 || shots < 512 {
            return self.score_lines(
                shots, dets, foff, fids, hoff, hids, corr, out, action, cbits,
            );
        }
        let r2b = corr == Correction::R2b;
        if r2b && !self.d.r2b.0 {
            return Err(XtimError::XdemFile(format!(
                "score(lines=, correction=\"r2b\"): the file is not in canonical single-stage form at t_c: {}; pass correction=\"optimal\" or \"none\"",
                self.d.r2b.1
            )));
        }
        check_lines_csr("XdemSampler.score_lines_mt", "fired", shots, foff, fids, self.d.num_lines)?;
        check_lines_csr("XdemSampler.score_lines_mt", "hypothesis", shots, hoff, hids, self.d.num_lines)?;

        self.ensure_slots(nt);
        let o_cnt = self.d.o;
        let out_ptr = SyncMutPtr(out.as_mut_ptr());
        let act_ptr = action.as_deref_mut().map(|s| SyncMutPtr(s.as_mut_ptr()));
        let cb_ptr = cbits.as_deref_mut().map(|s| SyncMutPtr(s.as_mut_ptr()));

        if corr == Correction::Optimal {
            if self.km.is_none() {
                self.km = Some(Box::new(KMemo::default()));
            }
            let km0 = self.km.as_deref_mut().unwrap();
            if !km0.kf.built {
                km0.kf = self.d.k_fast_setup()?;
            }
            if self.km_extra.len() < nt - 1 {
                self.km_extra.resize_with(nt - 1, KMemo::default);
            }
            let kf_ptr = (&km0.kf) as *const KFast as usize;
            let km0_ptr = SyncMutPtr(km0 as *mut KMemo);
            let kme_ptr = SyncMutPtr(self.km_extra.as_mut_ptr());
            let ts_ptr = SyncMutPtr(self.ts.as_mut_ptr());
            let d_ref = &self.d;
            let mut results: Vec<Result<(u64, u64, u64)>> = (0..nt).map(|_| Ok((0, 0, 0))).collect();
            let res_ptr = SyncMutPtr(results.as_mut_ptr());
            let pool = self.pool.get_or_insert_with(WorkerPool::new);
            pool.execute(nt, &|tid| {
                let s0 = (shots * tid) / nt;
                let s1 = (shots * (tid + 1)) / nt;
                let n = s1 - s0;
                unsafe {
                    let ts = &mut *ts_ptr.get().add(tid);
                    let m = if tid == 0 {
                        &mut *km0_ptr.get()
                    } else {
                        &mut *kme_ptr.get().add(tid - 1)
                    };
                    let kf = &*(kf_ptr as *const KFast);
                    let out_sl = std::slice::from_raw_parts_mut(out_ptr.get().add(s0), n);
                    *res_ptr.get().add(tid) = d_ref.score_optimal_range(
                        ts,
                        m,
                        kf,
                        s0,
                        s1,
                        dets,
                        Some((foff, fids)),
                        hoff,
                        hids,
                        Some(out_sl),
                        None,
                    );
                }
            });
            let (mut n_out, mut n_lossy, mut n_coin) = (0u64, 0u64, 0u64);
            for r in results {
                let (o_c, l_c, c_c) = r?;
                n_out += o_c;
                n_lossy += l_c;
                n_coin += c_c;
            }
            self.lines_shots += shots as u64;
            self.lines_outside += n_out;
            self.lines_lossy += n_lossy;
            self.lines_coin_after += n_coin;
            return Ok(());
        }

        let ts_ptr = SyncMutPtr(self.ts.as_mut_ptr());
        let d_ref = &self.d;
        let mut results: Vec<Result<(u64, u64, u64, u64)>> =
            (0..nt).map(|_| Ok((0, 0, 0, 0))).collect();
        let res_ptr = SyncMutPtr(results.as_mut_ptr());
        let pool = self.pool.get_or_insert_with(WorkerPool::new);
        pool.execute(nt, &|tid| {
            let s0 = (shots * tid) / nt;
            let s1 = (shots * (tid + 1)) / nt;
            let n = s1 - s0;
            unsafe {
                let ts = &mut *ts_ptr.get().add(tid);
                let out_sl = std::slice::from_raw_parts_mut(out_ptr.get().add(s0), n);
                let act_sl = act_ptr.map(|p| std::slice::from_raw_parts_mut(p.get().add(s0), n));
                let cb_sl = cb_ptr
                    .map(|p| std::slice::from_raw_parts_mut(p.get().add(s0 * o_cnt), n * o_cnt));
                *res_ptr.get().add(tid) = d_ref.score_lines_range(
                    ts,
                    s0,
                    s1,
                    dets,
                    foff,
                    fids,
                    hoff,
                    hids,
                    r2b,
                    Some(out_sl),
                    act_sl,
                    cb_sl,
                    None,
                );
            }
        });
        let (mut n_app, mut n_wh, mut n_coin, mut n_out) = (0u64, 0u64, 0u64, 0u64);
        for r in results {
            let (a, w, c, o) = r?;
            n_app += a;
            n_wh += w;
            n_coin += c;
            n_out += o;
        }
        self.lines_shots += shots as u64;
        self.lines_applied += n_app;
        self.lines_withheld += n_wh;
        self.lines_coin_after += n_coin;
        self.lines_outside += n_out;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn score_lines_impl(
        &mut self,
        shots: usize,
        dets: &[u8],
        foff: &[i64],
        fids: &[i32],
        hoff: &[i64],
        hids: &[i32],
        corr: Correction,
        out: Option<&mut [f64]>,
        action: Option<&mut [LinesAction]>,
        cbits: Option<&mut [u8]>,
        r2b_out: Option<&mut CorrectionOut>,
        count: bool,
    ) -> Result<()> {
        let r2b = corr == Correction::R2b;
        if r2b && !self.d.r2b.0 {
            return Err(XtimError::XdemFile(format!(
                "score(lines=, correction=\"r2b\"): the file is not in canonical single-stage form at t_c: {}; pass correction=\"optimal\" or \"none\"",
                self.d.r2b.1
            )));
        }
        check_lines_csr("XdemSampler.score_lines", "fired", shots, foff, fids, self.d.num_lines)?;
        check_lines_csr("XdemSampler.score_lines", "hypothesis", shots, hoff, hids, self.d.num_lines)?;
        if corr == Correction::Optimal {
            return self.score_optimal(shots, dets, Some((foff, fids)), hoff, hids, out, None);
        }

        self.ensure_slots(1);
        let (n_app, n_wh, n_coin, n_out) = self.d.score_lines_range(
            &mut self.ts[0],
            0,
            shots,
            dets,
            foff,
            fids,
            hoff,
            hids,
            r2b,
            out,
            action,
            cbits,
            r2b_out,
        )?;
        if count {
            self.lines_shots += shots as u64;
            self.lines_applied += n_app;
            self.lines_withheld += n_wh;
            self.lines_coin_after += n_coin;
            self.lines_outside += n_out;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn score_optimal(
        &mut self,
        shots: usize,
        dets: &[u8],
        fired: Option<(&[i64], &[i32])>,
        hoff: &[i64],
        hids: &[i32],
        out: Option<&mut [f64]>,
        cx: Option<&mut CorrectionOut>,
    ) -> Result<()> {
        self.ensure_slots(1);
        if self.km.is_none() {
            self.km = Some(Box::new(KMemo::default()));
        }
        let m = self.km.as_deref_mut().unwrap();
        if !m.kf.built {
            m.kf = self.d.k_fast_setup()?;
        }
        // SAFETY: `m.kf` is read-only inside `score_optimal_range` and never reallocated.
        let kf_ptr = (&m.kf) as *const KFast;
        let has_out = out.is_some();
        let (n_out, n_lossy, n_coin) = self.d.score_optimal_range(
            &mut self.ts[0],
            m,
            unsafe { &*kf_ptr },
            0,
            shots,
            dets,
            fired,
            hoff,
            hids,
            out,
            cx,
        )?;
        if has_out {
            self.lines_shots += shots as u64;
            self.lines_outside += n_out;
            self.lines_lossy += n_lossy;
            self.lines_coin_after += n_coin;
        }
        Ok(())
    }
}

impl SamplerData {
    #[allow(clippy::too_many_arguments)]
    fn score_optimal_range(
        &self,
        ts0: &mut ThreadState,
        m: &mut KMemo,
        kf_shared: &KFast,
        s0: usize,
        s1: usize,
        dets: &[u8],
        fired: Option<(&[i64], &[i32])>,
        hoff: &[i64],
        hids: &[i32],
        mut out: Option<&mut [f64]>,
        mut cx: Option<&mut CorrectionOut>,
    ) -> Result<(u64, u64, u64)> {
        let d_ref = self;
        let wd = d_ref.wd;
        let wo = d_ref.wo;
        let wf = d_ref.wf;
        let o_cnt = d_ref.o;
        let wa = d_ref.wa;
        let nb_d = d_ref.nb_d;
        let dlast = if (d_ref.d & 63) != 0 {
            (1u64 << (d_ref.d & 63)) - 1
        } else {
            !0u64
        };
        let blast = if (d_ref.d & 7) != 0 {
            (1u8 << (d_ref.d & 7)) - 1
        } else {
            0xff
        };

        m.fh.resize(wf + 1, 0);
        m.row.resize(wf + 1, 0);
        m.acc.resize(wf + 1, 0);
        m.hkey.resize(3 * wa, 0);
        m.tkey.resize(3 * wa, 0);
        m.lkey.resize(wa + 1, 0);
        m.fobs.resize(wo + 1, 0);
        m.sg.resize(o_cnt + 1, 0);
        m.lfu.resize(wf + wo + 1, 0);
        let mut dw = vec![0u64; wd + 1];
        let mut vv = vec![0u64; wd + 1];
        let mut ls = LawScratch::default();

        let r_d = d_ref.rho - d_ref.rho_l;
        let ksel = GaugeSelect::new(&kf_shared.s_comp, words_for(d_ref.r + o_cnt), kf_shared.rho_x);
        let mut kraw = vec![0u64; kf_shared.cw.max(1)];
        let mut ow = vec![0u64; wo + 1];
        let mut zw = vec![0u64; 2 * kf_shared.cw.max(1)];

        // Reusable multi-word fast-law buffers.
        let mut wcol = Vec::<u64>::new();
        let mut wpv = Vec::<u64>::new();
        let mut wpc = Vec::<u64>::new();
        let mut wkt = Vec::<u64>::new();
        let mut wv = Vec::<u64>::new();
        let mut wdep = Vec::<i32>::new();
        let mut wpcol = Vec::<i32>::new();
        let mut wpidx = Vec::<i32>::new();

        let ensure_xfast = |e: &mut KEntry, kf: &KFast, kraw: &mut [u64]| {
            if e.xfast_built {
                return;
            }
            let nx = e.xe.len();
            let nw_k = words_for(d_ref.r);
            if kf.cw != 0 {
                let c = kf.cw;
                e.x_t = vec![0u64; nx * c];
                e.x_k = vec![0u64; nx * c];
                for x in 0..nx {
                    let t = &mut e.x_t[x * c..(x + 1) * c];
                    let k = &mut e.x_k[x * c..(x + 1) * c];
                    let ncopy = nw_k.min(c);
                    k[..ncopy].copy_from_slice(&e.xkap[x * nw_k..x * nw_k + ncopy]);
                    for w in 0..wo {
                        let mut y = e.ximg[x * wf + wd + w];
                        while y != 0 {
                            let ob = w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            let ec = &kf.ec_w[ob * c..(ob + 1) * c];
                            for q in 0..c {
                                t[q] ^= ec[q];
                            }
                        }
                        let mut y = e.xdl[x * wo + w];
                        while y != 0 {
                            let b = d_ref.r + w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            k[b >> 6] |= 1u64 << (b & 63);
                        }
                    }
                    kraw[..c].copy_from_slice(k);
                    ksel.apply(t, &kraw[..c], k);
                }
            } else {
                e.x_t = vec![0u64; nx];
                e.x_k = vec![0u64; nx];
                for x in 0..nx {
                    let mut t = 0u64;
                    let mut k = if nw_k > 0 { e.xkap[x * nw_k] } else { 0 };
                    for w in 0..wo {
                        let mut y = e.ximg[x * wf + wd + w];
                        while y != 0 {
                            let ob = w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            t ^= kf.ecoord[ob];
                        }
                        let mut y = e.xdl[x * wo + w];
                        while y != 0 {
                            let b = d_ref.r + w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            k |= 1u64 << b;
                        }
                    }
                    e.x_t[x] = t;
                    let mut out_k = [0u64; 1];
                    ksel.apply(&[t], &[k], &mut out_k);
                    e.x_k[x] = out_k[0];
                }
            }
            e.xfast_built = true;
        };

        let mut build_law = |e: &mut KEntry,
                             odd: &[u64],
                             x_out: &mut XLaw,
                             kf: &KFast,
                             fast_laws: &mut u64,
                             ls: &mut LawScratch|
         -> Result<()> {
            if !kf.ok {
                return d_ref.k_law_generic(e, odd, x_out, ls);
            }
            ensure_xfast(e, kf, &mut kraw);
            *fast_laws += 1;
            if kf.cw == 0 {
                let r_dim = kf.rho_x;
                let mut col = [0u64; 64];
                let mut d0 = 0u64;
                let mut d1 = 0u64;
                let mut lin = 0u64;
                for w in 0..wa {
                    let mut y = odd[w];
                    while y != 0 {
                        let a = w * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        let t = d_ref.tc_c[a];
                        let kv = kf.kc1[a];
                        let mut tt = t;
                        while tt != 0 {
                            col[tt.trailing_zeros() as usize] ^= kv;
                            tt &= tt - 1;
                        }
                        d1 ^= d0 & t;
                        d0 ^= t;
                        lin ^= 0u64.wrapping_sub(d_ref.bb[a] as u64) & t;
                    }
                }
                for x in 0..e.xe.len() {
                    if (e.xe[x] & 1) != 0 {
                        let t = e.x_t[x];
                        let kv = e.x_k[x];
                        let mut tt = t;
                        while tt != 0 {
                            col[tt.trailing_zeros() as usize] ^= kv;
                            tt &= tt - 1;
                        }
                        d1 ^= d0 & t;
                        d0 ^= t;
                    }
                }
                let lw = law_kernel1(&col, r_dim, r_dim, d1, lin);
                x_out.fast = true;
                x_out.cw = 0;
                x_out.q = vec![0u64; wf + 1];
                let mask = if d_ref.rho >= 64 {
                    !0u64
                } else {
                    (1u64 << d_ref.rho) - 1
                };
                d_ref.xor_beta(&mut x_out.q[..wf], lw.omega & mask);
                for t in 0..kf.nn {
                    if ((lw.omega >> (d_ref.rho + t)) & 1) != 0 {
                        let nvi = &kf.nv_i[t * wf..(t + 1) * wf];
                        for u in 0..wf {
                            x_out.q[u] ^= nvi[u];
                        }
                    }
                }
                let mut lv = [0u64; 64];
                let mut llow = [0u64; 64];
                let mut pidx = [0i32; 64];
                let mut pmask = 0u64;
                let mut nl = 0usize;
                for j in r_d..r_dim {
                    let mut v = lw.kt[j];
                    loop {
                        let h = v & pmask;
                        if h == 0 {
                            break;
                        }
                        v ^= lv[pidx[h.trailing_zeros() as usize] as usize];
                    }
                    if v == 0 {
                        continue;
                    }
                    lv[nl] = v;
                    llow[nl] = v & v.wrapping_neg();
                    pidx[v.trailing_zeros() as usize] = nl as i32;
                    pmask |= llow[nl];
                    nl += 1;
                }
                x_out.nl = nl;
                x_out.fw.clear();
                x_out.fw.extend_from_slice(&lw.kt[..r_dim]);
                x_out.fw.extend_from_slice(&lv[..nl]);
                x_out.fw.extend_from_slice(&llow[..nl]);
                x_out.kdim = (r_dim - r_d) - nl;
                return Ok(());
            }

            // Multi-word fast law (kf.cw > 0).
            let c = kf.cw;
            let r_dim = kf.rho_x;
            let rc = r_dim * c;
            wcol.clear();
            wcol.resize(rc, 0);
            wkt.resize(rc, 0);
            wpv.resize(rc, 0);
            wpc.resize(rc, 0);
            wv.clear();
            wv.resize(7 * c, 0);
            wdep.resize(r_dim + 1, 0);
            wpcol.resize(r_dim + 1, 0);
            wpidx.resize(65 * c, 0);

            let (tc, rest) = wv.split_at_mut(c);
            let (d0, rest) = rest.split_at_mut(c);
            let (d1, rest) = rest.split_at_mut(c);
            let (lin, rest) = rest.split_at_mut(c);
            let (tv, rest) = rest.split_at_mut(c);
            let (pmk, om) = rest.split_at_mut(c);

            for w in 0..wa {
                let mut y = odd[w];
                while y != 0 {
                    let a = w * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    let t = &kf.tc_b[a * c..(a + 1) * c];
                    let kv = &kf.kc_b[a * c..(a + 1) * c];
                    for u in 0..c {
                        let mut tt = t[u];
                        while tt != 0 {
                            let idx = u * 64 + tt.trailing_zeros() as usize;
                            tt &= tt - 1;
                            let col_r = &mut wcol[idx * c..(idx + 1) * c];
                            for q in 0..c {
                                col_r[q] ^= kv[q];
                            }
                        }
                    }
                    let bm = if d_ref.bb[a] != 0 { !0u64 } else { 0 };
                    for q in 0..c {
                        d1[q] ^= d0[q] & t[q];
                        d0[q] ^= t[q];
                        lin[q] ^= bm & t[q];
                    }
                }
            }
            for x in 0..e.xe.len() {
                if (e.xe[x] & 1) == 0 {
                    continue;
                }
                let t = &e.x_t[x * c..(x + 1) * c];
                let kv = &e.x_k[x * c..(x + 1) * c];
                for u in 0..c {
                    let mut tt = t[u];
                    while tt != 0 {
                        let idx = u * 64 + tt.trailing_zeros() as usize;
                        tt &= tt - 1;
                        let col_r = &mut wcol[idx * c..(idx + 1) * c];
                        for q in 0..c {
                            col_r[q] ^= kv[q];
                        }
                    }
                }
                for q in 0..c {
                    d1[q] ^= d0[q] & t[q];
                    d0[q] ^= t[q];
                }
            }
            let (pidx, sw) = wpidx.split_at_mut(64 * c);
            law_kernelw_dispatch(
                c, r_dim, false, &wcol, d1, lin, tv, tc, pmk, &mut wpv, &mut wpc, pidx, sw,
                &mut wkt, &mut wdep, &mut wpcol, om,
            );
            x_out.fast = true;
            x_out.cw = c;
            x_out.q = vec![0u64; wf + 1];
            d_ref.k_xor_beta_x(kf, om, &mut x_out.q[..wf]);
            x_out.fw.clear();
            x_out.fw.extend_from_slice(&wkt[..rc]);
            x_out.lp.clear();
            let mut nl = 0usize;
            pmk.fill(0);
            for j in r_d..r_dim {
                tc.copy_from_slice(&wkt[j * c..(j + 1) * c]);
                reduce_low_dispatch(tc, None, c, pmk, pidx, &x_out.fw[rc..], None);
                let mut p_opt = None;
                for u in 0..c {
                    if tc[u] != 0 {
                        p_opt = Some(u * 64 + tc[u].trailing_zeros() as usize);
                        break;
                    }
                }
                let Some(p) = p_opt else {
                    continue;
                };
                x_out.fw.extend_from_slice(tc);
                x_out.lp.push(p);
                pidx[p] = nl as i32;
                pmk[p >> 6] |= 1u64 << (p & 63);
                nl += 1;
            }
            x_out.nl = nl;
            x_out.kdim = (r_dim - r_d) - nl;
            Ok(())
        };

        let coords_d = |v: &mut [u64]| -> Option<u64> {
            let mut s_d = 0u64;
            for j in 0..r_d {
                if bit_at(v, d_ref.p_d[j]) {
                    let b = &d_ref.b_dd[j * wd..(j + 1) * wd];
                    for w in 0..wd {
                        v[w] ^= b[w];
                    }
                    s_d |= 1u64 << j;
                }
            }
            (!any_word(&v[..wd])).then_some(s_d)
        };

        let coords_d_w = |v: &mut [u64], z: &mut [u64], cw: usize| -> bool {
            z[..cw].fill(0);
            for j in 0..r_d {
                if bit_at(v, d_ref.p_d[j]) {
                    let b = &d_ref.b_dd[j * wd..(j + 1) * wd];
                    for w in 0..wd {
                        v[w] ^= b[w];
                    }
                    z[j >> 6] |= 1u64 << (j & 63);
                }
            }
            !any_word(&v[..wd])
        };

        let fast_in = |x: &XLaw, v: &mut [u64], kf: &KFast, ow: &mut [u64], zw: &mut [u64]| -> bool {
            if x.cw != 0 {
                let c = x.cw;
                let (z, r) = zw.split_at_mut(c);
                if !coords_d_w(v, z, c) {
                    return false;
                }
                ow[..wo].copy_from_slice(&v[wd..wf]);
                let rd_words = words_for(r_d).min(c);
                for u in 0..rd_words {
                    let mut y = z[u];
                    if u + 1 == rd_words && (r_d & 63) != 0 {
                        y &= (1u64 << (r_d & 63)) - 1;
                    }
                    while y != 0 {
                        let j = u * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        let b = &d_ref.beta_o[j * wo..(j + 1) * wo];
                        for w in 0..wo {
                            ow[w] ^= b[w];
                        }
                    }
                }
                for i in 0..d_ref.rho_l {
                    if bit_at(&ow[..wo], d_ref.p_l[i]) {
                        let b = &d_ref.b_lo[i * wo..(i + 1) * wo];
                        for w in 0..wo {
                            ow[w] ^= b[w];
                        }
                        z[(r_d + i) >> 6] |= 1u64 << ((r_d + i) & 63);
                    }
                }
                for t in 0..kf.nn {
                    if bit_at(&ow[..wo], kf.np[t]) {
                        let nv = &kf.nv[t * wo..(t + 1) * wo];
                        for w in 0..wo {
                            ow[w] ^= nv[w];
                        }
                        z[(d_ref.rho + t) >> 6] |= 1u64 << ((d_ref.rho + t) & 63);
                    }
                }
                if any_word(&ow[..wo]) {
                    return false;
                }
                r[..c].fill(0);
                for u in 0..c {
                    let mut y = z[u];
                    while y != 0 {
                        let idx = u * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        let k = &x.fw[idx * c..(idx + 1) * c];
                        for q in 0..c {
                            r[q] ^= k[q];
                        }
                    }
                }
                return !any_word(&r[..c]);
            }
            let Some(mut z) = coords_d(v) else {
                return false;
            };
            ow[..wo].copy_from_slice(&v[wd..wf]);
            let mut y = z;
            while y != 0 {
                let j = y.trailing_zeros() as usize;
                y &= y - 1;
                let b = &d_ref.beta_o[j * wo..(j + 1) * wo];
                for w in 0..wo {
                    ow[w] ^= b[w];
                }
            }
            for i in 0..d_ref.rho_l {
                if bit_at(&ow[..wo], d_ref.p_l[i]) {
                    let b = &d_ref.b_lo[i * wo..(i + 1) * wo];
                    for w in 0..wo {
                        ow[w] ^= b[w];
                    }
                    z |= 1u64 << (r_d + i);
                }
            }
            for t in 0..kf.nn {
                if bit_at(&ow[..wo], kf.np[t]) {
                    let nv = &kf.nv[t * wo..(t + 1) * wo];
                    for w in 0..wo {
                        ow[w] ^= nv[w];
                    }
                    z |= 1u64 << (d_ref.rho + t);
                }
            }
            if any_word(&ow[..wo]) {
                return false;
            }
            let mut r = 0u64;
            let mut y = z;
            while y != 0 {
                r ^= x.fw[y.trailing_zeros() as usize];
                y &= y - 1;
            }
            r == 0
        };

        let fast_det_in = |x: &XLaw, v: &mut [u64], kf: &KFast, zw: &mut [u64]| -> bool {
            if x.cw != 0 {
                let c = x.cw;
                let (z, r) = zw.split_at_mut(c);
                if !coords_d_w(v, z, c) {
                    return false;
                }
                r[..c].fill(0);
                for u in 0..c {
                    let mut y = z[u];
                    while y != 0 {
                        let idx = u * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        let k = &x.fw[idx * c..(idx + 1) * c];
                        for q in 0..c {
                            r[q] ^= k[q];
                        }
                    }
                }
                let rc = kf.rho_x * c;
                for q in 0..x.nl {
                    if bit_at(&r[..c], x.lp[q]) {
                        let lv = &x.fw[rc + q * c..rc + (q + 1) * c];
                        for u in 0..c {
                            r[u] ^= lv[u];
                        }
                    }
                }
                return !any_word(&r[..c]);
            }
            let Some(s_d) = coords_d(v) else {
                return false;
            };
            let mut r = 0u64;
            let mut y = s_d;
            while y != 0 {
                r ^= x.fw[y.trailing_zeros() as usize];
                y &= y - 1;
            }
            let lv_off = kf.rho_x;
            let llow_off = kf.rho_x + x.nl;
            for q in 0..x.nl {
                let msk = 0u64.wrapping_sub(u64::from((r & x.fw[llow_off + q]) != 0));
                r ^= x.fw[lv_off + q] & msk;
            }
            r == 0
        };

        let in_det_span = |v: &mut [u64], e_d: &[u64], e_p: &[usize]| -> bool {
            for (i, &p) in e_p.iter().enumerate() {
                if bit_at(v, p) {
                    let r = &e_d[i * wd..(i + 1) * wd];
                    for w in 0..wd {
                        v[w] ^= r[w];
                    }
                }
            }
            !any_word(&v[..wd])
        };

        let mut n_out = 0u64;
        let mut n_lossy = 0u64;
        let mut n_coin = 0u64;

        for s in s0..s1 {
            let ls_idx = s - s0;
            let db = &dets[s * nb_d..(s + 1) * nb_d];
            if cx.is_none() && hoff[s + 1] == hoff[s] {
                if let Some((foff, _)) = fired {
                    if foff[s + 1] == foff[s] {
                        let mut acc = 0u8;
                        if nb_d > 0 {
                            for &b in &db[..nb_d - 1] {
                                acc |= b;
                            }
                            acc |= db[nb_d - 1] & blast;
                        }
                        if let Some(o_out) = out.as_deref_mut() {
                            o_out[ls_idx] = if acc != 0 { 0.0 } else { 1.0 };
                        }
                        n_out += u64::from(acc != 0);
                        continue;
                    }
                }
            }
            let hv = canon_view(&hids[hoff[s] as usize..hoff[s + 1] as usize], &mut m.hbuf);
            if nb_d > 0 {
                dw[..wd].fill(0);
                unsafe {
                    std::ptr::copy_nonoverlapping(db.as_ptr(), dw.as_mut_ptr() as *mut u8, nb_d);
                }
                dw[wd - 1] &= dlast;
            }
            m.hkey.resize(3 * wa, 0);
            d_ref.k_key(hv, &mut m.hkey);
            let id = if let Some(existing) = m.index.get(&m.hkey) {
                existing
            } else {
                if m.entries.len() >= d_ref.cap {
                    m.index.clear();
                    m.entries.clear();
                    m.lawidx.clear();
                    m.laws.clear();
                    m.clears += 1;
                }
                let mut ent = KEntry::default();
                d_ref.k_build(&m.hkey, &mut ent, &mut m.ks, true)?;
                let new_id = m.entries.len();
                m.entries.push(ent);
                m.index.insert(&m.hkey, new_id);
                new_id
            };

            d_ref.flips_into(hv, &mut m.fh);
            n_lossy += u64::from(m.entries[id].lossy);
            d_ref.k_frames(&m.entries[id], &m.fh, &dw, &mut m.fobs);
            if m.entries[id].lossy {
                if !m.entries[id].lf_built {
                    if !m.entries[id].same_built {
                        m.acc[..wf].fill(0);
                        d_ref.k_hi_images(&m.hkey, &mut m.acc);
                        for k in 0..o_cnt {
                            m.sg[k] = m.entries[id].rows[k].ts;
                        }
                        d_ref.k_strings(&m.entries[id], &m.sg, &mut m.acc);
                        let mut same = XLaw::default();
                        build_law(
                            &mut m.entries[id],
                            &m.hkey,
                            &mut same,
                            kf_shared,
                            &mut m.fast_laws,
                            &mut ls,
                        )?;
                        for u in 0..wf {
                            same.q[u] ^= m.acc[u];
                        }
                        m.entries[id].same = same;
                        m.entries[id].same_built = true;
                    }
                    let e = &mut m.entries[id];
                    let same_ref = std::mem::take(&mut e.same);
                    d_ref.k_lossy_setup(e, &same_ref, kf_shared);
                    e.same = same_ref;
                }
                d_ref.k_lossy_frames(&m.entries[id], &m.fh, &dw, &mut m.fobs, &mut m.lfu);
            }
            if let Some(cx_out) = cx.as_deref_mut() {
                let e = &m.entries[id];
                for k in 0..o_cnt {
                    let rk = e.rows[k];
                    cx_out.lossy.push(rk.lossy);
                    cx_out.y.push(rk.y);
                    cx_out.frame.push(u8::from(bit_at(&m.fobs, k)));
                    cx_out.axes.extend_from_slice(&e.s[rk.s0 as usize..rk.s1 as usize]);
                    cx_out.piv.extend_from_slice(&e.p[rk.p0 as usize..rk.p1 as usize]);
                    cx_out.axes_off.push(cx_out.axes.len() as i64);
                    cx_out.piv_off.push(cx_out.piv.len() as i64);
                }
            }
            let Some(out_sl) = out.as_deref_mut() else {
                continue;
            };
            let (foff, fids) = fired.unwrap();
            let tv = canon_view(&fids[foff[s] as usize..foff[s + 1] as usize], &mut m.tbuf);
            let same_list = tv == hv;
            if same_list {
                m.row[..wf].copy_from_slice(&m.fh[..wf]);
            } else {
                d_ref.flips_into(tv, &mut m.row);
                d_ref.k_key(tv, &mut m.tkey);
            }

            let is_same_comp = same_list || m.tkey[..3 * wa] == m.hkey[..3 * wa];
            let x_law_ptr: *const XLaw = if is_same_comp {
                if !m.entries[id].same_built {
                    m.acc[..wf].fill(0);
                    d_ref.k_hi_images(&m.hkey, &mut m.acc);
                    for k in 0..o_cnt {
                        m.sg[k] = m.entries[id].rows[k].ts;
                    }
                    d_ref.k_strings(&m.entries[id], &m.sg, &mut m.acc);
                    let mut same = XLaw::default();
                    build_law(
                        &mut m.entries[id],
                        &m.hkey,
                        &mut same,
                        kf_shared,
                        &mut m.fast_laws,
                        &mut ls,
                    )?;
                    for u in 0..wf {
                        same.q[u] ^= m.acc[u];
                    }
                    m.entries[id].same = same;
                    m.entries[id].same_built = true;
                }
                let x_ref = &m.entries[id].same;
                for w in 0..wd {
                    vv[w] = dw[w] ^ m.fh[w] ^ x_ref.q[w];
                }
                let in_sup = if x_ref.fast {
                    fast_det_in(x_ref, &mut vv, kf_shared, &mut zw)
                } else {
                    in_det_span(&mut vv, &x_ref.e_d, &x_ref.e_p)
                };
                n_out += u64::from(!in_sup);
                x_ref as *const XLaw
            } else {
                if !m.entries[id].sup_built {
                    d_ref.k_support(ts0, &mut m.entries[id])?;
                }
                {
                    let e = &m.entries[id];
                    for w in 0..wd {
                        vv[w] = dw[w] ^ m.fh[w] ^ e.g_d[w];
                    }
                    n_out += u64::from(!in_det_span(&mut vv, &e.e_d, &e.e_p));
                    d_ref.k_hi_images(&m.tkey, &mut m.row);
                    for k in 0..o_cnt {
                        let rk = e.rows[k];
                        let mut p = 0u32;
                        let mut t = rk.w0 as usize;
                        while t < rk.w1 as usize {
                            p ^= parity64(m.tkey[2 * wa + e.sw[t] as usize] & e.sw[t + 1]);
                            t += 2;
                        }
                        m.sg[k] = p as u8;
                    }
                    d_ref.k_strings(e, &m.sg, &mut m.row);
                }
                m.lkey[0] = id as u64;
                m.lkey[1..1 + wa].copy_from_slice(&m.tkey[..wa]);
                let lid = if let Some(existing) = m.lawidx.get(&m.lkey) {
                    existing
                } else {
                    if m.laws.len() >= d_ref.cap {
                        m.lawidx.clear();
                        m.laws.clear();
                        m.law_clears += 1;
                    }
                    let mut l = XLaw::default();
                    build_law(
                        &mut m.entries[id],
                        &m.tkey,
                        &mut l,
                        kf_shared,
                        &mut m.fast_laws,
                        &mut ls,
                    )?;
                    let new_lid = m.laws.len();
                    m.laws.push(l);
                    m.lawidx.insert(&m.lkey, new_lid);
                    new_lid
                };
                &m.laws[lid] as *const XLaw
            };

            // SAFETY: x_law_ptr points into m.entries[id].same or m.laws[lid] which is not mutated below.
            let x_law = unsafe { &*x_law_ptr };
            for u in 0..wf {
                m.row[u] ^= x_law.q[u];
            }
            for w in 0..wo {
                m.row[wd + w] ^= m.fobs[w];
            }
            for w in 0..wd {
                m.row[w] ^= dw[w];
            }
            let in_law = if x_law.fast {
                fast_in(x_law, &mut m.row, kf_shared, &mut ow, &mut zw)
            } else {
                for (i, &p) in x_law.piv.iter().enumerate() {
                    if bit_at(&m.row, p) {
                        let ci = &x_law.coins[i * wf..(i + 1) * wf];
                        for u in 0..wf {
                            m.row[u] ^= ci[u];
                        }
                    }
                }
                !any_word(&m.row[..wf])
            };
            out_sl[ls_idx] = if in_law {
                if x_law.kdim != 0 {
                    pow2_neg(x_law.kdim)
                } else {
                    1.0
                }
            } else {
                0.0
            };
            n_coin += u64::from(x_law.kdim > 0);
        }

        Ok((n_out, n_lossy, n_coin))
    }
}

impl XdemSampler {
    /// Optimal correction `K` for a single shot from scratch (SPEC §4.3 steps 1–5).
    pub fn k_optimal(&self, h: &[i32], s_words: &[u64]) -> Result<Vec<KObs>> {
        if self.d.sampler_only {
            return Err(XtimError::InvalidArg(
                "XdemSampler.k_optimal: built in sampler-only mode; construct with XdemSampler::new"
                    .to_string(),
            ));
        }
        for &id in h {
            if id < 0 || id as usize >= self.d.num_lines {
                return Err(XtimError::InvalidArg(format!(
                    "XdemSampler.k_optimal: line id {id} outside [0, num_lines = {})",
                    self.d.num_lines
                )));
            }
        }
        if s_words.len() < self.d.wd {
            return Err(XtimError::InvalidArg(
                "XdemSampler.k_optimal: detector word slice too short".to_string(),
            ));
        }
        let mut buf = Vec::new();
        let hv = canon_view(h, &mut buf);
        let mut key = vec![0u64; 3 * self.d.wa + 1];
        self.d.k_key(hv, &mut key);
        let mut e = KEntry::default();
        let mut x = KScratch::default();
        self.d.k_build(&key, &mut e, &mut x, false)?;
        let mut fh = vec![0u64; self.d.wf + 1];
        self.d.flips_into(hv, &mut fh);
        let mut d = vec![0u64; self.d.wd + 1];
        d[..self.d.wd].copy_from_slice(&s_words[..self.d.wd]);
        if self.d.wd > 0 && (self.d.d & 63) != 0 {
            d[self.d.wd - 1] &= (1u64 << (self.d.d & 63)) - 1;
        }
        let mut fobs = vec![0u64; self.d.wo + 1];
        self.d.k_frames(&e, &fh, &d, &mut fobs);
        if e.lossy {
            let mut xh = XLaw::default();
            let mut ls = LawScratch::default();
            let mut acc = vec![0u64; self.d.wf + 1];
            let mut sg = vec![0u8; self.d.o + 1];
            self.d.k_hi_images(&key, &mut acc);
            for k in 0..self.d.o {
                sg[k] = e.rows[k].ts;
            }
            self.d.k_strings(&e, &sg, &mut acc);
            self.d.k_law_generic(&mut e, &key, &mut xh, &mut ls)?;
            for u in 0..self.d.wf {
                xh.q[u] ^= acc[u];
            }
            self.d.k_lossy_setup(&mut e, &xh, &KFast::default());
            let mut u = vec![0u64; self.d.wf + self.d.wo + 1];
            self.d.k_lossy_frames(&e, &fh, &d, &mut fobs, &mut u);
        }
        let mut out = Vec::with_capacity(self.d.o);
        for k in 0..self.d.o {
            let rk = e.rows[k];
            out.push(KObs {
                lossy: rk.lossy != 0,
                p: e.p[rk.p0 as usize..rk.p1 as usize].to_vec(),
                s: e.s[rk.s0 as usize..rk.s1 as usize].to_vec(),
                y: rk.y,
                frame: u8::from(bit_at(&fobs, k)),
            });
        }
        Ok(out)
    }

    /// Export physical correction (`r2b` or `optimal`) for each shot (SPEC §4.6).
    pub fn correction(
        &mut self,
        shots: usize,
        dets: &[u8],
        hoff: &[i64],
        hids: &[i32],
        corr: Correction,
    ) -> Result<CorrectionOut> {
        if self.d.sampler_only {
            return Err(XtimError::InvalidArg(
                "XdemSampler.correction: built in sampler-only mode; construct with XdemSampler::new"
                    .to_string(),
            ));
        }
        if corr == Correction::None {
            return Err(XtimError::InvalidArg(
                "correction(): nothing to export for \"none\"".to_string(),
            ));
        }
        if corr == Correction::R2b && !self.d.r2b.0 {
            return Err(XtimError::XdemFile(format!(
                "correction(correction=\"r2b\"): the file is not in canonical single-stage form at t_c: {}; pass correction=\"optimal\" or \"none\"",
                self.d.r2b.1
            )));
        }
        let det_need = shots
            .checked_mul(self.d.nb_d)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.correction: dets size overflow".into()))?;
        if dets.len() < det_need {
            return Err(XtimError::InvalidArg(
                "XdemSampler.correction: dets slice too small".to_string(),
            ));
        }
        check_lines_csr("XdemSampler.correction", "hypothesis", shots, hoff, hids, self.d.num_lines)?;
        let mut out = CorrectionOut::default();
        if corr == Correction::Optimal {
            out.axes_off.push(0);
            out.piv_off.push(0);
            self.score_optimal(shots, dets, None, hoff, hids, None, Some(&mut out))?;
            return Ok(out);
        }
        let mut act = vec![LinesAction::None; shots];
        let mut cbits = vec![0u8; shots * self.d.o];
        out.late_off.reserve(shots + 1);
        out.tau_off.reserve(shots + 1);
        out.late_off.push(0);
        out.tau_off.push(0);
        self.score_lines_impl(
            shots,
            dets,
            hoff,
            hids,
            hoff,
            hids,
            Correction::R2b,
            None,
            Some(&mut act),
            Some(&mut cbits),
            Some(&mut out),
            false,
        )?;
        out.c = cbits;
        out.applied = act
            .iter()
            .map(|&a| u8::from(a == LinesAction::Applied))
            .collect();
        Ok(out)
    }
}
