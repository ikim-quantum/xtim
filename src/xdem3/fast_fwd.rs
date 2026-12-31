//! Compact, $\mathbb{F}_2$-contracted forward propagation graph for [`CausalModelV3`],
//! [`CausalShotV3`], and [`QueryV3`] / [`QueryRef`].
//!
//! In a raw `FactoredXdem`, ~93% of forward (`F`) nodes carry no rotation and ~67% have fan-out 1.
//! [`FastFwd`] contracts every non-rotation node with effective fan-out `<= MAX_CONTRACT_OUT`
//! (exact modulo 2 via symmetric difference), fuses single-parent non-entry nodes into their
//! unique parent, canonicalizes merged rotations per `(node, axis)` modulo 4, and packs each
//! surviving node into a single 16-byte [`FNode`] with inline rotation and up to 3 inline
//! children.
//!
//! Because both contraction and single-parent fusion are exact $\mathbb{F}_2$ identities (every
//! kept node's bit value is identical to its original `F` value for every line subset, and every
//! fused child is identically equal to its parent), [`FastFwd`] preserves exact semantics for
//! single-line queries, multi-line compositions, and arbitrary out-of-order mid-shot toggles.

use super::compile::{option_a_table, GateRec};
use super::{xor_reduce, Csr, FactoredXdem, NONE};

/// Maximum effective fan-out for contracting a non-rotation forward node.
const MAX_CONTRACT_OUT: usize = 8;

/// High-bit tag for overflow pointers in `FNode` and `line_f`.
const OVERFLOW_BIT: u32 = 0x8000_0000;

/// Bit-packed 16-byte contracted forward node (4 nodes per 64-byte cache line).
///
/// * `rot`:
///   - `NONE` (`u32::MAX`): no rotations on this node.
///   - bit 31 == 0: single inline rotation `(axis << 2) | e` with `e in {1, 2, 3}`.
///   - bit 31 == 1: overflow index `rot & 0x7FFF_FFFF` into `rot_off` / `rot_pool`.
/// * `c0`, `c1`, `c2`:
///   - `c0 == NONE`: 0 children.
///   - `c0 < OVERFLOW_BIT`: 1..=3 inline children (ascending, `> node_id`), `NONE`-terminated.
///   - `c0 == OVERFLOW_BIT`: overflow children in `fan_pool[c1 as usize..c2 as usize]`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct FNode {
    pub(crate) rot: u32,
    pub(crate) c0: u32,
    pub(crate) c1: u32,
    pub(crate) c2: u32,
}

/// Compact contracted forward propagator built once per model.
#[derive(Clone, Debug, Default)]
pub(crate) struct FastFwd {
    /// Number of contracted forward nodes (`nodes.len()`).
    pub(crate) nf: usize,
    /// Packed 16-byte nodes in topological order (every child `c > u`).
    pub(crate) nodes: Vec<FNode>,
    /// Overflow children for nodes with `>= 4` children (`c0 == OVERFLOW_BIT`).
    pub(crate) fan_pool: Vec<u32>,
    /// Overflow rotation CSR for nodes with `>= 2` distinct canonical `(axis, e)` entries.
    pub(crate) rot_off: Vec<u32>,
    pub(crate) rot_pool: Vec<u32>,
    /// Per-line contracted entry:
    /// - `NONE`: empty (line reaches no rotations).
    /// - `< OVERFLOW_BIT`: single entry node id.
    /// - `>= OVERFLOW_BIT` (and `!= NONE`): row `val & 0x7FFF_FFFF` of `line_f_pool`.
    pub(crate) line_f: Vec<u32>,
    pub(crate) line_f_pool: Csr,
}

/// Canonicalize a slice of `(axis << 2) | e` codes in place: sort by axis, sum `e` mod 4,
/// drop zeros.
fn canonicalize_rots(rots: &mut Vec<u32>) {
    if rots.len() <= 1 {
        if let Some(&c) = rots.first() {
            if c & 3 == 0 {
                rots.clear();
            }
        }
        return;
    }
    rots.sort_unstable_by_key(|&c| c >> 2);
    let mut w = 0usize;
    let mut i = 0usize;
    while i < rots.len() {
        let a = rots[i] >> 2;
        let mut e = rots[i] & 3;
        i += 1;
        while i < rots.len() && (rots[i] >> 2) == a {
            e = (e + (rots[i] & 3)) & 3;
            i += 1;
        }
        if e != 0 {
            rots[w] = (a << 2) | e;
            w += 1;
        }
    }
    rots.truncate(w);
}

impl FastFwd {
    /// Build the contracted forward graph directly from `f` using flat scratch buffers.
    pub(crate) fn build(f: &FactoredXdem) -> Self {
        let orig_nf = f.nf;
        let nl = f.num_lines();
        assert!(f.num_axes() < (1 << 29), "xdem3: too many axes for packed FastFwd");
        if orig_nf == 0 || f.num_rots() == 0 {
            return FastFwd {
                nf: 0,
                nodes: Vec::new(),
                fan_pool: Vec::new(),
                rot_off: vec![0],
                rot_pool: Vec::new(),
                line_f: vec![NONE; nl],
                line_f_pool: Csr::new(),
            };
        }

        // Build forward fan-out and rot_by_ctrl without touching backward network `b_def`.
        let f_fan = super::fanout(&f.f_def);
        let rot_by_ctrl = {
            let mut cnt = vec![0u32; orig_nf + 1];
            for &c in &f.rot_ctrl {
                cnt[c as usize + 1] += 1;
            }
            for i in 0..orig_nf {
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

        // Pass 1 (reverse topological order): contract non-rot nodes with effective out-degree
        // <= MAX_CONTRACT_OUT into a flat arena `ch_pool` (zero per-node Vec allocations).
        // `flags[k]`: bit 0 = reaches a rot (alive), bit 1 = contracted.
        let mut flags = vec![0u8; orig_nf];
        let mut ch_off = vec![0u32; orig_nf];
        let mut ch_len = vec![0u32; orig_nf];
        let mut ch_pool: Vec<u32> = Vec::with_capacity(f_fan.nnz().min(orig_nf * 4));
        let mut tmp: Vec<u32> = Vec::new();
        for k in (0..orig_nf).rev() {
            tmp.clear();
            for &c in f_fan.row(k) {
                let cu = c as usize;
                let fl = flags[cu];
                if fl & 1 == 0 {
                    continue;
                }
                if fl & 2 != 0 {
                    let s = ch_off[cu] as usize;
                    let len = ch_len[cu] as usize;
                    tmp.extend_from_slice(&ch_pool[s..s + len]);
                } else {
                    tmp.push(c);
                }
            }
            xor_reduce(&mut tmp);
            let has_rot = !rot_by_ctrl.row(k).is_empty();
            if !has_rot && tmp.is_empty() {
                continue;
            }
            let mut fl = 1u8;
            if !has_rot && tmp.len() <= MAX_CONTRACT_OUT {
                fl |= 2;
            }
            flags[k] = fl;
            ch_off[k] = ch_pool.len() as u32;
            ch_len[k] = tmp.len() as u32;
            ch_pool.extend_from_slice(&tmp);
        }
        drop(f_fan);

        // Pass 2: remap `f.l_f` through contracted nodes into a flat CSR and mark kept nodes.
        let mut kept = vec![false; orig_nf];
        let mut direct_in = vec![false; orig_nf];
        let mut raw_lf = Csr::with_capacity(nl, f.l_f.nnz());
        for l in 0..nl {
            tmp.clear();
            for &k in f.l_f.row(l) {
                let ku = k as usize;
                let fl = flags[ku];
                if fl & 1 == 0 {
                    continue;
                }
                if fl & 2 != 0 {
                    let s = ch_off[ku] as usize;
                    let len = ch_len[ku] as usize;
                    tmp.extend_from_slice(&ch_pool[s..s + len]);
                } else {
                    tmp.push(k);
                }
            }
            xor_reduce(&mut tmp);
            for &k in &tmp {
                kept[k as usize] = true;
                direct_in[k as usize] = true;
            }
            raw_lf.push_row(&tmp);
        }
        for k in 0..orig_nf {
            if kept[k] {
                debug_assert!(flags[k] & 2 == 0);
                let s = ch_off[k] as usize;
                let len = ch_len[k] as usize;
                for &c in &ch_pool[s..s + len] {
                    kept[c as usize] = true;
                }
            }
        }

        // Pass 3: compact kept nodes into `0..cn` (topological order preserved).
        let mut old_to_c = vec![NONE; orig_nf];
        let mut c_to_old: Vec<u32> = Vec::new();
        for k in 0..orig_nf {
            if kept[k] {
                old_to_c[k] = c_to_old.len() as u32;
                c_to_old.push(k as u32);
            }
        }
        let cn = c_to_old.len();
        let mut c_fan: Vec<Vec<u32>> = Vec::with_capacity(cn);
        let mut c_rots: Vec<Vec<u32>> = Vec::with_capacity(cn);
        let mut in_deg = vec![0u32; cn];
        let mut c_direct = vec![false; cn];
        for (ci, &ok) in c_to_old.iter().enumerate() {
            let ok = ok as usize;
            c_direct[ci] = direct_in[ok];
            let s = ch_off[ok] as usize;
            let len = ch_len[ok] as usize;
            let mut ch = Vec::with_capacity(len);
            for &c in &ch_pool[s..s + len] {
                let cc = old_to_c[c as usize];
                in_deg[cc as usize] += 1;
                ch.push(cc);
            }
            c_fan.push(ch);
            let rrow = rot_by_ctrl.row(ok);
            let mut rv = Vec::with_capacity(rrow.len());
            for &r in rrow {
                let ru = r as usize;
                let e = if f.rot_neg[ru] != 0 { 3u32 } else { 1u32 };
                rv.push((f.rot_axis[ru] << 2) | e);
            }
            c_rots.push(rv);
        }
        // Release large orig_nf-sized scratch before fusion & packing.
        drop(ch_pool);
        drop(ch_off);
        drop(ch_len);
        drop(flags);
        drop(kept);
        drop(direct_in);
        drop(c_to_old);
        drop(rot_by_ctrl);

        // Pass 4: fuse single-parent non-entry nodes bottom-up (exact F_2 identity: F_cu == F_ci).
        let mut fused = vec![false; cn];
        for ci in (0..cn).rev() {
            let mut changed = false;
            tmp.clear();
            for &c in &c_fan[ci] {
                let cu = c as usize;
                if in_deg[cu] == 1 && !c_direct[cu] {
                    fused[cu] = true;
                    changed = true;
                    tmp.extend_from_slice(&c_fan[cu]);
                    let mut moved = std::mem::take(&mut c_rots[cu]);
                    c_rots[ci].append(&mut moved);
                } else {
                    tmp.push(c);
                }
            }
            if changed {
                xor_reduce(&mut tmp);
                c_fan[ci] = tmp.clone();
            }
        }

        // Pass 5: final numbering and 16-byte FNode packing.
        let mut final_id = vec![NONE; cn];
        let mut nf = 0usize;
        for ci in 0..cn {
            if !fused[ci] {
                final_id[ci] = nf as u32;
                nf += 1;
            }
        }
        assert!(nf < OVERFLOW_BIT as usize, "xdem3: too many contracted nodes for FastFwd");

        let mut nodes = Vec::with_capacity(nf);
        let mut fan_pool = Vec::new();
        let mut rot_off = vec![0u32];
        let mut rot_pool = Vec::new();
        for ci in 0..cn {
            if fused[ci] {
                continue;
            }
            canonicalize_rots(&mut c_rots[ci]);
            let rot = match c_rots[ci].len() {
                0 => NONE,
                1 => c_rots[ci][0],
                _ => {
                    let idx = (rot_off.len() - 1) as u32;
                    rot_pool.extend_from_slice(&c_rots[ci]);
                    rot_off.push(rot_pool.len() as u32);
                    OVERFLOW_BIT | idx
                }
            };
            let ch = &c_fan[ci];
            let (c0, c1, c2) = match ch.len() {
                0 => (NONE, NONE, NONE),
                1 => (final_id[ch[0] as usize], NONE, NONE),
                2 => (final_id[ch[0] as usize], final_id[ch[1] as usize], NONE),
                3 => (
                    final_id[ch[0] as usize],
                    final_id[ch[1] as usize],
                    final_id[ch[2] as usize],
                ),
                _ => {
                    let start = fan_pool.len() as u32;
                    for &c in ch {
                        fan_pool.push(final_id[c as usize]);
                    }
                    let end = fan_pool.len() as u32;
                    (OVERFLOW_BIT, start, end)
                }
            };
            nodes.push(FNode { rot, c0, c1, c2 });
        }

        // Pack per-line entries inline (0 or 1 entry directly in `line_f[l]`; >= 2 in `line_f_pool`).
        let mut line_f = vec![NONE; nl];
        let mut line_f_pool = Csr::new();
        for l in 0..nl {
            let row = raw_lf.row(l);
            match row.len() {
                0 => {}
                1 => {
                    let ci = old_to_c[row[0] as usize] as usize;
                    debug_assert!(!fused[ci]);
                    line_f[l] = final_id[ci];
                }
                _ => {
                    let idx = line_f_pool.len() as u32;
                    for &ok in row {
                        let ci = old_to_c[ok as usize] as usize;
                        debug_assert!(!fused[ci]);
                        line_f_pool.idx.push(final_id[ci]);
                    }
                    line_f_pool.close_row();
                    line_f[l] = OVERFLOW_BIT | idx;
                }
            }
        }

        FastFwd { nf, nodes, fan_pool, rot_off, rot_pool, line_f, line_f_pool }
    }

    /// Number of 64-bit words required for a bitmap over contracted forward nodes.
    #[inline(always)]
    pub(crate) fn num_words(&self) -> usize {
        self.nf / 64 + 1
    }

    /// Seed the contracted forward entries of `line` into dirty bitmap `dv`, updating `[lo, hi]`.
    #[inline(always)]
    pub(crate) fn seed_line(&self, line: usize, dv: &mut [u64], lo: &mut usize, hi: &mut usize) {
        let entry = self.line_f[line];
        if entry == NONE {
            return;
        }
        if (entry as i32) >= 0 {
            let w = (entry >> 6) as usize;
            dv[w] ^= 1u64 << (entry & 63);
            if w < *lo {
                *lo = w;
            }
            if w > *hi {
                *hi = w;
            }
        } else {
            let idx = (entry & !OVERFLOW_BIT) as usize;
            for &k in self.line_f_pool.row(idx) {
                let w = (k >> 6) as usize;
                dv[w] ^= 1u64 << (k & 63);
                if w < *lo {
                    *lo = w;
                }
                if w > *hi {
                    *hi = w;
                }
            }
        }
    }

    /// Propagate a fresh (from-zero) dirty bitmap `dv[lo..=hi]` into `(eacc, etouch)` and
    /// optionally record set bits into `node_val` (when `Some`). Every popped node transitions
    /// `0 -> 1` exactly once; `dv[lo..=hi]` is cleared back to zero on return.
    #[inline]
    pub(crate) fn propagate_fresh(
        &self,
        dv: &mut [u64],
        mut node_val: Option<&mut [u64]>,
        lo: usize,
        mut hi: usize,
        eacc: &mut [u8],
        etouch: &mut Vec<u32>,
    ) {
        if lo == usize::MAX {
            return;
        }
        let nodes = &self.nodes;
        let fan_pool = &self.fan_pool;
        let rot_off = &self.rot_off;
        let rot_pool = &self.rot_pool;
        let mut w = lo;
        while w <= hi {
            if dv[w] == 0 {
                w += 1;
                continue;
            }
            let mut seen = 0u64;
            while dv[w] != 0 {
                let x = dv[w];
                dv[w] = x & (x - 1);
                let b = x.trailing_zeros();
                seen |= 1u64 << b;
                let u = w * 64 + b as usize;
                let node = nodes[u];
                let c0 = node.c0;
                if c0 != NONE {
                    if (c0 as i32) >= 0 {
                        let w0 = (c0 >> 6) as usize;
                        dv[w0] ^= 1u64 << (c0 & 63);
                        if w0 > hi {
                            hi = w0;
                        }
                        let c1 = node.c1;
                        if c1 != NONE {
                            let w1 = (c1 >> 6) as usize;
                            dv[w1] ^= 1u64 << (c1 & 63);
                            if w1 > hi {
                                hi = w1;
                            }
                            let c2 = node.c2;
                            if c2 != NONE {
                                let w2 = (c2 >> 6) as usize;
                                dv[w2] ^= 1u64 << (c2 & 63);
                                if w2 > hi {
                                    hi = w2;
                                }
                            }
                        }
                    } else {
                        for &c in &fan_pool[node.c1 as usize..node.c2 as usize] {
                            let cw = (c >> 6) as usize;
                            dv[cw] ^= 1u64 << (c & 63);
                            if cw > hi {
                                hi = cw;
                            }
                        }
                    }
                }
                let rot = node.rot;
                if rot != NONE {
                    if (rot as i32) >= 0 {
                        let a = (rot >> 2) as usize;
                        let prev = eacc[a];
                        if prev == 0 {
                            etouch.push(a as u32);
                        }
                        eacc[a] = 4 | (prev.wrapping_add(rot as u8) & 3);
                    } else {
                        let idx = (rot & !OVERFLOW_BIT) as usize;
                        for &code in &rot_pool[rot_off[idx] as usize..rot_off[idx + 1] as usize] {
                            let a = (code >> 2) as usize;
                            let prev = eacc[a];
                            if prev == 0 {
                                etouch.push(a as u32);
                            }
                            eacc[a] = 4 | (prev.wrapping_add(code as u8) & 3);
                        }
                    }
                }
            }
            if let Some(ref mut nv) = node_val {
                nv[w] = seen;
            }
            w += 1;
        }
    }

    /// Propagate incremental toggles in `dv[lo..=hi]` against existing `node_val`, flipping each
    /// affected node and accumulating exact signed `delta_eta` into `(eacc, etouch)`.
    #[inline]
    pub(crate) fn propagate_toggle(
        &self,
        dv: &mut [u64],
        node_val: &mut [u64],
        lo: usize,
        mut hi: usize,
        eacc: &mut [u8],
        etouch: &mut Vec<u32>,
    ) {
        if lo == usize::MAX {
            return;
        }
        let nodes = &self.nodes;
        let fan_pool = &self.fan_pool;
        let rot_off = &self.rot_off;
        let rot_pool = &self.rot_pool;
        let mut w = lo;
        while w <= hi {
            while dv[w] != 0 {
                let x = dv[w];
                dv[w] = x & (x - 1);
                let b = x.trailing_zeros();
                let bit = 1u64 << b;
                let nv_w = node_val[w] ^ bit;
                node_val[w] = nv_w;
                let on = (nv_w & bit) != 0;
                let u = w * 64 + b as usize;
                let node = nodes[u];
                let c0 = node.c0;
                if c0 != NONE {
                    if (c0 as i32) >= 0 {
                        let w0 = (c0 >> 6) as usize;
                        dv[w0] ^= 1u64 << (c0 & 63);
                        if w0 > hi {
                            hi = w0;
                        }
                        let c1 = node.c1;
                        if c1 != NONE {
                            let w1 = (c1 >> 6) as usize;
                            dv[w1] ^= 1u64 << (c1 & 63);
                            if w1 > hi {
                                hi = w1;
                            }
                            let c2 = node.c2;
                            if c2 != NONE {
                                let w2 = (c2 >> 6) as usize;
                                dv[w2] ^= 1u64 << (c2 & 63);
                                if w2 > hi {
                                    hi = w2;
                                }
                            }
                        }
                    } else {
                        for &c in &fan_pool[node.c1 as usize..node.c2 as usize] {
                            let cw = (c >> 6) as usize;
                            dv[cw] ^= 1u64 << (c & 63);
                            if cw > hi {
                                hi = cw;
                            }
                        }
                    }
                }
                let rot = node.rot;
                if rot != NONE {
                    if (rot as i32) >= 0 {
                        let a = (rot >> 2) as usize;
                        let prev = eacc[a];
                        if prev == 0 {
                            etouch.push(a as u32);
                        }
                        let delta = if on {
                            prev.wrapping_add(rot as u8)
                        } else {
                            prev.wrapping_sub(rot as u8)
                        };
                        eacc[a] = 4 | (delta & 3);
                    } else {
                        let idx = (rot & !OVERFLOW_BIT) as usize;
                        for &code in &rot_pool[rot_off[idx] as usize..rot_off[idx + 1] as usize] {
                            let a = (code >> 2) as usize;
                            let prev = eacc[a];
                            if prev == 0 {
                                etouch.push(a as u32);
                            }
                            let delta = if on {
                                prev.wrapping_add(code as u8)
                            } else {
                                prev.wrapping_sub(code as u8)
                            };
                            eacc[a] = 4 | (delta & 3);
                        }
                    }
                }
            }
            w += 1;
        }
    }

    /// Earliest image column of any axis rotatable from `line` (`NONE` if none).
    pub(crate) fn earliest_rot_col(&self, line: usize, min_col: &[u32], dv: &mut [u64]) -> u32 {
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        self.seed_line(line, dv, &mut lo, &mut hi);
        if lo == usize::MAX {
            return NONE;
        }
        let mut e = NONE;
        let nodes = &self.nodes;
        let fan_pool = &self.fan_pool;
        let rot_off = &self.rot_off;
        let rot_pool = &self.rot_pool;
        let mut w = lo;
        while w <= hi {
            while dv[w] != 0 {
                let x = dv[w];
                dv[w] = x & (x - 1);
                let u = w * 64 + x.trailing_zeros() as usize;
                let node = nodes[u];
                let c0 = node.c0;
                if c0 != NONE {
                    if (c0 as i32) >= 0 {
                        let w0 = (c0 >> 6) as usize;
                        dv[w0] ^= 1u64 << (c0 & 63);
                        if w0 > hi {
                            hi = w0;
                        }
                        let c1 = node.c1;
                        if c1 != NONE {
                            let w1 = (c1 >> 6) as usize;
                            dv[w1] ^= 1u64 << (c1 & 63);
                            if w1 > hi {
                                hi = w1;
                            }
                            let c2 = node.c2;
                            if c2 != NONE {
                                let w2 = (c2 >> 6) as usize;
                                dv[w2] ^= 1u64 << (c2 & 63);
                                if w2 > hi {
                                    hi = w2;
                                }
                            }
                        }
                    } else {
                        for &c in &fan_pool[node.c1 as usize..node.c2 as usize] {
                            let cw = (c >> 6) as usize;
                            dv[cw] ^= 1u64 << (c & 63);
                            if cw > hi {
                                hi = cw;
                            }
                        }
                    }
                }
                let rot = node.rot;
                if rot != NONE {
                    if (rot as i32) >= 0 {
                        e = e.min(min_col[(rot >> 2) as usize]);
                    } else {
                        let idx = (rot & !OVERFLOW_BIT) as usize;
                        for &code in &rot_pool[rot_off[idx] as usize..rot_off[idx + 1] as usize] {
                            e = e.min(min_col[(code >> 2) as usize]);
                        }
                    }
                }
            }
            w += 1;
        }
        e
    }
}

/// Compact record of one long-form `CCZ` gate that can be rewritten on the fly to its 3-rotation
/// Option-A short form during [`FastShort::propagate_short`].
#[derive(Clone, Copy, Debug)]
struct RewGate {
    ax: [u32; 8],
    /// Bit `v` (`1..8`) is `g.neg[v]`.
    neg_mask: u8,
    /// True when all 7 axes `ax[1..8]` are `!= NONE` (short form always available).
    all_ax: bool,
}

/// Canonicalize `(rew_gate_idx << 3) | leg_mask` entries in place: sort by gate id, XOR masks,
/// drop zeros.
fn canonicalize_legs(legs: &mut Vec<u32>) {
    if legs.len() <= 1 {
        if let Some(&c) = legs.first() {
            if c & 7 == 0 {
                legs.clear();
            }
        }
        return;
    }
    legs.sort_unstable_by_key(|&c| c >> 3);
    let mut w = 0usize;
    let mut i = 0usize;
    while i < legs.len() {
        let g = legs[i] >> 3;
        let mut m = legs[i] & 7;
        i += 1;
        while i < legs.len() && (legs[i] >> 3) == g {
            m ^= legs[i] & 7;
            i += 1;
        }
        if m != 0 {
            legs[w] = (g << 3) | m;
            w += 1;
        }
    }
    legs.truncate(w);
}

/// True iff `g` was compiled in 4-rotation long form (`>= 2` distinct reachable legs) and all 7
/// axes `Z^v` (`v in 1..8`) exist in the final model, so subtracting its 4-rotation long form and
/// adding its 3-rotation Option-A short form is an exact operator identity modulo global phase.
fn is_rewritable_ccz(g: &GateRec) -> bool {
    if g.ax[1..8].iter().any(|&a| a == NONE) {
        return false;
    }
    let mut first = NONE;
    for &l in &g.leg {
        if l != NONE {
            if first == NONE {
                first = l;
            } else if l != first {
                return true;
            }
        }
    }
    false
}

/// Lazily-built contracted forward propagator for short-form (3-rotation Option-A) composition.
///
/// * **Pure-`CCZ` direct mode (`direct == true`):** when every non-Clifford gate in the circuit is
///   a `CCZ` and no created axis was dropped by `crot`, contracts strictly to the reachable `CCZ`
///   leg nodes (`~3x` smaller than `FastFwd`, storing each node's leg code inline in `FNode.rot`),
///   then emits only the 3 short-form rotations (or 4 long-form if an axis is absent) per fired
///   gate.
/// * **General delta-rewrite mode (`direct == false`):** handles arbitrary mixed `CCZ`/`T`/`CS`/`CH`
///   circuits and cross-gate `crot` cancellations by accumulating `f.rot_*` and rewriting every
///   fired rewritable long-form `CCZ` gate in place via its exact 3-rot minus 4-rot delta.
#[derive(Clone, Debug, Default)]
pub(crate) struct FastShort {
    direct: bool,
    rew_gates: Vec<RewGate>,
    opt_a: [[i8; 8]; 8],
    pub(crate) nf: usize,
    nodes: Vec<FNode>,
    fan_pool: Vec<u32>,
    rot_off: Vec<u32>,
    rot_pool: Vec<u32>,
    /// Per contracted node in delta mode (`!direct`): `NONE`, single `(rew_gate << 3) | mask`, or
    /// `OVERFLOW_BIT | row` into `leg_pool`. Unused in direct mode (stored inline in `FNode.rot`).
    leg_head: Vec<u32>,
    leg_pool: Csr,
    line_f: Vec<u32>,
    line_f_pool: Csr,
}

impl FastShort {
    pub(crate) fn build(f: &FactoredXdem, gates: &[GateRec], pure_ccz: bool) -> Self {
        if gates.is_empty() || f.nf == 0 {
            return FastShort::default();
        }
        let mut rew_gates: Vec<RewGate> = Vec::new();
        let mut rew_legs: Vec<[u32; 3]> = Vec::new();
        if pure_ccz {
            for g in gates {
                if g.leg.iter().all(|&l| l == NONE) {
                    continue;
                }
                let mut neg_mask = 0u8;
                for v in 1..8usize {
                    if g.neg[v] {
                        neg_mask |= 1u8 << v;
                    }
                }
                let all_ax = g.ax[1..8].iter().all(|&a| a != NONE);
                rew_gates.push(RewGate { ax: g.ax, neg_mask, all_ax });
                rew_legs.push(g.leg);
            }
        } else {
            for g in gates {
                if is_rewritable_ccz(g) {
                    let mut neg_mask = 0u8;
                    for v in 1..8usize {
                        if g.neg[v] {
                            neg_mask |= 1u8 << v;
                        }
                    }
                    rew_gates.push(RewGate { ax: g.ax, neg_mask, all_ax: true });
                    rew_legs.push(g.leg);
                }
            }
        }
        if rew_gates.is_empty() {
            return FastShort::default();
        }
        assert!(rew_gates.len() < (1 << 28), "xdem3: too many CCZ gates for packed FastShort");
        assert!(f.num_axes() < (1 << 29), "xdem3: too many axes for packed FastShort");

        let orig_nf = f.nf;
        let nl = f.num_lines();
        let f_fan = super::fanout(&f.f_def);
        let rot_by_ctrl = if pure_ccz {
            Csr::new()
        } else {
            let mut cnt = vec![0u32; orig_nf + 1];
            for &c in &f.rot_ctrl {
                cnt[c as usize + 1] += 1;
            }
            for i in 0..orig_nf {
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
        let leg_by_node = {
            let mut cnt = vec![0u32; orig_nf + 1];
            let mut total = 0usize;
            for legs in &rew_legs {
                for &k in legs {
                    if k != NONE {
                        cnt[k as usize + 1] += 1;
                        total += 1;
                    }
                }
            }
            for i in 0..orig_nf {
                cnt[i + 1] += cnt[i];
            }
            let off = cnt.clone();
            let mut idx = vec![0u32; total];
            for (gi, legs) in rew_legs.iter().enumerate() {
                for (j, &k) in legs.iter().enumerate() {
                    if k != NONE {
                        let p = &mut cnt[k as usize];
                        idx[*p as usize] = ((gi as u32) << 3) | (1u32 << j);
                        *p += 1;
                    }
                }
            }
            Csr { off, idx }
        };
        drop(rew_legs);

        // Pass 1: contract non-payload nodes (out-deg <= MAX_CONTRACT_OUT).
        let mut flags = vec![0u8; orig_nf];
        let mut ch_off = vec![0u32; orig_nf];
        let mut ch_len = vec![0u32; orig_nf];
        let mut ch_pool: Vec<u32> = Vec::with_capacity(f_fan.nnz().min(orig_nf * 4));
        let mut tmp: Vec<u32> = Vec::new();
        for k in (0..orig_nf).rev() {
            tmp.clear();
            for &c in f_fan.row(k) {
                let cu = c as usize;
                let fl = flags[cu];
                if fl & 1 == 0 {
                    continue;
                }
                if fl & 2 != 0 {
                    let s = ch_off[cu] as usize;
                    let len = ch_len[cu] as usize;
                    tmp.extend_from_slice(&ch_pool[s..s + len]);
                } else {
                    tmp.push(c);
                }
            }
            xor_reduce(&mut tmp);
            let has_payload = (!pure_ccz && !rot_by_ctrl.row(k).is_empty()) || !leg_by_node.row(k).is_empty();
            if !has_payload && tmp.is_empty() {
                continue;
            }
            let mut fl = 1u8;
            if !has_payload && tmp.len() <= MAX_CONTRACT_OUT {
                fl |= 2;
            }
            flags[k] = fl;
            ch_off[k] = ch_pool.len() as u32;
            ch_len[k] = tmp.len() as u32;
            ch_pool.extend_from_slice(&tmp);
        }
        drop(f_fan);

        // Pass 2: remap `f.l_f` and mark kept nodes.
        let mut kept = vec![false; orig_nf];
        let mut direct_in = vec![false; orig_nf];
        let mut raw_lf = Csr::with_capacity(nl, f.l_f.nnz());
        for l in 0..nl {
            tmp.clear();
            for &k in f.l_f.row(l) {
                let ku = k as usize;
                let fl = flags[ku];
                if fl & 1 == 0 {
                    continue;
                }
                if fl & 2 != 0 {
                    let s = ch_off[ku] as usize;
                    let len = ch_len[ku] as usize;
                    tmp.extend_from_slice(&ch_pool[s..s + len]);
                } else {
                    tmp.push(k);
                }
            }
            xor_reduce(&mut tmp);
            for &k in &tmp {
                kept[k as usize] = true;
                direct_in[k as usize] = true;
            }
            raw_lf.push_row(&tmp);
        }
        for k in 0..orig_nf {
            if kept[k] {
                debug_assert!(flags[k] & 2 == 0);
                let s = ch_off[k] as usize;
                let len = ch_len[k] as usize;
                for &c in &ch_pool[s..s + len] {
                    kept[c as usize] = true;
                }
            }
        }

        // Pass 3: compact kept nodes into `0..cn`.
        let mut old_to_c = vec![NONE; orig_nf];
        let mut c_to_old: Vec<u32> = Vec::new();
        for k in 0..orig_nf {
            if kept[k] {
                old_to_c[k] = c_to_old.len() as u32;
                c_to_old.push(k as u32);
            }
        }
        let cn = c_to_old.len();
        let mut c_fan: Vec<Vec<u32>> = Vec::with_capacity(cn);
        let mut c_rots: Vec<Vec<u32>> = if pure_ccz { Vec::new() } else { Vec::with_capacity(cn) };
        let mut c_legs: Vec<Vec<u32>> = Vec::with_capacity(cn);
        let mut in_deg = vec![0u32; cn];
        let mut c_direct = vec![false; cn];
        for (ci, &ok) in c_to_old.iter().enumerate() {
            let ok = ok as usize;
            c_direct[ci] = direct_in[ok];
            let s = ch_off[ok] as usize;
            let len = ch_len[ok] as usize;
            let mut ch = Vec::with_capacity(len);
            for &c in &ch_pool[s..s + len] {
                let cc = old_to_c[c as usize];
                in_deg[cc as usize] += 1;
                ch.push(cc);
            }
            c_fan.push(ch);
            if !pure_ccz {
                let rrow = rot_by_ctrl.row(ok);
                let mut rv = Vec::with_capacity(rrow.len());
                for &r in rrow {
                    let ru = r as usize;
                    let e = if f.rot_neg[ru] != 0 { 3u32 } else { 1u32 };
                    rv.push((f.rot_axis[ru] << 2) | e);
                }
                c_rots.push(rv);
            }
            c_legs.push(leg_by_node.row(ok).to_vec());
        }
        drop(ch_pool);
        drop(ch_off);
        drop(ch_len);
        drop(flags);
        drop(kept);
        drop(direct_in);
        drop(c_to_old);
        drop(rot_by_ctrl);
        drop(leg_by_node);

        // Pass 4: fuse single-parent non-entry nodes bottom-up.
        let mut fused = vec![false; cn];
        for ci in (0..cn).rev() {
            let mut changed = false;
            tmp.clear();
            for &c in &c_fan[ci] {
                let cu = c as usize;
                if in_deg[cu] == 1 && !c_direct[cu] {
                    fused[cu] = true;
                    changed = true;
                    tmp.extend_from_slice(&c_fan[cu]);
                    if !pure_ccz {
                        let mut m_rots = std::mem::take(&mut c_rots[cu]);
                        c_rots[ci].append(&mut m_rots);
                    }
                    let mut m_legs = std::mem::take(&mut c_legs[cu]);
                    c_legs[ci].append(&mut m_legs);
                } else {
                    tmp.push(c);
                }
            }
            if changed {
                xor_reduce(&mut tmp);
                c_fan[ci] = tmp.clone();
            }
        }

        // Pass 5: pack nodes, leg table, and per-line entries.
        let mut final_id = vec![NONE; cn];
        let mut nf = 0usize;
        for ci in 0..cn {
            if !fused[ci] {
                final_id[ci] = nf as u32;
                nf += 1;
            }
        }
        assert!(nf < OVERFLOW_BIT as usize, "xdem3: too many contracted nodes for FastShort");

        let mut nodes = Vec::with_capacity(nf);
        let mut fan_pool = Vec::new();
        let mut rot_off = vec![0u32];
        let mut rot_pool = Vec::new();
        let mut leg_head = if pure_ccz { Vec::new() } else { Vec::with_capacity(nf) };
        let mut leg_pool = Csr::new();
        for ci in 0..cn {
            if fused[ci] {
                continue;
            }
            canonicalize_legs(&mut c_legs[ci]);
            let lh = match c_legs[ci].len() {
                0 => NONE,
                1 => c_legs[ci][0],
                _ => {
                    let idx = leg_pool.len() as u32;
                    leg_pool.push_row(&c_legs[ci]);
                    OVERFLOW_BIT | idx
                }
            };
            let rot = if pure_ccz {
                // Direct mode stores the leg payload inline in `FNode.rot` (1 cache line per node!).
                lh
            } else {
                leg_head.push(lh);
                canonicalize_rots(&mut c_rots[ci]);
                match c_rots[ci].len() {
                    0 => NONE,
                    1 => c_rots[ci][0],
                    _ => {
                        let idx = (rot_off.len() - 1) as u32;
                        rot_pool.extend_from_slice(&c_rots[ci]);
                        rot_off.push(rot_pool.len() as u32);
                        OVERFLOW_BIT | idx
                    }
                }
            };
            let ch = &c_fan[ci];
            let (c0, c1, c2) = match ch.len() {
                0 => (NONE, NONE, NONE),
                1 => (final_id[ch[0] as usize], NONE, NONE),
                2 => (final_id[ch[0] as usize], final_id[ch[1] as usize], NONE),
                3 => (
                    final_id[ch[0] as usize],
                    final_id[ch[1] as usize],
                    final_id[ch[2] as usize],
                ),
                _ => {
                    let start = fan_pool.len() as u32;
                    for &c in ch {
                        fan_pool.push(final_id[c as usize]);
                    }
                    let end = fan_pool.len() as u32;
                    (OVERFLOW_BIT, start, end)
                }
            };
            nodes.push(FNode { rot, c0, c1, c2 });
        }

        let mut line_f = vec![NONE; nl];
        let mut line_f_pool = Csr::new();
        for l in 0..nl {
            let row = raw_lf.row(l);
            match row.len() {
                0 => {}
                1 => {
                    let ci = old_to_c[row[0] as usize] as usize;
                    debug_assert!(!fused[ci]);
                    line_f[l] = final_id[ci];
                }
                _ => {
                    let idx = line_f_pool.len() as u32;
                    for &ok in row {
                        let ci = old_to_c[ok as usize] as usize;
                        debug_assert!(!fused[ci]);
                        line_f_pool.idx.push(final_id[ci]);
                    }
                    line_f_pool.close_row();
                    line_f[l] = OVERFLOW_BIT | idx;
                }
            }
        }

        FastShort {
            direct: pure_ccz,
            rew_gates,
            opt_a: option_a_table(),
            nf,
            nodes,
            fan_pool,
            rot_off,
            rot_pool,
            leg_head,
            leg_pool,
            line_f,
            line_f_pool,
        }
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.rew_gates.is_empty()
    }

    #[inline(always)]
    pub(crate) fn num_words(&self) -> usize {
        self.nf / 64 + 1
    }

    #[inline(always)]
    pub(crate) fn direct_gates(&self) -> Option<usize> {
        self.direct.then_some(self.rew_gates.len())
    }

    #[inline(always)]
    pub(crate) fn num_rew_gates(&self) -> usize {
        self.rew_gates.len()
    }

    /// Direct-mode leg sweep: propagates `dv[lo..=hi]` and accumulates active `(gate, leg_mask)`
    /// patterns into `(gate_pat, gate_touch)` (bits `0..3` hold the XOR of faulted legs; bit `3`
    /// marks membership in `gate_touch`).
    #[inline]
    pub(crate) fn propagate_legs(
        &self,
        dv: &mut [u64],
        lo: usize,
        mut hi: usize,
        gate_pat: &mut [u8],
        gate_touch: &mut Vec<u32>,
    ) {
        debug_assert!(self.direct);
        let nodes = &self.nodes;
        let fan_pool = &self.fan_pool;
        let leg_pool = &self.leg_pool;
        let mut w = lo;
        while w <= hi {
            if dv[w] == 0 {
                w += 1;
                continue;
            }
            while dv[w] != 0 {
                let x = dv[w];
                dv[w] = x & (x - 1);
                let u = w * 64 + x.trailing_zeros() as usize;
                let node = nodes[u];
                let c0 = node.c0;
                if c0 != NONE {
                    if (c0 as i32) >= 0 {
                        let w0 = (c0 >> 6) as usize;
                        dv[w0] ^= 1u64 << (c0 & 63);
                        if w0 > hi {
                            hi = w0;
                        }
                        let c1 = node.c1;
                        if c1 != NONE {
                            let w1 = (c1 >> 6) as usize;
                            dv[w1] ^= 1u64 << (c1 & 63);
                            if w1 > hi {
                                hi = w1;
                            }
                            let c2 = node.c2;
                            if c2 != NONE {
                                let w2 = (c2 >> 6) as usize;
                                dv[w2] ^= 1u64 << (c2 & 63);
                                if w2 > hi {
                                    hi = w2;
                                }
                            }
                        }
                    } else {
                        for &c in &fan_pool[node.c1 as usize..node.c2 as usize] {
                            let cw = (c >> 6) as usize;
                            dv[cw] ^= 1u64 << (c & 63);
                            if cw > hi {
                                hi = cw;
                            }
                        }
                    }
                }
                let lh = node.rot;
                if lh != NONE {
                    if (lh as i32) >= 0 {
                        let gi = (lh >> 3) as usize;
                        let p = &mut gate_pat[gi];
                        if *p == 0 {
                            gate_touch.push(gi as u32);
                        }
                        *p = 8 | ((*p ^ (lh as u8)) & 7);
                    } else {
                        let idx = (lh & !OVERFLOW_BIT) as usize;
                        for &code in leg_pool.row(idx) {
                            let gi = (code >> 3) as usize;
                            let p = &mut gate_pat[gi];
                            if *p == 0 {
                                gate_touch.push(gi as u32);
                            }
                            *p = 8 | ((*p ^ (code as u8)) & 7);
                        }
                    }
                }
            }
            w += 1;
        }
    }

    /// Emit the `(axis, exponent mod 4)` rotations of direct-mode gate `g` under faulted-leg mask
    /// `h` (`0..8`) via `add`.
    #[inline(always)]
    pub(crate) fn gate_eta(&self, g: usize, h: usize, mut add: impl FnMut(u32, u8)) {
        const SHORT_VS: [[u8; 3]; 8] = [
            [0, 0, 0],
            [2, 4, 6], // h = 1
            [1, 4, 5], // h = 2
            [3, 4, 7], // h = 3
            [1, 2, 3], // h = 4
            [2, 5, 7], // h = 5
            [1, 6, 7], // h = 6
            [3, 5, 6], // h = 7
        ];
        const LONG_VS: [[u8; 4]; 8] = [
            [0, 0, 0, 0],
            [1, 3, 5, 7], // h = 1
            [2, 3, 6, 7], // h = 2
            [1, 2, 5, 6], // h = 3
            [4, 5, 6, 7], // h = 4
            [1, 3, 4, 6], // h = 5
            [2, 3, 4, 5], // h = 6
            [1, 2, 4, 7], // h = 7
        ];
        if h == 0 {
            return;
        }
        let rg = &self.rew_gates[g];
        let sv = SHORT_VS[h];
        let use_short = rg.all_ax
            || (rg.ax[sv[0] as usize] != NONE
                && rg.ax[sv[1] as usize] != NONE
                && rg.ax[sv[2] as usize] != NONE);
        if use_short {
            let opt_row = &self.opt_a[h];
            for &vb in &sv {
                let v = vb as usize;
                let s = ((rg.neg_mask >> v) & 1) != 0;
                add(rg.ax[v], if (opt_row[v] < 0) ^ s { 3 } else { 1 });
            }
        } else {
            for &vb in &LONG_VS[h] {
                let v = vb as usize;
                debug_assert_ne!(rg.ax[v], NONE);
                let s = ((rg.neg_mask >> v) & 1) != 0;
                add(rg.ax[v], if ((v.count_ones() & 1) == 0) ^ s { 3 } else { 1 });
            }
        }
    }

    #[inline(always)]
    pub(crate) fn seed_line(&self, line: usize, dv: &mut [u64], lo: &mut usize, hi: &mut usize) {
        let entry = self.line_f[line];
        if entry == NONE {
            return;
        }
        if (entry as i32) >= 0 {
            let w = (entry >> 6) as usize;
            dv[w] ^= 1u64 << (entry & 63);
            if w < *lo {
                *lo = w;
            }
            if w > *hi {
                *hi = w;
            }
        } else {
            let idx = (entry & !OVERFLOW_BIT) as usize;
            for &k in self.line_f_pool.row(idx) {
                let w = (k >> 6) as usize;
                dv[w] ^= 1u64 << (k & 63);
                if w < *lo {
                    *lo = w;
                }
                if w > *hi {
                    *hi = w;
                }
            }
        }
    }

    /// Propagate `dv[lo..=hi]` through the contracted graph and accumulate short-form rotations
    /// into `(eacc, etouch)`.
    #[inline]
    pub(crate) fn propagate_short(
        &self,
        dv: &mut [u64],
        lo: usize,
        mut hi: usize,
        eacc: &mut [u8],
        etouch: &mut Vec<u32>,
        gate_pat: &mut [u8],
        gate_touch: &mut Vec<u32>,
    ) {
        if lo == usize::MAX {
            return;
        }
        if self.direct {
            self.propagate_legs(dv, lo, hi, gate_pat, gate_touch);
            for gi in gate_touch.drain(..) {
                let g = gi as usize;
                let h = (gate_pat[g] & 7) as usize;
                gate_pat[g] = 0;
                if h == 0 {
                    continue;
                }
                self.gate_eta(g, h, |a, delta| {
                    let au = a as usize;
                    let prev = eacc[au];
                    if prev == 0 {
                        etouch.push(a);
                    }
                    eacc[au] = 4 | (prev.wrapping_add(delta) & 3);
                });
            }
            return;
        }
        let nodes = &self.nodes;
        let fan_pool = &self.fan_pool;
        let leg_pool = &self.leg_pool;
        let rot_off = &self.rot_off;
        let rot_pool = &self.rot_pool;
        let leg_head = &self.leg_head;
        let mut w = lo;
        while w <= hi {
            if dv[w] == 0 {
                w += 1;
                continue;
            }
            while dv[w] != 0 {
                let x = dv[w];
                dv[w] = x & (x - 1);
                let u = w * 64 + x.trailing_zeros() as usize;
                let node = nodes[u];
                let c0 = node.c0;
                if c0 != NONE {
                    if (c0 as i32) >= 0 {
                        let w0 = (c0 >> 6) as usize;
                        dv[w0] ^= 1u64 << (c0 & 63);
                        if w0 > hi {
                            hi = w0;
                        }
                        let c1 = node.c1;
                        if c1 != NONE {
                            let w1 = (c1 >> 6) as usize;
                            dv[w1] ^= 1u64 << (c1 & 63);
                            if w1 > hi {
                                hi = w1;
                            }
                            let c2 = node.c2;
                            if c2 != NONE {
                                let w2 = (c2 >> 6) as usize;
                                dv[w2] ^= 1u64 << (c2 & 63);
                                if w2 > hi {
                                    hi = w2;
                                }
                            }
                        }
                    } else {
                        for &c in &fan_pool[node.c1 as usize..node.c2 as usize] {
                            let cw = (c >> 6) as usize;
                            dv[cw] ^= 1u64 << (c & 63);
                            if cw > hi {
                                hi = cw;
                            }
                        }
                    }
                }
                let rot = node.rot;
                if rot != NONE {
                    if (rot as i32) >= 0 {
                        let a = (rot >> 2) as usize;
                        let prev = eacc[a];
                        if prev == 0 {
                            etouch.push(a as u32);
                        }
                        eacc[a] = 4 | (prev.wrapping_add(rot as u8) & 3);
                    } else {
                        let idx = (rot & !OVERFLOW_BIT) as usize;
                        for &code in &rot_pool[rot_off[idx] as usize..rot_off[idx + 1] as usize] {
                            let a = (code >> 2) as usize;
                            let prev = eacc[a];
                            if prev == 0 {
                                etouch.push(a as u32);
                            }
                            eacc[a] = 4 | (prev.wrapping_add(code as u8) & 3);
                        }
                    }
                }
                let lh = leg_head[u];
                if lh != NONE {
                    if (lh as i32) >= 0 {
                        let gi = (lh >> 3) as usize;
                        let p = &mut gate_pat[gi];
                        if *p == 0 {
                            gate_touch.push(gi as u32);
                        }
                        *p = 8 | ((*p ^ (lh as u8)) & 7);
                    } else {
                        let idx = (lh & !OVERFLOW_BIT) as usize;
                        for &code in leg_pool.row(idx) {
                            let gi = (code >> 3) as usize;
                            let p = &mut gate_pat[gi];
                            if *p == 0 {
                                gate_touch.push(gi as u32);
                            }
                            *p = 8 | ((*p ^ (code as u8)) & 7);
                        }
                    }
                }
            }
            w += 1;
        }
        // Rewrite each fired rewritable CCZ gate from 4-rot long form to 3-rot Option-A form.
        for gi in gate_touch.drain(..) {
            let g = gi as usize;
            let h = (gate_pat[g] & 7) as usize;
            gate_pat[g] = 0;
            if h == 0 {
                continue;
            }
            let rg = &self.rew_gates[g];
            let opt_row = &self.opt_a[h];
            for v in 1..8usize {
                let a = rg.ax[v] as usize;
                let s = ((rg.neg_mask >> v) & 1) != 0;
                let delta = if ((v & h).count_ones() & 1) != 0 {
                    // Subtract long-form term emitted into `f.rot_*`.
                    let neg_orig = ((v.count_ones() & 1) == 0) ^ s;
                    if neg_orig { 1u8 } else { 3u8 }
                } else {
                    // Add 3-rotation Option-A short-form term.
                    let neg_short = (opt_row[v] < 0) ^ s;
                    if neg_short { 3u8 } else { 1u8 }
                };
                let prev = eacc[a];
                if prev == 0 {
                    etouch.push(a as u32);
                }
                eacc[a] = 4 | (prev.wrapping_add(delta) & 3);
            }
        }
    }
}
