//! File-only graph-state fast sampler, post-selection span test, and status C-space table.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::bits::{
    alloc_uninit_vec, build_g128_bitsliced128, build_g128_chunks4, build_g128_gather,
    build_g64_bitsliced128, build_g64_chunks4, build_g64_gather, compose_ext_dense,
    gauge_completion, hash_c, highest, law_kernel1, law_kernel128, law_kernel128_rl,
    law_kernel1_rl, law_kernelw, law_kernelw_sparse, parity64, put_row, reduce_low, rows_desc,
    rows_desc128, rref_high, rref_high128, rref_high64, sort_ids, words_for, Bits, BsPair1,
    BsPair2, BsPair3, GaugeSelect, LineBuf, PextPlan,
};
use crate::error::{Result, XtimError};
use crate::rng::{
    block_pos, fast_geom_skip_raw, geom_thresholds, mix, next_word, BLOCK_SHOTS, GAMMA, TAG_COIN,
    TAG_NOISE,
};
use crate::xdem::{
    check_op_member_xor, invisible_residues, late_axes, law_summary, parse_xdem_v1_header,
    parse_xdem_v1_stream, Axis, LawSummary, Rot, XdemFile, XdemStreamSink,
};

pub const DEFAULT_CACHE_CAP: usize = 65536;
const ENT_PAD: usize = 4;

/// Compressed-word post-selection span test: `zero(d)` and `in_span(d)` on a detector mask `M`.
#[derive(Debug, Clone, Default)]
pub struct XdemSpanTest {
    widx: Vec<u32>,
    wmask: Vec<u64>,
    min_words: usize,
    rank: usize,
    basis: Vec<u64>, // rank * words()
    pm: Vec<u64>,
    pext_plans: Vec<PextPlan>,
    pm_off: Vec<u32>,
    pm_red: Vec<u64>,
    pidx_red: Vec<i32>,
    tab: Vec<u64>,
}

impl XdemSpanTest {
    pub fn new(d: usize, flags: &[u8], vecs: &[u64], nvec: usize, stride: usize) -> Self {
        let wd = words_for(d);
        let mut m = vec![0u64; wd];
        let mut bits = 0usize;
        for (det, &fl) in flags.iter().enumerate().take(d) {
            if fl != 0 {
                m[det >> 6] |= 1u64 << (det & 63);
                bits += 1;
            }
        }
        let mut widx = Vec::new();
        let mut wmask = Vec::new();
        for (w, &mw) in m.iter().enumerate() {
            if mw != 0 {
                widx.push(w as u32);
                wmask.push(mw);
            }
        }
        let nw = widx.len();
        if nw == 0 {
            return Self::default();
        }
        let mut rank = 0usize;
        let mut basis = Vec::<u64>::new();
        let mut pk = Vec::<u32>::new();
        let mut pb = Vec::<u64>::new();
        let mut ps = Vec::<u8>::new();
        let mut v = vec![0u64; nw];

        for i in 0..nvec {
            if rank >= bits {
                break;
            }
            let src = &vecs[i * stride..i * stride + stride];
            let mut any = 0u64;
            for k in 0..nw {
                let val = src[widx[k] as usize] & wmask[k];
                v[k] = val;
                any |= val;
            }
            if any == 0 {
                continue;
            }
            for b in 0..rank {
                if (v[pk[b] as usize] & pb[b]) != 0 {
                    let brow = &basis[b * nw..(b + 1) * nw];
                    for k in 0..nw {
                        v[k] ^= brow[k];
                    }
                }
            }
            let mut kk = 0usize;
            while kk < nw && v[kk] == 0 {
                kk += 1;
            }
            if kk == nw {
                continue;
            }
            let bit = v[kk] & v[kk].wrapping_neg();
            for b in 0..rank {
                if (basis[b * nw + kk] & bit) != 0 {
                    let base = b * nw;
                    for k in 0..nw {
                        basis[base + k] ^= v[k];
                    }
                }
            }
            basis.extend_from_slice(&v);
            pk.push(kk as u32);
            pb.push(bit);
            ps.push(bit.trailing_zeros() as u8);
            rank += 1;
        }

        let mut pm = Vec::new();
        let mut pext_plans = Vec::new();
        let mut pm_off = Vec::new();
        let mut tab = Vec::new();
        let mut pm_red = vec![0u64; nw];
        let mut pidx_red = vec![-1i32; nw * 64];
        for b in 0..rank {
            let k = pk[b] as usize;
            let s = ps[b] as usize;
            pm_red[k] |= pb[b];
            pidx_red[k * 64 + s] = b as i32;
        }
        if rank <= 64 && nw <= 4 {
            let mut ord: Vec<usize> = (0..rank).collect();
            ord.sort_unstable_by(|&x, &y| pk[x].cmp(&pk[y]).then_with(|| pb[x].cmp(&pb[y])));
            pm = vec![0u64; nw];
            for b in 0..rank {
                pm[pk[b] as usize] |= pb[b];
            }
            pext_plans = pm.iter().map(|&m| PextPlan::new(m)).collect();
            pm_off = Vec::with_capacity(nw);
            let mut off = 0u32;
            for &m in &pm {
                pm_off.push(off);
                off = (off + m.count_ones()).min(63);
            }
            let ntab = (rank + 7) / 8;
            tab = vec![0u64; ntab * 256 * nw];
            for t in 0..ntab {
                for val in 1..256usize {
                    let j = t * 8 + val.trailing_zeros() as usize;
                    let prev_off = (t * 256 + (val & (val - 1))) * nw;
                    let dst_off = (t * 256 + val) * nw;
                    for k in 0..nw {
                        let bval = if j < rank { basis[ord[j] * nw + k] } else { 0 };
                        tab[dst_off + k] = tab[prev_off + k] ^ bval;
                    }
                }
            }
        }

        let min_words = widx.iter().copied().max().map_or(0, |m| m as usize + 1);
        Self {
            widx,
            wmask,
            min_words,
            rank,
            basis,
            pm,
            pext_plans,
            pm_off,
            pm_red,
            pidx_red,
            tab,
        }
    }

    #[inline(always)]
    pub fn words(&self) -> usize {
        self.widx.len()
    }

    #[inline(always)]
    pub fn word_index(&self) -> &[u32] {
        &self.widx
    }

    #[inline(always)]
    pub fn word_mask(&self) -> &[u64] {
        &self.wmask
    }

    #[inline(always)]
    pub fn rank(&self) -> usize {
        self.rank
    }

    #[inline(always)]
    pub fn selects(&self) -> bool {
        !self.widx.is_empty()
    }

    #[inline(always)]
    pub fn zero(&self, d: &[u64]) -> bool {
        assert!(d.len() >= self.min_words, "XdemSpanTest::zero: slice too short");
        let mut acc = 0u64;
        for k in 0..self.widx.len() {
            // SAFETY: widx[k] < min_words <= d.len()
            acc |= unsafe { *d.get_unchecked(*self.widx.get_unchecked(k) as usize) }
                & unsafe { *self.wmask.get_unchecked(k) };
        }
        acc == 0
    }

    #[inline(always)]
    pub fn in_span(&self, d: &[u64], scratch: &mut [u64]) -> bool {
        assert!(d.len() >= self.min_words, "XdemSpanTest::in_span: slice too short");
        if self.pm.is_empty() {
            assert!(
                scratch.len() >= self.widx.len(),
                "XdemSpanTest::in_span: scratch slice too short"
            );
        }
        if !self.pm.is_empty() {
            return match self.widx.len() {
                1 => span_table::<1>(
                    d,
                    &self.widx,
                    &self.wmask,
                    &self.pext_plans,
                    &self.pm_off,
                    &self.tab,
                ),
                2 => span_table::<2>(
                    d,
                    &self.widx,
                    &self.wmask,
                    &self.pext_plans,
                    &self.pm_off,
                    &self.tab,
                ),
                3 => span_table::<3>(
                    d,
                    &self.widx,
                    &self.wmask,
                    &self.pext_plans,
                    &self.pm_off,
                    &self.tab,
                ),
                _ => span_table::<4>(
                    d,
                    &self.widx,
                    &self.wmask,
                    &self.pext_plans,
                    &self.pm_off,
                    &self.tab,
                ),
            };
        }
        match self.widx.len() {
            1 => span_reduce::<1>(
                d,
                &self.widx,
                &self.wmask,
                1,
                &self.basis,
                &self.pm_red,
                &self.pidx_red,
                scratch,
            ),
            2 => span_reduce::<2>(
                d,
                &self.widx,
                &self.wmask,
                2,
                &self.basis,
                &self.pm_red,
                &self.pidx_red,
                scratch,
            ),
            3 => span_reduce::<3>(
                d,
                &self.widx,
                &self.wmask,
                3,
                &self.basis,
                &self.pm_red,
                &self.pidx_red,
                scratch,
            ),
            4 => span_reduce::<4>(
                d,
                &self.widx,
                &self.wmask,
                4,
                &self.basis,
                &self.pm_red,
                &self.pidx_red,
                scratch,
            ),
            nw => span_reduce::<0>(
                d,
                &self.widx,
                &self.wmask,
                nw,
                &self.basis,
                &self.pm_red,
                &self.pidx_red,
                scratch,
            ),
        }
    }
}

#[inline(always)]
fn span_table<const NW: usize>(
    d: &[u64],
    widx: &[u32],
    wmask: &[u64],
    plans: &[PextPlan],
    pm_off: &[u32],
    tab: &[u64],
) -> bool {
    let mut v = [0u64; NW];
    let mut any = 0u64;
    for k in 0..NW {
        // SAFETY: k < NW == widx.len()
        let x = unsafe { *d.get_unchecked(*widx.get_unchecked(k) as usize) }
            & unsafe { *wmask.get_unchecked(k) };
        v[k] = x;
        any |= x;
    }
    if any == 0 {
        return true;
    }
    let mut sel = 0u64;
    for k in 0..NW {
        let vk = v[k];
        if vk != 0 {
            sel |= unsafe { plans.get_unchecked(k).apply(vk) << *pm_off.get_unchecked(k) };
        }
    }
    let mut t = 0usize;
    while sel != 0 {
        let byte = (sel & 255) as usize;
        if byte != 0 {
            let row = (t * 256 + byte) * NW;
            for k in 0..NW {
                v[k] ^= unsafe { *tab.get_unchecked(row + k) };
            }
        }
        sel >>= 8;
        t += 1;
    }
    let mut acc = 0u64;
    for k in 0..NW {
        acc |= v[k];
    }
    acc == 0
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn span_reduce<const NW: usize>(
    d: &[u64],
    widx: &[u32],
    wmask: &[u64],
    nw_rt: usize,
    basis: &[u64],
    pm_red: &[u64],
    pidx_red: &[i32],
    scratch: &mut [u64],
) -> bool {
    let nw = if NW != 0 { NW } else { nw_rt };
    let mut stack = [0u64; 4];
    let v: &mut [u64] = if NW != 0 {
        &mut stack[..NW]
    } else {
        &mut scratch[..nw]
    };
    let mut any = 0u64;
    for k in 0..nw {
        let vk = unsafe { *d.get_unchecked(*widx.get_unchecked(k) as usize) }
            & unsafe { *wmask.get_unchecked(k) };
        v[k] = vk;
        any |= vk;
    }
    if any == 0 {
        return true;
    }
    // Basis is fully reduced (RREF): pivot bits of v are invariant under subtracting other basis rows,
    // so iterating only set bits of v[k] & pm_red[k] reduces O(rank * nw) to O(popcnt * nw).
    let bptr = basis.as_ptr();
    let pidx_p = pidx_red.as_ptr();
    let vp = v.as_mut_ptr();
    unsafe {
        for k in 0..nw {
            let mut y = *vp.add(k) & *pm_red.get_unchecked(k);
            while y != 0 {
                let bit = y.trailing_zeros() as usize;
                y &= y - 1;
                let b = *pidx_p.add(k * 64 + bit) as usize;
                let row = bptr.add(b * nw);
                for j in 0..nw {
                    *vp.add(j) ^= *row.add(j);
                }
            }
        }
    }
    let mut acc = 0u64;
    for k in 0..nw {
        acc |= v[k];
    }
    acc == 0
}

#[derive(Debug, Clone, Copy, Default)]
pub struct PsCounts {
    pub attempts: u64,
    pub passed: u64,
    pub early: u64,
}

#[derive(Debug, Clone, Default)]
pub struct FiredLines {
    pub off: Vec<i64>,
    pub ids: Vec<i32>,
}

impl FiredLines {
    #[inline]
    pub fn shot(&self, s: usize) -> &[i32] {
        let a = self.off[s] as usize;
        let b = self.off[s + 1] as usize;
        &self.ids[a..b]
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SamplerCounters {
    pub shots: u64,
    pub ext_shots: u64,
    pub coin_shots: u64,
    pub num_cspaces: u64,
    pub thread_slots: u64,
    pub lines_shots: u64,
    pub lines_applied: u64,
    pub lines_withheld: u64,
    pub lines_coin_after: u64,
    pub lines_lossy: u64,
    pub lines_outside: u64,
    pub kmemo_entries: u64,
    pub kmemo_clears: u64,
    pub kmemo_law_clears: u64,
    pub kfast_laws: u64,
}

#[derive(Debug, Clone)]
pub struct SampleOutput {
    pub dets: Vec<u8>,
    pub obs: Vec<u8>,
    pub cspace: Vec<i32>,
    pub det_bytes: usize,
    pub obs_bytes: usize,
    pub fired: Option<FiredLines>,
}

#[derive(Debug, Clone)]
pub struct PsSampleOutput {
    pub dets: Vec<u8>,
    pub obs: Vec<u8>,
    pub cspace: Vec<i32>,
    pub det_bytes: usize,
    pub obs_bytes: usize,
    pub counts: PsCounts,
    pub fired: Option<FiredLines>,
}

#[derive(Clone, Copy)]
pub(crate) struct LineEnt {
    pub(crate) mask: u64,
    pub(crate) word: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Member {
    pub(crate) beg: u32,
    pub(crate) cnt: u32,
    /// 1-based dense chronological index into `ext_xo` (`0` = not extended).
    pub(crate) ext_ord: u32,
}

pub(crate) struct Chain {
    pub(crate) p: f64,
    pub(crate) lp: f64,
    pub(crate) inv_lp: f64,
    pub(crate) w_skip: u64,
    pub(crate) w_zero: u64,
    pub(crate) always: bool,
    pub(crate) mem: Vec<Member>,
    pub(crate) lines: Vec<i32>,
}

/// Immutable compiled tables of `XdemSampler`, shared lock-free across worker threads.
pub(crate) struct SamplerData {
    pub(crate) sampler_only: bool,
    pub(crate) extended: bool,
    pub(crate) d: usize,
    pub(crate) o: usize,
    pub(crate) r: usize,
    pub(crate) m: usize,
    pub(crate) tc: usize,
    pub(crate) axes: Vec<Axis>,
    pub(crate) num_lines: usize,
    pub(crate) num_rotating: usize,
    pub(crate) wd: usize,
    pub(crate) wo: usize,
    pub(crate) wf: usize,
    pub(crate) w: usize,
    pub(crate) nb_d: usize,
    pub(crate) nb_o: usize,
    pub(crate) cap: usize,
    pub(crate) a_cnt: usize,
    pub(crate) wa: usize,
    pub(crate) img: Vec<u64>, // A * WF (internal layout)
    pub(crate) xa_compact: bool,
    pub(crate) xa: Vec<u64>,
    pub(crate) xa_dense_vn: usize,
    pub(crate) xa_e: Vec<u128>,
    pub(crate) xa_t: Vec<u128>,
    pub(crate) xo_of: Vec<u32>,
    pub(crate) ext_xo: Vec<u32>,
    pub(crate) fast1: bool,
    pub(crate) rho: usize,
    pub(crate) rho_l: usize,
    pub(crate) rmask: u64,
    pub(crate) tc_c: Vec<u64>,
    pub(crate) kc_c: Vec<u64>,
    pub(crate) kg_c: Vec<u64>,
    pub(crate) tc_eq_kg: bool,
    pub(crate) fast_tau_via_col: bool,
    pub(crate) tau_mtab: Vec<u64>,
    pub(crate) bb: Vec<u8>,
    pub(crate) btab: Vec<u64>,
    pub(crate) beta_o: Vec<u64>,
    pub(crate) loff: Vec<u64>,
    pub(crate) lent: Vec<LineEnt>,
    pub(crate) chains: Vec<Chain>,
    pub(crate) ext_chains_sorted: bool,
    pub(crate) all_chains_sorted: bool,
    pub(crate) mean_fired: f64,
    pub(crate) mean_ext: f64,
    // Scorer tables
    pub(crate) early_off: Vec<u64>,
    pub(crate) late_off: Vec<u64>,
    pub(crate) tau_full_off: Vec<u64>,
    pub(crate) tau_full: Vec<i32>,
    pub(crate) late_axes: Vec<usize>,
    pub(crate) late_axes_mask: Vec<u64>,
    pub(crate) r2b: (bool, String),
    pub(crate) inv: usize,
    pub(crate) b_dd: Vec<u64>,
    pub(crate) b_lo: Vec<u64>,
    pub(crate) p_d: Vec<usize>,
    pub(crate) p_l: Vec<usize>,
    pub(crate) kl: Vec<u64>,
    pub(crate) kl_of: Vec<u32>,
    // Multi-word fast path
    pub(crate) cw: usize,
    pub(crate) gntab: usize,
    pub(crate) kg_w: Vec<u64>,
    pub(crate) gc_w: Vec<u64>,
    pub(crate) gb_w: Vec<u64>,
    pub(crate) gtab: Vec<u64>,
    pub(crate) gbasis: Vec<u64>,
    pub(crate) creator: Vec<usize>,
    pub(crate) gc_eq_kg: bool,
    pub(crate) fast_dual_m: bool,
    pub(crate) compute_cspace: bool,
    // Native u128 specialization for cw == 2 (65..=128 coords) and general dual r_d / dual m-space
    pub(crate) gc_128: Vec<u128>,
    pub(crate) kg_128: Vec<u128>,
    pub(crate) gb_128: Vec<u128>,
    pub(crate) gc_nib_tab: Vec<u128>,
    pub(crate) tc_nib_tab: Vec<u64>,
    pub(crate) bb_bits: Vec<u64>,
    pub(crate) sj_off: Vec<u32>,
    pub(crate) sj_axes: Vec<u16>,
    pub(crate) ch4_off: Vec<u32>,
    pub(crate) ch4_bits: Vec<[u8; 4]>,
    pub(crate) ch4_m12: Vec<u64>,
    pub(crate) ch4_m34: Vec<u64>,
    pub(crate) ch4_m56: Vec<u64>,
    pub(crate) ch4_m78: Vec<u64>,
    pub(crate) ch4_m9p: Vec<u64>,
    pub(crate) ch4_fix: Vec<[u8; 8]>,
    // 128-shot bit-sliced buildG tables (symmetric cw == 0 / cw == 2 only)
    pub(crate) has_bitsliced: bool,
    pub(crate) bs_min_m_sum: usize,
    pub(crate) bs_sj_off: Vec<u32>,
    pub(crate) bs_sj_ax: Vec<u16>,
    pub(crate) bs_bb_off: Vec<u32>,
    pub(crate) bs_bb_ax: Vec<u16>,
    pub(crate) bs_p1: Vec<BsPair1>,
    pub(crate) bs_p2: Vec<BsPair2>,
    pub(crate) bs_p3: Vec<BsPair3>,
    pub(crate) bs_p4_ij: Vec<[u16; 2]>,
    pub(crate) bs_p4_off: Vec<u32>,
    pub(crate) bs_p4_ax: Vec<u16>,
    pub(crate) bs_row_blk_mask: Vec<u16>,
    pub(crate) gd_64: Vec<u64>,
    pub(crate) gy_128: Vec<u128>,
    pub(crate) gy_w: Vec<u64>,
    pub(crate) ax_dw: usize,
    pub(crate) ax_gd: Vec<u64>,
    pub(crate) ax_gy: Vec<u64>,
    // Status C y-coordinates
    pub(crate) y_w: usize,
    pub(crate) y_pivs: Vec<usize>,
    pub(crate) y_a: Vec<u64>,
    pub(crate) y_e: Vec<u64>,
    pub(crate) y_is_id: bool,
    pub(crate) yntab: usize,
    pub(crate) ytab: Vec<u64>,
}

const CSLOT_EMPTY: u64 = u64::MAX;

#[inline(always)]
fn cslot_pack(h: u64, id: usize) -> u64 {
    (h & 0xFFFF_FFFF_0000_0000) | (id as u32 as u64)
}

/// Cache-line-aligned per-worker scratch state (128B avoids Apple Silicon & x86_64 false sharing).
#[repr(align(128))]
pub(crate) struct ThreadState {
    pub(crate) buf: Vec<u64>,
    pub(crate) ckeys: Vec<u64>,
    pub(crate) ckoff: Vec<usize>,
    pub(crate) cvals: Vec<u64>,
    pub(crate) cvoff: Vec<usize>,
    pub(crate) chash: Vec<u64>,
    pub(crate) cslot: Vec<u64>,
    pub(crate) cmask: usize,
    pub(crate) remap: Vec<i32>,
    pub(crate) stamp: Vec<u32>,
    pub(crate) stamp_ctr: u32,
    pub(crate) first_ids: Vec<usize>,
    pub(crate) shots: u64,
    pub(crate) ext_shots: u64,
    pub(crate) coin_shots: u64,
    pub(crate) plo: LineBuf<u64>,
    pub(crate) phi: LineBuf<u64>,
    pub(crate) pdirty: LineBuf<u64>,
    pub(crate) sgn: LineBuf<u64>,
    pub(crate) odd: LineBuf<i32>,
    pub(crate) ckey: LineBuf<u64>,
    pub(crate) ps_scratch: Vec<u64>,
    pub(crate) ps_early: u64,
    pub(crate) epair: Vec<u64>,
    pub(crate) epos: Vec<u32>,
    pub(crate) exo: Vec<u32>,
    pub(crate) ecum: Vec<u32>,
    pub(crate) fpair: Vec<u64>,
    pub(crate) fpos: Vec<u32>,
    pub(crate) fmulti: Vec<u32>,
    pub(crate) fsort: Vec<i32>,
    pub(crate) fcnt: Vec<u32>,
    pub(crate) fids: Vec<i32>,
    // Law & scorer scratch
    pub(crate) lkt: [u64; 64],
    pub(crate) lnpv: usize,
    pub(crate) lnpv_d: usize,
    pub(crate) ld: Vec<u64>,
    pub(crate) lx: Vec<u64>,
    // Fast-path law memo for score_lines
    pub(crate) mtab: Vec<i32>,
    pub(crate) mmask: usize,
    pub(crate) mkey: Vec<u64>,
    pub(crate) mg: Vec<u64>,
    pub(crate) mkt: Vec<u64>,
    pub(crate) mtmp: Vec<u64>,
    pub(crate) mnpv: Vec<i32>,
    pub(crate) mnpv_d: Vec<i32>,
    pub(crate) mkind: Vec<i8>,
    pub(crate) mko: Vec<usize>,
    pub(crate) mkw: Vec<i32>,
    pub(crate) mhits: u64,
    pub(crate) mmiss: u64,
    pub(crate) mbypass: bool,
    // Cached L-echelon for law_given (avoids O(rho_l^2) Gaussian elimination per shot)
    pub(crate) l_memo_id: i32,
    pub(crate) l_ech_ok: bool,
    pub(crate) l_ech_pmask: u64,
    pub(crate) l_ech_pv: [u64; 64],
    pub(crate) l_ech_pc: [u64; 64],
    pub(crate) l_ech_pidx: [i32; 64],
    pub(crate) m_lech_ok: Vec<u8>,
    pub(crate) m_lech_pmask: Vec<u64>,
    pub(crate) m_lech_off: Vec<usize>,
    pub(crate) m_lech_np: Vec<u8>,
    pub(crate) m_lech_pv: Vec<u64>,
    pub(crate) m_lech_pc: Vec<u64>,
    pub(crate) l_ech_w_valid: bool,
    pub(crate) l_ech_w_has_pc: bool,
    // Multi-word scratch
    pub(crate) mws: LineBuf<u64>,
    pub(crate) mwi: LineBuf<i32>,
    pub(crate) active_kv: LineBuf<u128>,
    pub(crate) active_kv64: LineBuf<u64>,
    // 128-shot bit-sliced buildG scratch (allocated only when d.has_bitsliced)
    pub(crate) bs_plo: LineBuf<u64>,
    pub(crate) bs_phi: LineBuf<u64>,
    pub(crate) bs_p: LineBuf<u128>,
    pub(crate) bs_h: LineBuf<u128>,
    pub(crate) bs_g: LineBuf<u128>,
    pub(crate) bs_col64: LineBuf<u64>,
    pub(crate) bs_col128: LineBuf<u128>,
    pub(crate) bs_shots: Vec<u32>,
    pub(crate) lkt_w: Vec<u64>,
    pub(crate) lrw: Vec<u64>,
    pub(crate) lrp: Vec<i32>,
    pub(crate) lnk: usize,
}

impl ThreadState {
    pub(crate) fn new(d: &SamplerData) -> Self {
        let mut cslot = vec![CSLOT_EMPTY; 64];
        let h0 = hash_c(&[]);
        cslot[(h0 as usize) & 63] = cslot_pack(h0, 0);

        let mut mws = LineBuf::new();
        let mut mwi = LineBuf::new();
        let mut active_kv = LineBuf::new();
        if d.cw == 2 && !d.sj_axes.is_empty() {
            active_kv.resize(d.wa * 64, 0u128);
        }
        let mut active_kv64 = LineBuf::new();
        if d.fast1 && !d.sj_axes.is_empty() {
            active_kv64.resize(d.wa * 64, 0u64);
        }
        let mut bs_plo = LineBuf::new();
        let mut bs_phi = LineBuf::new();
        let mut bs_p = LineBuf::new();
        let mut bs_h = LineBuf::new();
        let mut bs_g = LineBuf::new();
        let mut bs_col64 = LineBuf::new();
        let mut bs_col128 = LineBuf::new();
        let mut bs_shots = Vec::new();
        if d.has_bitsliced {
            let wa_stride = d.wa.max(2 * d.xa_dense_vn);
            let col_stride = d.rho | 1;
            bs_plo = LineBuf::zeroed(128 * wa_stride);
            bs_phi = LineBuf::zeroed(128 * wa_stride);
            bs_p = LineBuf::zeroed(d.wa * 64);
            bs_h = LineBuf::zeroed(d.wa * 64);
            bs_g = LineBuf::zeroed(d.rho * d.rho);
            if d.cw == 0 {
                bs_col64 = LineBuf::zeroed(128 * col_stride);
            } else {
                bs_col128 = LineBuf::zeroed(128 * col_stride);
            }
            bs_shots = Vec::with_capacity(BLOCK_SHOTS);
        }
        let mut lkt_w = Vec::new();
        let mut lrw = Vec::new();
        let mut lrp = Vec::new();
        if d.cw > 0 {
            let r_max = d.rho.max(1);
            mws = LineBuf::zeroed(7 * d.cw + 4 * r_max * d.cw);
            mwi = LineBuf::zeroed(3 * r_max + 65 * d.cw);
            if !d.sampler_only {
                lkt_w = vec![0u64; r_max * d.cw];
                lrw = vec![0u64; (2 * r_max + 6) * d.cw + d.wf + 1];
                lrp = vec![0i32; 64 * d.cw];
            }
        }

        Self {
            buf: Vec::new(),
            ckeys: Vec::new(),
            ckoff: vec![0, 0],
            cvals: Vec::new(),
            cvoff: vec![0, 0],
            chash: vec![h0],
            cslot,
            cmask: 63,
            remap: vec![0],
            stamp: vec![0],
            stamp_ctr: 0,
            first_ids: Vec::new(),
            shots: 0,
            ext_shots: 0,
            coin_shots: 0,
            plo: LineBuf::zeroed((d.wa + 2).max(2 * d.xa_dense_vn)),
            phi: LineBuf::zeroed((d.wa + 2).max(2 * d.xa_dense_vn)),
            pdirty: LineBuf::zeroed((d.wa + 63) / 64 + 1),
            sgn: LineBuf::zeroed(d.wa + 1),
            odd: LineBuf::zeroed(d.a_cnt),
            ckey: LineBuf::new(),
            ps_scratch: Vec::new(),
            ps_early: 0,
            epair: Vec::new(),
            epos: Vec::new(),
            exo: Vec::new(),
            ecum: Vec::new(),
            fpair: Vec::new(),
            fpos: Vec::new(),
            fmulti: Vec::new(),
            fsort: Vec::new(),
            fcnt: Vec::new(),
            fids: Vec::new(),
            lkt: [0u64; 64],
            lnpv: 0,
            lnpv_d: 0,
            ld: Vec::new(),
            lx: Vec::new(),
            mtab: Vec::new(),
            mmask: 0,
            mkey: Vec::new(),
            mg: Vec::new(),
            mkt: Vec::new(),
            mtmp: Vec::new(),
            mnpv: Vec::new(),
            mnpv_d: Vec::new(),
            mkind: Vec::new(),
            mko: Vec::new(),
            mkw: Vec::new(),
            mhits: 0,
            mmiss: 0,
            mbypass: false,
            l_memo_id: -1,
            l_ech_ok: false,
            l_ech_pmask: 0,
            l_ech_pv: [0u64; 64],
            l_ech_pc: [0u64; 64],
            l_ech_pidx: [0i32; 64],
            m_lech_ok: Vec::new(),
            m_lech_pmask: Vec::new(),
            m_lech_off: Vec::new(),
            m_lech_np: Vec::new(),
            m_lech_pv: Vec::new(),
            m_lech_pc: Vec::new(),
            l_ech_w_valid: false,
            l_ech_w_has_pc: false,
            mws,
            mwi,
            active_kv,
            active_kv64,
            bs_plo,
            bs_phi,
            bs_p,
            bs_h,
            bs_g,
            bs_col64,
            bs_col128,
            bs_shots,
            lkt_w,
            lrw,
            lrp,
            lnk: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn local_len(&self) -> usize {
        self.chash.len()
    }

    #[cfg(test)]
    #[inline(always)]
    pub(crate) fn local_val(&self, id: usize, y_is_id: bool) -> &[u64] {
        if y_is_id {
            &self.ckeys[self.ckoff[id]..self.ckoff[id + 1]]
        } else {
            &self.cvals[self.cvoff[id]..self.cvoff[id + 1]]
        }
    }

    pub(crate) fn reset_local_cspace(&mut self) {
        let h0 = hash_c(&[]);
        self.ckeys = Vec::new();
        self.ckoff.clear();
        self.ckoff.push(0);
        self.ckoff.push(0);
        self.cvals = Vec::new();
        self.cvoff.clear();
        self.cvoff.push(0);
        self.cvoff.push(0);
        self.chash.clear();
        self.chash.push(h0);
        if self.cslot.len() == 64 || (self.cslot.len() <= 256 && self.cslot.len().is_power_of_two())
        {
            self.cslot.fill(CSLOT_EMPTY);
            self.cmask = self.cslot.len() - 1;
        } else {
            self.cslot = vec![CSLOT_EMPTY; 64];
            self.cmask = 63;
        }
        self.cslot[(h0 as usize) & self.cmask] = cslot_pack(h0, 0);
        self.remap.clear();
        self.remap.push(0);
        self.stamp.clear();
        self.stamp.push(0);
        if self.ckoff.capacity() > 512 {
            self.ckoff.shrink_to(64);
            self.cvoff.shrink_to(64);
            self.chash.shrink_to(64);
            self.remap.shrink_to(64);
            self.stamp.shrink_to(64);
        }
        self.stamp_ctr = 0;
    }

    #[inline(always)]
    pub(crate) fn local_cspace(&self, key: &[u64], h: u64) -> Option<usize> {
        let mut i = (h as usize) & self.cmask;
        let h_hi = h & 0xFFFF_FFFF_0000_0000;
        let cslot = self.cslot.as_ptr();
        let chash = self.chash.as_ptr();
        let ckoff = self.ckoff.as_ptr();
        let ckeys = self.ckeys.as_ptr();
        let klen = key.len();
        unsafe {
            loop {
                let entry = *cslot.add(i);
                if entry == CSLOT_EMPTY {
                    return None;
                }
                if (entry & 0xFFFF_FFFF_0000_0000) == h_hi {
                    let xu = (entry as u32) as usize;
                    if *chash.add(xu) == h {
                        let a = *ckoff.add(xu);
                        let b = *ckoff.add(xu + 1);
                        if b - a == klen && std::slice::from_raw_parts(ckeys.add(a), klen) == key {
                            return Some(xu);
                        }
                    }
                }
                i = (i + 1) & self.cmask;
            }
        }
    }

    #[inline]
    fn local_grow_slot_if_needed(&mut self, id: usize) {
        if 2 * (id + 1) > self.cslot.len() {
            let new_len = self.cslot.len() * 2;
            let m = new_len - 1;
            let mut ns = vec![CSLOT_EMPTY; new_len];
            for &entry in &self.cslot {
                if entry != CSLOT_EMPTY {
                    let xu = (entry as u32) as usize;
                    let mut j = (self.chash[xu] as usize) & m;
                    while ns[j] != CSLOT_EMPTY {
                        j = (j + 1) & m;
                    }
                    ns[j] = entry;
                }
            }
            self.cslot = ns;
            self.cmask = m;
        }
    }

    /// Insert `self.ckey[..n]` when `y_is_id == true` (zero per-shot heap alloc, zero value copy).
    #[inline]
    pub(crate) fn local_insert_id_from_ckey(&mut self, n: usize, h: u64) -> usize {
        let id = self.chash.len();
        self.local_grow_slot_if_needed(id);
        let mut i = (h as usize) & self.cmask;
        while self.cslot[i] != CSLOT_EMPTY {
            i = (i + 1) & self.cmask;
        }
        self.ckeys.extend_from_slice(&self.ckey[..n]);
        self.ckoff.push(self.ckeys.len());
        self.remap.push(-1);
        self.stamp.push(0);
        self.chash.push(h);
        self.cslot[i] = cslot_pack(h, id);
        id
    }

    /// Finish inserting an entry whose value was already appended to `self.cvals` (`y_is_id == false`).
    #[inline]
    pub(crate) fn local_insert_val_from_ckey(&mut self, n: usize, h: u64) -> usize {
        let id = self.chash.len();
        self.local_grow_slot_if_needed(id);
        let mut i = (h as usize) & self.cmask;
        while self.cslot[i] != CSLOT_EMPTY {
            i = (i + 1) & self.cmask;
        }
        self.ckeys.extend_from_slice(&self.ckey[..n]);
        self.ckoff.push(self.ckeys.len());
        self.cvoff.push(self.cvals.len());
        self.remap.push(-1);
        self.stamp.push(0);
        self.chash.push(h);
        self.cslot[i] = cslot_pack(h, id);
        id
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CEntry {
    pub(crate) off: usize,
    pub(crate) len: u32,
    pub(crate) chunk: u32,
}

/// Memory-accounting probe for the sampler's global & thread-local status-C arena.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CspaceStorage {
    pub entries: usize,
    pub chunks: usize,
    pub stored_words: usize,
    pub entry_words: usize,
    pub capacity_words: usize,
    pub local_words: usize,
}

struct PoolState {
    gen: u64,
    active: usize,
    done: usize,
    shutdown: bool,
    func: Option<fn(*const (), usize)>,
    ctx: usize,
}

/// Reusable scoped worker pool (caller executes worker 0; `nt - 1` background threads stay warm).
pub(crate) struct WorkerPool {
    shared: Arc<(Mutex<PoolState>, Condvar)>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl WorkerPool {
    pub(crate) fn new() -> Self {
        Self {
            shared: Arc::new((
                Mutex::new(PoolState {
                    gen: 0,
                    active: 0,
                    done: 0,
                    shutdown: false,
                    func: None,
                    ctx: 0,
                }),
                Condvar::new(),
            )),
            handles: Vec::new(),
        }
    }

    fn ensure_workers(&mut self, need: usize) {
        while self.handles.len() < need {
            let wid = self.handles.len() + 1;
            let shared = Arc::clone(&self.shared);
            let h = std::thread::spawn(move || {
                let (mu, cv) = &*shared;
                let mut my_gen = 0u64;
                loop {
                    let job = {
                        let mut st = mu.lock().unwrap();
                        while st.gen == my_gen && !st.shutdown {
                            st = cv.wait(st).unwrap();
                        }
                        if st.shutdown {
                            break;
                        }
                        my_gen = st.gen;
                        if wid <= st.active {
                            Some((st.func.unwrap(), st.ctx))
                        } else {
                            None
                        }
                    };
                    if let Some((func, ctx)) = job {
                        func(ctx as *const (), wid);
                        let mut st = mu.lock().unwrap();
                        st.done += 1;
                        if st.done == st.active {
                            cv.notify_all();
                        }
                    }
                }
            });
            self.handles.push(h);
        }
    }

    /// Execute `f(t)` for `t in 0..nt`, running `t = 0` on the calling thread and `1..nt` on warm workers.
    pub(crate) fn execute<F: Fn(usize) + Sync>(&mut self, nt: usize, f: &F) {
        if nt <= 1 {
            f(0);
            return;
        }
        fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), wid: usize) {
            // SAFETY: caller holds `f` alive on stack until all workers report `done == active`.
            let f = unsafe { &*(ctx as *const F) };
            f(wid);
        }
        let workers = nt - 1;
        self.ensure_workers(workers);
        {
            let (mu, cv) = &*self.shared;
            let mut st = mu.lock().unwrap();
            st.func = Some(trampoline::<F>);
            st.ctx = (f as *const F) as usize;
            st.active = workers;
            st.done = 0;
            st.gen = st.gen.wrapping_add(1);
            cv.notify_all();
        }
        // Calling thread participates immediately as worker 0 (zero wakeup latency).
        f(0);
        {
            let (mu, cv) = &*self.shared;
            let mut st = mu.lock().unwrap();
            while st.done < workers {
                st = cv.wait(st).unwrap();
            }
            st.func = None;
            st.ctx = 0;
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        {
            let (mu, cv) = &*self.shared;
            let mut st = mu.lock().unwrap();
            st.shutdown = true;
            cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Fast CPU sampler & scorer for `.xdem` v1 and conventional Stim `.dem` files.
pub struct XdemSampler {
    pub(crate) d: SamplerData,
    pub(crate) ts: Vec<ThreadState>,
    pub(crate) pool: Option<WorkerPool>,
    pub(crate) cchunks: Vec<Vec<u64>>,
    pub(crate) ctail: u32,
    pub(crate) centries: Vec<CEntry>,
    pub(crate) cdim: Vec<usize>,
    pub(crate) cslot: Vec<u64>,
    pub(crate) chash: Vec<u64>,
    pub(crate) cslot_mask: usize,
    pub(crate) shots_total: u64,
    ps_flags: Vec<u8>,
    ps: XdemSpanTest,
    ps_built: bool,
    // Scorer state & counters
    pub(crate) lines_shots: u64,
    pub(crate) lines_applied: u64,
    pub(crate) lines_withheld: u64,
    pub(crate) lines_coin_after: u64,
    pub(crate) lines_outside: u64,
    pub(crate) lines_lossy: u64,
    pub(crate) km: Option<Box<crate::scoring::KMemo>>,
    pub(crate) km_extra: Vec<crate::scoring::KMemo>,
}

impl XdemSampler {
    pub fn from_text(text: &str) -> Result<Self> {
        let f = crate::xdem::parse(text)?;
        Self::new(f, DEFAULT_CACHE_CAP)
    }

    pub fn new(f: XdemFile, cache_cap: usize) -> Result<Self> {
        Self::new_with_mode(f, cache_cap, false)
    }

    /// Construct a leaner `XdemSampler` that skips scorer-only tables (`tau_full`, `kl`,
    /// `early_off`, `late_off`, `late_axes`, `r2b`, `inv`), saving memory and init time when
    /// `score_lines` / `k_optimal` / `correction` are not needed.
    pub fn new_sampler_only(f: XdemFile, cache_cap: usize) -> Result<Self> {
        Self::new_with_mode(f, cache_cap, true)
    }

    /// Stream an `.xdem` v1 file directly from disk into a sampler-only `XdemSampler` without
    /// buffering the full text or intermediate `XdemFile` line arrays in RAM.
    /// Plain Stim `.dem` files automatically fall back to `parse()` + `new_sampler_only()`.
    pub fn from_xdem_file_sampler_only(
        path: impl AsRef<std::path::Path>,
        cache_cap: usize,
    ) -> Result<Self> {
        Self::from_xdem_file_sampler_only_with_threads(path, cache_cap, 0)
    }

    /// Streaming sampler-only loader with explicit worker count (`threads == 0` uses auto).
    pub fn from_xdem_file_sampler_only_with_threads(
        path: impl AsRef<std::path::Path>,
        cache_cap: usize,
        threads: usize,
    ) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path)
            .map_err(|e| XtimError::XdemFile(format!("failed to open {}: {e}", path.display())))?;
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        // Fast parallel dense byte-streaming path for medium/large .xdem v1 files (>= 512 KiB).
        // Bounded raw-byte RAM (~4-8 MiB); falls back cleanly to exact sequential streaming on any
        // non-fast-path construct (plain DEM, repeat blocks, shift_detectors, wa > 16, syntax errors).
        if file_len >= 512 * 1024 {
            if let Some(s) =
                Self::from_xdem_file_parallel_dense(file, file_len, cache_cap, threads)?
            {
                return Ok(s);
            }
            let file2 = std::fs::File::open(path)
                .map_err(|e| XtimError::XdemFile(format!("failed to open {}: {e}", path.display())))?;
            let reader = std::io::BufReader::with_capacity(256 * 1024, file2);
            if let Some(s) = Self::from_xdem_reader_sampler_only_inner(reader, cache_cap)? {
                return Ok(s);
            }
        } else {
            let reader = std::io::BufReader::with_capacity(256 * 1024, file);
            if let Some(s) = Self::from_xdem_reader_sampler_only_inner(reader, cache_cap)? {
                return Ok(s);
            }
        }
        let text = std::fs::read_to_string(path)
            .map_err(|e| XtimError::XdemFile(format!("failed to read {}: {e}", path.display())))?;
        let f = crate::xdem::parse(&text)?;
        drop(text);
        Self::new_sampler_only(f, cache_cap)
    }

    /// Chunked parallel single-pass dense byte loader for `.xdem` v1 files (`wa <= 16`).
    /// Reads batches of `\n`-aligned raw byte chunks (bounded ~4-8 MiB RAM), parses & validates each
    /// chunk in parallel (deduplicating `E` and `tau` directly into `u128` tables and checking
    /// `op_member` via NEON only on newly seen unique `tau` records), and merges chunks in strict file
    /// order so RNG chains, ordinals, and outputs are 100% bit-for-bit identical to `XdemSampler::new`.
    fn from_xdem_file_parallel_dense(
        file: std::fs::File,
        file_len: u64,
        cache_cap: usize,
        max_threads: usize,
    ) -> Result<Option<Self>> {
        use std::io::{BufRead, Read};
        if cache_cap < 1 {
            return Err(XtimError::InvalidArg(
                "XdemSampler: cache_cap must be >= 1".to_string(),
            ));
        }
        let mut reader = std::io::BufReader::with_capacity(256 * 1024, file);
        let Some(hdr) = parse_xdem_v1_header(&mut reader)? else {
            return Ok(None);
        };
        let d = hdr.d;
        let o = hdr.o;
        let r = hdr.r;
        let m = hdr.m;
        let tc = hdr.tc;
        let a_cnt = hdr.axes.len();
        let wa = words_for(a_cnt);
        if wa == 0 || wa > 16 {
            return Ok(None);
        }
        let vn = (wa + 1) / 2;
        let e_u64 = 4 * vn;
        let t_u64 = 2 * vn;
        let wd = words_for(d);
        let wo = words_for(o);
        let wf = wd + wo;
        let pad_o = 64 * wd - d;
        let op_kw = hdr.op_kw;
        let op_member = hdr.op_member;

        struct DenseTable {
            data: Vec<u128>,
            stride_u128: usize,
            stride_u64: usize,
            slots: Vec<i32>,
            hashes: Vec<u64>,
            count: usize,
        }
        impl DenseTable {
            fn new(stride_u128: usize, init_cap: usize) -> Self {
                let mut cap = 64usize;
                while cap < init_cap * 2 {
                    cap <<= 1;
                }
                let mut data = Vec::with_capacity((init_cap + 1) * stride_u128);
                data.resize(stride_u128, 0u128);
                Self {
                    data,
                    stride_u128,
                    stride_u64: stride_u128 * 2,
                    slots: vec![-1i32; cap],
                    hashes: vec![0u64],
                    count: 1,
                }
            }
            #[inline]
            fn intern(&mut self, key: &[u64]) -> Option<(u16, bool)> {
                let h = hash_c(key);
                if 2 * (self.count + 1) > self.slots.len() {
                    let new_len = self.slots.len() * 2;
                    let nm = new_len - 1;
                    let mut ns = vec![-1i32; new_len];
                    for &x in &self.slots {
                        if x >= 0 {
                            let mut j = (self.hashes[x as usize] as usize) & nm;
                            while ns[j] >= 0 {
                                j = (j + 1) & nm;
                            }
                            ns[j] = x;
                        }
                    }
                    self.slots = ns;
                }
                let mask = self.slots.len() - 1;
                let mut i = (h as usize) & mask;
                let data_u64 = unsafe {
                    std::slice::from_raw_parts(
                        self.data.as_ptr() as *const u64,
                        self.data.len() * 2,
                    )
                };
                loop {
                    let x = self.slots[i];
                    if x < 0 {
                        if self.count >= 65536 {
                            return None;
                        }
                        let id = self.count;
                        let old_len = self.data.len();
                        self.data.resize(old_len + self.stride_u128, 0u128);
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (self.data.as_mut_ptr() as *mut u64).add(id * self.stride_u64),
                                self.stride_u64,
                            )
                        };
                        dst.copy_from_slice(key);
                        self.hashes.push(h);
                        self.slots[i] = id as i32;
                        self.count += 1;
                        return Some((id as u16, true));
                    }
                    let xu = x as usize;
                    if self.hashes[xu] == h
                        && &data_u64[xu * self.stride_u64..(xu + 1) * self.stride_u64] == key
                    {
                        return Some((xu as u16, false));
                    }
                    i = (i + 1) & mask;
                }
            }
        }

        // Fast open-addressed u64 -> usize map with 1-entry MRU cache (replaces BTreeMap for chain_of).
        struct ChainMap {
            keys: Vec<u64>,
            vals: Vec<u32>,
            mask: usize,
            used: usize,
            last_k: u64,
            last_v: usize,
            has_last: bool,
        }
        impl ChainMap {
            fn new() -> Self {
                Self {
                    keys: vec![0; 256],
                    vals: vec![u32::MAX; 256],
                    mask: 255,
                    used: 0,
                    last_k: 0,
                    last_v: 0,
                    has_last: false,
                }
            }
            #[inline(always)]
            fn get_or_insert<F: FnOnce() -> usize>(&mut self, pb: u64, make: F) -> usize {
                if self.has_last && self.last_k == pb {
                    return self.last_v;
                }
                let h = pb.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                let mut i = ((h ^ (h >> 32)) as usize) & self.mask;
                loop {
                    let v = self.vals[i];
                    if v == u32::MAX {
                        let idx = make();
                        self.keys[i] = pb;
                        self.vals[i] = idx as u32;
                        self.used += 1;
                        if 2 * self.used > self.vals.len() {
                            let nc = self.vals.len() * 2;
                            let nm = nc - 1;
                            let mut nk = vec![0u64; nc];
                            let mut nv = vec![u32::MAX; nc];
                            for j in 0..self.vals.len() {
                                if self.vals[j] != u32::MAX {
                                    let kj = self.keys[j];
                                    let hj = kj.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                                    let mut s = ((hj ^ (hj >> 32)) as usize) & nm;
                                    while nv[s] != u32::MAX {
                                        s = (s + 1) & nm;
                                    }
                                    nk[s] = kj;
                                    nv[s] = self.vals[j];
                                }
                            }
                            self.keys = nk;
                            self.vals = nv;
                            self.mask = nm;
                        }
                        self.last_k = pb;
                        self.last_v = idx;
                        self.has_last = true;
                        return idx;
                    }
                    if self.keys[i] == pb {
                        let idx = v as usize;
                        self.last_k = pb;
                        self.last_v = idx;
                        self.has_last = true;
                        return idx;
                    }
                    i = (i + 1) & self.mask;
                }
            }
        }

        #[derive(Clone, Copy)]
        struct ChunkLine {
            p: f64,
            flip_cnt: u32,
            e_id: u16,
            t_id: u16,
        }

        struct ChunkOut {
            ok: bool,
            lent: Vec<LineEnt>,
            lines: Vec<ChunkLine>,
            e_tab: DenseTable,
            t_tab: DenseTable,
            rotated: [u64; 16],
            num_rotating: usize,
        }

        #[inline(always)]
        fn parse_u32_canon(b: &[u8]) -> Option<usize> {
            let n = b.len();
            if n == 0 || (n > 1 && b[0] == b'0') {
                return None;
            }
            let mut v = 0u64;
            for &c in b {
                let d = c.wrapping_sub(b'0');
                if d > 9 {
                    return None;
                }
                v = v * 10 + d as u64;
                if v > i32::MAX as u64 {
                    return None;
                }
            }
            Some(v as usize)
        }

        #[inline]
        fn parse_prob_strict(b: &[u8]) -> Option<f64> {
            // Trim ASCII spaces/tabs around the probability argument; reject ',', hex, inf, nan, '_'.
            let mut s = 0usize;
            let mut e = b.len();
            while s < e && (b[s] == b' ' || b[s] == b'\t') {
                s += 1;
            }
            while e > s && (b[e - 1] == b' ' || b[e - 1] == b'\t') {
                e -= 1;
            }
            let t = &b[s..e];
            if t.is_empty() {
                return None;
            }
            for &c in t {
                if !c.is_ascii()
                    || matches!(c, b',' | b'_' | b'x' | b'X' | b'i' | b'I' | b'n' | b'N')
                {
                    return None;
                }
            }
            let st = unsafe { std::str::from_utf8_unchecked(t) };
            let p: f64 = st.parse().ok()?;
            if !(0.0..=1.0).contains(&p) || !p.is_finite() {
                return None;
            }
            Some(p)
        }

        fn parse_chunk(
            chunk: &[u8],
            d: usize,
            o: usize,
            a_cnt: usize,
            pad_o: usize,
            vn: usize,
            op_kw: usize,
            op_member: &[u64],
        ) -> ChunkOut {
            let e_u64 = 4 * vn;
            let t_u64 = 2 * vn;
            let mut out = ChunkOut {
                ok: true,
                lent: Vec::with_capacity(chunk.len() / 64 + 64),
                lines: Vec::with_capacity(chunk.len() / 256 + 64),
                e_tab: DenseTable::new(2 * vn, 512),
                t_tab: DenseTable::new(vn, 512),
                rotated: [0u64; 16],
                num_rotating: 0,
            };
            // 64-slot direct-mapped exact-bytes float cache (avoids >99% of str::parse::<f64> calls).
            let mut p_cache_len = [0u8; 64];
            let mut p_cache_buf = [[0u8; 32]; 64];
            let mut p_cache_val = [0.0f64; 64];

            let mut tgt = Vec::<i32>::with_capacity(16);
            let mut tau_tmp = Vec::<i32>::with_capacity(256);
            let mut op_acc = vec![0u64; op_kw];
            let mut e_buf = [0u64; 32];
            let mut t_buf = [0u64; 16];

            let bytes = chunk;
            let total = bytes.len();
            let mut pos = 0usize;
            while pos < total {
                let start = pos;
                let nl = memchr_nl(&bytes[pos..]).map_or(total, |off| pos + off);
                pos = if nl < total { nl + 1 } else { total };
                let mut end = nl;
                if end > start && bytes[end - 1] == b'\r' {
                    end -= 1;
                }
                let mut b = start;
                while b < end && bytes[b] == b' ' {
                    b += 1;
                }
                if b == end {
                    continue;
                }
                if bytes[b] == b'#' {
                    continue;
                }
                if bytes[b] == b'\t' {
                    out.ok = false;
                    return out;
                }
                let line = &bytes[b..end];
                if line.len() < 7 || &line[..6] != b"error(" {
                    out.ok = false;
                    return out;
                }
                let Some(rp_rel) = line[6..].iter().position(|&c| c == b')') else {
                    out.ok = false;
                    return out;
                };
                let p_bytes = &line[6..6 + rp_rel];
                let p = if p_bytes.len() <= 32 {
                    let mut h = p_bytes.len() as u64;
                    for &c in p_bytes {
                        h = h.wrapping_mul(31).wrapping_add(c as u64);
                    }
                    let slot = (h as usize) & 63;
                    if p_cache_len[slot] as usize == p_bytes.len()
                        && &p_cache_buf[slot][..p_bytes.len()] == p_bytes
                    {
                        p_cache_val[slot]
                    } else {
                        let Some(pv) = parse_prob_strict(p_bytes) else {
                            out.ok = false;
                            return out;
                        };
                        p_cache_len[slot] = p_bytes.len() as u8;
                        p_cache_buf[slot][..p_bytes.len()].copy_from_slice(p_bytes);
                        p_cache_val[slot] = pv;
                        pv
                    }
                } else {
                    let Some(pv) = parse_prob_strict(p_bytes) else {
                        out.ok = false;
                        return out;
                    };
                    pv
                };

                let rest = &line[7 + rp_rel..];
                let rn = rest.len();
                tgt.clear();
                tau_tmp.clear();
                let mut asc = true;
                let mut prev_tgt = -1i32;
                let mut has_e = false;
                let mut has_t = false;
                let mut line_rot = false;
                let mut saw_late = false;

                if rn > 0 {
                    if rest[0] != b' ' || rest[rn - 1] == b' ' {
                        out.ok = false;
                        return out;
                    }
                    let mut idx = 1usize;
                    let mut in_fields = false;
                    let mut cur: i32 = -1;
                    let mut next_field: i32 = 0;
                    let mut cnt = 0usize;
                    let mut prev_ax: i64 = -1;

                    while idx < rn {
                        let t0 = idx;
                        while idx < rn && rest[idx] != b' ' {
                            let c = rest[idx];
                            if c == b'\t' || c == b'#' {
                                out.ok = false;
                                return out;
                            }
                            idx += 1;
                        }
                        if idx == t0 {
                            // Double space violates canonical_spacing.
                            out.ok = false;
                            return out;
                        }
                        let tok = &rest[t0..idx];
                        if idx < rn {
                            idx += 1; // consume single space
                        }
                        let b0 = tok[0];
                        let kw_opt = match b0 {
                            b'x' if tok.len() == 1 => Some(0i32),
                            b'r' if tok == b"rot" => Some(1i32),
                            b'l' if tok == b"late" => Some(2i32),
                            _ => None,
                        };
                        if !in_fields {
                            if let Some(kw) = kw_opt {
                                // Validate no tabs/double-spaces in prefix error(p) too.
                                for &c in p_bytes {
                                    if c == b'\t' {
                                        out.ok = false;
                                        return out;
                                    }
                                }
                                in_fields = true;
                                cur = kw;
                                next_field = kw + 1;
                                cnt = 0;
                                prev_ax = -1;
                                continue;
                            }
                            if tok.len() < 2 {
                                out.ok = false;
                                return out;
                            }
                            let col = match b0 {
                                b'D' | b'd' => {
                                    let Some(j) = parse_u32_canon(&tok[1..]) else {
                                        out.ok = false;
                                        return out;
                                    };
                                    if j >= d {
                                        out.ok = false;
                                        return out;
                                    }
                                    j as i32
                                }
                                b'L' | b'l' => {
                                    let Some(j) = parse_u32_canon(&tok[1..]) else {
                                        out.ok = false;
                                        return out;
                                    };
                                    if j >= o {
                                        out.ok = false;
                                        return out;
                                    }
                                    (d + j) as i32
                                }
                                _ => {
                                    out.ok = false;
                                    return out;
                                }
                            };
                            if col <= prev_tgt {
                                asc = false;
                            }
                            prev_tgt = col;
                            tgt.push(col);
                            continue;
                        }

                        if let Some(kw) = kw_opt {
                            if cur >= 0 && cnt == 0 {
                                out.ok = false;
                                return out;
                            }
                            if kw < next_field {
                                out.ok = false;
                                return out;
                            }
                            cur = kw;
                            next_field = kw + 1;
                            cnt = 0;
                            prev_ax = -1;
                            continue;
                        }

                        if cur == 0 {
                            if tok.len() < 2 || b0 != b'Q' {
                                out.ok = false;
                                return out;
                            }
                            let Some(a) = parse_u32_canon(&tok[1..]) else {
                                out.ok = false;
                                return out;
                            };
                            if a >= a_cnt || a as i64 <= prev_ax {
                                out.ok = false;
                                return out;
                            }
                            prev_ax = a as i64;
                            cnt += 1;
                            if !has_t {
                                t_buf[..t_u64].fill(0);
                                has_t = true;
                            }
                            t_buf[a >> 6] |= 1u64 << (a & 63);
                            if op_kw > 0 {
                                tau_tmp.push(a as i32);
                            }
                        } else {
                            if tok.len() < 3 || (b0 != b'+' && b0 != b'-') || tok[1] != b'Q' {
                                out.ok = false;
                                return out;
                            }
                            let Some(a) = parse_u32_canon(&tok[2..]) else {
                                out.ok = false;
                                return out;
                            };
                            if a >= a_cnt || a as i64 <= prev_ax {
                                out.ok = false;
                                return out;
                            }
                            prev_ax = a as i64;
                            cnt += 1;
                            line_rot = true;
                            let w = a >> 6;
                            let bit = 1u64 << (a & 63);
                            out.rotated[w] |= bit;
                            if !has_e {
                                e_buf[..e_u64].fill(0);
                                has_e = true;
                            }
                            if cur == 1 {
                                e_buf[w] |= bit;
                                if b0 == b'-' {
                                    e_buf[2 * vn + w] |= bit;
                                }
                            } else {
                                saw_late = true;
                                let old0 = e_buf[w] & bit;
                                let add1 = if b0 == b'-' { bit } else { 0u64 };
                                e_buf[w] ^= bit;
                                e_buf[2 * vn + w] ^= add1 ^ old0;
                            }
                        }
                    }
                    if in_fields && cur >= 0 && cnt == 0 {
                        out.ok = false;
                        return out;
                    }
                }

                if line_rot {
                    out.num_rotating += 1;
                }
                if saw_late && has_e {
                    has_e = e_buf[..e_u64].iter().any(|&x| x != 0);
                }

                let t_id = if has_t {
                    let Some((tid, is_new)) = out.t_tab.intern(&t_buf[..t_u64]) else {
                        out.ok = false;
                        return out;
                    };
                    if is_new && op_kw > 0 {
                        if check_op_member_xor(&tau_tmp, op_member, op_kw, &mut op_acc).is_some() {
                            out.ok = false;
                            return out;
                        }
                    }
                    tid
                } else {
                    0u16
                };
                let e_id = if has_e {
                    let Some((eid, _)) = out.e_tab.intern(&e_buf[..e_u64]) else {
                        out.ok = false;
                        return out;
                    };
                    eid
                } else {
                    0u16
                };

                // Encode flips into chunk `lent`.
                let first_l = out.lent.len();
                if asc {
                    for &col in &tgt {
                        let j = col as usize;
                        let k = if j < d { j } else { j + pad_o };
                        let kw = (k >> 6) as u64;
                        let km = 1u64 << (k & 63);
                        if out.lent.len() > first_l && out.lent.last().unwrap().word == kw {
                            out.lent.last_mut().unwrap().mask ^= km;
                        } else {
                            out.lent.push(LineEnt { mask: km, word: kw });
                        }
                    }
                } else {
                    tgt.sort_unstable();
                    let mut ti = 0usize;
                    while ti < tgt.len() {
                        let mut tj = ti + 1;
                        while tj < tgt.len() && tgt[tj] == tgt[ti] {
                            tj += 1;
                        }
                        if ((tj - ti) & 1) != 0 {
                            let j = tgt[ti] as usize;
                            let k = if j < d { j } else { j + pad_o };
                            let kw = (k >> 6) as u64;
                            let km = 1u64 << (k & 63);
                            if out.lent.len() > first_l && out.lent.last().unwrap().word == kw {
                                out.lent.last_mut().unwrap().mask ^= km;
                            } else {
                                out.lent.push(LineEnt { mask: km, word: kw });
                            }
                        }
                        ti = tj;
                    }
                }
                let flip_cnt = (out.lent.len() - first_l) as u32;
                out.lines.push(ChunkLine {
                    p,
                    flip_cnt,
                    e_id,
                    t_id,
                });
            }
            out
        }

        #[inline(always)]
        fn memchr_nl(s: &[u8]) -> Option<usize> {
            s.iter().position(|&b| b == b'\n')
        }

        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let n_workers = if max_threads > 0 {
            max_threads.min(avail).clamp(1, 8)
        } else {
            avail.clamp(1, 8)
        };
        let chunk_target = (((file_len as usize) + n_workers - 1) / n_workers)
            .clamp(64 * 1024, 1024 * 1024);
        let mut chunk_bufs: Vec<Vec<u8>> = (0..n_workers)
            .map(|_| Vec::with_capacity(chunk_target + 4096))
            .collect();

        let mut g_e = DenseTable::new(2 * vn, 1024);
        let mut g_t = DenseTable::new(vn, 1024);
        let mut global_rotated = [0u64; 16];
        let mut num_lines = 0usize;
        let mut num_rotating = 0usize;
        let mut lent: Vec<LineEnt> = Vec::with_capacity((file_len as usize / 256).min(1 << 22));
        let mut loff: Vec<u64> = vec![0u64];
        let mut xo_of: Vec<u32> = Vec::new();
        let mut ext_xo: Vec<u32> = vec![0u32];
        let mut chain_map = ChainMap::new();
        let mut chains: Vec<Chain> = Vec::new();
        let mut line_p: Vec<f64> = Vec::new();
        let mut mean_fired = 0.0f64;
        let mut mean_ext = 0.0f64;

        let mut pending_first = hdr.first_body_line;
        let mut eof = false;
        let mut e_map = Vec::<u16>::new();
        let mut t_map = Vec::<u16>::new();
        let mut pool = if n_workers > 1 {
            Some(WorkerPool::new())
        } else {
            None
        };
        let mut results: Vec<Option<ChunkOut>> = (0..n_workers).map(|_| None).collect();

        while !eof {
            let mut n_batch = 0usize;
            for w in 0..n_workers {
                let buf = &mut chunk_bufs[w];
                buf.clear();
                if !pending_first.is_empty() {
                    buf.extend_from_slice(&pending_first);
                    pending_first.clear();
                }
                let rem_want = chunk_target.saturating_sub(buf.len());
                if rem_want > 0 {
                    let prev_len = buf.len();
                    let got = reader
                        .by_ref()
                        .take(rem_want as u64)
                        .read_to_end(buf)
                        .map_err(|e| XtimError::XdemFile(e.to_string()))?;
                    if got < rem_want {
                        eof = true;
                    } else if buf.len() > prev_len && *buf.last().unwrap() != b'\n' {
                        let tail = reader
                            .read_until(b'\n', buf)
                            .map_err(|e| XtimError::XdemFile(e.to_string()))?;
                        if tail == 0 {
                            eof = true;
                        }
                    }
                }
                if !buf.is_empty() {
                    n_batch += 1;
                }
                if eof {
                    break;
                }
            }
            if n_batch == 0 {
                break;
            }

            let op_mem_ref = op_member.as_slice();
            if n_batch == 1 {
                results[0] = Some(parse_chunk(
                    &chunk_bufs[0],
                    d,
                    o,
                    a_cnt,
                    pad_o,
                    vn,
                    op_kw,
                    op_mem_ref,
                ));
            } else if let Some(ref mut p) = pool {
                let bufs_slice = &chunk_bufs[..n_batch];
                let res_ptr = results.as_mut_ptr() as usize;
                p.execute(n_batch, &|w| {
                    let co = parse_chunk(
                        &bufs_slice[w],
                        d,
                        o,
                        a_cnt,
                        pad_o,
                        vn,
                        op_kw,
                        op_mem_ref,
                    );
                    // SAFETY: each worker `w in 0..n_batch` writes exclusively to `results[w]`.
                    unsafe {
                        *(res_ptr as *mut Option<ChunkOut>).add(w) = Some(co);
                    }
                });
            }

            for slot in &mut results[..n_batch] {
                let res = slot.take().unwrap();
                if !res.ok {
                    return Ok(None);
                }
                if num_lines + res.lines.len() >= i32::MAX as usize {
                    return Err(XtimError::XdemFile(
                        "xdem: error lines exceed the sampler's limit of 2^31 - 1 lines".to_string(),
                    ));
                }
                if lent.len() + res.lent.len() > u32::MAX as usize {
                    return Err(XtimError::XdemFile(
                        "xdem: flip entries exceed 2^32 - 1 entries".to_string(),
                    ));
                }
                e_map.clear();
                e_map.push(0u16);
                let e_src_u64 = unsafe {
                    std::slice::from_raw_parts(
                        res.e_tab.data.as_ptr() as *const u64,
                        res.e_tab.data.len() * 2,
                    )
                };
                for id in 1..res.e_tab.count {
                    let Some((gid, _)) = g_e.intern(&e_src_u64[id * e_u64..(id + 1) * e_u64]) else {
                        return Ok(None);
                    };
                    e_map.push(gid);
                }
                t_map.clear();
                t_map.push(0u16);
                let t_src_u64 = unsafe {
                    std::slice::from_raw_parts(
                        res.t_tab.data.as_ptr() as *const u64,
                        res.t_tab.data.len() * 2,
                    )
                };
                for id in 1..res.t_tab.count {
                    let Some((gid, _)) = g_t.intern(&t_src_u64[id * t_u64..(id + 1) * t_u64]) else {
                        return Ok(None);
                    };
                    t_map.push(gid);
                }
                if g_e.data.len() + g_t.data.len() > 1_000_000 {
                    return Ok(None);
                }

                for w in 0..wa {
                    global_rotated[w] |= res.rotated[w];
                }
                num_rotating += res.num_rotating;

                let mut lent_cursor = lent.len();
                lent.extend_from_slice(&res.lent);
                loff.reserve(res.lines.len());
                xo_of.reserve(res.lines.len());
                line_p.reserve(res.lines.len());

                for cl in &res.lines {
                    let line_idx = num_lines;
                    num_lines += 1;
                    let ge = e_map[cl.e_id as usize];
                    let gt = t_map[cl.t_id as usize];
                    let pk = ((gt as u32) << 16) | (ge as u32);
                    let ord = if pk != 0 {
                        let ord = ext_xo.len() as u32;
                        ext_xo.push(pk);
                        ord
                    } else {
                        0u32
                    };
                    xo_of.push(pk);
                    line_p.push(cl.p);
                    let beg = lent_cursor as u32;
                    lent_cursor += cl.flip_cnt as usize;
                    loff.push(lent_cursor as u64);

                    if cl.p != 0.0 {
                        mean_fired += cl.p;
                        if pk != 0 {
                            mean_ext += cl.p;
                        }
                        let pb = cl.p.to_bits();
                        let c = chain_map.get_or_insert(pb, || {
                            let idx = chains.len();
                            let always = cl.p == 1.0;
                            let lp = if always { 0.0 } else { (-cl.p).ln_1p() };
                            chains.push(Chain {
                                p: cl.p,
                                lp,
                                inv_lp: if always { 0.0 } else { 1.0 / lp },
                                w_skip: 0,
                                w_zero: 1u64 << 53,
                                always,
                                mem: Vec::new(),
                                lines: Vec::new(),
                            });
                            idx
                        });
                        chains[c].mem.push(Member {
                            beg,
                            cnt: cl.flip_cnt,
                            ext_ord: ord,
                        });
                        chains[c].lines.push(line_idx as i32);
                    }
                }
            }
        }
        drop(chunk_bufs);
        drop(op_member);

        if tc > num_lines {
            return Ok(None);
        }

        // Check if any declared axis was never rotated; if so, mask unrotated bits out of g_t in O(g_t.count).
        let mut any_unrot = false;
        for a in 0..a_cnt {
            if ((global_rotated[a >> 6] >> (a & 63)) & 1) == 0 {
                any_unrot = true;
                break;
            }
        }
        if any_unrot {
            let mut g_t2 = DenseTable::new(vn, g_t.count.max(64));
            let mut remap_t = Vec::with_capacity(g_t.count);
            remap_t.push(0u16);
            let old_u64 = unsafe {
                std::slice::from_raw_parts(g_t.data.as_ptr() as *const u64, g_t.data.len() * 2)
            };
            let mut masked = [0u64; 16];
            for id in 1..g_t.count {
                masked[..t_u64].fill(0);
                let mut nz = 0u64;
                for w in 0..wa {
                    let v = old_u64[id * t_u64 + w] & global_rotated[w];
                    masked[w] = v;
                    nz |= v;
                }
                if nz == 0 {
                    remap_t.push(0u16);
                } else {
                    let Some((nid, _)) = g_t2.intern(&masked[..t_u64]) else {
                        return Ok(None);
                    };
                    remap_t.push(nid);
                }
            }
            g_t = g_t2;
            ext_xo.clear();
            ext_xo.push(0u32);
            let mut ext_ord_of = vec![0u32; num_lines];
            mean_ext = 0.0;
            for i in 0..num_lines {
                let pk = xo_of[i];
                if pk == 0 {
                    continue;
                }
                let ge = pk & 0xffff;
                let gt = remap_t[(pk >> 16) as usize] as u32;
                let npk = (gt << 16) | ge;
                xo_of[i] = npk;
                if npk != 0 {
                    let ord = ext_xo.len() as u32;
                    ext_xo.push(npk);
                    ext_ord_of[i] = ord;
                    if line_p[i] != 0.0 {
                        mean_ext += line_p[i];
                    }
                }
            }
            for ch in &mut chains {
                for mi in 0..ch.mem.len() {
                    ch.mem[mi].ext_ord = ext_ord_of[ch.lines[mi] as usize];
                }
            }
        }
        drop(line_p);

        for _ in 0..ENT_PAD {
            lent.push(LineEnt { mask: 0, word: 0 });
        }
        lent.shrink_to_fit();
        ext_xo.shrink_to_fit();
        g_e.data.shrink_to_fit();
        g_t.data.shrink_to_fit();

        let has_any_ext = ext_xo.len() > 1;
        let xa_dense_vn = if has_any_ext { vn } else { 0 };
        let (xa_e, xa_t) = if has_any_ext {
            (g_e.data, g_t.data)
        } else {
            (Vec::new(), Vec::new())
        };

        let mut img = vec![0u64; a_cnt * wf];
        for a in 0..a_cnt {
            let out = &mut img[a * wf..(a + 1) * wf];
            for (wi, &word) in hdr.axes[a].img.w.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let j = wi * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    let k = if j < d { j } else { 64 * wd + (j - d) };
                    out[k >> 6] ^= 1u64 << (k & 63);
                }
            }
        }

        let nb_d = (d + 7) / 8;
        let nb_o = (o + 7) / 8;
        let mut data = SamplerData {
            sampler_only: true,
            extended: true,
            d,
            o,
            r,
            m,
            tc,
            axes: hdr.axes,
            num_lines,
            num_rotating,
            wd,
            wo,
            wf,
            w: wf,
            nb_d,
            nb_o,
            cap: cache_cap,
            a_cnt,
            wa,
            img,
            xa_compact: true,
            xa: vec![0u64],
            xa_dense_vn,
            xa_e,
            xa_t,
            xo_of,
            ext_xo,
            fast1: false,
            rho: 0,
            rho_l: 0,
            rmask: 0,
            tc_c: Vec::new(),
            kc_c: Vec::new(),
            kg_c: Vec::new(),
            tc_eq_kg: false,
            fast_tau_via_col: false,
            tau_mtab: Vec::new(),
            bb: Vec::new(),
            btab: Vec::new(),
            beta_o: Vec::new(),
            loff,
            lent,
            chains,
            ext_chains_sorted: false,
            all_chains_sorted: false,
            mean_fired,
            mean_ext,
            early_off: Vec::new(),
            late_off: Vec::new(),
            tau_full_off: Vec::new(),
            tau_full: Vec::new(),
            late_axes: Vec::new(),
            late_axes_mask: Vec::new(),
            r2b: (false, "sampler-only mode".to_string()),
            inv: 0,
            b_dd: Vec::new(),
            b_lo: Vec::new(),
            p_d: Vec::new(),
            p_l: Vec::new(),
            kl: Vec::new(),
            kl_of: Vec::new(),
            cw: 0,
            gntab: 0,
            kg_w: Vec::new(),
            gc_w: Vec::new(),
            gb_w: Vec::new(),
            gtab: Vec::new(),
            gbasis: Vec::new(),
            creator: Vec::new(),
            gc_eq_kg: false,
            fast_dual_m: false,
            compute_cspace: true,
            gc_128: Vec::new(),
            kg_128: Vec::new(),
            gb_128: Vec::new(),
            gc_nib_tab: Vec::new(),
            tc_nib_tab: Vec::new(),
            bb_bits: Vec::new(),
            sj_off: Vec::new(),
            sj_axes: Vec::new(),
            ch4_off: Vec::new(),
            ch4_bits: Vec::new(),
            ch4_m12: Vec::new(),
            ch4_m34: Vec::new(),
            ch4_m56: Vec::new(),
            ch4_m78: Vec::new(),
            ch4_m9p: Vec::new(),
            ch4_fix: Vec::new(),
            has_bitsliced: false,
            bs_min_m_sum: 0,
            bs_sj_off: Vec::new(),
            bs_sj_ax: Vec::new(),
            bs_bb_off: Vec::new(),
            bs_bb_ax: Vec::new(),
            bs_p1: Vec::new(),
            bs_p2: Vec::new(),
            bs_p3: Vec::new(),
            bs_p4_ij: Vec::new(),
            bs_p4_off: Vec::new(),
            bs_p4_ax: Vec::new(),
            bs_row_blk_mask: Vec::new(),
            gd_64: Vec::new(),
            gy_128: Vec::new(),
            gy_w: Vec::new(),
            ax_dw: 0,
            ax_gd: Vec::new(),
            ax_gy: Vec::new(),
            y_w: 0,
            y_pivs: Vec::new(),
            y_a: Vec::new(),
            y_e: Vec::new(),
            y_is_id: false,
            yntab: 0,
            ytab: Vec::new(),
        };

        data.build_beta()?;
        data.build_ycoords()?;
        data.finalize_sampler_data();

        let h0 = hash_c(&[]);
        let mut cslot = vec![CSLOT_EMPTY; 1024];
        cslot[(h0 as usize) & 1023] = cslot_pack(h0, 0);

        Ok(Some(Self {
            d: data,
            ts: Vec::new(),
            pool,
            cchunks: vec![Vec::new()],
            ctail: 0,
            centries: vec![CEntry {
                off: 0,
                len: 0,
                chunk: 0,
            }],
            cdim: vec![0],
            cslot,
            chash: vec![h0],
            cslot_mask: 1023,
            shots_total: 0,
            ps_flags: Vec::new(),
            ps: XdemSpanTest::default(),
            ps_built: false,
            lines_shots: 0,
            lines_applied: 0,
            lines_withheld: 0,
            lines_coin_after: 0,
            lines_outside: 0,
            lines_lossy: 0,
            km: None,
            km_extra: Vec::new(),
        }))
    }

    fn from_xdem_reader_sampler_only_inner<R: std::io::BufRead>(
        reader: R,
        cache_cap: usize,
    ) -> Result<Option<Self>> {
        if cache_cap < 1 {
            return Err(XtimError::InvalidArg(
                "XdemSampler: cache_cap must be >= 1".to_string(),
            ));
        }

        struct StreamBuild {
            d: usize,
            o: usize,
            r: usize,
            m: usize,
            tc: usize,
            wd: usize,
            wo: usize,
            wf: usize,
            pad_o: usize,
            a_cnt: usize,
            wa: usize,
            xa_compact: bool,
            axes: Vec<Axis>,
            rotated: Vec<bool>,
            num_lines: usize,
            num_rotating: usize,
            xo_of: Vec<u32>,
            ext_xo: Vec<u32>,
            xa: Vec<u64>,
            dedup_slots: Vec<(u32, u32, u64)>,
            dedup_mask: usize,
            dedup_used: usize,
            rec: Vec<u64>,
            loff: Vec<u64>,
            lent: Vec<LineEnt>,
            chain_of: BTreeMap<u64, usize>,
            chains: Vec<Chain>,
            line_p: Vec<f64>,
            mean_fired: f64,
            mean_ext: f64,
        }

        impl StreamBuild {
            #[inline]
            fn intern_rec(&mut self) -> Result<u32> {
                let h = hash_c(&self.rec);
                let rlen = self.rec.len();
                let rlen_u32 = rlen as u32;
                let mut slot = (h as usize) & self.dedup_mask;
                loop {
                    let (so, sl, sh) = self.dedup_slots[slot];
                    if so == 0 {
                        if self.xa.len() + rlen > u32::MAX as usize {
                            return Err(XtimError::XdemFile(
                                "xdem: extended lines' exponent and tau entries exceed 2^32 - 1 words"
                                    .to_string(),
                            ));
                        }
                        let new_off = self.xa.len() as u32;
                        self.xa.extend_from_slice(&self.rec);
                        self.dedup_slots[slot] = (new_off, rlen_u32, h);
                        self.dedup_used += 1;
                        if 2 * self.dedup_used > self.dedup_slots.len() {
                            let new_cap = self.dedup_slots.len() * 2;
                            let nm = new_cap - 1;
                            let mut ns = vec![(0u32, 0u32, 0u64); new_cap];
                            for &(eo, el, eh) in &self.dedup_slots {
                                if eo != 0 {
                                    let mut j = (eh as usize) & nm;
                                    while ns[j].0 != 0 {
                                        j = (j + 1) & nm;
                                    }
                                    ns[j] = (eo, el, eh);
                                }
                            }
                            self.dedup_slots = ns;
                            self.dedup_mask = nm;
                        }
                        return Ok(new_off);
                    }
                    if sh == h
                        && sl == rlen_u32
                        && &self.xa[so as usize..so as usize + rlen] == self.rec.as_slice()
                    {
                        return Ok(so);
                    }
                    slot = (slot + 1) & self.dedup_mask;
                }
            }
        }

        impl XdemStreamSink for StreamBuild {
            fn on_axes(
                &mut self,
                d: usize,
                o: usize,
                r: usize,
                m: usize,
                tc: usize,
                axes: Vec<Axis>,
            ) -> Result<()> {
                self.d = d;
                self.o = o;
                self.r = r;
                self.m = m;
                self.tc = tc;
                self.wd = words_for(d);
                self.wo = words_for(o);
                self.wf = self.wd + self.wo;
                self.pad_o = 64 * self.wd - d;
                self.a_cnt = axes.len();
                self.wa = words_for(self.a_cnt);
                self.xa_compact = self.wa <= 64;
                self.rotated = vec![false; self.a_cnt];
                self.axes = axes;
                Ok(())
            }

            fn on_error(
                &mut self,
                ln: usize,
                p: f64,
                flips: &[i32],
                tau: &[i32],
                rot: &[Rot],
                late: &[Rot],
            ) -> Result<()> {
                let i = self.num_lines;
                if i >= i32::MAX as usize {
                    return Err(XtimError::XdemFile(format!(
                        "xdem: error lines exceed the sampler's limit of 2^31 - 1 lines"
                    )));
                }
                if !(0.0..=1.0).contains(&p) {
                    return Err(XtimError::xdem_file(ln, "error probability outside [0, 1]"));
                }
                self.num_lines += 1;
                if !rot.is_empty() || !late.is_empty() {
                    self.num_rotating += 1;
                }
                for r in rot {
                    self.rotated[r.axis as usize] = true;
                }
                for r in late {
                    self.rotated[r.axis as usize] = true;
                }

                // Encode extended record (keeping all tau axes for now; filtered at EOF only if any axis is unrotated).
                self.rec.clear();
                let mut has_ext = false;
                let mut a0 = 0usize;
                let mut b0 = 0usize;
                if self.xa_compact {
                    self.rec.push(0);
                    self.rec.push(0);
                    let mut last_ew = usize::MAX;
                    while a0 < rot.len() || b0 < late.len() {
                        let (ax, mut e);
                        if b0 >= late.len() || (a0 < rot.len() && rot[a0].axis <= late[b0].axis) {
                            ax = rot[a0].axis as usize;
                            e = rot[a0].e as u32;
                            a0 += 1;
                            if b0 < late.len() && late[b0].axis as usize == ax {
                                e += late[b0].e as u32;
                                b0 += 1;
                            }
                        } else {
                            ax = late[b0].axis as usize;
                            e = late[b0].e as u32;
                            b0 += 1;
                        }
                        if (e & 3) == 0 {
                            continue;
                        }
                        let w = ax >> 6;
                        if w != last_ew {
                            self.rec[0] |= 1u64 << w;
                            self.rec.push(0);
                            self.rec.push(0);
                            last_ew = w;
                        }
                        let bit = ax & 63;
                        let rlen = self.rec.len();
                        self.rec[rlen - 2] |= ((e & 1) as u64) << bit;
                        self.rec[rlen - 1] |= (((e >> 1) & 1) as u64) << bit;
                    }
                    let mut last_tw = usize::MAX;
                    for &ax_i32 in tau {
                        let ax = ax_i32 as usize;
                        let w = ax >> 6;
                        if w != last_tw {
                            self.rec[1] |= 1u64 << w;
                            self.rec.push(0);
                            last_tw = w;
                        }
                        *self.rec.last_mut().unwrap() |= 1u64 << (ax & 63);
                    }
                    has_ext = self.rec[0] != 0 || self.rec[1] != 0;
                } else {
                    self.rec.push(0);
                    let mut n_e = 0u64;
                    let mut n_t = 0u64;
                    while a0 < rot.len() || b0 < late.len() {
                        let (ax, mut e);
                        if b0 >= late.len() || (a0 < rot.len() && rot[a0].axis <= late[b0].axis) {
                            ax = rot[a0].axis as usize;
                            e = rot[a0].e as u32;
                            a0 += 1;
                            if b0 < late.len() && late[b0].axis as usize == ax {
                                e += late[b0].e as u32;
                                b0 += 1;
                            }
                        } else {
                            ax = late[b0].axis as usize;
                            e = late[b0].e as u32;
                            b0 += 1;
                        }
                        if (e & 3) == 0 {
                            continue;
                        }
                        let w = (ax >> 6) as u64;
                        if n_e == 0 || self.rec[self.rec.len() - 3] != w {
                            self.rec.extend_from_slice(&[w, 0, 0]);
                            n_e += 1;
                        }
                        let bit = ax & 63;
                        let rlen = self.rec.len();
                        self.rec[rlen - 2] |= ((e & 1) as u64) << bit;
                        self.rec[rlen - 1] |= (((e >> 1) & 1) as u64) << bit;
                    }
                    for &ax_i32 in tau {
                        let ax = ax_i32 as usize;
                        let w = (ax >> 6) as u64;
                        if n_t == 0 || self.rec[self.rec.len() - 2] != w {
                            self.rec.extend_from_slice(&[w, 0]);
                            n_t += 1;
                        }
                        *self.rec.last_mut().unwrap() |= 1u64 << (ax & 63);
                    }
                    if n_e != 0 || n_t != 0 {
                        self.rec[0] = n_e | (n_t << 32);
                        has_ext = true;
                    }
                }

                let (xo, ord) = if has_ext {
                    let off = self.intern_rec()?;
                    let ord = self.ext_xo.len() as u32;
                    self.ext_xo.push(off);
                    (off, ord)
                } else {
                    (0u32, 0u32)
                };
                self.xo_of.push(xo);
                self.line_p.push(p);

                // Append flips into `lent` + `loff`.
                let first = self.lent.len();
                for &col in flips {
                    let j = col as usize;
                    let k = if j < self.d { j } else { j + self.pad_o };
                    let kw = (k >> 6) as u64;
                    let km = 1u64 << (k & 63);
                    if self.lent.len() > first && self.lent.last().unwrap().word == kw {
                        self.lent.last_mut().unwrap().mask ^= km;
                    } else {
                        self.lent.push(LineEnt { mask: km, word: kw });
                    }
                }
                let cnt = (self.lent.len() - first) as u32;
                self.loff.push(self.lent.len() as u64);

                if p != 0.0 {
                    self.mean_fired += p;
                    if xo != 0 {
                        self.mean_ext += p;
                    }
                    let pb = p.to_bits();
                    let c = if let Some(&idx) = self.chain_of.get(&pb) {
                        idx
                    } else {
                        let idx = self.chains.len();
                        self.chain_of.insert(pb, idx);
                        let always = p == 1.0;
                        let lp = if always { 0.0 } else { (-p).ln_1p() };
                        self.chains.push(Chain {
                            p,
                            lp,
                            inv_lp: if always { 0.0 } else { 1.0 / lp },
                            w_skip: 0,
                            w_zero: 1u64 << 53,
                            always,
                            mem: Vec::new(),
                            lines: Vec::new(),
                        });
                        idx
                    };
                    self.chains[c].mem.push(Member {
                        beg: first as u32,
                        cnt,
                        ext_ord: ord,
                    });
                    self.chains[c].lines.push(i as i32);
                }
                Ok(())
            }
        }

        let mut sb = StreamBuild {
            d: 0,
            o: 0,
            r: 0,
            m: 0,
            tc: 0,
            wd: 0,
            wo: 0,
            wf: 0,
            pad_o: 0,
            a_cnt: 0,
            wa: 0,
            xa_compact: true,
            axes: Vec::new(),
            rotated: Vec::new(),
            num_lines: 0,
            num_rotating: 0,
            xo_of: Vec::new(),
            ext_xo: vec![0u32],
            xa: vec![0u64],
            dedup_slots: vec![(0, 0, 0); 1024],
            dedup_mask: 1023,
            dedup_used: 0,
            rec: Vec::new(),
            loff: vec![0u64],
            lent: Vec::new(),
            chain_of: BTreeMap::new(),
            chains: Vec::new(),
            line_p: Vec::new(),
            mean_fired: 0.0,
            mean_ext: 0.0,
        };

        if !parse_xdem_v1_stream(reader, &mut sb)? {
            return Ok(None);
        }

        // If any declared axis was never rotated, mask unrotated bits out of tau records so
        // `xa`, `xo_of`, `ext_xo`, `chains`, and `mean_ext` match `XdemSampler::new` bit-for-bit.
        if sb.rotated.iter().any(|&r| !r) {
            let mut rmask = vec![0u64; sb.wa];
            for (a, &rot) in sb.rotated.iter().enumerate() {
                if rot {
                    rmask[a >> 6] |= 1u64 << (a & 63);
                }
            }
            let old_xa = std::mem::replace(&mut sb.xa, vec![0u64]);
            let old_xo_of = std::mem::replace(&mut sb.xo_of, vec![0u32; sb.num_lines]);
            sb.ext_xo.clear();
            sb.ext_xo.push(0u32);
            sb.dedup_slots = vec![(0, 0, 0); 1024];
            sb.dedup_mask = 1023;
            sb.dedup_used = 0;
            let mut ext_ord_of = vec![0u32; sb.num_lines];
            sb.mean_ext = 0.0;
            for i in 0..sb.num_lines {
                let xo = old_xo_of[i] as usize;
                if xo == 0 {
                    continue;
                }
                sb.rec.clear();
                let keep = if sb.xa_compact {
                    let em = old_xa[xo];
                    let mut tm = old_xa[xo + 1];
                    let ne = em.count_ones() as usize;
                    sb.rec.push(em);
                    sb.rec.push(0);
                    sb.rec.extend_from_slice(&old_xa[xo + 2..xo + 2 + 2 * ne]);
                    let mut tp = xo + 2 + 2 * ne;
                    while tm != 0 {
                        let w = tm.trailing_zeros() as usize;
                        tm &= tm - 1;
                        let masked = old_xa[tp] & rmask[w];
                        tp += 1;
                        if masked != 0 {
                            sb.rec[1] |= 1u64 << w;
                            sb.rec.push(masked);
                        }
                    }
                    sb.rec[0] != 0 || sb.rec[1] != 0
                } else {
                    let hdr = old_xa[xo];
                    let ne = (hdr & 0xffff_ffff) as usize;
                    let nt = (hdr >> 32) as usize;
                    sb.rec.push(0);
                    sb.rec.extend_from_slice(&old_xa[xo + 1..xo + 1 + 3 * ne]);
                    let mut new_nt = 0u64;
                    let base = xo + 1 + 3 * ne;
                    for k in 0..nt {
                        let w = old_xa[base + 2 * k] as usize;
                        let masked = old_xa[base + 2 * k + 1] & rmask[w];
                        if masked != 0 {
                            sb.rec.push(w as u64);
                            sb.rec.push(masked);
                            new_nt += 1;
                        }
                    }
                    sb.rec[0] = (ne as u64) | (new_nt << 32);
                    ne != 0 || new_nt != 0
                };
                if keep {
                    let off = sb.intern_rec()?;
                    sb.xo_of[i] = off;
                    let ord = sb.ext_xo.len() as u32;
                    sb.ext_xo.push(off);
                    ext_ord_of[i] = ord;
                    if sb.line_p[i] != 0.0 {
                        sb.mean_ext += sb.line_p[i];
                    }
                }
            }
            for ch in &mut sb.chains {
                for m in 0..ch.mem.len() {
                    ch.mem[m].ext_ord = ext_ord_of[ch.lines[m] as usize];
                }
            }
        }
        drop(sb.dedup_slots);
        drop(sb.line_p);
        drop(sb.rotated);
        sb.xa.shrink_to_fit();
        sb.ext_xo.shrink_to_fit();
        for _ in 0..ENT_PAD {
            sb.lent.push(LineEnt { mask: 0, word: 0 });
        }
        sb.lent.shrink_to_fit();

        let mut img = vec![0u64; sb.a_cnt * sb.wf];
        for a in 0..sb.a_cnt {
            let out = &mut img[a * sb.wf..(a + 1) * sb.wf];
            for (wi, &word) in sb.axes[a].img.w.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let j = wi * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    let k = if j < sb.d { j } else { 64 * sb.wd + (j - sb.d) };
                    out[k >> 6] ^= 1u64 << (k & 63);
                }
            }
        }

        let nb_d = (sb.d + 7) / 8;
        let nb_o = (sb.o + 7) / 8;
        let mut data = SamplerData {
            sampler_only: true,
            extended: true,
            d: sb.d,
            o: sb.o,
            r: sb.r,
            m: sb.m,
            tc: sb.tc,
            axes: sb.axes,
            num_lines: sb.num_lines,
            num_rotating: sb.num_rotating,
            wd: sb.wd,
            wo: sb.wo,
            wf: sb.wf,
            w: sb.wf,
            nb_d,
            nb_o,
            cap: cache_cap,
            a_cnt: sb.a_cnt,
            wa: sb.wa,
            img,
            xa_compact: sb.xa_compact,
            xa: sb.xa,
            xa_dense_vn: 0,
            xa_e: Vec::new(),
            xa_t: Vec::new(),
            xo_of: sb.xo_of,
            ext_xo: sb.ext_xo,
            fast1: false,
            rho: 0,
            rho_l: 0,
            rmask: 0,
            tc_c: Vec::new(),
            kc_c: Vec::new(),
            kg_c: Vec::new(),
            tc_eq_kg: false,
            fast_tau_via_col: false,
            tau_mtab: Vec::new(),
            bb: Vec::new(),
            btab: Vec::new(),
            beta_o: Vec::new(),
            loff: sb.loff,
            lent: sb.lent,
            chains: sb.chains,
            ext_chains_sorted: false,
            all_chains_sorted: false,
            mean_fired: sb.mean_fired,
            mean_ext: sb.mean_ext,
            early_off: Vec::new(),
            late_off: Vec::new(),
            tau_full_off: Vec::new(),
            tau_full: Vec::new(),
            late_axes: Vec::new(),
            late_axes_mask: Vec::new(),
            r2b: (false, "sampler-only mode".to_string()),
            inv: 0,
            b_dd: Vec::new(),
            b_lo: Vec::new(),
            p_d: Vec::new(),
            p_l: Vec::new(),
            kl: Vec::new(),
            kl_of: Vec::new(),
            cw: 0,
            gntab: 0,
            kg_w: Vec::new(),
            gc_w: Vec::new(),
            gb_w: Vec::new(),
            gtab: Vec::new(),
            gbasis: Vec::new(),
            creator: Vec::new(),
            gc_eq_kg: false,
            fast_dual_m: false,
            compute_cspace: true,
            gc_128: Vec::new(),
            kg_128: Vec::new(),
            gb_128: Vec::new(),
            gc_nib_tab: Vec::new(),
            tc_nib_tab: Vec::new(),
            bb_bits: Vec::new(),
            sj_off: Vec::new(),
            sj_axes: Vec::new(),
            ch4_off: Vec::new(),
            ch4_bits: Vec::new(),
            ch4_m12: Vec::new(),
            ch4_m34: Vec::new(),
            ch4_m56: Vec::new(),
            ch4_m78: Vec::new(),
            ch4_m9p: Vec::new(),
            ch4_fix: Vec::new(),
            has_bitsliced: false,
            bs_min_m_sum: 0,
            bs_sj_off: Vec::new(),
            bs_sj_ax: Vec::new(),
            bs_bb_off: Vec::new(),
            bs_bb_ax: Vec::new(),
            bs_p1: Vec::new(),
            bs_p2: Vec::new(),
            bs_p3: Vec::new(),
            bs_p4_ij: Vec::new(),
            bs_p4_off: Vec::new(),
            bs_p4_ax: Vec::new(),
            bs_row_blk_mask: Vec::new(),
            gd_64: Vec::new(),
            gy_128: Vec::new(),
            gy_w: Vec::new(),
            ax_dw: 0,
            ax_gd: Vec::new(),
            ax_gy: Vec::new(),
            y_w: 0,
            y_pivs: Vec::new(),
            y_a: Vec::new(),
            y_e: Vec::new(),
            y_is_id: false,
            yntab: 0,
            ytab: Vec::new(),
        };

        data.build_beta()?;
        data.build_ycoords()?;
        data.convert_xa_to_dense();
        data.finalize_sampler_data();

        let h0 = hash_c(&[]);
        let mut cslot = vec![CSLOT_EMPTY; 1024];
        cslot[(h0 as usize) & 1023] = cslot_pack(h0, 0);

        Ok(Some(Self {
            d: data,
            ts: Vec::new(),
            pool: None,
            cchunks: vec![Vec::new()],
            ctail: 0,
            centries: vec![CEntry {
                off: 0,
                len: 0,
                chunk: 0,
            }],
            cdim: vec![0],
            cslot,
            chash: vec![h0],
            cslot_mask: 1023,
            shots_total: 0,
            ps_flags: Vec::new(),
            ps: XdemSpanTest::default(),
            ps_built: false,
            lines_shots: 0,
            lines_applied: 0,
            lines_withheld: 0,
            lines_coin_after: 0,
            lines_outside: 0,
            lines_lossy: 0,
            km: None,
            km_extra: Vec::new(),
        }))
    }

    fn new_with_mode(mut f: XdemFile, cache_cap: usize, sampler_only: bool) -> Result<Self> {
        if cache_cap < 1 {
            return Err(XtimError::InvalidArg(
                "XdemSampler: cache_cap must be >= 1".to_string(),
            ));
        }
        let d = f.d;
        let o = f.o;
        let wd = words_for(d);
        let wo = words_for(o);
        let wf = wd + wo;
        let a_cnt = f.axes.len();
        let wa = words_for(a_cnt);
        let num_lines = f.num_lines();
        if num_lines > i32::MAX as usize {
            return Err(XtimError::XdemFile(format!(
                "xdem: {num_lines} error lines exceed the sampler's limit of 2^31 - 1 lines"
            )));
        }
        let nb_d = (d + 7) / 8;
        let nb_o = (o + 7) / 8;

        // Build extended-line records (total exponent E^< + E^> mod 4, tau restricted to rotated axes).
        // When wa <= 64 (A <= 4096 axes), pack bitmask headers [e_mask, t_mask, (e0,e1)*n_e, t*n_t]
        // and deduplicate identical records into `xa` while preserving chronological order via `ext_xo`.
        let mut rotated = vec![false; a_cnt];
        for r in &f.rot {
            rotated[r.axis as usize] = true;
        }
        for r in &f.late {
            rotated[r.axis as usize] = true;
        }
        let xa_compact = wa <= 64;
        let mut xo_of = vec![0u32; num_lines];
        let mut ext_ord_of = vec![0u32; num_lines];
        let mut ext_xo = vec![0u32]; // 0 = not extended; 1.. = chronological extended-line index
        let mut xa = vec![0u64]; // 0 = not extended
        let mut dedup_slots: Vec<(u32, u32, u64)> = vec![(0, 0, 0); 1024];
        let mut dedup_mask: usize = 1023;
        let mut dedup_used: usize = 0;
        let mut num_rotating = 0usize;
        let mut rec = Vec::<u64>::new();
        for i in 0..num_lines {
            let mut a0 = f.rot_off[i] as usize;
            let a1 = f.rot_off[i + 1] as usize;
            let mut b0 = f.late_off[i] as usize;
            let b1 = f.late_off[i + 1] as usize;
            if a1 > a0 || b1 > b0 {
                num_rotating += 1;
            }
            rec.clear();
            if xa_compact {
                rec.push(0); // e_mask
                rec.push(0); // t_mask
                let mut last_ew = usize::MAX;
                while a0 < a1 || b0 < b1 {
                    let (ax, mut e);
                    if b0 >= b1 || (a0 < a1 && f.rot[a0].axis <= f.late[b0].axis) {
                        ax = f.rot[a0].axis as usize;
                        e = f.rot[a0].e as u32;
                        a0 += 1;
                        if b0 < b1 && f.late[b0].axis as usize == ax {
                            e += f.late[b0].e as u32;
                            b0 += 1;
                        }
                    } else {
                        ax = f.late[b0].axis as usize;
                        e = f.late[b0].e as u32;
                        b0 += 1;
                    }
                    if (e & 3) == 0 {
                        continue;
                    }
                    let w = ax >> 6;
                    if w != last_ew {
                        debug_assert!(last_ew == usize::MAX || w > last_ew);
                        rec[0] |= 1u64 << w;
                        rec.push(0);
                        rec.push(0);
                        last_ew = w;
                    }
                    let bit = ax & 63;
                    let rlen = rec.len();
                    rec[rlen - 2] |= ((e & 1) as u64) << bit;
                    rec[rlen - 1] |= (((e >> 1) & 1) as u64) << bit;
                }
                let mut last_tw = usize::MAX;
                for &ax_i32 in &f.tau_ax[f.tau_off[i] as usize..f.tau_off[i + 1] as usize] {
                    let ax = ax_i32 as usize;
                    if !rotated[ax] {
                        continue;
                    }
                    let w = ax >> 6;
                    if w != last_tw {
                        debug_assert!(last_tw == usize::MAX || w > last_tw);
                        rec[1] |= 1u64 << w;
                        rec.push(0);
                        last_tw = w;
                    }
                    *rec.last_mut().unwrap() |= 1u64 << (ax & 63);
                }
                if rec[0] == 0 && rec[1] == 0 {
                    continue;
                }
            } else {
                rec.push(0);
                let mut n_e = 0u64;
                let mut n_t = 0u64;
                while a0 < a1 || b0 < b1 {
                    let (ax, mut e);
                    if b0 >= b1 || (a0 < a1 && f.rot[a0].axis <= f.late[b0].axis) {
                        ax = f.rot[a0].axis as usize;
                        e = f.rot[a0].e as u32;
                        a0 += 1;
                        if b0 < b1 && f.late[b0].axis as usize == ax {
                            e += f.late[b0].e as u32;
                            b0 += 1;
                        }
                    } else {
                        ax = f.late[b0].axis as usize;
                        e = f.late[b0].e as u32;
                        b0 += 1;
                    }
                    if (e & 3) == 0 {
                        continue;
                    }
                    let w = (ax >> 6) as u64;
                    if n_e == 0 || rec[rec.len() - 3] != w {
                        rec.extend_from_slice(&[w, 0, 0]);
                        n_e += 1;
                    }
                    let bit = ax & 63;
                    let rlen = rec.len();
                    rec[rlen - 2] |= ((e & 1) as u64) << bit;
                    rec[rlen - 1] |= (((e >> 1) & 1) as u64) << bit;
                }
                for &ax_i32 in &f.tau_ax[f.tau_off[i] as usize..f.tau_off[i + 1] as usize] {
                    let ax = ax_i32 as usize;
                    if !rotated[ax] {
                        continue;
                    }
                    let w = (ax >> 6) as u64;
                    if n_t == 0 || rec[rec.len() - 2] != w {
                        rec.extend_from_slice(&[w, 0]);
                        n_t += 1;
                    }
                    *rec.last_mut().unwrap() |= 1u64 << (ax & 63);
                }
                if n_e == 0 && n_t == 0 {
                    continue;
                }
                rec[0] = n_e | (n_t << 32);
            }
            let h = hash_c(&rec);
            let rlen_u32 = rec.len() as u32;
            let mut slot = (h as usize) & dedup_mask;
            let off = loop {
                let (so, sl, sh) = dedup_slots[slot];
                if so == 0 {
                    if xa.len() + rec.len() > u32::MAX as usize {
                        return Err(XtimError::XdemFile(
                            "xdem: extended lines' exponent and tau entries exceed 2^32 - 1 words"
                                .to_string(),
                        ));
                    }
                    let new_off = xa.len() as u32;
                    xa.extend_from_slice(&rec);
                    dedup_slots[slot] = (new_off, rlen_u32, h);
                    dedup_used += 1;
                    if 2 * dedup_used > dedup_slots.len() {
                        let new_cap = dedup_slots.len() * 2;
                        let nm = new_cap - 1;
                        let mut ns = vec![(0u32, 0u32, 0u64); new_cap];
                        for &(eo, el, eh) in &dedup_slots {
                            if eo != 0 {
                                let mut j = (eh as usize) & nm;
                                while ns[j].0 != 0 {
                                    j = (j + 1) & nm;
                                }
                                ns[j] = (eo, el, eh);
                            }
                        }
                        dedup_slots = ns;
                        dedup_mask = nm;
                    }
                    break new_off;
                }
                if sh == h
                    && sl == rlen_u32
                    && &xa[so as usize..so as usize + rec.len()] == rec.as_slice()
                {
                    break so;
                }
                slot = (slot + 1) & dedup_mask;
            };
            xo_of[i] = off;
            let ord = ext_xo.len() as u32;
            ext_xo.push(off);
            ext_ord_of[i] = ord;
        }
        drop(dedup_slots);
        xa.shrink_to_fit();
        ext_xo.shrink_to_fit();
        if sampler_only {
            f.tau_ax = Vec::new();
            f.tau_off = Vec::new();
            f.rot = Vec::new();
            f.rot_off = Vec::new();
            f.late = Vec::new();
            f.late_off = Vec::new();
        }

        // Per-line sparse flip arena + equal-p chains in first-appearance order.
        let mut loff = Vec::with_capacity(num_lines + 1);
        loff.push(0u64);
        let mut lent = Vec::<LineEnt>::new();
        let pad_o = 64 * wd - d;
        let mut chain_of = BTreeMap::<u64, usize>::new();
        let mut chains = Vec::<Chain>::new();
        let mut mean_fired = 0.0f64;
        let mut mean_ext = 0.0f64;
        for i in 0..num_lines {
            let first = lent.len();
            for &col in &f.flip_cols[f.flip_off[i] as usize..f.flip_off[i + 1] as usize] {
                let j = col as usize;
                let k = if j < d { j } else { j + pad_o };
                let kw = (k >> 6) as u64;
                let km = 1u64 << (k & 63);
                if lent.len() > first && lent.last().unwrap().word == kw {
                    lent.last_mut().unwrap().mask ^= km;
                } else {
                    lent.push(LineEnt { mask: km, word: kw });
                }
            }
            loff.push(lent.len() as u64);
            let p = f.p[i];
            if !(0.0..=1.0).contains(&p) {
                let ln = f.src_line.get(i).copied().unwrap_or(0);
                return Err(XtimError::xdem_file(
                    ln as usize,
                    "error probability outside [0, 1]",
                ));
            }
            if p == 0.0 {
                continue;
            }
            mean_fired += p;
            if xo_of[i] != 0 {
                mean_ext += p;
            }
            let pb = p.to_bits();
            let c = if let Some(&idx) = chain_of.get(&pb) {
                idx
            } else {
                let idx = chains.len();
                chain_of.insert(pb, idx);
                let always = p == 1.0;
                let lp = if always { 0.0 } else { (-p).ln_1p() };
                chains.push(Chain {
                    p,
                    lp,
                    inv_lp: if always { 0.0 } else { 1.0 / lp },
                    w_skip: 0,
                    w_zero: 1u64 << 53,
                    always,
                    mem: Vec::new(),
                    lines: Vec::new(),
                });
                idx
            };
            chains[c].mem.push(Member {
                beg: 0,
                cnt: 0,
                ext_ord: ext_ord_of[i],
            });
            chains[c].lines.push(i as i32);
        }
        for _ in 0..ENT_PAD {
            lent.push(LineEnt { mask: 0, word: 0 });
        }
        lent.shrink_to_fit();
        for ch in &mut chains {
            for m in 0..ch.mem.len() {
                let i = ch.lines[m] as usize;
                ch.mem[m].beg = loff[i] as u32;
                ch.mem[m].cnt = (loff[i + 1] - loff[i]) as u32;
            }
        }

        // File-level facts & scorer arrays (skipped in sampler-only mode).
        let (late_ax, r2b, inv, kl_of, kl, early_off, late_off, tau_full_off, tau_full) =
            if sampler_only {
                (
                    Vec::new(),
                    (false, "sampler-only mode".to_string()),
                    0usize,
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                let late_ax = late_axes(&f);
                let r2b = crate::xdem::r2b_available_with_late(&f, &late_ax);
                let inv = invisible_residues(&f);
                let mut kl_of = vec![0u32; num_lines];
                let mut kl = vec![0u64];
                for i in 0..num_lines {
                    let b0 = f.late_off[i] as usize;
                    let b1 = f.late_off[i + 1] as usize;
                    if b0 == b1 {
                        continue;
                    }
                    let at = kl.len();
                    kl.push(0);
                    for r_rot in &f.late[b0..b1] {
                        let ax = r_rot.axis as usize;
                        let e = r_rot.e as u64;
                        let w = (ax >> 6) as u64;
                        if kl[at] == 0 || kl[kl.len() - 3] != w {
                            kl.extend_from_slice(&[w, 0, 0]);
                            kl[at] += 1;
                        }
                        let bit = ax & 63;
                        let klen = kl.len();
                        kl[klen - 2] |= (e & 1) << bit;
                        kl[klen - 1] |= ((e >> 1) & 1) << bit;
                    }
                    if at > u32::MAX as usize {
                        return Err(XtimError::XdemFile(
                            "xdem: late exponents exceed 2^32 - 1 words".to_string(),
                        ));
                    }
                    kl_of[i] = at as u32;
                }
                let early_off = std::mem::take(&mut f.rot_off);
                let late_off = std::mem::take(&mut f.late_off);
                let tau_full_off = std::mem::take(&mut f.tau_off);
                let tau_full = std::mem::take(&mut f.tau_ax);
                (
                    late_ax,
                    r2b,
                    inv,
                    kl_of,
                    kl,
                    early_off,
                    late_off,
                    tau_full_off,
                    tau_full,
                )
            };
        // Release line arrays no longer needed.
        f.p = Vec::new();
        f.flip_off = Vec::new();
        f.flip_cols = Vec::new();
        f.rot = Vec::new();
        f.late = Vec::new();
        f.src_line = Vec::new();

        // Axis images in internal layout (detectors in words [0..WD), observables in [WD..WF)).
        let mut img = vec![0u64; a_cnt * wf];
        for a in 0..a_cnt {
            let out = &mut img[a * wf..(a + 1) * wf];
            for (wi, &word) in f.axes[a].img.w.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let j = wi * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    let k = if j < d { j } else { 64 * wd + (j - d) };
                    out[k >> 6] ^= 1u64 << (k & 63);
                }
            }
        }

        let mut late_axes_mask = vec![0u64; wa];
        for &a in &late_ax {
            late_axes_mask[a >> 6] |= 1u64 << (a & 63);
        }
        let mut data = SamplerData {
            sampler_only,
            extended: f.extended,
            d,
            o,
            r: f.r,
            m: f.m,
            tc: f.tc,
            axes: f.axes,
            num_lines,
            num_rotating,
            wd,
            wo,
            wf,
            w: wf,
            nb_d,
            nb_o,
            cap: cache_cap,
            a_cnt,
            wa,
            img,
            xa_compact,
            xa,
            xa_dense_vn: 0,
            xa_e: Vec::new(),
            xa_t: Vec::new(),
            xo_of,
            ext_xo,
            fast1: false,
            rho: 0,
            rho_l: 0,
            rmask: 0,
            tc_c: Vec::new(),
            kc_c: Vec::new(),
            kg_c: Vec::new(),
            tc_eq_kg: false,
            fast_tau_via_col: false,
            tau_mtab: Vec::new(),
            bb: Vec::new(),
            btab: Vec::new(),
            beta_o: Vec::new(),
            loff,
            lent,
            chains,
            ext_chains_sorted: false,
            all_chains_sorted: false,
            mean_fired,
            mean_ext,
            early_off,
            late_off,
            tau_full_off,
            tau_full,
            late_axes: late_ax,
            late_axes_mask,
            r2b,
            inv,
            b_dd: Vec::new(),
            b_lo: Vec::new(),
            p_d: Vec::new(),
            p_l: Vec::new(),
            kl,
            kl_of,
            cw: 0,
            gntab: 0,
            kg_w: Vec::new(),
            gc_w: Vec::new(),
            gb_w: Vec::new(),
            gtab: Vec::new(),
            gbasis: Vec::new(),
            creator: Vec::new(),
            gc_eq_kg: false,
            fast_dual_m: false,
            compute_cspace: true,
            gc_128: Vec::new(),
            kg_128: Vec::new(),
            gb_128: Vec::new(),
            gc_nib_tab: Vec::new(),
            tc_nib_tab: Vec::new(),
            bb_bits: Vec::new(),
            sj_off: Vec::new(),
            sj_axes: Vec::new(),
            ch4_off: Vec::new(),
            ch4_bits: Vec::new(),
            ch4_m12: Vec::new(),
            ch4_m34: Vec::new(),
            ch4_m56: Vec::new(),
            ch4_m78: Vec::new(),
            ch4_m9p: Vec::new(),
            ch4_fix: Vec::new(),
            has_bitsliced: false,
            bs_min_m_sum: 0,
            bs_sj_off: Vec::new(),
            bs_sj_ax: Vec::new(),
            bs_bb_off: Vec::new(),
            bs_bb_ax: Vec::new(),
            bs_p1: Vec::new(),
            bs_p2: Vec::new(),
            bs_p3: Vec::new(),
            bs_p4_ij: Vec::new(),
            bs_p4_off: Vec::new(),
            bs_p4_ax: Vec::new(),
            bs_row_blk_mask: Vec::new(),
            gd_64: Vec::new(),
            gy_128: Vec::new(),
            gy_w: Vec::new(),
            ax_dw: 0,
            ax_gd: Vec::new(),
            ax_gy: Vec::new(),
            y_w: 0,
            y_pivs: Vec::new(),
            y_a: Vec::new(),
            y_e: Vec::new(),
            y_is_id: false,
            yntab: 0,
            ytab: Vec::new(),
        };

        data.build_beta()?;
        data.build_ycoords()?;
        data.convert_xa_to_dense();
        data.finalize_sampler_data();

        let h0 = hash_c(&[]);
        let mut cslot = vec![CSLOT_EMPTY; 1024];
        cslot[(h0 as usize) & 1023] = cslot_pack(h0, 0);

        Ok(Self {
            d: data,
            ts: Vec::new(),
            pool: None,
            cchunks: vec![Vec::new()],
            ctail: 0,
            centries: vec![CEntry {
                off: 0,
                len: 0,
                chunk: 0,
            }],
            cdim: vec![0],
            cslot,
            chash: vec![h0],
            cslot_mask: 1023,
            shots_total: 0,
            ps_flags: Vec::new(),
            ps: XdemSpanTest::default(),
            ps_built: false,
            lines_shots: 0,
            lines_applied: 0,
            lines_withheld: 0,
            lines_coin_after: 0,
            lines_outside: 0,
            lines_lossy: 0,
            km: None,
            km_extra: Vec::new(),
        })
    }

    pub fn extended(&self) -> bool {
        self.d.extended
    }
    /// Enable/disable the `O(m^2 * cw + m^3/64)` dual `m`-space graph-state solver for multi-word
    /// shots with `1 <= m <= 64 && 2 * m < rho`. Samples from the exact same probability
    /// distribution with identical canonical `cspaces`, but uses a different coin basis per seed
    /// (off by default to preserve exact C++ RNG-stream parity).
    pub fn set_fast_dual_m(&mut self, enable: bool) {
        if enable {
            let _ = self.d.ensure_ax_dual_coords();
        }
        self.d.fast_dual_m = enable;
    }
    /// Enable/disable per-shot status-C `cspace` computation (default `true`).
    /// Setting `false` skips status-C basis canonicalization and table merging for pure `(dets, obs)`
    /// Monte Carlo sampling while keeping `(dets, obs)` bit-for-bit identical.
    pub fn set_compute_cspace(&mut self, enable: bool) {
        self.d.compute_cspace = enable;
    }
    pub fn num_detectors(&self) -> usize {
        self.d.d
    }
    pub fn num_observables(&self) -> usize {
        self.d.o
    }
    pub fn num_gauge(&self) -> usize {
        self.d.r
    }
    pub fn num_hidden(&self) -> usize {
        self.d.m
    }
    pub fn num_axes(&self) -> usize {
        self.d.a_cnt
    }
    pub fn num_lines(&self) -> usize {
        self.d.num_lines
    }
    pub fn num_rotating(&self) -> usize {
        self.d.num_rotating
    }
    pub fn tc(&self) -> usize {
        self.d.tc
    }
    pub fn det_bytes(&self) -> usize {
        self.d.nb_d
    }
    pub fn obs_bytes(&self) -> usize {
        self.d.nb_o
    }
    pub fn obs_words(&self) -> usize {
        self.d.wo
    }
    pub fn coord_words(&self) -> usize {
        if self.d.cw != 0 {
            self.d.cw
        } else {
            1
        }
    }
    #[inline(always)]
    pub fn cspace_slice(&self, id: usize) -> &[u64] {
        let e = self.centries[id];
        let s = e.off;
        &self.cchunks[e.chunk as usize][s..s + e.len as usize]
    }
    pub fn cspaces(&self) -> Vec<Vec<u64>> {
        (0..self.num_cspaces())
            .map(|id| self.cspace_slice(id).to_vec())
            .collect()
    }
    pub fn cspace_storage(&self) -> CspaceStorage {
        let mut st = CspaceStorage {
            entries: self.centries.len(),
            chunks: self.cchunks.len(),
            ..Default::default()
        };
        for c in &self.cchunks {
            st.stored_words += c.len();
            st.capacity_words += c.capacity();
        }
        for e in &self.centries {
            st.entry_words += e.len as usize;
        }
        for t in &self.ts {
            st.local_words += t.ckeys.capacity()
                + t.cvals.capacity()
                + t.chash.capacity()
                + t.ckoff.capacity()
                + t.cvoff.capacity()
                + t.cslot.capacity()
                + (t.remap.capacity() + t.stamp.capacity()) / 2;
        }
        st
    }

    pub fn num_cspaces(&self) -> usize {
        self.chash.len()
    }
    pub fn cspace_dim(&self, id: usize) -> Result<usize> {
        self.cdim
            .get(id)
            .copied()
            .ok_or_else(|| XtimError::InvalidArg("XdemSampler: cspace id out of range".to_string()))
    }
    pub fn late_axes(&self) -> &[usize] {
        &self.d.late_axes
    }
    pub fn r2b_available(&self) -> &(bool, String) {
        &self.d.r2b
    }
    pub fn invisible_residues(&self) -> usize {
        self.d.inv
    }
    pub fn is_sampler_only(&self) -> bool {
        self.d.sampler_only
    }

    pub fn counters(&self) -> SamplerCounters {
        let mut c = SamplerCounters {
            num_cspaces: self.num_cspaces() as u64,
            thread_slots: self.ts.len() as u64,
            lines_shots: self.lines_shots,
            lines_applied: self.lines_applied,
            lines_withheld: self.lines_withheld,
            lines_coin_after: self.lines_coin_after,
            lines_outside: self.lines_outside,
            lines_lossy: self.lines_lossy,
            ..Default::default()
        };
        for t in &self.ts {
            c.shots += t.shots;
            c.ext_shots += t.ext_shots;
            c.coin_shots += t.coin_shots;
        }
        if let Some(km) = &self.km {
            c.kmemo_entries = km.entries.len() as u64;
            c.kmemo_clears = km.clears;
            c.kmemo_law_clears = km.law_clears;
            c.kfast_laws = km.fast_laws;
        }
        c
    }

    pub(crate) fn ensure_slots(&mut self, nt: usize) {
        while self.ts.len() < nt {
            self.ts.push(ThreadState::new(&self.d));
        }
    }

    fn reserve_global_cspace(&mut self, extra_entries: usize) {
        let target_entries = self.chash.len() + extra_entries;
        if 2 * target_entries > self.cslot.len() {
            let mut new_len = self.cslot.len().max(1024);
            while 2 * target_entries > new_len {
                new_len *= 2;
            }
            let m = new_len - 1;
            let mut ns = vec![CSLOT_EMPTY; new_len];
            for &entry in &self.cslot {
                if entry != CSLOT_EMPTY {
                    let xu = (entry as u32) as usize;
                    let mut j = (self.chash[xu] as usize) & m;
                    while ns[j] != CSLOT_EMPTY {
                        j = (j + 1) & m;
                    }
                    ns[j] = entry;
                }
            }
            self.cslot = ns;
            self.cslot_mask = m;
        }
        self.centries.reserve(extra_entries);
        self.cdim.reserve(extra_entries);
        self.chash.reserve(extra_entries);
    }

    /// Append `data` into the active append chunk without ever reallocating a chunk that existing entries point into.
    #[inline]
    fn arena_append(&mut self, data: &[u64]) -> (u32, usize) {
        let len = data.len();
        let mut tail_idx = self.ctail as usize;
        if self.cchunks[tail_idx].len() + len > self.cchunks[tail_idx].capacity() {
            if self.cchunks[tail_idx].is_empty() {
                self.cchunks[tail_idx].reserve(len.max(512));
            } else {
                let cap = len.max((2 * self.cchunks[tail_idx].capacity()).min(1usize << 22));
                self.cchunks.push(Vec::with_capacity(cap));
                tail_idx = self.cchunks.len() - 1;
                self.ctail = tail_idx as u32;
            }
        }
        let tail = &mut self.cchunks[tail_idx];
        let off = tail.len();
        if len != 0 {
            tail.extend_from_slice(data);
        }
        (self.ctail, off)
    }

    /// Stage each worker's per-call C arena, intern new entries in deterministic block order, adopt
    /// an arena in O(1) zero-copy when >= 50% of its words are new (so `stored_words <= 2 * entry_words`
    /// always holds), and otherwise copy only the new entries into the append chunk and release the
    /// staged arena so repeated calls never leak recurring C-spaces.
    fn merge_fast_cspaces(
        &mut self,
        nt: usize,
        nb: usize,
        bt: &[usize],
        first_off: &[usize],
        first_len: &[usize],
    ) {
        let y_is_id = self.d.y_is_id;
        let mut est_entries = 0usize;
        for t in 0..nt {
            let local_n = self.ts[t].local_len();
            if local_n > 1 {
                est_entries += local_n - 1;
            }
        }
        if est_entries == 0 {
            return;
        }
        self.reserve_global_cspace(est_entries);
        let n0 = self.centries.len();
        let base = self.cchunks.len();
        let mut chunk_of = vec![u32::MAX; nt];
        let mut ts_all = std::mem::take(&mut self.ts);
        for t in 0..nt {
            if ts_all[t].local_len() > 1 {
                let data = if y_is_id {
                    std::mem::take(&mut ts_all[t].ckeys)
                } else {
                    std::mem::take(&mut ts_all[t].cvals)
                };
                chunk_of[t] = self.cchunks.len() as u32;
                self.cchunks.push(data);
            }
        }
        let n_staged = self.cchunks.len() - base;
        let mut new_words = vec![0usize; n_staged];
        for b in 0..nb {
            let flen = first_len[b];
            if flen == 0 {
                continue;
            }
            let f0 = first_off[b];
            let t = bt[b];
            let ch = chunk_of[t];
            let ts = &mut ts_all[t];
            let offs = if y_is_id { &ts.ckoff } else { &ts.cvoff };
            for i in f0..f0 + flen {
                let tu = ts.first_ids[i];
                if ts.remap[tu] < 0 {
                    let a = offs[tu];
                    let len = offs[tu + 1] - a;
                    let h = ts.chash[tu];
                    let (gid, inserted) = self.global_cspace_ref(ch, a, len, h);
                    if inserted {
                        new_words[ch as usize - base] += len;
                    }
                    ts.remap[tu] = gid as i32;
                }
            }
        }
        self.ts = ts_all;

        // Fast path: if every staged arena has >= 50% live words (always true on fresh single/multi-thread
        // batches), keep all staged chunks directly in place in O(1) with zero copies or entry rewrites.
        let mut all_adopt = true;
        for s in 0..n_staged {
            let total = self.cchunks[base + s].len();
            if total == 0 || 2 * new_words[s] < total {
                all_adopt = false;
                break;
            }
        }
        if all_adopt {
            return;
        }

        let mut staged: Vec<Vec<u64>> = self.cchunks.drain(base..).collect();
        let mut kept_ch = vec![u32::MAX; n_staged];
        for s in 0..n_staged {
            let total = staged[s].len();
            if total != 0 && 2 * new_words[s] >= total {
                kept_ch[s] = self.cchunks.len() as u32;
                self.cchunks.push(std::mem::take(&mut staged[s]));
            }
        }
        let n1 = self.centries.len();
        for id in n0..n1 {
            let e = self.centries[id];
            let s = e.chunk as usize - base;
            let kch = kept_ch[s];
            if kch != u32::MAX {
                self.centries[id].chunk = kch;
            } else {
                let len = e.len as usize;
                let (ch, off) = self.arena_append(&staged[s][e.off..e.off + len]);
                self.centries[id].chunk = ch;
                self.centries[id].off = off;
            }
        }
    }

    /// Intern an entry already stored in `self.cchunks[chunk][off..off+len]` (zero-copy!).
    #[inline]
    pub(crate) fn global_cspace_ref(
        &mut self,
        chunk: u32,
        off: usize,
        len: usize,
        h: u64,
    ) -> (usize, bool) {
        let mut i = (h as usize) & self.cslot_mask;
        let h_hi = h & 0xFFFF_FFFF_0000_0000;
        let cslot_p = self.cslot.as_ptr();
        let chash_p = self.chash.as_ptr();
        let cent_p = self.centries.as_ptr();
        let key_ptr = unsafe { self.cchunks.get_unchecked(chunk as usize).as_ptr().add(off) };
        let key = unsafe { std::slice::from_raw_parts(key_ptr, len) };
        unsafe {
            loop {
                let entry = *cslot_p.add(i);
                if entry == CSLOT_EMPTY {
                    break;
                }
                if (entry & 0xFFFF_FFFF_0000_0000) == h_hi {
                    let xu = (entry as u32) as usize;
                    if *chash_p.add(xu) == h {
                        let e = *cent_p.add(xu);
                        if e.len as usize == len {
                            let p = self
                                .cchunks
                                .get_unchecked(e.chunk as usize)
                                .as_ptr()
                                .add(e.off);
                            if std::slice::from_raw_parts(p, len) == key {
                                return (xu, false);
                            }
                        }
                    }
                }
                i = (i + 1) & self.cslot_mask;
            }
        }
        let id = self.chash.len();
        let dim = if self.d.wo != 0 {
            len / self.d.wo
        } else {
            0
        };
        if 2 * (id + 1) > self.cslot.len() {
            let new_len = self.cslot.len() * 2;
            let m = new_len - 1;
            let mut ns = vec![CSLOT_EMPTY; new_len];
            for &entry in &self.cslot {
                if entry != CSLOT_EMPTY {
                    let xu = (entry as u32) as usize;
                    let mut j = (self.chash[xu] as usize) & m;
                    while ns[j] != CSLOT_EMPTY {
                        j = (j + 1) & m;
                    }
                    ns[j] = entry;
                }
            }
            self.cslot = ns;
            self.cslot_mask = m;
            i = (h as usize) & m;
            while self.cslot[i] != CSLOT_EMPTY {
                i = (i + 1) & m;
            }
        }
        self.centries.push(CEntry {
            off,
            len: len as u32,
            chunk,
        });
        self.cdim.push(dim);
        self.chash.push(h);
        self.cslot[i] = cslot_pack(h, id);
        (id, true)
    }

    /// Sample `shots` shots, returning owned bit-packed `dets`, `obs`, `cspace`, and optional `fired`.
    pub fn sample(
        &mut self,
        shots: usize,
        seed: u64,
        threads: usize,
        first_block: u64,
        keep_fired: bool,
    ) -> Result<SampleOutput> {
        let det_len = shots
            .checked_mul(self.d.nb_d)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample: dets size overflow".into()))?;
        let obs_len = shots
            .checked_mul(self.d.nb_o)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample: obs size overflow".into()))?;
        let mut dets = Vec::<u8>::new();
        dets.try_reserve_exact(det_len)
            .map_err(|_| XtimError::Capacity("XdemSampler.sample: dets allocation failed".into()))?;
        let mut obs = Vec::<u8>::new();
        obs.try_reserve_exact(obs_len)
            .map_err(|_| XtimError::Capacity("XdemSampler.sample: obs allocation failed".into()))?;
        let mut cspace = Vec::<i32>::new();
        cspace
            .try_reserve_exact(shots)
            .map_err(|_| XtimError::Capacity("XdemSampler.sample: cspace allocation failed".into()))?;
        // SAFETY: capacity reserved and sample_into initializes every element in [0..shots).
        unsafe {
            dets.set_len(det_len);
            obs.set_len(obs_len);
            cspace.set_len(shots);
        }
        let mut fired = keep_fired.then(FiredLines::default);
        self.sample_into(
            shots,
            seed,
            threads,
            &mut dets,
            &mut obs,
            &mut cspace,
            first_block,
            fired.as_mut(),
        )?;
        Ok(SampleOutput {
            dets,
            obs,
            cspace,
            det_bytes: self.d.nb_d,
            obs_bytes: self.d.nb_o,
            fired,
        })
    }

    /// Sample into caller-supplied output slices (zero-allocation steady state).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_into(
        &mut self,
        shots: usize,
        seed: u64,
        threads: usize,
        dets: &mut [u8],
        obs: &mut [u8],
        cspace: &mut [i32],
        first_block: u64,
        fired: Option<&mut FiredLines>,
    ) -> Result<()> {
        let det_need = shots
            .checked_mul(self.d.nb_d)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample: dets size overflow".into()))?;
        let obs_need = shots
            .checked_mul(self.d.nb_o)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample: obs size overflow".into()))?;
        if dets.len() < det_need || obs.len() < obs_need || cspace.len() < shots {
            return Err(XtimError::InvalidArg(
                "XdemSampler.sample: output buffer too small".to_string(),
            ));
        }
        self.run_blocks(
            shots,
            seed,
            threads,
            first_block,
            dets,
            obs,
            cspace,
            false,
            None,
            fired,
        )
    }

    /// Post-selected sampling: `shots` attempted shots; returns survivors where `flags[d] != 0` are all 0.
    pub fn sample_ps(
        &mut self,
        shots: usize,
        seed: u64,
        threads: usize,
        flags: &[u8],
        first_block: u64,
        keep_fired: bool,
    ) -> Result<PsSampleOutput> {
        let det_len = shots
            .checked_mul(self.d.nb_d)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample_ps: dets size overflow".into()))?;
        let obs_len = shots
            .checked_mul(self.d.nb_o)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample_ps: obs size overflow".into()))?;
        let mut dets = Vec::<u8>::new();
        dets.try_reserve_exact(det_len)
            .map_err(|_| XtimError::Capacity("XdemSampler.sample_ps: dets allocation failed".into()))?;
        let mut obs = Vec::<u8>::new();
        obs.try_reserve_exact(obs_len)
            .map_err(|_| XtimError::Capacity("XdemSampler.sample_ps: obs allocation failed".into()))?;
        let mut cspace = Vec::<i32>::new();
        cspace
            .try_reserve_exact(shots)
            .map_err(|_| XtimError::Capacity("XdemSampler.sample_ps: cspace allocation failed".into()))?;
        // SAFETY: first counts.passed rows are written before truncation.
        unsafe {
            dets.set_len(det_len);
            obs.set_len(obs_len);
            cspace.set_len(shots);
        }
        let mut fired = keep_fired.then(FiredLines::default);
        let counts = self.sample_ps_into(
            shots,
            seed,
            threads,
            flags,
            &mut dets,
            &mut obs,
            &mut cspace,
            first_block,
            fired.as_mut(),
        )?;
        let passed = counts.passed as usize;
        dets.truncate(passed * self.d.nb_d);
        obs.truncate(passed * self.d.nb_o);
        cspace.truncate(passed);
        Ok(PsSampleOutput {
            dets,
            obs,
            cspace,
            det_bytes: self.d.nb_d,
            obs_bytes: self.d.nb_o,
            counts,
            fired,
        })
    }

    /// Post-selected sampling into caller-supplied slices of capacity `shots` rows.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_ps_into(
        &mut self,
        shots: usize,
        seed: u64,
        threads: usize,
        flags: &[u8],
        dets: &mut [u8],
        obs: &mut [u8],
        cspace: &mut [i32],
        first_block: u64,
        fired: Option<&mut FiredLines>,
    ) -> Result<PsCounts> {
        if flags.len() != self.d.d {
            return Err(XtimError::InvalidArg(format!(
                "XdemSampler.sample_ps: the mask needs {} entries (got {})",
                self.d.d,
                flags.len()
            )));
        }
        let det_need = shots
            .checked_mul(self.d.nb_d)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample_ps: dets size overflow".into()))?;
        let obs_need = shots
            .checked_mul(self.d.nb_o)
            .ok_or_else(|| XtimError::Capacity("XdemSampler.sample_ps: obs size overflow".into()))?;
        if dets.len() < det_need || obs.len() < obs_need || cspace.len() < shots {
            return Err(XtimError::InvalidArg(
                "XdemSampler.sample_ps: output buffer too small".to_string(),
            ));
        }
        let same = self.ps_built
            && self
                .ps_flags
                .iter()
                .zip(flags.iter())
                .all(|(&a, &b)| (a != 0) == (b != 0));
        if !same {
            self.ps_built = false;
            self.ps_flags = flags.iter().map(|&x| u8::from(x != 0)).collect();
            self.ps = XdemSpanTest::new(
                self.d.d,
                &self.ps_flags,
                &self.d.img,
                self.d.a_cnt,
                self.d.wf,
            );
            self.ps_built = true;
        }
        let mut counts = PsCounts {
            attempts: shots as u64,
            passed: 0,
            early: 0,
        };
        self.run_blocks(
            shots,
            seed,
            threads,
            first_block,
            dets,
            obs,
            cspace,
            true,
            Some(&mut counts),
            fired,
        )?;
        Ok(counts)
    }

    /// Exact law of a forced line multiset (offset + coin basis in File bit layout) and `dim C`.
    pub fn law_of(&mut self, line_ids: &[i32]) -> Result<(Bits, Vec<Bits>, usize)> {
        self.ensure_slots(1);
        let mut row = vec![0u64; self.d.w + 1];
        let mut ext = Vec::new();
        self.d.canonical_ids(line_ids, "law_of", Some(&mut row), &mut ext)?;
        let mut rows = Vec::new();
        let kind = if !ext.is_empty() {
            let t = &mut self.ts[0];
            self.d.compose_ext(t, &ext);
            self.d.law_coins(t, &mut row, &mut rows)?
        } else {
            0
        };
        let dim = self.d.law_dim(&self.ts[0], kind);
        let offset = to_file_bits(&row, self.d.d, self.d.o, self.d.wd, self.d.wf);
        let mut coins = Vec::with_capacity(if self.d.wf > 0 { rows.len() / self.d.wf } else { 0 });
        if self.d.wf > 0 {
            for chunk in rows.chunks_exact(self.d.wf) {
                coins.push(to_file_bits(chunk, self.d.d, self.d.o, self.d.wd, self.d.wf));
            }
        }
        Ok((offset, coins, dim))
    }

    /// Exact conditioned law summary of a line multiset under a post-selection mask (`XdemSampler.law`).
    pub fn law(&mut self, line_ids: &[i32], mask: &[u8]) -> Result<LawSummary> {
        let (off, coins, _) = self.law_of(line_ids)?;
        law_summary(self.d.d, self.d.o, &off, &coins, mask)
    }

    /// Score bit-packed observables against proposed `flips` (`shots * O` bytes of 0/1) using `cspace`.
    pub fn score(
        &self,
        shots: usize,
        obs: &[u8],
        cspace: &[i32],
        flips: &[u8],
        out: &mut [f64],
    ) -> Result<()> {
        if obs.len() < shots * self.d.nb_o
            || cspace.len() < shots
            || flips.len() < shots * self.d.o
            || out.len() < shots
        {
            return Err(XtimError::InvalidArg(
                "XdemSampler.score: input/output slice too small".to_string(),
            ));
        }
        #[inline(always)]
        fn pow2_neg(dim: usize) -> f64 {
            if dim <= 1022 {
                f64::from_bits(((1023usize - dim) as u64) << 52)
            } else {
                2.0f64.powi(-(dim as i32))
            }
        }
        let last = if (self.d.o & 63) != 0 {
            (1u64 << (self.d.o & 63)) - 1
        } else {
            !0u64
        };
        let n_cs = self.num_cspaces();
        if self.d.wo <= 1 {
            let nb_o = self.d.nb_o;
            let o = self.d.o;
            for s in 0..shots {
                let id = cspace[s];
                if id < 0 || id as usize >= n_cs {
                    return Err(XtimError::InvalidArg(format!(
                        "XdemSampler.score: cspace id {id} at shot {s} is not in this sampler's table"
                    )));
                }
                let mut x = 0u64;
                let ob = &obs[s * nb_o..(s + 1) * nb_o];
                for (b, &byte) in ob.iter().enumerate() {
                    x |= (byte as u64) << (8 * b);
                }
                x &= last;
                let f = &flips[s * o..(s + 1) * o];
                let mut bad = 0u8;
                for (oi, &fv) in f.iter().enumerate() {
                    bad |= fv;
                    x ^= ((fv & 1) as u64) << oi;
                }
                if bad > 1 {
                    return Err(XtimError::InvalidArg(
                        "XdemSampler.score: flips must be 0 or 1".to_string(),
                    ));
                }
                let c = self.cspace_slice(id as usize);
                if c.is_empty() {
                    out[s] = if x != 0 { 0.0 } else { 1.0 };
                    continue;
                }
                for &ci in c {
                    let pi = 63 - ci.leading_zeros() as usize;
                    x ^= ci & 0u64.wrapping_sub((x >> pi) & 1);
                }
                out[s] = if x != 0 { 0.0 } else { pow2_neg(c.len()) };
            }
            return Ok(());
        }
        if self.d.wo == 2 {
            let nb_o = self.d.nb_o;
            let o = self.d.o;
            let last128: u128 = u64::MAX as u128 | ((last as u128) << 64);
            for s in 0..shots {
                let id = cspace[s];
                if id < 0 || id as usize >= n_cs {
                    return Err(XtimError::InvalidArg(format!(
                        "XdemSampler.score: cspace id {id} at shot {s} is not in this sampler's table"
                    )));
                }
                let mut raw = [0u8; 16];
                raw[..nb_o].copy_from_slice(&obs[s * nb_o..(s + 1) * nb_o]);
                let mut x = u128::from_le_bytes(raw) & last128;
                let f = &flips[s * o..(s + 1) * o];
                let mut bad = 0u8;
                let mut f_lo = 0u64;
                let mut f_hi = 0u64;
                for oi in 0..64 {
                    let fv = unsafe { *f.get_unchecked(oi) };
                    bad |= fv;
                    f_lo |= ((fv & 1) as u64) << oi;
                }
                for oi in 64..o {
                    let fv = unsafe { *f.get_unchecked(oi) };
                    bad |= fv;
                    f_hi |= ((fv & 1) as u64) << (oi - 64);
                }
                if bad > 1 {
                    return Err(XtimError::InvalidArg(
                        "XdemSampler.score: flips must be 0 or 1".to_string(),
                    ));
                }
                x ^= (f_lo as u128) | ((f_hi as u128) << 64);
                let c = self.cspace_slice(id as usize);
                let dim = self.cdim[id as usize];
                let cp = c.as_ptr();
                for i in 0..dim {
                    let ci = unsafe {
                        (*cp.add(2 * i) as u128) | ((*cp.add(2 * i + 1) as u128) << 64)
                    };
                    let pi = 127 - ci.leading_zeros() as usize;
                    x ^= ci & 0u128.wrapping_sub(((x >> pi) as u128) & 1);
                }
                out[s] = if x != 0 { 0.0 } else { pow2_neg(dim) };
            }
            return Ok(());
        }
        let wo = self.d.wo;
        let nb_o = self.d.nb_o;
        let o = self.d.o;
        let mut w = vec![0u64; wo];
        for s in 0..shots {
            let id = cspace[s];
            if id < 0 || id as usize >= n_cs {
                return Err(XtimError::InvalidArg(format!(
                    "XdemSampler.score: cspace id {id} at shot {s} is not in this sampler's table"
                )));
            }
            w.fill(0);
            if nb_o > 0 {
                // SAFETY: w has wo*8 >= nb_o bytes, little-endian bit layout matches C++.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        obs.as_ptr().add(s * nb_o),
                        w.as_mut_ptr() as *mut u8,
                        nb_o,
                    );
                }
                w[wo - 1] &= last;
            }
            let f = &flips[s * o..(s + 1) * o];
            let mut bad = 0u8;
            for (oi, &fv) in f.iter().enumerate() {
                bad |= fv;
                w[oi >> 6] ^= ((fv & 1) as u64) << (oi & 63);
            }
            if bad > 1 {
                return Err(XtimError::InvalidArg(
                    "XdemSampler.score: flips must be 0 or 1".to_string(),
                ));
            }
            let c = self.cspace_slice(id as usize);
            let dim = self.cdim[id as usize];
            let mut hi_w = wo - 1;
            for i in 0..dim {
                let row = &c[i * wo..(i + 1) * wo];
                while hi_w > 0 && row[hi_w] == 0 {
                    hi_w -= 1;
                }
                let pi = hi_w * 64 + 63 - row[hi_w].leading_zeros() as usize;
                let mask = 0u64.wrapping_sub((w[hi_w] >> (pi & 63)) & 1);
                for k in 0..=hi_w {
                    w[k] ^= row[k] & mask;
                }
            }
            let mut nz = 0u64;
            for &wk in &w {
                nz |= wk;
            }
            out[s] = if nz != 0 { 0.0 } else { pow2_neg(dim) };
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_blocks(
        &mut self,
        shots: usize,
        seed: u64,
        threads: usize,
        first_block: u64,
        dets: &mut [u8],
        obs: &mut [u8],
        cspace: &mut [i32],
        use_ps: bool,
        mut pc: Option<&mut PsCounts>,
        mut fired: Option<&mut FiredLines>,
    ) -> Result<()> {
        if threads < 1 {
            return Err(XtimError::InvalidArg(
                "XdemSampler.sample: threads must be >= 1".to_string(),
            ));
        }
        if let Some(f) = fired.as_deref_mut() {
            f.off.clear();
            f.off.push(0);
            f.ids.clear();
        }
        let nb = (shots + BLOCK_SHOTS - 1) / BLOCK_SHOTS;
        if nb == 0 {
            return Ok(());
        }
        if first_block > u64::MAX - nb as u64 {
            return Err(XtimError::InvalidArg(
                "XdemSampler.sample: first_block out of range".to_string(),
            ));
        }
        let nt = threads.min(nb);
        self.ensure_slots(nt);

        let keep_fired = fired.is_some();
        for t in 0..nt {
            let ts = &mut self.ts[t];
            ts.ps_early = 0;
            ts.first_ids.clear();
            let want = ((BLOCK_SHOTS as f64) * self.d.mean_ext * 1.25) as usize + BLOCK_SHOTS;
            if ts.epair.len() < want {
                ts.epair.resize(want, 0);
            }
            if keep_fired {
                ts.fcnt.clear();
                ts.fids.clear();
                let per_t_shots = shots.min(((nb + nt - 1) / nt) * BLOCK_SHOTS);
                let est = ((per_t_shots as f64) * self.d.mean_fired * 1.05) as usize + BLOCK_SHOTS;
                if ts.fids.capacity() < est {
                    ts.fids.reserve(est - ts.fids.len());
                }
            }
        }
        if let Some(f) = fired.as_deref_mut() {
            if !use_ps {
                // SAFETY: every entry [1..=shots] is written before reading.
                f.off = unsafe { alloc_uninit_vec::<i64>(shots + 1) };
                f.off[0] = 0;
            }
        }

        let fresh_1t = nt == 1 && self.num_cspaces() == 1 && self.ts[0].local_len() == 1;
        let d_ref = &self.d;
        let ps_ref = if use_ps { Some(&self.ps) } else { None };
        let nb_d = d_ref.nb_d;
        let nb_o = d_ref.nb_o;

        // Per-block metadata written exclusively by the single worker claiming block `b`.
        let mut fc0 = vec![0usize; if keep_fired { nb } else { 0 }];
        let mut fid0 = vec![0usize; if keep_fired { nb } else { 0 }];
        let mut fid1 = vec![0usize; if keep_fired { nb } else { 0 }];
        let mut kept = vec![0usize; if use_ps { nb } else { 0 }];
        let mut dst = vec![0usize; if use_ps { nb } else { 0 }];
        let mut first_off = vec![0usize; nb];
        let mut first_len = vec![0usize; nb];
        let mut bt = vec![0usize; nb];

        if nt == 1 {
            let ts = &mut self.ts[0];
            let mut cursor = 0usize;
            for b in 0..nb {
                let s0 = b * BLOCK_SHOTS;
                let n = BLOCK_SHOTS.min(shots - s0);
                bt[b] = 0;
                first_off[b] = ts.first_ids.len();
                if keep_fired {
                    fc0[b] = ts.fcnt.len();
                    fid0[b] = ts.fids.len();
                }
                if use_ps {
                    let r0 = cursor;
                    dst[b] = r0;
                    let d_sl = &mut dets[r0 * nb_d..(r0 + n) * nb_d];
                    let o_sl = &mut obs[r0 * nb_o..(r0 + n) * nb_o];
                    let c_sl = &mut cspace[r0..r0 + n];
                    if keep_fired {
                        d_ref.run_one_block::<true, true>(
                            ts,
                            seed,
                            first_block + b as u64,
                            n,
                            d_sl,
                            o_sl,
                            c_sl,
                            None,
                            ps_ref,
                            &mut kept[b],
                        )?;
                    } else {
                        d_ref.run_one_block::<true, false>(
                            ts,
                            seed,
                            first_block + b as u64,
                            n,
                            d_sl,
                            o_sl,
                            c_sl,
                            None,
                            ps_ref,
                            &mut kept[b],
                        )?;
                    }
                    cursor += kept[b];
                } else {
                    let mut unused = 0usize;
                    let d_sl = &mut dets[s0 * nb_d..(s0 + n) * nb_d];
                    let o_sl = &mut obs[s0 * nb_o..(s0 + n) * nb_o];
                    let c_sl = &mut cspace[s0..s0 + n];
                    if let Some(f) = fired.as_deref_mut() {
                        let foff_sl = &mut f.off[s0 + 1..s0 + 1 + n];
                        d_ref.run_one_block::<false, true>(
                            ts,
                            seed,
                            first_block + b as u64,
                            n,
                            d_sl,
                            o_sl,
                            c_sl,
                            Some(foff_sl),
                            None,
                            &mut unused,
                        )?;
                    } else {
                        d_ref.run_one_block::<false, false>(
                            ts,
                            seed,
                            first_block + b as u64,
                            n,
                            d_sl,
                            o_sl,
                            c_sl,
                            None,
                            None,
                            &mut unused,
                        )?;
                    }
                }
                first_len[b] = ts.first_ids.len() - first_off[b];
                if keep_fired {
                    fid1[b] = ts.fids.len();
                }
            }
            if let Some(f) = fired.as_deref_mut() {
                if !use_ps {
                    std::mem::swap(&mut f.ids, &mut ts.fids);
                } else {
                    let mut rb = vec![0usize; nb + 1];
                    let mut ib = vec![0usize; nb + 1];
                    for b in 0..nb {
                        rb[b + 1] = rb[b] + kept[b];
                        ib[b + 1] = ib[b] + (fid1[b] - fid0[b]);
                    }
                    f.off = unsafe { alloc_uninit_vec::<i64>(rb[nb] + 1) };
                    f.off[0] = 0;
                    f.ids = unsafe { alloc_uninit_vec::<i32>(ib[nb]) };
                    for b in 0..nb {
                        let m = rb[b + 1] - rb[b];
                        let base = ib[b] as i64;
                        for i in 0..m {
                            f.off[rb[b] + 1 + i] = base + ts.fcnt[fc0[b] + i] as i64;
                        }
                        if ib[b + 1] > ib[b] {
                            f.ids[ib[b]..ib[b + 1]]
                                .copy_from_slice(&ts.fids[fid0[b]..fid1[b]]);
                        }
                    }
                }
            }
        } else {
            // Multi-threaded execution using persistent WorkerPool + chunked block claiming (reduces
            // thread-spawn latency, atomic contention, and 7-array cache-line false sharing).
            struct SendPtr<T>(*mut T);
            impl<T> Clone for SendPtr<T> {
                fn clone(&self) -> Self {
                    *self
                }
            }
            impl<T> Copy for SendPtr<T> {}
            impl<T> SendPtr<T> {
                #[inline(always)]
                fn ptr(self) -> *mut T {
                    self.0
                }
            }
            unsafe impl<T> Send for SendPtr<T> {}
            unsafe impl<T> Sync for SendPtr<T> {}

            let chunk_b = (nb / (8 * nt)).clamp(1, 8);
            let next = AtomicUsize::new(0);
            let dets_p = SendPtr(dets.as_mut_ptr());
            let obs_p = SendPtr(obs.as_mut_ptr());
            let cs_p = SendPtr(cspace.as_mut_ptr());
            let fc0_p = SendPtr(fc0.as_mut_ptr());
            let fid0_p = SendPtr(fid0.as_mut_ptr());
            let fid1_p = SendPtr(fid1.as_mut_ptr());
            let kept_p = SendPtr(kept.as_mut_ptr());
            let dst_p = SendPtr(dst.as_mut_ptr());
            let foff_blk_p = SendPtr(first_off.as_mut_ptr());
            let flen_blk_p = SendPtr(first_len.as_mut_ptr());
            let bt_p = SendPtr(bt.as_mut_ptr());
            let foff_init_p = SendPtr(
                fired
                    .as_deref_mut()
                    .filter(|_| !use_ps)
                    .map_or(std::ptr::null_mut(), |f| f.off.as_mut_ptr()),
            );

            // Barrier + fired merge state.
            struct MergeState {
                bar_in: usize,
                bar_open: bool,
                do_merge: bool,
                rb: Vec<usize>,
                ib: Vec<usize>,
                fired_off: *mut i64,
                fired_ids: *mut i32,
            }
            unsafe impl Send for MergeState {}
            let merge_mu = Mutex::new(MergeState {
                bar_in: 0,
                bar_open: false,
                do_merge: false,
                rb: Vec::new(),
                ib: Vec::new(),
                fired_off: std::ptr::null_mut(),
                fired_ids: std::ptr::null_mut(),
            });
            let merge_cv = Condvar::new();
            let fired_mu = Mutex::new(fired);
            let errs: Vec<Mutex<Option<(usize, XtimError)>>> =
                (0..nt).map(|_| Mutex::new(None)).collect();

            let ts_p = SendPtr(self.ts.as_mut_ptr());
            let pool = self.pool.get_or_insert_with(WorkerPool::new);
            let work = |t: usize| {
                // SAFETY: each worker `t in 0..nt` exclusively accesses `ts[t]`.
                let ts = unsafe { &mut *ts_p.ptr().add(t) };
                'outer: loop {
                    let b0 = next.fetch_add(chunk_b, Ordering::Relaxed);
                    if b0 >= nb {
                        break;
                    }
                    let b1 = (b0 + chunk_b).min(nb);
                    for b in b0..b1 {
                        let s0 = b * BLOCK_SHOTS;
                        let n = BLOCK_SHOTS.min(shots - s0);
                        let f_start = ts.first_ids.len();
                        // SAFETY: block `b` is claimed exclusively by this thread.
                        unsafe {
                            *bt_p.ptr().add(b) = t;
                            *foff_blk_p.ptr().add(b) = f_start;
                            if keep_fired {
                                *fc0_p.ptr().add(b) = ts.fcnt.len();
                                *fid0_p.ptr().add(b) = ts.fids.len();
                            }
                        }
                        let res = if use_ps {
                            unsafe {
                                *dst_p.ptr().add(b) = s0;
                                let d_sl = std::slice::from_raw_parts_mut(
                                    dets_p.ptr().add(s0 * nb_d),
                                    n * nb_d,
                                );
                                let o_sl = std::slice::from_raw_parts_mut(
                                    obs_p.ptr().add(s0 * nb_o),
                                    n * nb_o,
                                );
                                let c_sl = std::slice::from_raw_parts_mut(cs_p.ptr().add(s0), n);
                                let k_ref = &mut *kept_p.ptr().add(b);
                                if keep_fired {
                                    d_ref.run_one_block::<true, true>(
                                        ts,
                                        seed,
                                        first_block + b as u64,
                                        n,
                                        d_sl,
                                        o_sl,
                                        c_sl,
                                        None,
                                        ps_ref,
                                        k_ref,
                                    )
                                } else {
                                    d_ref.run_one_block::<true, false>(
                                        ts,
                                        seed,
                                        first_block + b as u64,
                                        n,
                                        d_sl,
                                        o_sl,
                                        c_sl,
                                        None,
                                        ps_ref,
                                        k_ref,
                                    )
                                }
                            }
                        } else {
                            let mut unused = 0usize;
                            unsafe {
                                let d_sl = std::slice::from_raw_parts_mut(
                                    dets_p.ptr().add(s0 * nb_d),
                                    n * nb_d,
                                );
                                let o_sl = std::slice::from_raw_parts_mut(
                                    obs_p.ptr().add(s0 * nb_o),
                                    n * nb_o,
                                );
                                let c_sl = std::slice::from_raw_parts_mut(cs_p.ptr().add(s0), n);
                                if keep_fired {
                                    let foff_sl = std::slice::from_raw_parts_mut(
                                        foff_init_p.ptr().add(s0 + 1),
                                        n,
                                    );
                                    d_ref.run_one_block::<false, true>(
                                        ts,
                                        seed,
                                        first_block + b as u64,
                                        n,
                                        d_sl,
                                        o_sl,
                                        c_sl,
                                        Some(foff_sl),
                                        None,
                                        &mut unused,
                                    )
                                } else {
                                    d_ref.run_one_block::<false, false>(
                                        ts,
                                        seed,
                                        first_block + b as u64,
                                        n,
                                        d_sl,
                                        o_sl,
                                        c_sl,
                                        None,
                                        None,
                                        &mut unused,
                                    )
                                }
                            }
                        };
                        unsafe {
                            *flen_blk_p.ptr().add(b) = ts.first_ids.len() - f_start;
                        }
                        if let Err(e) = res {
                            *errs[t].lock().unwrap() = Some((b, e));
                            next.store(nb, Ordering::Relaxed);
                            break 'outer;
                        }
                        if keep_fired {
                            unsafe {
                                *fid1_p.ptr().add(b) = ts.fids.len();
                            }
                        }
                    }
                }
                if !keep_fired {
                    return;
                }
                // Barrier before parallel fired merge.
                let is_last = {
                    let mut st = merge_mu.lock().unwrap();
                    st.bar_in += 1;
                    if st.bar_in == nt {
                        true
                    } else {
                        while !st.bar_open {
                            st = merge_cv.wait(st).unwrap();
                        }
                        false
                    }
                };
                if is_last {
                    let ok = errs.iter().all(|m| m.lock().unwrap().is_none());
                    let mut rb = vec![0usize; nb + 1];
                    let mut ib = vec![0usize; nb + 1];
                    let mut fired_off = std::ptr::null_mut();
                    let mut fired_ids = std::ptr::null_mut();
                    if ok {
                        for b in 0..nb {
                            let rows_b = if use_ps {
                                unsafe { *kept_p.ptr().add(b) }
                            } else {
                                BLOCK_SHOTS.min(shots - b * BLOCK_SHOTS)
                            };
                            rb[b + 1] = rb[b] + rows_b;
                            ib[b + 1] = ib[b]
                                + unsafe { *fid1_p.ptr().add(b) - *fid0_p.ptr().add(b) };
                        }
                        let mut fg = fired_mu.lock().unwrap();
                        if let Some(f) = fg.as_deref_mut() {
                            if use_ps {
                                f.off = unsafe { alloc_uninit_vec::<i64>(rb[nb] + 1) };
                                f.off[0] = 0;
                            }
                            f.ids = unsafe { alloc_uninit_vec::<i32>(ib[nb]) };
                            fired_off = f.off.as_mut_ptr();
                            fired_ids = f.ids.as_mut_ptr();
                        }
                    }
                    let mut st = merge_mu.lock().unwrap();
                    st.rb = rb;
                    st.ib = ib;
                    st.fired_off = fired_off;
                    st.fired_ids = fired_ids;
                    st.do_merge = ok;
                    st.bar_open = true;
                    merge_cv.notify_all();
                }
                let (do_merge, rb_ptr, ib_ptr, off_p, ids_p) = {
                    let st = merge_mu.lock().unwrap();
                    (
                        st.do_merge,
                        st.rb.as_ptr(),
                        st.ib.as_ptr(),
                        st.fired_off,
                        st.fired_ids,
                    )
                };
                if do_merge {
                    for b in 0..nb {
                        if unsafe { *bt_p.ptr().add(b) } != t {
                            continue;
                        }
                        unsafe {
                            let rb0 = *rb_ptr.add(b);
                            let rb1 = *rb_ptr.add(b + 1);
                            let ib0 = *ib_ptr.add(b);
                            let ib1 = *ib_ptr.add(b + 1);
                            let o = off_p.add(rb0 + 1);
                            let m = rb1 - rb0;
                            if use_ps {
                                let c0 = *fc0_p.ptr().add(b);
                                let base = ib0 as i64;
                                for i in 0..m {
                                    *o.add(i) = base + ts.fcnt[c0 + i] as i64;
                                }
                            } else {
                                let delta = ib0 as i64 - (*fid0_p.ptr().add(b) as i64);
                                if delta != 0 {
                                    for i in 0..m {
                                        *o.add(i) += delta;
                                    }
                                }
                            }
                            if ib1 > ib0 {
                                let f0 = *fid0_p.ptr().add(b);
                                std::ptr::copy_nonoverlapping(
                                    ts.fids.as_ptr().add(f0),
                                    ids_p.add(ib0),
                                    ib1 - ib0,
                                );
                            }
                        }
                    }
                }
            };
            pool.execute(nt, &work);

            // Propagate error from lowest failing block.
            let mut best_err: Option<(usize, XtimError)> = None;
            for m in errs {
                if let Some((b, e)) = m.into_inner().unwrap() {
                    if best_err.as_ref().map_or(true, |(bb, _)| b < *bb) {
                        best_err = Some((b, e));
                    }
                }
            }
            if let Some((_, e)) = best_err {
                return Err(e);
            }
        }

        // Deterministic global C-table merge in block order (zero-copy chunk adoption!).
        let y_is_id = self.d.y_is_id;
        if fresh_1t {
            let k = self.ts[0].local_len();
            if k > 1 {
                let wo = self.d.wo;
                let ts0 = &mut self.ts[0];
                let (data, offs) = if y_is_id {
                    (
                        std::mem::take(&mut ts0.ckeys),
                        std::mem::take(&mut ts0.ckoff),
                    )
                } else {
                    (
                        std::mem::take(&mut ts0.cvals),
                        std::mem::take(&mut ts0.cvoff),
                    )
                };
                let chunk = self.cchunks.len() as u32;
                self.cchunks.push(data);
                self.centries = (0..k)
                    .map(|i| CEntry {
                        off: offs[i],
                        len: (offs[i + 1] - offs[i]) as u32,
                        chunk,
                    })
                    .collect();
                self.chash = std::mem::take(&mut ts0.chash);
                self.cslot = std::mem::take(&mut ts0.cslot);
                self.cslot_mask = ts0.cmask;
                self.cdim = if wo != 0 {
                    (0..k).map(|i| (offs[i + 1] - offs[i]) / wo).collect()
                } else {
                    vec![0; k]
                };
                ts0.reset_local_cspace();
            }
            if use_ps {
                let mut at = 0usize;
                for b in 0..nb {
                    let k = kept[b];
                    if k > 0 && dst[b] != at {
                        if nb_d > 0 {
                            dets.copy_within(dst[b] * nb_d..(dst[b] + k) * nb_d, at * nb_d);
                        }
                        if nb_o > 0 {
                            obs.copy_within(dst[b] * nb_o..(dst[b] + k) * nb_o, at * nb_o);
                        }
                        cspace.copy_within(dst[b]..dst[b] + k, at);
                    }
                    at += k;
                }
                if let Some(counts) = pc.as_deref_mut() {
                    counts.passed = at as u64;
                    counts.early += self.ts[0].ps_early;
                }
            }
            self.shots_total += shots as u64;
            return Ok(());
        }

        // Staged compaction merge: keeps an arena in place when >= 50% of its words are new,
        // else copies new entries to the append chunk and drops the staged arena.
        self.merge_fast_cspaces(nt, nb, &bt, &first_off, &first_len);

        if use_ps {
            let mut at = 0usize;
            for b in 0..nb {
                let k = kept[b];
                if k > 0 && dst[b] != at {
                    if nb_d > 0 {
                        dets.copy_within(dst[b] * nb_d..(dst[b] + k) * nb_d, at * nb_d);
                    }
                    if nb_o > 0 {
                        obs.copy_within(dst[b] * nb_o..(dst[b] + k) * nb_o, at * nb_o);
                    }
                    cspace.copy_within(dst[b]..dst[b] + k, at);
                }
                let ts = &self.ts[bt[b]];
                if ts.local_len() > 1 {
                    let remap = &ts.remap;
                    for c in &mut cspace[at..at + k] {
                        *c = remap[*c as usize];
                    }
                }
                at += k;
            }
            if let Some(counts) = pc.as_deref_mut() {
                counts.passed = at as u64;
                for t in 0..nt {
                    counts.early += self.ts[t].ps_early;
                }
            }
        } else {
            for b in 0..nb {
                let ts = &self.ts[bt[b]];
                if ts.local_len() <= 1 {
                    continue;
                }
                let remap = &ts.remap;
                let s0 = b * BLOCK_SHOTS;
                let s1 = shots.min(s0 + BLOCK_SHOTS);
                for c in &mut cspace[s0..s1] {
                    *c = remap[*c as usize];
                }
            }
        }
        for t in 0..nt {
            if self.ts[t].local_len() > 1 {
                self.ts[t].reset_local_cspace();
            }
        }
        self.shots_total += shots as u64;
        Ok(())
    }
}

impl SamplerData {
    fn build_beta(&mut self) -> Result<()> {
        self.fast1 = false;
        if self.a_cnt == 0 {
            self.fast1 = true;
            return Ok(());
        }
        if self.r > 64 {
            return self.build_multi();
        }
        let mut b_d: Vec<Vec<u64>> = Vec::new();
        let mut b_l: Vec<Vec<u64>> = Vec::new();
        let mut p_d: Vec<usize> = Vec::new();
        let mut p_l: Vec<usize> = Vec::new();
        let mut c_d = vec![0u64; self.a_cnt];
        let mut c_l = vec![0u64; self.a_cnt];
        let mut cr_d: Vec<usize> = Vec::new();
        let mut cr_l: Vec<usize> = Vec::new();

        for a in 0..self.a_cnt {
            let mut v = self.img[a * self.wf..(a + 1) * self.wf].to_vec();
            for i in 0..b_d.len() {
                let p = p_d[i];
                if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..self.wf {
                        v[w] ^= b_d[i][w];
                    }
                    c_d[a] ^= 1u64 << i;
                }
            }
            let mut pd = None;
            for w in 0..self.wd {
                if v[w] != 0 {
                    pd = Some(w * 64 + v[w].trailing_zeros() as usize);
                    break;
                }
            }
            if let Some(pd) = pd {
                if b_d.len() + b_l.len() >= 64 {
                    return self.build_multi();
                }
                c_d[a] ^= 1u64 << b_d.len();
                cr_d.push(a);
                p_d.push(pd);
                b_d.push(v);
                continue;
            }
            for i in 0..b_l.len() {
                let p = p_l[i];
                if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..self.wf {
                        v[w] ^= b_l[i][w];
                    }
                    c_l[a] ^= 1u64 << i;
                }
            }
            if let Some(ph) = highest(&v) {
                if b_d.len() + b_l.len() >= 64 {
                    return self.build_multi();
                }
                c_l[a] ^= 1u64 << b_l.len();
                cr_l.push(a);
                p_l.push(ph);
                b_l.push(v);
            }
        }

        let r_d = b_d.len();
        let r_l = b_l.len();
        self.rho = r_d + r_l;
        self.rho_l = r_l;
        self.rmask = if self.r >= 64 {
            !0u64
        } else if self.r > 0 {
            (1u64 << self.r) - 1
        } else {
            0
        };
        self.tc_c = vec![0u64; self.a_cnt];
        self.kc_c = vec![0u64; self.a_cnt];
        self.bb = vec![0u8; self.a_cnt];
        for a in 0..self.a_cnt {
            self.tc_c[a] = c_d[a] | if r_l > 0 { c_l[a] << r_d } else { 0 };
            self.kc_c[a] = self.axes[a].k.first().copied().unwrap_or(0);
            self.bb[a] = self.axes[a].b;
        }
        cr_d.extend_from_slice(&cr_l);
        self.creator = cr_d;
        let mut kg = vec![0u64; self.a_cnt];
        self.image_kappa(&self.tc_c, 1, &self.creator, &self.tc_c, 1, &mut kg, 1);
        self.kg_c = kg;

        let mut beta = Vec::with_capacity(self.rho);
        beta.extend(b_d.iter().cloned());
        beta.extend(b_l.iter().cloned());
        let ntab = (self.rho + 7) / 8;
        self.btab = vec![0u64; ntab * 256 * self.wf];
        for t in 0..ntab {
            for val in 1..256usize {
                let j = t * 8 + val.trailing_zeros() as usize;
                let prev = (t * 256 + (val & (val - 1))) * self.wf;
                let dst = (t * 256 + val) * self.wf;
                for w in 0..self.wf {
                    let bval = if j < self.rho { beta[j][w] } else { 0 };
                    self.btab[dst + w] = self.btab[prev + w] ^ bval;
                }
            }
        }
        self.beta_o = vec![0u64; self.rho * self.wo];
        for j in 0..self.rho {
            for w in 0..self.wo {
                self.beta_o[j * self.wo + w] = beta[j][self.wd + w];
            }
        }
        self.b_dd.clear();
        self.b_lo.clear();
        for v in &b_d {
            self.b_dd.extend_from_slice(&v[..self.wd]);
        }
        for v in &b_l {
            self.b_lo.extend_from_slice(&v[self.wd..]);
        }
        self.p_d = p_d;
        self.p_l = p_l.into_iter().map(|p| p - 64 * self.wd).collect();
        self.fast1 = true;

        // Pad tc_c / kg_c to wa * 64 and build CSR S_j + bb_bits + raw-gauge -> beta-coord map.
        let pad_a = self.wa * 64;
        self.tc_eq_kg = (0..self.a_cnt).all(|a| self.tc_c[a] == self.kg_c[a]);
        self.tc_c.resize(pad_a, 0);
        self.kg_c.resize(pad_a, 0);
        self.bb_bits = vec![0u64; self.wa];
        for a in 0..self.a_cnt {
            if self.bb[a] != 0 {
                self.bb_bits[a >> 6] |= 1u64 << (a & 63);
            }
        }
        self.sj_off.clear();
        self.sj_axes.clear();
        self.ch4_off.clear();
        self.ch4_bits.clear();
        self.ch4_m12.clear();
        self.ch4_m34.clear();
        self.ch4_m56.clear();
        self.ch4_m78.clear();
        self.ch4_m9p.clear();
        self.ch4_fix.clear();
        self.tc_nib_tab.clear();
        if self.a_cnt <= 2048 && self.rho > 0 {
            let mut cnt = vec![0u32; self.rho];
            let mut tot = 0usize;
            let mut ch_off = vec![0u32; self.a_cnt + 1];
            let mut ch_bits = Vec::<[u8; 4]>::new();
            let mut ch_m12 = vec![0u64; self.wa];
            let mut ch_m34 = vec![0u64; self.wa];
            let mut ch_m56 = vec![0u64; self.wa];
            let mut ch_m78 = vec![0u64; self.wa];
            let mut ch_m9p = vec![0u64; self.wa];
            let mut ch_fix = vec![[64u8, 65, 66, 67, 64, 65, 66, 67]; self.a_cnt];
            for a in 0..self.a_cnt {
                let mut g = self.tc_c[a];
                let mut bits = [0u8; 64];
                let mut nb = 0usize;
                while g != 0 {
                    let j = g.trailing_zeros() as usize;
                    cnt[j] += 1;
                    bits[nb] = j as u8;
                    nb += 1;
                    g &= g - 1;
                }
                tot += nb;
                if nb != 0 {
                    if nb <= 2 {
                        for k in nb..2 {
                            bits[k] = 64 + (k & 3) as u8;
                        }
                        ch_m12[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a][..2].copy_from_slice(&bits[..2]);
                    } else if nb <= 4 {
                        for k in nb..4 {
                            bits[k] = 64 + (k & 3) as u8;
                        }
                        ch_m34[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a][..4].copy_from_slice(&bits[..4]);
                    } else if nb <= 6 {
                        for k in nb..6 {
                            bits[k] = 64 + (k & 3) as u8;
                        }
                        ch_m56[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a][..6].copy_from_slice(&bits[..6]);
                    } else if nb <= 8 {
                        for k in nb..8 {
                            bits[k] = 64 + (k & 3) as u8;
                        }
                        ch_m78[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a].copy_from_slice(&bits[..8]);
                    } else {
                        let nch = (nb + 3) / 4;
                        for k in nb..(nch * 4) {
                            bits[k] = 64 + (k & 3) as u8;
                        }
                        ch_m9p[a >> 6] |= 1u64 << (a & 63);
                        for c in 0..nch {
                            ch_bits.push([
                                bits[4 * c],
                                bits[4 * c + 1],
                                bits[4 * c + 2],
                                bits[4 * c + 3],
                            ]);
                        }
                    }
                }
                ch_off[a + 1] = ch_bits.len() as u32;
            }
            self.ch4_off = ch_off;
            self.ch4_bits = ch_bits;
            self.ch4_m12 = ch_m12;
            self.ch4_m34 = ch_m34;
            self.ch4_m56 = ch_m56;
            self.ch4_m78 = ch_m78;
            self.ch4_m9p = ch_m9p;
            self.ch4_fix = ch_fix;
            if self.wa <= 32 {
                let mut ntab = vec![0u64; self.wa * 256];
                for w in 0..self.wa {
                    for nib in 0..16usize {
                        let b = w * 64 + nib * 4;
                        let g0 = self.tc_c[b];
                        let g1 = self.tc_c[b + 1];
                        let g2 = self.tc_c[b + 2];
                        let g3 = self.tc_c[b + 3];
                        let dst = &mut ntab[w * 256 + nib * 16..w * 256 + (nib + 1) * 16];
                        dst[0] = 0;
                        dst[1] = g0;
                        dst[2] = g1;
                        dst[3] = g0 ^ g1;
                        dst[4] = g2;
                        dst[5] = g2 ^ g0;
                        dst[6] = g2 ^ g1;
                        dst[7] = g2 ^ dst[3];
                        dst[8] = g3;
                        dst[9] = g3 ^ g0;
                        dst[10] = g3 ^ g1;
                        dst[11] = g3 ^ dst[3];
                        dst[12] = g3 ^ g2;
                        dst[13] = g3 ^ dst[5];
                        dst[14] = g3 ^ dst[6];
                        dst[15] = g3 ^ dst[7];
                    }
                }
                self.tc_nib_tab = ntab;
            }
            let mut off = vec![0u32; self.rho + 1];
            for j in 0..self.rho {
                off[j + 1] = off[j] + cnt[j];
            }
            let mut cur = off[..self.rho].to_vec();
            let mut axes = vec![0u16; tot];
            for a in 0..self.a_cnt {
                let mut g = self.tc_c[a];
                while g != 0 {
                    let j = g.trailing_zeros() as usize;
                    g &= g - 1;
                    axes[cur[j] as usize] = a as u16;
                    cur[j] += 1;
                }
            }
            self.sj_off = off;
            self.sj_axes = axes;
        }
        self.fast_tau_via_col = false;
        self.tau_mtab.clear();
        if self.tc_eq_kg && self.rho > 0 && self.rho <= 64 && self.r > 0 && self.r <= 64 {
            // Solve T_cr * U = K_cr for U[0..rho], then verify kc_c[a] == XOR_{j in tc_c[a]} U[j].
            let mut mat = [0u64; 64];
            let mut rhs = [0u64; 64];
            for i in 0..self.rho {
                let a = self.creator[i];
                mat[i] = self.tc_c[a];
                rhs[i] = self.kc_c[a];
            }
            let mut ok = true;
            for col in 0..self.rho {
                let bit = 1u64 << col;
                let mut piv = None;
                for row in col..self.rho {
                    if (mat[row] & bit) != 0 {
                        piv = Some(row);
                        break;
                    }
                }
                let Some(pr) = piv else {
                    ok = false;
                    break;
                };
                mat.swap(col, pr);
                rhs.swap(col, pr);
                let mp = mat[col];
                let rp = rhs[col];
                for row in 0..self.rho {
                    if row != col && (mat[row] & bit) != 0 {
                        mat[row] ^= mp;
                        rhs[row] ^= rp;
                    }
                }
            }
            if ok {
                for a in 0..self.a_cnt {
                    let mut got = 0u64;
                    let mut g = self.tc_c[a];
                    while g != 0 {
                        got ^= rhs[g.trailing_zeros() as usize];
                        g &= g - 1;
                    }
                    if got != self.kc_c[a] {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                let mut m_col = [0u64; 64];
                for j in 0..self.rho {
                    let mut u = rhs[j];
                    while u != 0 {
                        let b = u.trailing_zeros() as usize;
                        u &= u - 1;
                        m_col[b] |= 1u64 << j;
                    }
                }
                let nt = (self.r + 7) / 8;
                let mut tab = vec![0u64; nt * 256];
                for t in 0..nt {
                    for val in 1..256usize {
                        let b = t * 8 + val.trailing_zeros() as usize;
                        let prev = tab[t * 256 + (val & (val - 1))];
                        tab[t * 256 + val] = prev ^ if b < self.r { m_col[b] } else { 0 };
                    }
                }
                self.tau_mtab = tab;
                self.fast_tau_via_col = true;
            }
        }
        self.build_bitsliced_tables();
        Ok(())
    }

    /// Build compact upper-triangle pair CSR and per-row block masks for 128-shot bit-sliced
    /// `buildG` on symmetric `cw == 0` (`fast_tau_via_col`) and `cw == 2` (`gc_eq_kg`) circuits.
    fn build_bitsliced_tables(&mut self) {
        self.has_bitsliced = false;
        self.bs_min_m_sum = 0;
        self.bs_sj_off.clear();
        self.bs_sj_ax.clear();
        self.bs_bb_off.clear();
        self.bs_bb_ax.clear();
        self.bs_p1.clear();
        self.bs_p2.clear();
        self.bs_p3.clear();
        self.bs_p4_ij.clear();
        self.bs_p4_off.clear();
        self.bs_p4_ax.clear();
        self.bs_row_blk_mask.clear();

        let eligible = if self.cw == 0 {
            self.fast_tau_via_col
                && self.tc_eq_kg
                && self.a_cnt > 0
                && self.a_cnt <= 2048
                && self.rho > 0
                && self.rho <= 64
        } else if self.cw == 2 {
            self.gc_eq_kg
                && self.a_cnt > 0
                && self.a_cnt <= 2048
                && self.rho > 0
                && self.rho <= 128
        } else {
            false
        };
        if !eligible {
            return;
        }

        let r_dim = self.rho;
        let mut sum_pop = 0usize;
        let mut t_upper = 0usize;
        let mut sj_cnt = vec![0u32; r_dim];
        let mut bb_cnt = vec![0u32; r_dim];
        for a in 0..self.a_cnt {
            let g: u128 = if self.cw == 0 {
                self.tc_c[a] as u128
            } else {
                self.gc_128[a]
            };
            let nb = g.count_ones() as usize;
            if nb == 0 {
                continue;
            }
            sum_pop += nb;
            t_upper += nb * (nb - 1) / 2;
            let is_bb = self.bb[a] != 0;
            let mut lo = g as u64;
            while lo != 0 {
                let j = lo.trailing_zeros() as usize;
                lo &= lo - 1;
                sj_cnt[j] += 1;
                if is_bb {
                    bb_cnt[j] += 1;
                }
            }
            let mut hi = (g >> 64) as u64;
            while hi != 0 {
                let j = 64 + hi.trailing_zeros() as usize;
                hi &= hi - 1;
                sj_cnt[j] += 1;
                if is_bb {
                    bb_cnt[j] += 1;
                }
            }
        }
        if sum_pop == 0 || t_upper > 131_072 {
            return;
        }

        // Build full S_j and bb-subset S^{bb}_j CSR tables.
        let mut sj_off = vec![0u32; r_dim + 1];
        let mut bb_off = vec![0u32; r_dim + 1];
        for j in 0..r_dim {
            sj_off[j + 1] = sj_off[j] + sj_cnt[j];
            bb_off[j + 1] = bb_off[j] + bb_cnt[j];
        }
        let mut sj_cur = sj_off[..r_dim].to_vec();
        let mut bb_cur = bb_off[..r_dim].to_vec();
        let mut sj_ax = vec![0u16; sj_off[r_dim] as usize];
        let mut bb_ax = vec![0u16; bb_off[r_dim] as usize];
        let mut pair_cnt = vec![0u16; r_dim * r_dim];
        let mut bits = [0usize; 128];

        for a in 0..self.a_cnt {
            let g: u128 = if self.cw == 0 {
                self.tc_c[a] as u128
            } else {
                self.gc_128[a]
            };
            if g == 0 {
                continue;
            }
            let mut nb = 0usize;
            let mut lo = g as u64;
            while lo != 0 {
                let j = lo.trailing_zeros() as usize;
                lo &= lo - 1;
                bits[nb] = j;
                nb += 1;
            }
            let mut hi = (g >> 64) as u64;
            while hi != 0 {
                let j = 64 + hi.trailing_zeros() as usize;
                hi &= hi - 1;
                bits[nb] = j;
                nb += 1;
            }
            let is_bb = self.bb[a] != 0;
            for u in 0..nb {
                let i = bits[u];
                sj_ax[sj_cur[i] as usize] = a as u16;
                sj_cur[i] += 1;
                if is_bb {
                    bb_ax[bb_cur[i] as usize] = a as u16;
                    bb_cur[i] += 1;
                }
                let row_off = i * r_dim;
                for v in (u + 1)..nb {
                    pair_cnt[row_off + bits[v]] += 1;
                }
            }
        }

        // Partition nonzero upper-triangle pairs by intersection size (1, 2, 3, 4+)
        // and build per-row 8-column structural nonzero block masks.
        let mut row_blk_mask = vec![0u16; r_dim];
        for i in 0..r_dim {
            if sj_off[i] < sj_off[i + 1] {
                row_blk_mask[i] |= 1u16 << (i >> 3);
            }
        }
        let mut pair_slot = vec![u32::MAX; r_dim * r_dim];
        let mut p1 = Vec::<BsPair1>::new();
        let mut p2 = Vec::<BsPair2>::new();
        let mut p3 = Vec::<BsPair3>::new();
        let mut p4_ij = Vec::<[u16; 2]>::new();
        let mut p4_off = Vec::<u32>::new();
        let mut tot4 = 0usize;
        for i in 0..r_dim {
            let row_off = i * r_dim;
            for j in (i + 1)..r_dim {
                let c = pair_cnt[row_off + j] as usize;
                if c == 0 {
                    continue;
                }
                row_blk_mask[i] |= 1u16 << (j >> 3);
                row_blk_mask[j] |= 1u16 << (i >> 3);
                let ij0 = (row_off + j) as u16;
                let ij1 = (j * r_dim + i) as u16;
                match c {
                    1 => {
                        pair_slot[row_off + j] = p1.len() as u32;
                        p1.push(BsPair1 { ij0, ij1, a0: 0 });
                    }
                    2 => {
                        pair_slot[row_off + j] = p2.len() as u32;
                        p2.push(BsPair2 {
                            ij0,
                            ij1,
                            a0: 0,
                            a1: 0,
                        });
                    }
                    3 => {
                        pair_slot[row_off + j] = p3.len() as u32;
                        p3.push(BsPair3 {
                            ij0,
                            ij1,
                            a0: 0,
                            a1: 0,
                            a2: 0,
                        });
                    }
                    _ => {
                        pair_slot[row_off + j] = p4_ij.len() as u32;
                        p4_ij.push([ij0, ij1]);
                        p4_off.push(tot4 as u32);
                        tot4 += c;
                    }
                }
            }
        }
        p4_off.push(tot4 as u32);
        let mut p4_ax = vec![0u16; tot4];
        let mut p4_cur = p4_off[..p4_ij.len()].to_vec();
        let mut pair_seen = vec![0u16; r_dim * r_dim];

        for a in 0..self.a_cnt {
            let g: u128 = if self.cw == 0 {
                self.tc_c[a] as u128
            } else {
                self.gc_128[a]
            };
            if g == 0 {
                continue;
            }
            let mut nb = 0usize;
            let mut lo = g as u64;
            while lo != 0 {
                let j = lo.trailing_zeros() as usize;
                lo &= lo - 1;
                bits[nb] = j;
                nb += 1;
            }
            let mut hi = (g >> 64) as u64;
            while hi != 0 {
                let j = 64 + hi.trailing_zeros() as usize;
                hi &= hi - 1;
                bits[nb] = j;
                nb += 1;
            }
            for u in 0..nb {
                let row_off = bits[u] * r_dim;
                for v in (u + 1)..nb {
                    let idx = row_off + bits[v];
                    let c = pair_cnt[idx];
                    let sl = pair_slot[idx] as usize;
                    let seen = pair_seen[idx];
                    pair_seen[idx] = seen + 1;
                    match c {
                        1 => p1[sl].a0 = a as u16,
                        2 => {
                            if seen == 0 {
                                p2[sl].a0 = a as u16;
                            } else {
                                p2[sl].a1 = a as u16;
                            }
                        }
                        3 => match seen {
                            0 => p3[sl].a0 = a as u16,
                            1 => p3[sl].a1 = a as u16,
                            _ => p3[sl].a2 = a as u16,
                        },
                        _ => {
                            p4_ax[p4_cur[sl] as usize] = a as u16;
                            p4_cur[sl] += 1;
                        }
                    }
                }
            }
        }

        let tot_blks: usize = row_blk_mask.iter().map(|&m| m.count_ones() as usize).sum();
        let bs_work = 60 * self.wa + 4 * sum_pop + 2 * t_upper + 70 * tot_blks + 16 * r_dim;
        let avg_pop_x4 = ((4 * sum_pop) / self.a_cnt.max(1)).max(4);
        self.bs_min_m_sum = (bs_work * 4) / (avg_pop_x4 * 3);

        self.bs_sj_off = sj_off;
        self.bs_sj_ax = sj_ax;
        self.bs_bb_off = bb_off;
        self.bs_bb_ax = bb_ax;
        self.bs_p1 = p1;
        self.bs_p2 = p2;
        self.bs_p3 = p3;
        self.bs_p4_ij = p4_ij;
        self.bs_p4_off = p4_off;
        self.bs_p4_ax = p4_ax;
        self.bs_row_blk_mask = row_blk_mask;
        self.has_bitsliced = true;
    }

    fn build_multi(&mut self) -> Result<()> {
        let mut b_d: Vec<Vec<u64>> = Vec::new();
        let mut b_l: Vec<Vec<u64>> = Vec::new();
        let mut p_d: Vec<usize> = Vec::new();
        let mut p_l: Vec<usize> = Vec::new();
        let dw = words_for(self.a_cnt.min(self.d));
        let lw = words_for(self.a_cnt.min(self.o));
        let mut c_d = vec![0u64; self.a_cnt * dw];
        let mut c_l = vec![0u64; self.a_cnt * lw];
        let mut cr_d: Vec<usize> = Vec::new();
        let mut cr_l: Vec<usize> = Vec::new();

        for a in 0..self.a_cnt {
            let mut v = self.img[a * self.wf..(a + 1) * self.wf].to_vec();
            let ca = &mut c_d[a * dw..(a + 1) * dw];
            for i in 0..b_d.len() {
                let p = p_d[i];
                if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..self.wf {
                        v[w] ^= b_d[i][w];
                    }
                    ca[i >> 6] ^= 1u64 << (i & 63);
                }
            }
            let mut pd = None;
            for w in 0..self.wd {
                if v[w] != 0 {
                    pd = Some(w * 64 + v[w].trailing_zeros() as usize);
                    break;
                }
            }
            if let Some(pd) = pd {
                ca[b_d.len() >> 6] ^= 1u64 << (b_d.len() & 63);
                cr_d.push(a);
                p_d.push(pd);
                b_d.push(v);
                continue;
            }
            let la = &mut c_l[a * lw..(a + 1) * lw];
            for i in 0..b_l.len() {
                let p = p_l[i];
                if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..self.wf {
                        v[w] ^= b_l[i][w];
                    }
                    la[i >> 6] ^= 1u64 << (i & 63);
                }
            }
            if let Some(ph) = highest(&v) {
                la[b_l.len() >> 6] ^= 1u64 << (b_l.len() & 63);
                cr_l.push(a);
                p_l.push(ph);
                b_l.push(v);
            }
        }

        let r_d = b_d.len();
        let r_l = b_l.len();
        self.rho = r_d + r_l;
        self.rho_l = r_l;
        let mut cw = words_for(self.r.max(self.rho));
        if cw < 2 {
            return Err(XtimError::Internal(
                "xdem: multi-word coordinates for a one-word file".to_string(),
            ));
        }
        if cw == 5 || cw == 7 {
            cw += 1;
        }
        self.cw = cw;
        self.gc_w = vec![0u64; self.a_cnt * cw];
        self.bb = self.axes.iter().map(|ax| ax.b).collect();

        let mut beta = Vec::with_capacity(self.rho);
        beta.extend(b_d.iter().cloned());
        beta.extend(b_l.iter().cloned());

        let mut g: Vec<Vec<u64>> = Vec::with_capacity(self.rho);
        let mut gp: Vec<usize> = Vec::with_capacity(self.rho);
        for b in &beta {
            let mut v = b.clone();
            for i in 0..g.len() {
                let p = gp[i];
                if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..self.wf {
                        v[w] ^= g[i][w];
                    }
                }
            }
            let Some(p) = highest(&v) else {
                return Err(XtimError::Internal("xdem: dependent beta".to_string()));
            };
            for i in 0..g.len() {
                if ((g[i][p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..self.wf {
                        g[i][w] ^= v[w];
                    }
                }
            }
            g.push(v);
            gp.push(p);
        }
        let mut go: Vec<usize> = (0..self.rho).collect();
        go.sort_unstable_by_key(|&x| gp[x]);

        let gcoords = |v: &[u64], out: &mut [u64]| {
            for (j, &gj) in go.iter().enumerate() {
                let p = gp[gj];
                if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                    out[j >> 6] |= 1u64 << (j & 63);
                }
            }
        };

        const GTAB_MAX_BYTES: usize = 16 * 1024 * 1024;
        let want_gntab = (self.rho + 7) / 8;
        let gtab_bytes = want_gntab
            .saturating_mul(256)
            .saturating_mul(self.wf)
            .saturating_mul(8);
        if gtab_bytes <= GTAB_MAX_BYTES {
            self.gntab = want_gntab;
            self.gbasis.clear();
            self.gtab = vec![0u64; self.gntab * 256 * self.wf];
            for t in 0..self.gntab {
                for val in 1..256usize {
                    let j = t * 8 + val.trailing_zeros() as usize;
                    let prev = (t * 256 + (val & (val - 1))) * self.wf;
                    let dst = (t * 256 + val) * self.wf;
                    for w in 0..self.wf {
                        let gval = if j < self.rho { g[go[j]][w] } else { 0 };
                        self.gtab[dst + w] = self.gtab[prev + w] ^ gval;
                    }
                }
            }
        } else {
            self.gntab = 0;
            self.gtab.clear();
            self.gbasis = vec![0u64; self.rho * self.wf];
            for j in 0..self.rho {
                self.gbasis[j * self.wf..(j + 1) * self.wf]
                    .copy_from_slice(&g[go[j]][..self.wf]);
            }
        }
        let mut chk = vec![0u64; self.wf];
        for a in 0..self.a_cnt {
            gcoords(
                &self.img[a * self.wf..(a + 1) * self.wf],
                &mut self.gc_w[a * cw..(a + 1) * cw],
            );
            chk.fill(0);
            self.xor_gamma(&mut chk, &self.gc_w[a * cw..(a + 1) * cw]);
            if chk != self.img[a * self.wf..(a + 1) * self.wf] {
                return Err(XtimError::Internal("xdem: gamma coordinates".to_string()));
            }
        }

        let bw = words_for(self.rho);
        let mut tb = vec![0u64; self.a_cnt * bw];
        for a in 0..self.a_cnt {
            let o = &mut tb[a * bw..(a + 1) * bw];
            for u in 0..dw {
                let mut x = c_d[a * dw + u];
                while x != 0 {
                    let j = u * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    o[j >> 6] |= 1u64 << (j & 63);
                }
            }
            for u in 0..lw {
                let mut x = c_l[a * lw + u];
                while x != 0 {
                    let j = r_d + u * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    o[j >> 6] |= 1u64 << (j & 63);
                }
            }
        }
        cr_d.extend_from_slice(&cr_l);
        self.creator = cr_d;
        let mut kg_w = vec![0u64; self.a_cnt * cw];
        self.image_kappa(&tb, bw, &self.creator, &self.gc_w, cw, &mut kg_w, cw);
        self.kg_w = kg_w;

        self.gb_w = vec![0u64; self.rho * cw];
        for j in 0..self.rho {
            gcoords(&beta[j], &mut self.gb_w[j * cw..(j + 1) * cw]);
        }
        self.beta_o = vec![0u64; self.rho * self.wo];
        for j in 0..self.rho {
            for w in 0..self.wo {
                self.beta_o[j * self.wo + w] = beta[j][self.wd + w];
            }
        }
        self.b_dd.clear();
        self.b_lo.clear();
        for v in &b_d {
            self.b_dd.extend_from_slice(&v[..self.wd]);
        }
        for v in &b_l {
            self.b_lo.extend_from_slice(&v[self.wd..]);
        }
        self.p_d = p_d;
        self.p_l = p_l.into_iter().map(|p| p - 64 * self.wd).collect();
        self.gc_eq_kg = self.gc_w == self.kg_w;
        self.gc_128.clear();
        self.kg_128.clear();
        self.gb_128.clear();
        self.gc_nib_tab.clear();
        self.tc_nib_tab.clear();
        self.bb_bits.clear();
        self.sj_off.clear();
        self.sj_axes.clear();
        self.ch4_off.clear();
        self.ch4_bits.clear();
        self.ch4_m12.clear();
        self.ch4_m34.clear();
        self.ch4_m56.clear();
        self.ch4_m78.clear();
        self.ch4_m9p.clear();
        self.ch4_fix.clear();
        if self.cw == 2 {
            let pad_a = self.wa * 64;
            self.gc_128 = vec![0u128; pad_a];
            self.kg_128 = vec![0u128; pad_a];
            for a in 0..self.a_cnt {
                self.gc_128[a] =
                    (self.gc_w[2 * a] as u128) | ((self.gc_w[2 * a + 1] as u128) << 64);
                self.kg_128[a] =
                    (self.kg_w[2 * a] as u128) | ((self.kg_w[2 * a + 1] as u128) << 64);
            }
            self.gb_128 = (0..self.rho)
                .map(|j| (self.gb_w[2 * j] as u128) | ((self.gb_w[2 * j + 1] as u128) << 64))
                .collect();
            self.bb_bits = vec![0u64; self.wa];
            for a in 0..self.a_cnt {
                if self.bb[a] != 0 {
                    self.bb_bits[a >> 6] |= 1u64 << (a & 63);
                }
            }
            // Pre-unpack gc_128[a] into 5 exact popcnt buckets (1..=2, 3..=4, 5..=6, 7..=8, >= 9),
            // using distinct dummy slots 128..132 to avoid store-forwarding stalls.
            let mut ch_off = vec![0u32; self.a_cnt + 1];
            let mut ch_bits = Vec::<[u8; 4]>::new();
            let mut ch_m12 = vec![0u64; self.wa];
            let mut ch_m34 = vec![0u64; self.wa];
            let mut ch_m56 = vec![0u64; self.wa];
            let mut ch_m78 = vec![0u64; self.wa];
            let mut ch_m9p = vec![0u64; self.wa];
            let mut ch_fix = vec![[128u8, 129, 130, 131, 128, 129, 130, 131]; self.a_cnt];
            let mut tot = 0usize;
            for a in 0..self.a_cnt {
                let g = self.gc_128[a];
                let mut bits = [0u8; 128];
                let mut nb = 0usize;
                let mut lo = g as u64;
                while lo != 0 {
                    bits[nb] = lo.trailing_zeros() as u8;
                    nb += 1;
                    lo &= lo - 1;
                }
                let mut hi = (g >> 64) as u64;
                while hi != 0 {
                    bits[nb] = (64 + hi.trailing_zeros()) as u8;
                    nb += 1;
                    hi &= hi - 1;
                }
                tot += nb;
                if nb != 0 {
                    if nb <= 2 {
                        for k in nb..2 {
                            bits[k] = 128 + (k & 3) as u8;
                        }
                        ch_m12[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a][..2].copy_from_slice(&bits[..2]);
                    } else if nb <= 4 {
                        for k in nb..4 {
                            bits[k] = 128 + (k & 3) as u8;
                        }
                        ch_m34[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a][..4].copy_from_slice(&bits[..4]);
                    } else if nb <= 6 {
                        for k in nb..6 {
                            bits[k] = 128 + (k & 3) as u8;
                        }
                        ch_m56[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a][..6].copy_from_slice(&bits[..6]);
                    } else if nb <= 8 {
                        for k in nb..8 {
                            bits[k] = 128 + (k & 3) as u8;
                        }
                        ch_m78[a >> 6] |= 1u64 << (a & 63);
                        ch_fix[a].copy_from_slice(&bits[..8]);
                    } else {
                        let nch = (nb + 3) / 4;
                        for k in nb..(nch * 4) {
                            bits[k] = 128 + (k & 3) as u8;
                        }
                        ch_m9p[a >> 6] |= 1u64 << (a & 63);
                        for c in 0..nch {
                            ch_bits.push([
                                bits[4 * c],
                                bits[4 * c + 1],
                                bits[4 * c + 2],
                                bits[4 * c + 3],
                            ]);
                        }
                    }
                }
                ch_off[a + 1] = ch_bits.len() as u32;
            }
            self.ch4_off = ch_off;
            self.ch4_bits = ch_bits;
            self.ch4_m12 = ch_m12;
            self.ch4_m34 = ch_m34;
            self.ch4_m56 = ch_m56;
            self.ch4_m78 = ch_m78;
            self.ch4_m9p = ch_m9p;
            self.ch4_fix = ch_fix;
            // Only build CSR S_j gather table when compact (tot <= 2048, e.g. merlin_bh100);
            // larger S_j (e.g. bt81) is faster with NEON popcnt-bucketed chunked-4 scatter.
            if self.a_cnt <= 2048 && tot <= 2048 {
                let mut cnt = vec![0u32; self.rho];
                for a in 0..self.a_cnt {
                    let g = self.gc_128[a];
                    let mut lo = g as u64;
                    while lo != 0 {
                        cnt[lo.trailing_zeros() as usize] += 1;
                        lo &= lo - 1;
                    }
                    let mut hi = (g >> 64) as u64;
                    while hi != 0 {
                        cnt[64 + hi.trailing_zeros() as usize] += 1;
                        hi &= hi - 1;
                    }
                }
                let mut off = vec![0u32; self.rho + 1];
                for j in 0..self.rho {
                    off[j + 1] = off[j] + cnt[j];
                }
                let mut cur = off[..self.rho].to_vec();
                let mut axes = vec![0u16; tot];
                for a in 0..self.a_cnt {
                    let g = self.gc_128[a];
                    let mut lo = g as u64;
                    while lo != 0 {
                        let j = lo.trailing_zeros() as usize;
                        lo &= lo - 1;
                        axes[cur[j] as usize] = a as u16;
                        cur[j] += 1;
                    }
                    let mut hi = (g >> 64) as u64;
                    while hi != 0 {
                        let j = 64 + hi.trailing_zeros() as usize;
                        hi &= hi - 1;
                        axes[cur[j] as usize] = a as u16;
                        cur[j] += 1;
                    }
                }
                self.sj_off = off;
                self.sj_axes = axes;
            }
            if self.wa <= 32 {
                // 4-bit nibble lookup table for zg = XOR_{a in phi} gc_128[a] (<= 128 KB).
                let mut ntab = vec![0u128; self.wa * 256];
                for w in 0..self.wa {
                    for nib in 0..16usize {
                        let b = w * 64 + nib * 4;
                        let g0 = self.gc_128[b];
                        let g1 = self.gc_128[b + 1];
                        let g2 = self.gc_128[b + 2];
                        let g3 = self.gc_128[b + 3];
                        let dst = &mut ntab[w * 256 + nib * 16..w * 256 + (nib + 1) * 16];
                        dst[0] = 0;
                        dst[1] = g0;
                        dst[2] = g1;
                        dst[3] = g0 ^ g1;
                        dst[4] = g2;
                        dst[5] = g2 ^ g0;
                        dst[6] = g2 ^ g1;
                        dst[7] = g2 ^ dst[3];
                        dst[8] = g3;
                        dst[9] = g3 ^ g0;
                        dst[10] = g3 ^ g1;
                        dst[11] = g3 ^ dst[3];
                        dst[12] = g3 ^ g2;
                        dst[13] = g3 ^ dst[5];
                        dst[14] = g3 ^ dst[6];
                        dst[15] = g3 ^ dst[7];
                    }
                }
                self.gc_nib_tab = ntab;
            }
        }
        self.fast1 = false;
        self.build_bitsliced_tables();
        Ok(())
    }

    fn build_ycoords(&mut self) -> Result<()> {
        let r_l = self.rho_l;
        let wo = self.wo;
        self.y_w = words_for(r_l);
        self.y_a = vec![0u64; r_l * self.y_w];
        self.y_e = vec![0u64; r_l * wo];
        self.y_is_id = false;
        self.yntab = 0;
        self.ytab.clear();
        self.gd_64.clear();
        self.gy_128.clear();
        self.gy_w.clear();
        self.ax_dw = 0;
        self.ax_gd.clear();
        self.ax_gy.clear();
        if r_l == 0 {
            return Ok(());
        }
        let mut e = self.b_lo[..r_l * wo].to_vec();
        let mut pm = vec![0u64; wo];
        let mut pidx = vec![0i32; wo * 64];
        let mut ord = vec![0i32; r_l];
        if rref_high::<0>(&mut e, r_l, wo, &mut pm, &mut pidx) != r_l {
            return Err(XtimError::Internal(
                "xdem: dependent beta_L observable parts".to_string(),
            ));
        }
        rows_desc(&pm, wo, &pidx, &mut ord);
        let mut p_vec = vec![0usize; r_l];
        for k in 0..r_l {
            let i = ord[r_l - 1 - k] as usize;
            p_vec[k] = highest(&e[i * wo..(i + 1) * wo]).unwrap();
            self.y_e[k * wo..(k + 1) * wo].copy_from_slice(&e[i * wo..(i + 1) * wo]);
        }
        for j in 0..r_l {
            for k in 0..r_l {
                let pk = p_vec[k];
                if ((self.b_lo[j * wo + (pk >> 6)] >> (pk & 63)) & 1) != 0 {
                    self.y_a[j * self.y_w + (k >> 6)] |= 1u64 << (k & 63);
                }
            }
        }
        // Check whether y_e is the identity matrix (common whenever rho_l == o, e.g. bt27/bt81/merlin).
        let mut y_id = self.y_w == wo;
        if y_id {
            for k in 0..r_l {
                let w0 = k >> 6;
                let b0 = 1u64 << (k & 63);
                for w in 0..wo {
                    let want = if w == w0 { b0 } else { 0 };
                    if self.y_e[k * wo + w] != want {
                        y_id = false;
                        break;
                    }
                }
                if !y_id {
                    break;
                }
            }
        }
        self.y_is_id = y_id;
        // Build 8-bit byte lookup table for y_e * ckey (skipped when y_is_id; capped at 2 MiB).
        let yntab = (r_l + 7) / 8;
        if !y_id && yntab.saturating_mul(256).saturating_mul(wo) <= 262_144 {
            self.yntab = yntab;
            self.ytab = vec![0u64; yntab * 256 * wo];
            for t in 0..yntab {
                for val in 1..256usize {
                    let j = t * 8 + val.trailing_zeros() as usize;
                    let prev = (t * 256 + (val & (val - 1))) * wo;
                    let dst = (t * 256 + val) * wo;
                    for w in 0..wo {
                        let yval = if j < r_l { self.y_e[j * wo + w] } else { 0 };
                        self.ytab[dst + w] = self.ytab[prev + w] ^ yval;
                    }
                }
            }
        }
        let r_d = self.rho - r_l;
        // Precompute dual gamma -> (beta_D, y_e) coordinates for multi-word when r_d < rho_l && r_d <= 64.
        if self.cw >= 2 && r_d < r_l && r_d <= 64 {
            self.gd_64 = vec![0u64; self.rho];
            if self.cw == 2 {
                self.gy_128 = vec![0u128; self.rho];
            } else {
                self.gy_w = vec![0u64; self.rho * self.y_w];
            }
            let mut gamma_l = vec![0u64; self.wf];
            let mut e_l = vec![0u64; self.cw];
            let mut v = vec![0u64; self.wf];
            let mut chk = vec![0u64; self.wf];
            for l in 0..self.rho {
                gamma_l.fill(0);
                e_l.fill(0);
                e_l[l >> 6] = 1u64 << (l & 63);
                self.xor_gamma(&mut gamma_l, &e_l);
                v.copy_from_slice(&gamma_l);
                let mut gd = 0u64;
                for i in 0..r_d {
                    let p = self.p_d[i];
                    if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                        for w in 0..self.wd {
                            v[w] ^= self.b_dd[i * self.wd + w];
                        }
                        for w in 0..wo {
                            v[self.wd + w] ^= self.beta_o[i * wo + w];
                        }
                        gd |= 1u64 << i;
                    }
                }
                if v[..self.wd].iter().any(|&x| x != 0) {
                    return Err(XtimError::Internal(
                        "xdem: dual gamma detector reduction failed".to_string(),
                    ));
                }
                chk.fill(0);
                for i in 0..r_d {
                    if ((gd >> i) & 1) != 0 {
                        for w in 0..self.wd {
                            chk[w] ^= self.b_dd[i * self.wd + w];
                        }
                        for w in 0..wo {
                            chk[self.wd + w] ^= self.beta_o[i * wo + w];
                        }
                    }
                }
                if self.cw == 2 {
                    let mut gy = 0u128;
                    for k in 0..r_l {
                        let pk = p_vec[k];
                        if ((v[self.wd + (pk >> 6)] >> (pk & 63)) & 1) != 0 {
                            gy |= 1u128 << k;
                            for w in 0..wo {
                                chk[self.wd + w] ^= self.y_e[k * wo + w];
                            }
                        }
                    }
                    self.gy_128[l] = gy;
                } else {
                    let gy = &mut self.gy_w[l * self.y_w..(l + 1) * self.y_w];
                    for k in 0..r_l {
                        let pk = p_vec[k];
                        if ((v[self.wd + (pk >> 6)] >> (pk & 63)) & 1) != 0 {
                            gy[k >> 6] |= 1u64 << (k & 63);
                            for w in 0..wo {
                                chk[self.wd + w] ^= self.y_e[k * wo + w];
                            }
                        }
                    }
                }
                if chk != gamma_l {
                    return Err(XtimError::Internal(
                        "xdem: dual gamma coordinate reconstruction mismatch".to_string(),
                    ));
                }
                self.gd_64[l] = gd;
            }
        }
        // Save observable y-pivot indices so per-axis (beta_D, y_e) tables for optional
        // `fast_dual_m` can be built lazily on demand rather than eagerly at init time.
        self.y_pivs = p_vec;
        Ok(())
    }

    fn ensure_ax_dual_coords(&mut self) -> Result<()> {
        if self.cw < 2 || !self.ax_gd.is_empty() {
            return Ok(());
        }
        let r_d = self.p_d.len();
        let r_l = self.y_pivs.len();
        let wo = self.wo;
        let ax_dw = words_for(r_d);
        self.ax_dw = ax_dw;
        self.ax_gd = vec![0u64; self.a_cnt * ax_dw];
        self.ax_gy = vec![0u64; self.a_cnt * self.y_w];
        let mut v = vec![0u64; self.wf];
        for a in 0..self.a_cnt {
            v.copy_from_slice(&self.img[a * self.wf..(a + 1) * self.wf]);
            let gd = &mut self.ax_gd[a * ax_dw..(a + 1) * ax_dw];
            for i in 0..r_d {
                let p = self.p_d[i];
                if ((v[p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..self.wd {
                        v[w] ^= self.b_dd[i * self.wd + w];
                    }
                    for w in 0..wo {
                        v[self.wd + w] ^= self.beta_o[i * wo + w];
                    }
                    gd[i >> 6] |= 1u64 << (i & 63);
                }
            }
            if v[..self.wd].iter().any(|&x| x != 0) {
                return Err(XtimError::Internal(
                    "xdem: axis detector reduction failed".to_string(),
                ));
            }
            let gy = &mut self.ax_gy[a * self.y_w..(a + 1) * self.y_w];
            for k in 0..r_l {
                let pk = self.y_pivs[k];
                if ((v[self.wd + (pk >> 6)] >> (pk & 63)) & 1) != 0 {
                    gy[k >> 6] |= 1u64 << (k & 63);
                }
            }
        }
        Ok(())
    }

    fn finalize_sampler_data(&mut self) {
        let mut ext_chains = 0usize;
        for ch in &mut self.chains {
            if !ch.always {
                let s_total = (ch.mem.len() as u64) * (BLOCK_SHOTS as u64);
                let (w_skip, w_zero) = geom_thresholds(ch.p, ch.lp, s_total);
                ch.w_skip = w_skip;
                ch.w_zero = w_zero;
            }
            if ch.mem.iter().any(|m| m.ext_ord != 0) {
                ext_chains += 1;
            }
        }
        self.ext_chains_sorted = ext_chains <= 1;
        self.all_chains_sorted = self.chains.len() <= 1;
        if self.sampler_only {
            self.axes.clear();
            self.axes.shrink_to_fit();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn image_kappa(
        &self,
        tb: &[u64],
        bw: usize,
        creator: &[usize],
        t: &[u64],
        tw: usize,
        out: &mut [u64],
        ow: usize,
    ) {
        let rw = words_for(self.r);
        let s = gauge_completion(
            self.a_cnt,
            tb,
            bw,
            rw,
            creator,
            self.r.saturating_sub(self.rho),
            |a, x| {
                let k = &self.axes[a].k;
                for u in 0..rw.min(k.len()) {
                    x[u] ^= k[u];
                }
            },
        );
        let sel = GaugeSelect::new(&s, rw, self.rho);
        for a in 0..self.a_cnt {
            sel.apply(
                &t[a * tw..(a + 1) * tw],
                &self.axes[a].k,
                &mut out[a * ow..(a + 1) * ow],
            );
        }
    }

    pub(crate) fn xor_beta_range(&self, row: &mut [u64], mut z: u64, w0: usize, w1: usize) {
        let wf = self.wf;
        let mut t = 0usize;
        while z != 0 {
            let v = (z & 255) as usize;
            if v != 0 {
                let base = (t * 256 + v) * wf;
                for w in w0..w1 {
                    row[w] ^= unsafe { *self.btab.get_unchecked(base + w) };
                }
            }
            t += 1;
            z >>= 8;
        }
    }

    #[inline(always)]
    pub(crate) fn xor_beta(&self, row: &mut [u64], z: u64) {
        self.xor_beta_range(row, z, 0, self.wf);
    }

    #[inline(always)]
    pub(crate) fn xor_gamma_range(&self, row: &mut [u64], z: &[u64], w0: usize, w1: usize) {
        let wf = self.wf;
        assert!(row.len() >= wf);
        let rp = row.as_mut_ptr();
        let zp = z.as_ptr();
        if self.gntab > 0 {
            let gp = self.gtab.as_ptr();
            unsafe {
                for t in 0..self.gntab {
                    let v = ((*zp.add(t >> 3) >> (8 * (t & 7))) & 255) as usize;
                    if v == 0 {
                        continue;
                    }
                    let g = gp.add((t * 256 + v) * wf);
                    for w in w0..w1 {
                        *rp.add(w) ^= *g.add(w);
                    }
                }
            }
        } else {
            let bp = self.gbasis.as_ptr();
            let nw = words_for(self.rho);
            debug_assert!(z.len() >= nw);
            unsafe {
                for zw in 0..nw {
                    let mut bits = *zp.add(zw);
                    while bits != 0 {
                        let j = (zw << 6) + bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if j < self.rho {
                            let g = bp.add(j * wf);
                            for w in w0..w1 {
                                *rp.add(w) ^= *g.add(w);
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn xor_gamma(&self, row: &mut [u64], z: &[u64]) {
        self.xor_gamma_range(row, z, 0, self.wf);
    }

    #[inline(always)]
    pub(crate) fn xor_gamma128_range(&self, row: &mut [u64], mut z: u128, w0: usize, w1: usize) {
        let wf = self.wf;
        assert!(row.len() >= wf);
        let rp = row.as_mut_ptr();
        if self.gntab > 0 {
            let gp = self.gtab.as_ptr();
            let mut t = 0usize;
            unsafe {
                while z != 0 {
                    let v = (z & 255) as usize;
                    if v != 0 {
                        let g = gp.add((t * 256 + v) * wf);
                        for w in w0..w1 {
                            *rp.add(w) ^= *g.add(w);
                        }
                    }
                    t += 1;
                    z >>= 8;
                }
            }
        } else {
            let bp = self.gbasis.as_ptr();
            unsafe {
                while z != 0 {
                    let j = z.trailing_zeros() as usize;
                    z &= z - 1;
                    if j < self.rho {
                        let g = bp.add(j * wf);
                        for w in w0..w1 {
                            *rp.add(w) ^= *g.add(w);
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub(crate) fn xor_gamma128(&self, row: &mut [u64], z: u128) {
        self.xor_gamma128_range(row, z, 0, self.wf);
    }

    pub(crate) fn canonical_ids(
        &self,
        line_ids: &[i32],
        who: &str,
        mut row: Option<&mut [u64]>,
        ext: &mut Vec<u32>,
    ) -> Result<()> {
        for &id in line_ids {
            if id < 0 || id as usize >= self.num_lines {
                return Err(XtimError::InvalidArg(format!(
                    "{who}: line id {id} out of range"
                )));
            }
        }
        let mut ids = line_ids.to_vec();
        ids.sort_unstable();
        let mut order = Vec::with_capacity(ids.len());
        for id in ids {
            if order.last() == Some(&id) {
                order.pop();
            } else {
                order.push(id);
            }
        }
        ext.clear();
        for id in order {
            let iu = id as usize;
            if let Some(r) = row.as_deref_mut() {
                for &ent in &self.lent[self.loff[iu] as usize..self.loff[iu + 1] as usize] {
                    r[ent.word as usize] ^= ent.mask;
                }
            }
            let xo = self.xo_of[iu];
            if xo != 0 {
                ext.push(xo);
            }
        }
        Ok(())
    }

    /// When `xa_compact` is active and `wa <= 16` (`vn = ceil(wa/2) <= 8`) with dense records,
    /// split and separately deduplicate `self.xa` into 16-byte-aligned `xa_e` (`[e0; 2*vn],
    /// [e1; 2*vn]`) and `xa_t` (`[t; 2*vn]`) tables, packing `(t_id << 16) | e_id` into `ext_xo`
    /// and `xo_of` so `compose_ext` stays register-resident in NEON and fits in L2 cache.
    fn convert_xa_to_dense(&mut self) {
        if !self.xa_compact || self.wa == 0 || self.wa > 16 || self.xa.len() <= 1 {
            return;
        }
        let vn = (self.wa + 1) / 2;
        let e_u64 = 4 * vn;
        let t_u64 = 2 * vn;
        let mut n_rec = 0usize;
        let mut pos = 1usize;
        while pos < self.xa.len() {
            let em = self.xa[pos];
            let tm = self.xa[pos + 1];
            pos += 2 + 2 * (em.count_ones() as usize) + (tm.count_ones() as usize);
            n_rec += 1;
        }
        if n_rec == 0 {
            return;
        }

        // Open-addressed interning helper for fixed-width u64 slices backed by a Vec<u128>.
        struct DenseIntern {
            data: Vec<u128>,
            stride_u128: usize,
            stride_u64: usize,
            slots: Vec<i32>,
            hashes: Vec<u64>,
            count: usize,
        }
        impl DenseIntern {
            fn new(stride_u128: usize, init_cap: usize) -> Self {
                let mut cap = 64usize;
                while cap < init_cap * 2 {
                    cap <<= 1;
                }
                let mut data = Vec::with_capacity((init_cap + 1) * stride_u128);
                // Record 0 = all zeros sentinel.
                data.resize(stride_u128, 0u128);
                Self {
                    data,
                    stride_u128,
                    stride_u64: stride_u128 * 2,
                    slots: vec![-1i32; cap],
                    hashes: vec![0u64],
                    count: 1,
                }
            }
            fn intern(&mut self, key: &[u64]) -> Option<u16> {
                let h = hash_c(key);
                if 2 * (self.count + 1) > self.slots.len() {
                    let new_len = self.slots.len() * 2;
                    let m = new_len - 1;
                    let mut ns = vec![-1i32; new_len];
                    for &x in &self.slots {
                        if x >= 0 {
                            let mut j = (self.hashes[x as usize] as usize) & m;
                            while ns[j] >= 0 {
                                j = (j + 1) & m;
                            }
                            ns[j] = x;
                        }
                    }
                    self.slots = ns;
                }
                let mask = self.slots.len() - 1;
                let mut i = (h as usize) & mask;
                let data_u64 = unsafe {
                    std::slice::from_raw_parts(
                        self.data.as_ptr() as *const u64,
                        self.data.len() * 2,
                    )
                };
                loop {
                    let x = self.slots[i];
                    if x < 0 {
                        if self.count >= 65536 {
                            return None;
                        }
                        let id = self.count;
                        let old_len = self.data.len();
                        self.data.resize(old_len + self.stride_u128, 0u128);
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (self.data.as_mut_ptr() as *mut u64).add(id * self.stride_u64),
                                self.stride_u64,
                            )
                        };
                        dst.copy_from_slice(key);
                        self.hashes.push(h);
                        self.slots[i] = id as i32;
                        self.count += 1;
                        return Some(id as u16);
                    }
                    let xu = x as usize;
                    if self.hashes[xu] == h
                        && &data_u64[xu * self.stride_u64..(xu + 1) * self.stride_u64] == key
                    {
                        return Some(xu as u16);
                    }
                    i = (i + 1) & mask;
                }
            }
        }

        let mut e_int = DenseIntern::new(2 * vn, (n_rec / 2).max(64));
        let mut t_int = DenseIntern::new(vn, (n_rec / 2).max(64));
        let mut old_offs = Vec::with_capacity(n_rec);
        let mut new_packed = Vec::with_capacity(n_rec);
        let mut e_buf = [0u64; 32];
        let mut t_buf = [0u64; 16];

        let mut pos = 1usize;
        for _ in 0..n_rec {
            old_offs.push(pos as u32);
            let mut em = self.xa[pos];
            let mut tm = self.xa[pos + 1];
            let mut g = pos + 2;
            let e_id = if em == 0 {
                0u16
            } else {
                e_buf[..e_u64].fill(0);
                while em != 0 {
                    let w = em.trailing_zeros() as usize;
                    em &= em - 1;
                    e_buf[w] = self.xa[g];
                    e_buf[2 * vn + w] = self.xa[g + 1];
                    g += 2;
                }
                match e_int.intern(&e_buf[..e_u64]) {
                    Some(id) => id,
                    None => return,
                }
            };
            let t_id = if tm == 0 {
                0u16
            } else {
                t_buf[..t_u64].fill(0);
                while tm != 0 {
                    let w = tm.trailing_zeros() as usize;
                    tm &= tm - 1;
                    t_buf[w] = self.xa[g];
                    g += 1;
                }
                match t_int.intern(&t_buf[..t_u64]) {
                    Some(id) => id,
                    None => return,
                }
            };
            new_packed.push(((t_id as u32) << 16) | (e_id as u32));
            pos = g;
        }

        let dense_u128 = e_int.data.len() + t_int.data.len();
        if dense_u128 * 2 > self.xa.len().saturating_mul(3) || dense_u128 > 1_000_000 {
            return;
        }
        e_int.data.shrink_to_fit();
        t_int.data.shrink_to_fit();
        // O(1) remap using self.xa (which is dropped immediately below) instead of 2*L binary searches.
        for (&off, &pk) in old_offs.iter().zip(new_packed.iter()) {
            self.xa[off as usize] = pk as u64;
        }
        for x in &mut self.ext_xo {
            if *x != 0 {
                *x = self.xa[*x as usize] as u32;
            }
        }
        for x in &mut self.xo_of {
            if *x != 0 {
                *x = self.xa[*x as usize] as u32;
            }
        }
        self.xa_e = e_int.data;
        self.xa_t = t_int.data;
        self.xa_dense_vn = vn;
        self.xa = vec![0u64];
        self.xa.shrink_to_fit();
    }

    #[inline(always)]
    pub(crate) fn xa_add_e(
        &self,
        xo: usize,
        lo: &mut [u64],
        hi: &mut [u64],
        dm: &mut [u64],
        sg: &[u64],
    ) {
        if self.xa_dense_vn != 0 {
            let e_id = xo & 0xffff;
            if e_id == 0 {
                return;
            }
            let vn = self.xa_dense_vn;
            let wa = self.wa;
            let r = unsafe {
                std::slice::from_raw_parts(
                    (self.xa_e.as_ptr() as *const u64).add(e_id * 4 * vn),
                    4 * vn,
                )
            };
            for w in 0..wa {
                let e0 = r[w];
                let e1 = r[2 * vn + w] ^ (e0 & sg[w]);
                let c = lo[w] & e0;
                lo[w] ^= e0;
                hi[w] ^= e1 ^ c;
            }
            dm[0] |= (1u64 << wa) - 1;
            return;
        }
        if self.xa_compact {
            let mut em = self.xa[xo];
            dm[0] |= em;
            let mut g = xo + 2;
            while em != 0 {
                let w = em.trailing_zeros() as usize;
                em &= em - 1;
                let e0 = self.xa[g];
                let e1 = self.xa[g + 1] ^ (e0 & sg[w]);
                let c = lo[w] & e0;
                lo[w] ^= e0;
                hi[w] ^= e1 ^ c;
                g += 2;
            }
        } else {
            let ne = (self.xa[xo] & 0xffff_ffff) as usize;
            let mut g = xo + 1;
            for _ in 0..ne {
                let w = self.xa[g] as usize;
                let e0 = self.xa[g + 1];
                let e1 = self.xa[g + 2] ^ (e0 & sg[w]);
                let c = lo[w] & e0;
                lo[w] ^= e0;
                hi[w] ^= e1 ^ c;
                dm[w >> 6] |= 1u64 << (w & 63);
                g += 3;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn xa_xor_tau(&self, xo: usize, sg: &mut [u64]) {
        if self.xa_dense_vn != 0 {
            let t_id = xo >> 16;
            if t_id == 0 {
                return;
            }
            let vn = self.xa_dense_vn;
            let wa = self.wa;
            let r = unsafe {
                std::slice::from_raw_parts(
                    (self.xa_t.as_ptr() as *const u64).add(t_id * 2 * vn),
                    wa,
                )
            };
            for w in 0..wa {
                sg[w] ^= r[w];
            }
            return;
        }
        if self.xa_compact {
            let em = self.xa[xo];
            let mut tm = self.xa[xo + 1];
            if tm != 0 {
                let mut tp = xo + 2 + 2 * (em.count_ones() as usize);
                while tm != 0 {
                    let w = tm.trailing_zeros() as usize;
                    tm &= tm - 1;
                    sg[w] ^= self.xa[tp];
                    tp += 1;
                }
            }
        } else {
            let hdr = self.xa[xo];
            let ne = (hdr & 0xffff_ffff) as usize;
            let nt = (hdr >> 32) as usize;
            let base = xo + 1 + 3 * ne;
            for k in 0..nt {
                sg[self.xa[base + 2 * k] as usize] ^= self.xa[base + 2 * k + 1];
            }
        }
    }

    #[inline(always)]
    pub(crate) fn xa_clear_tau(&self, xo: usize, sg: &mut [u64]) {
        if self.xa_dense_vn != 0 {
            for w in 0..self.wa {
                sg[w] = 0;
            }
            return;
        }
        if self.xa_compact {
            let mut tm = self.xa[xo + 1];
            while tm != 0 {
                let w = tm.trailing_zeros() as usize;
                tm &= tm - 1;
                sg[w] = 0;
            }
        } else {
            let hdr = self.xa[xo];
            let ne = (hdr & 0xffff_ffff) as usize;
            let nt = (hdr >> 32) as usize;
            let base = xo + 1 + 3 * ne;
            for k in 0..nt {
                sg[self.xa[base + 2 * k] as usize] = 0;
            }
        }
    }

    #[inline(always)]
    pub(crate) fn xa_apply_both(
        &self,
        xo: usize,
        lo: &mut [u64],
        hi: &mut [u64],
        tau: &mut [u64],
    ) {
        if self.xa_dense_vn != 0 {
            let e_id = xo & 0xffff;
            let t_id = xo >> 16;
            let vn = self.xa_dense_vn;
            let wa = self.wa;
            if e_id != 0 {
                let re = unsafe {
                    std::slice::from_raw_parts(
                        (self.xa_e.as_ptr() as *const u64).add(e_id * 4 * vn),
                        4 * vn,
                    )
                };
                for w in 0..wa {
                    let e0 = re[w];
                    let e1 = re[2 * vn + w] ^ (e0 & tau[w]);
                    let c = lo[w] & e0;
                    lo[w] ^= e0;
                    hi[w] ^= e1 ^ c;
                }
            }
            if t_id != 0 {
                let rt = unsafe {
                    std::slice::from_raw_parts(
                        (self.xa_t.as_ptr() as *const u64).add(t_id * 2 * vn),
                        wa,
                    )
                };
                for w in 0..wa {
                    tau[w] ^= rt[w];
                }
            }
            return;
        }
        if self.xa_compact {
            let mut em = self.xa[xo];
            let mut tm = self.xa[xo + 1];
            let mut g = xo + 2;
            while em != 0 {
                let w = em.trailing_zeros() as usize;
                em &= em - 1;
                let e0 = self.xa[g];
                let e1 = self.xa[g + 1] ^ (e0 & tau[w]);
                let c = lo[w] & e0;
                lo[w] ^= e0;
                hi[w] ^= e1 ^ c;
                g += 2;
            }
            while tm != 0 {
                let w = tm.trailing_zeros() as usize;
                tm &= tm - 1;
                tau[w] ^= self.xa[g];
                g += 1;
            }
        } else {
            let hdr = self.xa[xo];
            let ne = (hdr & 0xffff_ffff) as usize;
            let nt = (hdr >> 32) as usize;
            let mut g = xo + 1;
            for _ in 0..ne {
                let w = self.xa[g] as usize;
                let e0 = self.xa[g + 1];
                let e1 = self.xa[g + 2] ^ (e0 & tau[w]);
                let c = lo[w] & e0;
                lo[w] ^= e0;
                hi[w] ^= e1 ^ c;
                g += 3;
            }
            for _ in 0..nt {
                tau[self.xa[g] as usize] ^= self.xa[g + 1];
                g += 2;
            }
        }
    }

    #[inline]
    pub(crate) fn compose_ext(&self, t: &mut ThreadState, xo: &[u32]) {
        self.compose_ext_slices::<false>(
            xo,
            t.plo.as_mut_slice(),
            t.phi.as_mut_slice(),
            t.pdirty.as_mut_slice(),
            t.sgn.as_mut_slice(),
        );
    }

    #[inline]
    fn compose_ext_range<const BY_ORD: bool>(&self, t: &mut ThreadState, e0: usize, ne: usize) {
        self.compose_ext_slices::<BY_ORD>(
            &t.exo[e0..e0 + ne],
            t.plo.as_mut_slice(),
            t.phi.as_mut_slice(),
            t.pdirty.as_mut_slice(),
            t.sgn.as_mut_slice(),
        );
    }

    #[inline]
    fn compose_ext_slices<const BY_ORD: bool>(
        &self,
        seq: &[u32],
        plo: &mut [u64],
        phi: &mut [u64],
        pdirty: &mut [u64],
        sgn: &mut [u64],
    ) {
        let lo = plo.as_mut_ptr();
        let hi = phi.as_mut_ptr();
        let dm = pdirty.as_mut_ptr();
        let sg = sgn.as_mut_ptr();
        let xa = self.xa.as_ptr();
        let ext_xo = self.ext_xo.as_ptr();
        // SAFETY: all record offsets and axis words are validated at construction.
        unsafe {
            if self.xa_dense_vn != 0 {
                let xe = self.xa_e.as_ptr();
                let xt = self.xa_t.as_ptr();
                let wa = self.wa;
                match self.xa_dense_vn {
                    1 => compose_ext_dense::<1, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    2 => compose_ext_dense::<2, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    3 => compose_ext_dense::<3, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    4 => compose_ext_dense::<4, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    5 => compose_ext_dense::<5, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    6 => compose_ext_dense::<6, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    7 => compose_ext_dense::<7, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    8 => compose_ext_dense::<8, BY_ORD>(seq, wa, xe, xt, ext_xo, lo, hi, dm),
                    _ => unreachable!(),
                }
                return;
            }
            if self.xa_compact {
                let mut prev_tm = 0u64;
                let mut prev_tp: *const u64 = std::ptr::null();
                let mut pdirty0 = 0u64;
                let mut sdirty = 0u64;
                for &idx in seq {
                    if prev_tm != 0 {
                        sdirty |= prev_tm;
                        let mut tm = prev_tm;
                        let mut tp = prev_tp;
                        while tm != 0 {
                            let w = tm.trailing_zeros() as usize;
                            tm &= tm - 1;
                            *sg.add(w) ^= *tp;
                            tp = tp.add(1);
                        }
                    }
                    let off = if BY_ORD {
                        *ext_xo.add(idx as usize) as usize
                    } else {
                        idx as usize
                    };
                    let r = xa.add(off);
                    let mut em = *r;
                    prev_tm = *r.add(1);
                    pdirty0 |= em;
                    let mut g = r.add(2);
                    while em != 0 {
                        let w = em.trailing_zeros() as usize;
                        em &= em - 1;
                        let e0 = *g;
                        let e1 = *g.add(1) ^ (e0 & *sg.add(w));
                        let lw = lo.add(w);
                        let hw = hi.add(w);
                        let c = *lw & e0;
                        *lw ^= e0;
                        *hw ^= e1 ^ c;
                        g = g.add(2);
                    }
                    prev_tp = g;
                }
                if pdirty0 != 0 {
                    *dm |= pdirty0;
                }
                while sdirty != 0 {
                    let w = sdirty.trailing_zeros() as usize;
                    sdirty &= sdirty - 1;
                    *sg.add(w) = 0;
                }
                return;
            }

            let n = seq.len();
            let mut prev: *const u64 = std::ptr::null();
            for &idx in seq {
                let off = if BY_ORD {
                    *ext_xo.add(idx as usize) as usize
                } else {
                    idx as usize
                };
                let r = xa.add(off);
                if !prev.is_null() {
                    let ne_p = (*prev & 0xffff_ffff) as usize;
                    let nt_p = (*prev >> 32) as usize;
                    let mut tp = prev.add(1 + 3 * ne_p);
                    for _ in 0..nt_p {
                        *sg.add(*tp as usize) ^= *tp.add(1);
                        tp = tp.add(2);
                    }
                }
                let ne = (*r & 0xffff_ffff) as usize;
                let mut g = r.add(1);
                for _ in 0..ne {
                    let w = *g as usize;
                    let e0 = *g.add(1);
                    let e1 = *g.add(2) ^ (e0 & *sg.add(w));
                    let lw = lo.add(w);
                    let hw = hi.add(w);
                    let c = *lw & e0;
                    *lw ^= e0;
                    *hw ^= e1 ^ c;
                    *dm.add(w >> 6) |= 1u64 << (w & 63);
                    g = g.add(3);
                }
                prev = r;
            }
            for &idx in &seq[..n.saturating_sub(1)] {
                let off = if BY_ORD {
                    *ext_xo.add(idx as usize) as usize
                } else {
                    idx as usize
                };
                let q = xa.add(off);
                let ne_q = (*q & 0xffff_ffff) as usize;
                let nt_q = (*q >> 32) as usize;
                let mut tp = q.add(1 + 3 * ne_q);
                for _ in 0..nt_q {
                    *sg.add(*tp as usize) = 0;
                    tp = tp.add(2);
                }
            }
        }
    }

    fn sort_ext(&self, t: &mut ThreadState, np: usize, n: usize) {
        t.epos.clear();
        t.epos.resize(n + 1, 0);
        if np == 0 {
            return;
        }
        if t.exo.len() < np {
            t.exo.resize(np, 0);
        }
        for i in 0..np {
            let sh = (t.epair[i] >> 32) as usize;
            t.epos[sh] += 1;
        }
        let mut acc = 0u32;
        for s in 0..n {
            acc += t.epos[s];
            t.epos[s] = acc;
        }
        t.epos[n] = acc;
        for i in (0..np).rev() {
            let pr = t.epair[i];
            let sh = (pr >> 32) as usize;
            t.epos[sh] -= 1;
            t.exo[t.epos[sh] as usize] = pr as u32;
        }
    }

    fn fast_cspace(&self, t: &mut ThreadState, nr: usize) -> usize {
        let y_w = self.y_w;
        let n = nr * y_w;
        let h = hash_c(&t.ckey[..n]);
        if let Some(id) = t.local_cspace(&t.ckey[..n], h) {
            return id;
        }
        if self.y_is_id {
            return t.local_insert_id_from_ckey(n, h);
        }
        let wo = self.wo;
        let base = t.cvals.len();
        let out_len = nr * wo;
        t.cvals.reserve(out_len);
        if !self.ytab.is_empty() && (wo == 1 || wo == 2) {
            // SAFETY: every element in cvals[base..base + out_len] is unconditionally written below.
            unsafe { t.cvals.set_len(base + out_len) };
        } else {
            t.cvals.resize(base + out_len, 0);
        }
        let c = &mut t.cvals[base..base + out_len];
        if !self.ytab.is_empty() {
            let ytab_p = self.ytab.as_ptr();
            let ckey_p = t.ckey.as_ptr();
            let c_p = c.as_mut_ptr();
            unsafe {
                if wo == 1 {
                    for i in 0..nr {
                        let mut acc = 0u64;
                        let y = ckey_p.add(i * y_w);
                        for u in 0..y_w {
                            let mut w = *y.add(u);
                            let mut byte = u * 8;
                            while w != 0 {
                                let v = (w & 255) as usize;
                                if v != 0 {
                                    acc ^= *ytab_p.add(byte * 256 + v);
                                }
                                w >>= 8;
                                byte += 1;
                            }
                        }
                        *c_p.add(i) = acc;
                    }
                } else if wo == 2 {
                    for i in 0..nr {
                        let mut acc0 = 0u64;
                        let mut acc1 = 0u64;
                        let y = ckey_p.add(i * y_w);
                        for u in 0..y_w {
                            let mut w = *y.add(u);
                            let mut byte = u * 8;
                            while w != 0 {
                                let v = (w & 255) as usize;
                                if v != 0 {
                                    let p = ytab_p.add((byte * 256 + v) * 2);
                                    acc0 ^= *p;
                                    acc1 ^= *p.add(1);
                                }
                                w >>= 8;
                                byte += 1;
                            }
                        }
                        *c_p.add(2 * i) = acc0;
                        *c_p.add(2 * i + 1) = acc1;
                    }
                } else {
                    for i in 0..nr {
                        let o = c_p.add(i * wo);
                        let y = ckey_p.add(i * y_w);
                        for u in 0..y_w {
                            let mut w = *y.add(u);
                            let mut byte = u * 8;
                            while w != 0 {
                                let v = (w & 255) as usize;
                                if v != 0 {
                                    let p = ytab_p.add((byte * 256 + v) * wo);
                                    for k in 0..wo {
                                        *o.add(k) ^= *p.add(k);
                                    }
                                }
                                w >>= 8;
                                byte += 1;
                            }
                        }
                    }
                }
            }
        } else {
            for i in 0..nr {
                let o = &mut c[i * wo..(i + 1) * wo];
                let y = &t.ckey[i * y_w..(i + 1) * y_w];
                for (u, &yu) in y.iter().enumerate() {
                    let mut x = yu;
                    while x != 0 {
                        let idx = u * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let e = &self.y_e[idx * wo..(idx + 1) * wo];
                        for w in 0..wo {
                            o[w] ^= e[w];
                        }
                    }
                }
            }
        }
        t.local_insert_val_from_ckey(n, h)
    }

    /// One-word graph-state fast post-processor (`rho <= 64 && r <= 64`).
    /// Returns `Ok(Some(local_cspace_id))` or `Ok(None)` when rejected by `PS`.
    /// When `LAW == true`, returns `Ok(Some(1))` if coins exist else `Ok(Some(0))`.
    pub(crate) fn post_fast<const PS: bool, const LAW: bool>(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        cpos: Option<&mut u64>,
        zt: Option<&XdemSpanTest>,
    ) -> Result<Option<usize>> {
        if LAW {
            let mut zhi = 0u64;
            let mut m = 0usize;
            {
                let dm = t.pdirty.as_mut_slice();
                let lo = t.plo.as_mut_slice();
                let hi = t.phi.as_mut_slice();
                let odd = t.odd.as_mut_slice();
                let mut di = 0usize;
                while di * 64 < self.wa {
                    let mut x = dm[di];
                    while x != 0 {
                        let w = di * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let mut y = hi[w];
                        while y != 0 {
                            let a = w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            zhi ^= unsafe { *self.tc_c.get_unchecked(a) };
                        }
                        let mut y = lo[w];
                        while y != 0 {
                            let a = w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            unsafe { *odd.get_unchecked_mut(m) = a as i32 };
                            m += 1;
                        }
                        lo[w] = 0;
                        hi[w] = 0;
                    }
                    dm[di] = 0;
                    di += 1;
                }
            }
            if m == 0 {
                self.xor_beta(row, zhi);
                return Ok(Some(0));
            }
            let mut col = [0u64; 64];
            let mut d0 = 0u64;
            let mut d1 = 0u64;
            let mut lin = 0u64;
            for i in 0..m {
                let a = unsafe { *t.odd.get_unchecked(i) as usize };
                let tv = unsafe { *self.tc_c.get_unchecked(a) };
                let kv = unsafe { *self.kg_c.get_unchecked(a) };
                let mut tt = tv;
                while tt != 0 {
                    col[tt.trailing_zeros() as usize] ^= kv;
                    tt &= tt - 1;
                }
                d1 ^= d0 & tv;
                d0 ^= tv;
                lin ^= 0u64.wrapping_sub(unsafe { *self.bb.get_unchecked(a) as u64 }) & tv;
            }
            let lw = law_kernel1(&col, self.rho, self.rho - self.rho_l, d1, lin);
            self.xor_beta(row, zhi ^ lw.omega);
            t.lkt[..self.rho].copy_from_slice(&lw.kt[..self.rho]);
            t.lnpv = lw.npv;
            t.lnpv_d = lw.npv_d;
            return Ok(Some(usize::from(lw.npv != 0)));
        }

        // Hot sampling path (`LAW == false`).
        let r_dim = self.rho;
        let mut col_u = std::mem::MaybeUninit::<[u64; 68]>::uninit();
        let col_p = col_u.as_mut_ptr() as *mut u64;
        let mut zhi = 0u64;
        let mut d0 = 0u64;
        let mut d1 = 0u64;
        let mut lin = 0u64;
        let mut m = 0usize;

        if self.fast_tau_via_col && !self.ch4_fix.is_empty() {
            let mut m_est = 0usize;
            {
                let lo = t.plo.as_slice();
                for w in 0..self.wa {
                    m_est += unsafe { *lo.get_unchecked(w) }.count_ones() as usize;
                }
            }
            if m_est == 0 {
                let dm = t.pdirty.as_mut_slice();
                let lo = t.plo.as_mut_slice();
                let hi = t.phi.as_mut_slice();
                let mut di = 0usize;
                while di * 64 < self.wa {
                    let mut x = dm[di];
                    while x != 0 {
                        let w = di * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let mut y = hi[w];
                        while y != 0 {
                            let a = w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            zhi ^= unsafe { *self.tc_c.get_unchecked(a) };
                        }
                        lo[w] = 0;
                        hi[w] = 0;
                    }
                    dm[di] = 0;
                    di += 1;
                }
                self.xor_beta(row, zhi);
                if PS && !zt.unwrap().zero(row) {
                    return Ok(None);
                }
                return Ok(Some(0));
            }
            let use_gather = !self.sj_axes.is_empty() && m_est * 4 >= self.sj_axes.len();
            if use_gather {
                let (gd1, glin, gzhi) = unsafe {
                    build_g64_gather(
                        self.wa,
                        r_dim,
                        self.tc_eq_kg,
                        t.plo.as_mut_ptr(),
                        t.phi.as_mut_ptr(),
                        t.pdirty.as_mut_ptr(),
                        t.active_kv64.as_mut_ptr(),
                        self.tc_c.as_ptr(),
                        self.kg_c.as_ptr(),
                        self.bb_bits.as_ptr(),
                        self.sj_off.as_ptr(),
                        self.sj_axes.as_ptr(),
                        col_p,
                    )
                };
                d1 = gd1;
                lin = glin;
                zhi = gzhi;
            } else {
                let nib_p = if self.tc_nib_tab.is_empty() {
                    std::ptr::null()
                } else {
                    self.tc_nib_tab.as_ptr()
                };
                let (gd1, glin, gzhi) = unsafe {
                    build_g64_chunks4(
                        self.wa,
                        r_dim,
                        self.tc_eq_kg,
                        t.plo.as_mut_ptr(),
                        t.phi.as_mut_ptr(),
                        t.pdirty.as_mut_ptr(),
                        self.tc_c.as_ptr(),
                        self.kg_c.as_ptr(),
                        nib_p,
                        self.bb_bits.as_ptr(),
                        self.ch4_m12.as_ptr(),
                        self.ch4_m34.as_ptr(),
                        self.ch4_m56.as_ptr(),
                        self.ch4_m78.as_ptr(),
                        self.ch4_m9p.as_ptr(),
                        self.ch4_fix.as_ptr(),
                        self.ch4_off.as_ptr(),
                        self.ch4_bits.as_ptr(),
                        col_p,
                    )
                };
                d1 = gd1;
                lin = glin;
                zhi = gzhi;
            }
        } else {
            {
                let dm = t.pdirty.as_mut_slice();
                let lo = t.plo.as_mut_slice();
                let hi = t.phi.as_mut_slice();
                let odd = t.odd.as_mut_slice();
                let mut di = 0usize;
                while di * 64 < self.wa {
                    let mut x = dm[di];
                    while x != 0 {
                        let w = di * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let mut y = hi[w];
                        while y != 0 {
                            let a = w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            zhi ^= unsafe { *self.tc_c.get_unchecked(a) };
                        }
                        let mut y = lo[w];
                        while y != 0 {
                            let a = w * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            unsafe { *odd.get_unchecked_mut(m) = a as i32 };
                            m += 1;
                        }
                        lo[w] = 0;
                        hi[w] = 0;
                    }
                    dm[di] = 0;
                    di += 1;
                }
            }
            if m == 0 {
                self.xor_beta(row, zhi);
                if PS && !zt.unwrap().zero(row) {
                    return Ok(None);
                }
                return Ok(Some(0));
            }
            unsafe {
                std::ptr::write_bytes(col_p, 0, r_dim);
                let odd_p = t.odd.as_ptr();
                let tc_p = self.tc_c.as_ptr();
                let kg_p = self.kg_c.as_ptr();
                let bb_p = self.bb.as_ptr();
                for i in 0..m {
                    let a = *odd_p.add(i) as usize;
                    let tv = *tc_p.add(a);
                    let kv = *kg_p.add(a);
                    let mut tt = tv;
                    while tt != 0 {
                        *col_p.add(tt.trailing_zeros() as usize) ^= kv;
                        tt &= tt - 1;
                    }
                    d1 ^= d0 & tv;
                    d0 ^= tv;
                    lin ^= 0u64.wrapping_sub(*bb_p.add(a) as u64) & tv;
                }
            }
        }
        let col = unsafe { std::slice::from_raw_parts(col_p, r_dim) };
        if self.fast_tau_via_col {
            self.post_fast_from_g::<PS, true>(t, row, col, d1, lin, zhi, m, cpos, zt)
        } else {
            self.post_fast_from_g::<PS, false>(t, row, col, d1, lin, zhi, m, cpos, zt)
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn post_fast_from_g<const PS: bool, const FAST_TAU: bool>(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        col: &[u64],
        d1: u64,
        lin: u64,
        zhi: u64,
        m: usize,
        cpos: Option<&mut u64>,
        zt: Option<&XdemSpanTest>,
    ) -> Result<Option<usize>> {
        let r_dim = self.rho;
        let r_d = self.rho - self.rho_l;
        let col_p = col.as_ptr();
        let mut ker_tc_u = std::mem::MaybeUninit::<[u64; 64]>::uninit();
        let mut depj_u = std::mem::MaybeUninit::<[i32; 64]>::uninit();
        let mut pcol_u = std::mem::MaybeUninit::<[i32; 64]>::uninit();
        let (npv, npv_d, nker_nz, omega) = unsafe {
            law_kernel1_rl(
                col,
                r_dim,
                r_d,
                d1,
                lin,
                &mut *ker_tc_u.as_mut_ptr(),
                &mut *depj_u.as_mut_ptr(),
                &mut *pcol_u.as_mut_ptr(),
            )
        };

        let mut tau = 0u64;
        if npv != 0 {
            let mut tv = 0u64;
            if let Some(cp) = cpos {
                tv = next_word(cp) & self.rmask;
                t.coin_shots += 1;
            }
            if tv != 0 {
                if FAST_TAU {
                    let mut tv_beta = 0u64;
                    let tab = self.tau_mtab.as_ptr();
                    let mut w = tv;
                    let mut byte = 0usize;
                    unsafe {
                        while w != 0 {
                            let v = (w & 255) as usize;
                            if v != 0 {
                                tv_beta ^= *tab.add(byte * 256 + v);
                            }
                            w >>= 8;
                            byte += 1;
                        }
                        while tv_beta != 0 {
                            tau ^= *col_p.add(tv_beta.trailing_zeros() as usize);
                            tv_beta &= tv_beta - 1;
                        }
                    }
                } else {
                    for i in 0..m {
                        let a = unsafe { *t.odd.get_unchecked(i) as usize };
                        let par = parity64(tv & unsafe { *self.kc_c.get_unchecked(a) }) as u64;
                        tau ^= unsafe { *self.tc_c.get_unchecked(a) } & 0u64.wrapping_sub(par);
                    }
                }
            }
        }
        let z_tot = zhi ^ omega ^ tau;
        if PS {
            self.xor_beta_range(row, z_tot, 0, self.wd);
            if !zt.unwrap().zero(row) {
                return Ok(None);
            }
            if self.wo > 0 {
                self.xor_beta_range(row, z_tot, self.wd, self.wf);
            }
        } else {
            self.xor_beta(row, z_tot);
        }
        if !self.compute_cspace || self.rho_l == 0 || npv == npv_d {
            return Ok(Some(0));
        }

        // Zero-elimination status C: because law_kernel1_rl processes j = 0..r_d before r_d..rho,
        // the observable-half coin dual basis vectors {v_i : i in npv_d..npv} ALREADY have zero
        // detector projection and span the exact status-C subspace (dim = npv - npv_d).
        let nk = npv - npv_d;
        let mut kern_u = std::mem::MaybeUninit::<[u64; 64]>::uninit();
        let mut p2i_u = std::mem::MaybeUninit::<[u8; 64]>::uninit();
        let mut pidx_u = std::mem::MaybeUninit::<[i32; 64]>::uninit();
        let mut ord_u = std::mem::MaybeUninit::<[i32; 64]>::uninit();
        let kern_p = kern_u.as_mut_ptr() as *mut u64;
        let p2i = p2i_u.as_mut_ptr() as *mut u8;
        let ker_tc_p = ker_tc_u.as_ptr() as *const u64;
        let depj_p = depj_u.as_ptr() as *const i32;
        let pcol_p = pcol_u.as_ptr() as *const i32;
        let ya_p = self.y_a.as_ptr();
        unsafe {
            for i in 0..nk {
                let p = *pcol_p.add(npv_d + i) as usize;
                let off = p - r_d;
                *p2i.add(off) = i as u8;
                *kern_p.add(i) = *ya_p.add(off);
            }
            for k in 0..nker_nz {
                let j = *depj_p.add(k) as usize;
                if j < r_d {
                    continue;
                }
                let yj = *ya_p.add(j - r_d);
                let mut ob = (*ker_tc_p.add(k) ^ (1u64 << j)) >> r_d;
                while ob != 0 {
                    let b = ob.trailing_zeros() as usize;
                    ob &= ob - 1;
                    *kern_p.add(*p2i.add(b) as usize) ^= yj;
                }
            }
            let kern_sl = std::slice::from_raw_parts_mut(kern_p, nk);
            let pidx = &mut *pidx_u.as_mut_ptr();
            let ord = &mut *ord_u.as_mut_ptr();
            let (nr, pm) = rref_high64(kern_sl, nk, pidx);
            rows_desc(&[pm], 1, pidx, ord);
            t.ckey.resize(nr, 0);
            let ck = t.ckey.as_mut_ptr();
            for i in 0..nr {
                *ck.add(i) = *kern_p.add(*ord.get_unchecked(i) as usize);
            }
            Ok(Some(self.fast_cspace(t, nr)))
        }
    }

    pub(crate) fn post_multi<const NW: usize, const PS: bool, const LAW: bool>(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        cpos: Option<&mut u64>,
        mut coins_out: Option<&mut Vec<u64>>,
        zt: Option<&XdemSpanTest>,
    ) -> Result<Option<usize>> {
        let cw = if NW != 0 { NW } else { self.cw };
        let r_dim = self.rho;
        let r_d = self.rho - self.rho_l;

        // Partition flat multi-word scratch slices cleanly.
        let mws = t.mws.as_mut_slice();
        let (zg, rest) = mws.split_at_mut(cw);
        let (tv, rest) = rest.split_at_mut(cw);
        let (tc, rest) = rest.split_at_mut(cw);
        let (d0, rest) = rest.split_at_mut(cw);
        let (d1, rest) = rest.split_at_mut(cw);
        let (lin, rest) = rest.split_at_mut(cw);
        let (pmk, rest) = rest.split_at_mut(cw);
        let (col, rest) = rest.split_at_mut(r_dim * cw);
        let (pvv, rest) = rest.split_at_mut(r_dim * cw);
        let (pvc, rest) = rest.split_at_mut(r_dim * cw);
        let (kt, _) = rest.split_at_mut(r_dim * cw);

        let mwi = t.mwi.as_mut_slice();
        let (depj, irest) = mwi.split_at_mut(r_dim);
        let (pcol, irest) = irest.split_at_mut(r_dim);
        let (ord, irest) = irest.split_at_mut(r_dim);
        let (pidx, sw) = irest.split_at_mut(64 * cw);

        zg.fill(0);
        let mut m = 0usize;
        {
            let dm = t.pdirty.as_mut_slice();
            let lo = t.plo.as_mut_slice();
            let hi = t.phi.as_mut_slice();
            let odd = t.odd.as_mut_slice();
            let mut di = 0usize;
            while di * 64 < self.wa {
                let mut x = dm[di];
                while x != 0 {
                    let w = di * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    let mut y = hi[w];
                    while y != 0 {
                        let a = w * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        let g = &self.gc_w[a * cw..(a + 1) * cw];
                        for q in 0..cw {
                            zg[q] ^= g[q];
                        }
                    }
                    let mut y = lo[w];
                    while y != 0 {
                        let a = w * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        odd[m] = a as i32;
                        m += 1;
                    }
                    lo[w] = 0;
                    hi[w] = 0;
                }
                dm[di] = 0;
                di += 1;
            }
        }
        if m == 0 {
            self.xor_gamma(row, zg);
            if PS && !zt.unwrap().zero(row) {
                return Ok(None);
            }
            return Ok(Some(0));
        }
        if self.fast_dual_m && !LAW && coins_out.is_none() && m <= 64 && m * 2 < r_dim {
            return self.post_dual_m::<NW, PS>(t, row, m, cpos, zt);
        }

        if !LAW && coins_out.is_none() {
            // Hot sampling path for cw >= 3: lazy zero-memset buildG (touches only active u_mask
            // columns instead of zeroing r_dim * cw), sparse zero-kt law_kernelw_sparse, zero-kt
            // coin draw, and zero-kt dual / depj-embedded primal status C (100% exact parity).
            d0.fill(0);
            d1.fill(0);
            lin.fill(0);
            tc.fill(0); // tc holds u_mask during buildG
            {
                let odd_p = t.odd.as_ptr();
                let kg_p = self.kg_w.as_ptr();
                let gc_p = self.gc_w.as_ptr();
                let bb_p = self.bb.as_ptr();
                let col_p = col.as_mut_ptr();
                let d0_p = d0.as_mut_ptr();
                let d1_p = d1.as_mut_ptr();
                let lin_p = lin.as_mut_ptr();
                let um_p = tc.as_mut_ptr();
                let gc_eq_kg = self.gc_eq_kg;
                unsafe {
                    for i in 0..m {
                        let a = *odd_p.add(i) as usize;
                        let tv_a = gc_p.add(a * cw);
                        let kv = if gc_eq_kg { tv_a } else { kg_p.add(a * cw) };
                        for u in 0..cw {
                            let mut tt = *tv_a.add(u);
                            while tt != 0 {
                                let tz = tt.trailing_zeros() as usize;
                                tt &= tt - 1;
                                let bmask = 1u64 << tz;
                                let bit = u * 64 + tz;
                                let c = col_p.add(bit * cw);
                                let um_u = um_p.add(u);
                                if (*um_u & bmask) == 0 {
                                    *um_u |= bmask;
                                    for q in 0..cw {
                                        *c.add(q) = *kv.add(q);
                                    }
                                } else {
                                    for q in 0..cw {
                                        *c.add(q) ^= *kv.add(q);
                                    }
                                }
                            }
                        }
                        let bm = 0u64.wrapping_sub(u64::from(*bb_p.add(a) != 0));
                        for q in 0..cw {
                            let tq = *tv_a.add(q);
                            *d1_p.add(q) ^= *d0_p.add(q) & tq;
                            *d0_p.add(q) ^= tq;
                            *lin_p.add(q) ^= bm & tq;
                        }
                    }
                }
            }
            // Move u_mask -> d0 (d0 is dead after buildG; now d0 holds u_nz).
            d0.copy_from_slice(tc);
            let u_nz = d0;

            let (npv, nker_nz) = law_kernelw_sparse::<NW>(
                cw, r_dim, u_nz, col, d1, lin, tv, tc, pmk, pvv, pvc, pidx, kt, depj, pcol, zg,
            );
            if npv != 0 {
                if let Some(cp) = cpos {
                    t.coin_shots += 1;
                    tc.fill(0); // coin_p[0..cw]
                    let pcol_p = pcol.as_ptr();
                    let depj_p = depj.as_ptr();
                    let ker_p = kt.as_ptr();
                    let zg_p = zg.as_mut_ptr();
                    let tc_p = tc.as_mut_ptr();
                    let mut c0 = 0usize;
                    unsafe {
                        while c0 < npv {
                            let mut bits = next_word(cp);
                            let rem = npv - c0;
                            if rem < 64 {
                                bits &= (1u64 << rem) - 1;
                            }
                            while bits != 0 {
                                let p = *pcol_p.add(c0 + bits.trailing_zeros() as usize) as usize;
                                bits &= bits - 1;
                                *tc_p.add(p >> 6) |= 1u64 << (p & 63);
                            }
                            c0 += 64;
                        }
                        for q in 0..cw {
                            *zg_p.add(q) ^= *tc_p.add(q);
                        }
                        for k in 0..nker_nz {
                            let kr = ker_p.add(k * cw);
                            let mut acc = 0u64;
                            for q in 0..cw {
                                acc ^= *tc_p.add(q) & *kr.add(q);
                            }
                            if (acc.count_ones() & 1) != 0 {
                                let j = *depj_p.add(k) as usize;
                                *zg_p.add(j >> 6) ^= 1u64 << (j & 63);
                            }
                        }
                    }
                }
            }
            if PS {
                self.xor_gamma_range(row, zg, 0, self.wd);
                if !zt.unwrap().zero(row) {
                    return Ok(None);
                }
                if self.wo > 0 {
                    self.xor_gamma_range(row, zg, self.wd, self.wf);
                }
            } else {
                self.xor_gamma(row, zg);
            }
            if !self.compute_cspace || self.rho_l == 0 || npv == 0 {
                return Ok(Some(0));
            }
            let y_w = self.y_w;
            if r_d < self.rho_l && r_d <= 64 && !self.gy_w.is_empty() && r_dim * cw >= 64 * y_w {
                // Zero-kt dual r_d-elimination directly from ker_tc[..nker_nz].
                let coin_d = &mut pvv[..npv];
                let coin_y = &mut pvc[..npv * y_w];
                for i in 0..npv {
                    let p = pcol[i] as usize;
                    pidx[p] = i as i32;
                    coin_d[i] = self.gd_64[p];
                    coin_y[i * y_w..(i + 1) * y_w]
                        .copy_from_slice(&self.gy_w[p * y_w..(p + 1) * y_w]);
                }
                for k in 0..nker_nz {
                    let j = depj[k] as usize;
                    let dk = self.gd_64[j];
                    let gyk = &self.gy_w[j * y_w..(j + 1) * y_w];
                    let kr = &kt[k * cw..(k + 1) * cw];
                    for u in 0..cw {
                        let mut x = kr[u];
                        if u == (j >> 6) {
                            x ^= 1u64 << (j & 63);
                        }
                        while x != 0 {
                            let p = u * 64 + x.trailing_zeros() as usize;
                            x &= x - 1;
                            let idx = pidx[p] as usize;
                            coin_d[idx] ^= dk;
                            let dst_y = &mut coin_y[idx * y_w..(idx + 1) * y_w];
                            for w in 0..y_w {
                                dst_y[w] ^= gyk[w];
                            }
                        }
                    }
                }
                let mut dv = [0u64; 64];
                let mut d_pidx = [0i32; 64];
                let mut d_pmask = 0u64;
                let mut nd = 0usize;
                let dy = &mut col[..64 * y_w];
                let mut nk = 0usize;
                for i in 0..npv {
                    let mut d = coin_d[i];
                    tc[..y_w].copy_from_slice(&coin_y[i * y_w..(i + 1) * y_w]);
                    loop {
                        let h = d & d_pmask;
                        if h == 0 {
                            break;
                        }
                        let q = d_pidx[h.trailing_zeros() as usize] as usize;
                        d ^= dv[q];
                        let dq = &dy[q * y_w..(q + 1) * y_w];
                        for w in 0..y_w {
                            tc[w] ^= dq[w];
                        }
                    }
                    if d != 0 {
                        dv[nd] = d;
                        dy[nd * y_w..(nd + 1) * y_w].copy_from_slice(&tc[..y_w]);
                        d_pidx[d.trailing_zeros() as usize] = nd as i32;
                        d_pmask |= d & d.wrapping_neg();
                        nd += 1;
                    } else if tc[..y_w].iter().any(|&w| w != 0) {
                        // Safe in-place overwrite: nk <= i always holds.
                        coin_y[nk * y_w..(nk + 1) * y_w].copy_from_slice(&tc[..y_w]);
                        nk += 1;
                    }
                }
                if nk == 0 {
                    return Ok(Some(0));
                }
                let nr = match y_w {
                    1 => {
                        let p64: &mut [i32; 64] = (&mut pidx[..64]).try_into().unwrap();
                        let (r, pm0) = rref_high64(coin_y, nk, p64);
                        pmk[0] = pm0;
                        r
                    }
                    2 if (coin_y.as_ptr() as usize) & 15 == 0 => {
                        let c128 = unsafe {
                            std::slice::from_raw_parts_mut(coin_y.as_mut_ptr() as *mut u128, nk)
                        };
                        let p128: &mut [i32; 128] = (&mut pidx[..128]).try_into().unwrap();
                        let (r, pm128) = rref_high128(c128, nk, p128);
                        pmk[0] = pm128 as u64;
                        pmk[1] = (pm128 >> 64) as u64;
                        r
                    }
                    _ => rref_high::<0>(coin_y, nk, y_w, &mut pmk[..y_w], pidx),
                };
                rows_desc(&pmk[..y_w], y_w, pidx, ord);
                t.ckey.resize(nr * y_w, 0);
                for i in 0..nr {
                    let oi = ord[i] as usize;
                    t.ckey[i * y_w..(i + 1) * y_w]
                        .copy_from_slice(&coin_y[oi * y_w..(oi + 1) * y_w]);
                }
                return Ok(Some(self.fast_cspace(t, nr)));
            }

            // Zero-kt primal status C: embed each nonzero kernel coordinate k at its distinct
            // position depj[k] in u_nz, and trivial zero-column coordinates directly at gb[j] & !u_nz.
            // Because depj[0..nker_nz] subseteq u_nz is disjoint from !u_nz, this bijects all nker
            // kernel coordinates into 0..r_dim without collision, preserving the exact left kernel!
            let lv = col;
            let lc = pvv;
            let kern = pvc;
            let mut nl = 0usize;
            let mut nk = 0usize;
            pmk.fill(0);
            let gb_base = self.gb_w.as_ptr();
            let ker_base = kt.as_ptr();
            let depj_p = depj.as_ptr();
            let u_nz_p = u_nz.as_ptr();
            let tv_p = tv.as_mut_ptr();
            for j in r_d..r_dim {
                unsafe {
                    let gb = gb_base.add(j * cw);
                    for q in 0..cw {
                        *tv_p.add(q) = *gb.add(q) & !*u_nz_p.add(q);
                    }
                    for k in 0..nker_nz {
                        let kr = ker_base.add(k * cw);
                        let mut acc = 0u64;
                        for q in 0..cw {
                            acc ^= *gb.add(q) & *kr.add(q);
                        }
                        if (acc.count_ones() & 1) != 0 {
                            let dj = *depj_p.add(k) as usize;
                            *tv_p.add(dj >> 6) |= 1u64 << (dj & 63);
                        }
                    }
                }
                let ya = &self.y_a[(j - r_d) * y_w..(j - r_d + 1) * y_w];
                tc[..y_w].copy_from_slice(ya);
                tc[y_w..cw].fill(0);
                reduce_low::<NW>(tv, Some(tc), cw, pmk, pidx, lv, Some(lc));
                let mut lw_idx = None;
                for q in 0..cw {
                    if tv[q] != 0 {
                        lw_idx = Some(q);
                        break;
                    }
                }
                if let Some(lw_q) = lw_idx {
                    lv[nl * cw..(nl + 1) * cw].copy_from_slice(tv);
                    lc[nl * cw..(nl + 1) * cw].copy_from_slice(tc);
                    pidx[lw_q * 64 + tv[lw_q].trailing_zeros() as usize] = nl as i32;
                    pmk[lw_q] |= tv[lw_q] & tv[lw_q].wrapping_neg();
                    nl += 1;
                } else {
                    kern[nk * cw..(nk + 1) * cw].copy_from_slice(tc);
                    nk += 1;
                }
            }
            if nk == 0 {
                return Ok(Some(0));
            }
            let nr = rref_high::<NW>(kern, nk, cw, pmk, pidx);
            rows_desc(pmk, cw, pidx, ord);
            t.ckey.resize(nr * y_w, 0);
            for i in 0..nr {
                let oi = ord[i] as usize;
                t.ckey[i * y_w..(i + 1) * y_w].copy_from_slice(&kern[oi * cw..oi * cw + y_w]);
            }
            return Ok(Some(self.fast_cspace(t, nr)));
        }

        col.fill(0);
        d0.fill(0);
        d1.fill(0);
        lin.fill(0);
        {
            let odd_p = t.odd.as_ptr();
            let kg_p = self.kg_w.as_ptr();
            let gc_p = self.gc_w.as_ptr();
            let bb_p = self.bb.as_ptr();
            let col_p = col.as_mut_ptr();
            let d0_p = d0.as_mut_ptr();
            let d1_p = d1.as_mut_ptr();
            let lin_p = lin.as_mut_ptr();
            unsafe {
                for i in 0..m {
                    let a = *odd_p.add(i) as usize;
                    let kv = kg_p.add(a * cw);
                    let tv_a = gc_p.add(a * cw);
                    for u in 0..cw {
                        let mut tt = *tv_a.add(u);
                        while tt != 0 {
                            let bit = u * 64 + tt.trailing_zeros() as usize;
                            tt &= tt - 1;
                            let c = col_p.add(bit * cw);
                            for q in 0..cw {
                                *c.add(q) ^= *kv.add(q);
                            }
                        }
                    }
                    let bm = 0u64.wrapping_sub(u64::from(*bb_p.add(a) != 0));
                    for q in 0..cw {
                        let tq = *tv_a.add(q);
                        *d1_p.add(q) ^= *d0_p.add(q) & tq;
                        *d0_p.add(q) ^= tq;
                        *lin_p.add(q) ^= bm & tq;
                    }
                }
            }
        }

        let (npv, nker) = law_kernelw::<NW>(
            cw, r_dim, true, col, d1, lin, tv, tc, pmk, pvv, pvc, pidx, sw, kt, depj, pcol, zg,
        );
        if npv != 0 {
            if let Some(cp) = cpos {
                t.coin_shots += 1;
                tc.fill(0);
                let pcol_p = pcol.as_ptr();
                let depj_p = depj.as_ptr();
                let kt_p = kt.as_ptr();
                let zg_p = zg.as_mut_ptr();
                let tc_p = tc.as_mut_ptr();
                let mut c0 = 0usize;
                unsafe {
                    while c0 < npv {
                        let mut bits = next_word(cp);
                        let rem = npv - c0;
                        if rem < 64 {
                            bits &= (1u64 << rem) - 1;
                        }
                        while bits != 0 {
                            let p = *pcol_p.add(c0 + bits.trailing_zeros() as usize) as usize;
                            bits &= bits - 1;
                            *zg_p.add(p >> 6) ^= 1u64 << (p & 63);
                            let kr = kt_p.add(p * cw);
                            for q in 0..cw {
                                *tc_p.add(q) ^= *kr.add(q);
                            }
                        }
                        c0 += 64;
                    }
                    for u in 0..cw {
                        let mut x = *tc_p.add(u);
                        while x != 0 {
                            let j = *depj_p.add(u * 64 + x.trailing_zeros() as usize) as usize;
                            x &= x - 1;
                            *zg_p.add(j >> 6) ^= 1u64 << (j & 63);
                        }
                    }
                }
            }
            if let Some(co) = coins_out.as_deref_mut() {
                co.clear();
                co.resize(npv * cw, 0);
                for i in 0..npv {
                    let c = &mut co[i * cw..(i + 1) * cw];
                    let p = pcol[i] as usize;
                    c[p >> 6] ^= 1u64 << (p & 63);
                    let kr = &kt[p * cw..(p + 1) * cw];
                    for u in 0..cw {
                        let mut x = kr[u];
                        while x != 0 {
                            let j = depj[u * 64 + x.trailing_zeros() as usize] as usize;
                            x &= x - 1;
                            c[j >> 6] ^= 1u64 << (j & 63);
                        }
                    }
                }
            }
        }
        self.xor_gamma(row, zg);
        if LAW {
            let kb = &mut t.lkt_w[..r_dim * cw];
            kb.fill(0);
            for j in 0..r_dim {
                let krow = &mut kb[j * cw..(j + 1) * cw];
                let gb = &self.gb_w[j * cw..(j + 1) * cw];
                for u in 0..cw {
                    let mut x = gb[u];
                    while x != 0 {
                        let idx = u * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let kr = &kt[idx * cw..(idx + 1) * cw];
                        for q in 0..cw {
                            krow[q] ^= kr[q];
                        }
                    }
                }
            }
            let mut dimc = 0usize;
            if self.rho_l != 0 && npv != 0 {
                let mut nl = 0usize;
                pmk.fill(0);
                for j in r_d..r_dim {
                    tv.copy_from_slice(&kb[j * cw..(j + 1) * cw]);
                    reduce_low::<NW>(tv, None, cw, pmk, pidx, col, None);
                    let mut lw_idx = None;
                    for q in 0..cw {
                        if tv[q] != 0 {
                            lw_idx = Some(q);
                            break;
                        }
                    }
                    let Some(lw_q) = lw_idx else {
                        dimc += 1;
                        continue;
                    };
                    col[nl * cw..(nl + 1) * cw].copy_from_slice(tv);
                    pidx[lw_q * 64 + tv[lw_q].trailing_zeros() as usize] = nl as i32;
                    pmk[lw_q] |= tv[lw_q] & tv[lw_q].wrapping_neg();
                    nl += 1;
                }
            }
            t.lnpv = dimc;
            t.lnpv_d = 0;
            t.lnk = nker;
            return Ok(Some(if npv != 0 { 3 } else { 0 }));
        }

        if PS && !zt.unwrap().zero(row) {
            return Ok(None);
        }
        if !self.compute_cspace || self.rho_l == 0 || npv == 0 {
            return Ok(Some(0));
        }
        let y_w = self.y_w;
        if r_d < self.rho_l && r_d <= 64 && !self.gy_w.is_empty() {
            // Dual r_d-elimination for cw >= 3 when r_d < rho_l && r_d <= 64 (100% exact RREF parity).
            let mut dv = [0u64; 64];
            let mut d_pidx = [0i32; 64];
            let mut d_pmask = 0u64;
            let mut nd = 0usize;
            let dy = pvv; // up to 64 rows * y_w
            let kern = pvc; // up to npv rows * y_w
            let mut nk = 0usize;
            for i in 0..npv {
                let p = pcol[i] as usize;
                let mut d = self.gd_64[p];
                tc[..y_w].copy_from_slice(&self.gy_w[p * y_w..(p + 1) * y_w]);
                let kr = &kt[p * cw..(p + 1) * cw];
                for u in 0..cw {
                    let mut x = kr[u];
                    while x != 0 {
                        let j = depj[u * 64 + x.trailing_zeros() as usize] as usize;
                        x &= x - 1;
                        d ^= self.gd_64[j];
                        let gy = &self.gy_w[j * y_w..(j + 1) * y_w];
                        for w in 0..y_w {
                            tc[w] ^= gy[w];
                        }
                    }
                }
                loop {
                    let h = d & d_pmask;
                    if h == 0 {
                        break;
                    }
                    let q = d_pidx[h.trailing_zeros() as usize] as usize;
                    d ^= dv[q];
                    let dq = &dy[q * y_w..(q + 1) * y_w];
                    for w in 0..y_w {
                        tc[w] ^= dq[w];
                    }
                }
                if d != 0 {
                    dv[nd] = d;
                    dy[nd * y_w..(nd + 1) * y_w].copy_from_slice(&tc[..y_w]);
                    d_pidx[d.trailing_zeros() as usize] = nd as i32;
                    d_pmask |= d & d.wrapping_neg();
                    nd += 1;
                } else if tc[..y_w].iter().any(|&w| w != 0) {
                    kern[nk * y_w..(nk + 1) * y_w].copy_from_slice(&tc[..y_w]);
                    nk += 1;
                }
            }
            if nk == 0 {
                return Ok(Some(0));
            }
            let nr = rref_high::<0>(kern, nk, y_w, &mut pmk[..y_w], pidx);
            rows_desc(&pmk[..y_w], y_w, pidx, ord);
            t.ckey.resize(nr * y_w, 0);
            for i in 0..nr {
                let oi = ord[i] as usize;
                t.ckey[i * y_w..(i + 1) * y_w].copy_from_slice(&kern[oi * y_w..(oi + 1) * y_w]);
            }
            return Ok(Some(self.fast_cspace(t, nr)));
        }
        let lv = col;
        let lc = pvv;
        let kern = pvc;
        let mut nl = 0usize;
        let mut nk = 0usize;
        pmk.fill(0);
        for j in r_d..r_dim {
            tv.fill(0);
            unsafe {
                let gb = self.gb_w.as_ptr().add(j * cw);
                let kt_p = kt.as_ptr();
                let tv_p = tv.as_mut_ptr();
                for u in 0..cw {
                    let mut x = *gb.add(u);
                    while x != 0 {
                        let idx = u * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let kr = kt_p.add(idx * cw);
                        for q in 0..cw {
                            *tv_p.add(q) ^= *kr.add(q);
                        }
                    }
                }
            }
            let ya = &self.y_a[(j - r_d) * y_w..(j - r_d + 1) * y_w];
            tc[..y_w].copy_from_slice(ya);
            tc[y_w..cw].fill(0);
            reduce_low::<NW>(tv, Some(tc), cw, pmk, pidx, lv, Some(lc));
            let mut lw_idx = None;
            for q in 0..cw {
                if tv[q] != 0 {
                    lw_idx = Some(q);
                    break;
                }
            }
            if let Some(lw_q) = lw_idx {
                lv[nl * cw..(nl + 1) * cw].copy_from_slice(tv);
                lc[nl * cw..(nl + 1) * cw].copy_from_slice(tc);
                pidx[lw_q * 64 + tv[lw_q].trailing_zeros() as usize] = nl as i32;
                pmk[lw_q] |= tv[lw_q] & tv[lw_q].wrapping_neg();
                nl += 1;
            } else {
                kern[nk * cw..(nk + 1) * cw].copy_from_slice(tc);
                nk += 1;
            }
        }
        if nk == 0 {
            return Ok(Some(0));
        }
        let nr = rref_high::<NW>(kern, nk, cw, pmk, pidx);
        rows_desc(pmk, cw, pidx, ord);
        t.ckey.resize(nr * y_w, 0);
        for i in 0..nr {
            let oi = ord[i] as usize;
            t.ckey[i * y_w..(i + 1) * y_w].copy_from_slice(&kern[oi * cw..oi * cw + y_w]);
        }
        Ok(Some(self.fast_cspace(t, nr)))
    }

    /// Native `u128` specialization of `post_multi::<2, PS, LAW>` for `cw == 2` (`65..=128` coords).
    /// Keeps all `u128` vectors in registers/L1 stack arrays and uses dual `r_d`-elimination for
    /// status C whenever `r_d < rho_l` (exact bit-for-bit parity with `post_multi::<2>`).
    pub(crate) fn post_multi128<const PS: bool, const LAW: bool>(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        cpos: Option<&mut u64>,
        mut coins_out: Option<&mut Vec<u64>>,
        zt: Option<&XdemSpanTest>,
    ) -> Result<Option<usize>> {
        let r_dim = self.rho;
        let r_d = self.rho - self.rho_l;
        let mut col_u = std::mem::MaybeUninit::<[u128; 132]>::uninit();
        let col_p = col_u.as_mut_ptr() as *mut u128;

        // Fast popcount of active odd axes to pick between gather, NEON chunks4, and dual-m.
        let mut m_est = 0usize;
        {
            let lo = t.plo.as_slice();
            for w in 0..self.wa {
                m_est += unsafe { *lo.get_unchecked(w) }.count_ones() as usize;
            }
        }
        if m_est == 0 {
            let mut zg = 0u128;
            let dm = t.pdirty.as_mut_slice();
            let lo = t.plo.as_mut_slice();
            let hi = t.phi.as_mut_slice();
            let gc_p = self.gc_128.as_ptr();
            let mut di = 0usize;
            while di * 64 < self.wa {
                let mut x = dm[di];
                while x != 0 {
                    let w = di * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    let mut y = hi[w];
                    while y != 0 {
                        let a = w * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        zg ^= unsafe { *gc_p.add(a) };
                    }
                    lo[w] = 0;
                    hi[w] = 0;
                }
                dm[di] = 0;
                di += 1;
            }
            self.xor_gamma128(row, zg);
            if PS && !zt.unwrap().zero(row) {
                return Ok(None);
            }
            return Ok(Some(0));
        }
        let want_dual_m = self.fast_dual_m
            && !LAW
            && coins_out.is_none()
            && m_est <= 32
            && m_est * 3 < r_dim
            && (r_d < self.rho_l || m_est <= 20);

        if want_dual_m {
            let mut zg = 0u128;
            let mut m = 0usize;
            let dm = t.pdirty.as_mut_slice();
            let lo = t.plo.as_mut_slice();
            let hi = t.phi.as_mut_slice();
            let odd = t.odd.as_mut_slice();
            let gc_p = self.gc_128.as_ptr();
            let mut di = 0usize;
            while di * 64 < self.wa {
                let mut x = dm[di];
                while x != 0 {
                    let w = di * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    let mut y = hi[w];
                    while y != 0 {
                        let a = w * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        zg ^= unsafe { *gc_p.add(a) };
                    }
                    let mut y = lo[w];
                    while y != 0 {
                        let a = w * 64 + y.trailing_zeros() as usize;
                        y &= y - 1;
                        unsafe { *odd.get_unchecked_mut(m) = a as i32 };
                        m += 1;
                    }
                    lo[w] = 0;
                    hi[w] = 0;
                }
                dm[di] = 0;
                di += 1;
            }
            t.mws[0] = zg as u64;
            t.mws[1] = (zg >> 64) as u64;
            return self.post_dual_m::<2, PS>(t, row, m, cpos, zt);
        }

        let use_gather = !self.sj_axes.is_empty() && m_est * 4 >= self.sj_axes.len();
        let (d1, lin, u_mask, mut zg) = if use_gather {
            unsafe {
                build_g128_gather(
                    self.wa,
                    r_dim,
                    self.gc_eq_kg,
                    t.plo.as_mut_ptr(),
                    t.phi.as_mut_ptr(),
                    t.pdirty.as_mut_ptr(),
                    t.active_kv.as_mut_ptr(),
                    self.gc_128.as_ptr(),
                    self.kg_128.as_ptr(),
                    self.bb_bits.as_ptr(),
                    self.sj_off.as_ptr(),
                    self.sj_axes.as_ptr(),
                    col_p,
                )
            }
        } else {
            let nib_p = if self.gc_nib_tab.is_empty() {
                std::ptr::null()
            } else {
                self.gc_nib_tab.as_ptr()
            };
            unsafe {
                build_g128_chunks4(
                    self.wa,
                    r_dim,
                    self.gc_eq_kg,
                    t.plo.as_mut_ptr(),
                    t.phi.as_mut_ptr(),
                    t.pdirty.as_mut_ptr(),
                    self.gc_128.as_ptr(),
                    self.kg_128.as_ptr(),
                    nib_p,
                    self.bb_bits.as_ptr(),
                    self.ch4_m12.as_ptr(),
                    self.ch4_m34.as_ptr(),
                    self.ch4_m56.as_ptr(),
                    self.ch4_m78.as_ptr(),
                    self.ch4_m9p.as_ptr(),
                    self.ch4_fix.as_ptr(),
                    self.ch4_off.as_ptr(),
                    self.ch4_bits.as_ptr(),
                    col_p,
                )
            }
        };
        let col = unsafe { std::slice::from_raw_parts(col_p, r_dim) };

        if LAW || coins_out.is_some() {
            let mut kt = [0u128; 128];
            let mut depj = [0i32; 128];
            let mut pcol = [0i32; 128];
            let (npv, nker) = law_kernel128(
                r_dim, true, &col, d1, lin, &mut kt, &mut depj, &mut pcol, &mut zg,
            );
            if npv != 0 {
                if let Some(cp) = cpos {
                    t.coin_shots += 1;
                    let mut tc = 0u128;
                    let mut c0 = 0usize;
                    while c0 < npv {
                        let mut bits = next_word(cp);
                        let rem = npv - c0;
                        if rem < 64 {
                            bits &= (1u64 << rem) - 1;
                        }
                        while bits != 0 {
                            let p = unsafe { *pcol.get_unchecked(c0 + bits.trailing_zeros() as usize) }
                                as usize;
                            bits &= bits - 1;
                            zg ^= 1u128 << p;
                            tc ^= unsafe { *kt.get_unchecked(p) };
                        }
                        c0 += 64;
                    }
                    let mut tc_lo = tc as u64;
                    while tc_lo != 0 {
                        let j = unsafe { *depj.get_unchecked(tc_lo.trailing_zeros() as usize) } as usize;
                        tc_lo &= tc_lo - 1;
                        zg ^= 1u128 << j;
                    }
                    let mut tc_hi = (tc >> 64) as u64;
                    while tc_hi != 0 {
                        let j = unsafe { *depj.get_unchecked(64 + tc_hi.trailing_zeros() as usize) }
                            as usize;
                        tc_hi &= tc_hi - 1;
                        zg ^= 1u128 << j;
                    }
                }
                if let Some(co) = coins_out.as_deref_mut() {
                    co.clear();
                    co.resize(npv * 2, 0);
                    for i in 0..npv {
                        let p = pcol[i] as usize;
                        let mut c = 1u128 << p;
                        let kr = kt[p];
                        let mut lo = kr as u64;
                        while lo != 0 {
                            let j = depj[lo.trailing_zeros() as usize] as usize;
                            lo &= lo - 1;
                            c ^= 1u128 << j;
                        }
                        let mut hi = (kr >> 64) as u64;
                        while hi != 0 {
                            let j = depj[64 + hi.trailing_zeros() as usize] as usize;
                            hi &= hi - 1;
                            c ^= 1u128 << j;
                        }
                        co[2 * i] = c as u64;
                        co[2 * i + 1] = (c >> 64) as u64;
                    }
                }
            }
            self.xor_gamma128(row, zg);
            if LAW {
                let kb = &mut t.lkt_w[..r_dim * 2];
                let mut kb_128 = [0u128; 128];
                for j in 0..r_dim {
                    let mut krow = 0u128;
                    let gb = self.gb_128[j];
                    let mut lo = gb as u64;
                    while lo != 0 {
                        krow ^= kt[lo.trailing_zeros() as usize];
                        lo &= lo - 1;
                    }
                    let mut hi = (gb >> 64) as u64;
                    while hi != 0 {
                        krow ^= kt[64 + hi.trailing_zeros() as usize];
                        hi &= hi - 1;
                    }
                    kb_128[j] = krow;
                    kb[2 * j] = krow as u64;
                    kb[2 * j + 1] = (krow >> 64) as u64;
                }
                let mut dimc = 0usize;
                if self.rho_l != 0 && npv != 0 {
                    let mut lv = [0u128; 128];
                    let mut pidx = [0i32; 128];
                    let mut pmk = 0u128;
                    let mut nl = 0usize;
                    for j in r_d..r_dim {
                        let mut tv = kb_128[j];
                        loop {
                            let h = tv & pmk;
                            if h == 0 {
                                break;
                            }
                            let h_lo = h as u64;
                            let bit = if h_lo != 0 {
                                h_lo.trailing_zeros() as usize
                            } else {
                                64 + ((h >> 64) as u64).trailing_zeros() as usize
                            };
                            tv ^= lv[pidx[bit] as usize];
                        }
                        if tv == 0 {
                            dimc += 1;
                            continue;
                        }
                        let tv_lo = tv as u64;
                        let bit = if tv_lo != 0 {
                            tv_lo.trailing_zeros() as usize
                        } else {
                            64 + ((tv >> 64) as u64).trailing_zeros() as usize
                        };
                        lv[nl] = tv;
                        pidx[bit] = nl as i32;
                        pmk |= 1u128 << bit;
                        nl += 1;
                    }
                }
                t.lnpv = dimc;
                t.lnpv_d = 0;
                t.lnk = nker;
                return Ok(Some(if npv != 0 { 3 } else { 0 }));
            }
            if PS && !zt.unwrap().zero(row) {
                return Ok(None);
            }
            return Ok(Some(0));
        }

        self.post_multi128_from_g::<PS>(t, row, col, d1, lin, u_mask, zg, cpos, zt)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn post_multi128_from_g<const PS: bool>(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        col: &[u128],
        d1: u128,
        lin: u128,
        u_mask: u128,
        mut zg: u128,
        cpos: Option<&mut u64>,
        zt: Option<&XdemSpanTest>,
    ) -> Result<Option<usize>> {
        let r_dim = self.rho;
        let r_d = self.rho - self.rho_l;
        // Hot sampling path: right-looking NEON elimination, zero kt[128] scatter.
        let mut ker_tc_u = std::mem::MaybeUninit::<[u128; 128]>::uninit();
        let mut depj_u = std::mem::MaybeUninit::<[i32; 128]>::uninit();
        let mut pcol_u = std::mem::MaybeUninit::<[i32; 128]>::uninit();
        let (npv, nker, u_nz) = unsafe {
            law_kernel128_rl(
                u_mask,
                col,
                d1,
                lin,
                &mut *ker_tc_u.as_mut_ptr(),
                &mut *depj_u.as_mut_ptr(),
                &mut *pcol_u.as_mut_ptr(),
                &mut zg,
            )
        };
        let ker_tc_p = ker_tc_u.as_ptr() as *const u128;
        let depj_p = depj_u.as_ptr() as *const i32;
        let pcol_p = pcol_u.as_ptr() as *const i32;

        if npv != 0 {
            if let Some(cp) = cpos {
                t.coin_shots += 1;
                let mut coin_p = 0u128;
                let mut c0 = 0usize;
                unsafe {
                    while c0 < npv {
                        let mut bits = next_word(cp);
                        let rem = npv - c0;
                        if rem < 64 {
                            bits &= (1u64 << rem) - 1;
                        }
                        while bits != 0 {
                            let p = *pcol_p.add(c0 + bits.trailing_zeros() as usize) as usize;
                            bits &= bits - 1;
                            coin_p |= 1u128 << p;
                        }
                        c0 += 64;
                    }
                    zg ^= coin_p;
                    for k in 0..nker {
                        let z = coin_p & *ker_tc_p.add(k);
                        if (((z as u64) ^ ((z >> 64) as u64)).count_ones() & 1) != 0 {
                            zg ^= 1u128 << (*depj_p.add(k) as usize);
                        }
                    }
                }
            }
        }
        if PS {
            self.xor_gamma128_range(row, zg, 0, self.wd);
            if !zt.unwrap().zero(row) {
                return Ok(None);
            }
            if self.wo > 0 {
                self.xor_gamma128_range(row, zg, self.wd, self.wf);
            }
        } else {
            self.xor_gamma128(row, zg);
        }
        if !self.compute_cspace || self.rho_l == 0 || npv == 0 {
            return Ok(Some(0));
        }

        if r_d < self.rho_l {
            // Dual r_d-elimination directly from ker_tc[..nker] (zero kt[128] / nibble table):
            // coin_d[i] = gd[pcol[i]] ^ XOR_{k: pcol[i] in ker_tc[k]} gd[depj[k]].
            let mut coin_d_u = std::mem::MaybeUninit::<[u64; 128]>::uninit();
            let mut coin_y_u = std::mem::MaybeUninit::<[u128; 128]>::uninit();
            let mut p2i_u = std::mem::MaybeUninit::<[u8; 128]>::uninit();
            let mut kern_u = std::mem::MaybeUninit::<[u128; 128]>::uninit();
            let mut dv_u = std::mem::MaybeUninit::<[u64; 64]>::uninit();
            let mut dy_u = std::mem::MaybeUninit::<[u128; 64]>::uninit();
            let mut d_pidx_u = std::mem::MaybeUninit::<[i32; 64]>::uninit();
            let coin_d = coin_d_u.as_mut_ptr() as *mut u64;
            let coin_y = coin_y_u.as_mut_ptr() as *mut u128;
            let p2i = p2i_u.as_mut_ptr() as *mut u8;
            let kern_p = kern_u.as_mut_ptr() as *mut u128;
            let dv = dv_u.as_mut_ptr() as *mut u64;
            let dy = dy_u.as_mut_ptr() as *mut u128;
            let d_pidx = d_pidx_u.as_mut_ptr() as *mut i32;
            let gd_p = self.gd_64.as_ptr();
            let gy_p = self.gy_128.as_ptr();
            let mut nk = 0usize;
            unsafe {
                for i in 0..npv {
                    let p = *pcol_p.add(i) as usize;
                    *p2i.add(p) = i as u8;
                    *coin_d.add(i) = *gd_p.add(p);
                    *coin_y.add(i) = *gy_p.add(p);
                }
                for k in 0..nker {
                    let j = *depj_p.add(k) as usize;
                    let dk = *gd_p.add(j);
                    let yk = *gy_p.add(j);
                    let tc = *ker_tc_p.add(k) ^ (1u128 << j);
                    let mut lo = tc as u64;
                    while lo != 0 {
                        let idx = *p2i.add(lo.trailing_zeros() as usize) as usize;
                        lo &= lo - 1;
                        *coin_d.add(idx) ^= dk;
                        *coin_y.add(idx) ^= yk;
                    }
                    let mut hi = (tc >> 64) as u64;
                    while hi != 0 {
                        let idx = *p2i.add(64 + hi.trailing_zeros() as usize) as usize;
                        hi &= hi - 1;
                        *coin_d.add(idx) ^= dk;
                        *coin_y.add(idx) ^= yk;
                    }
                }
                let mut d_pmask = 0u64;
                let mut nd = 0usize;
                for i in 0..npv {
                    let mut d = *coin_d.add(i);
                    let mut y = *coin_y.add(i);
                    loop {
                        let h = d & d_pmask;
                        if h == 0 {
                            break;
                        }
                        let q = *d_pidx.add(h.trailing_zeros() as usize) as usize;
                        d ^= *dv.add(q);
                        y ^= *dy.add(q);
                    }
                    if d != 0 {
                        *dv.add(nd) = d;
                        *dy.add(nd) = y;
                        *d_pidx.add(d.trailing_zeros() as usize) = nd as i32;
                        d_pmask |= d & d.wrapping_neg();
                        nd += 1;
                    } else if y != 0 {
                        *kern_p.add(nk) = y;
                        nk += 1;
                    }
                }
                if nk == 0 {
                    return Ok(Some(0));
                }
                let mut pidx_u = std::mem::MaybeUninit::<[i32; 128]>::uninit();
                let mut ord_u = std::mem::MaybeUninit::<[i32; 128]>::uninit();
                let kern_sl = std::slice::from_raw_parts_mut(kern_p, nk);
                let pidx = &mut *pidx_u.as_mut_ptr();
                let ord = &mut *ord_u.as_mut_ptr();
                let (nr, pm) = rref_high128(kern_sl, nk, pidx);
                rows_desc128(pm, pidx, ord);
                if self.y_w == 1 {
                    t.ckey.resize(nr, 0);
                    let ck = t.ckey.as_mut_ptr();
                    for i in 0..nr {
                        *ck.add(i) = *kern_p.add(*ord.get_unchecked(i) as usize) as u64;
                    }
                } else {
                    t.ckey.resize(nr * 2, 0);
                    let ck = t.ckey.as_mut_ptr();
                    for i in 0..nr {
                        let row_y = *kern_p.add(*ord.get_unchecked(i) as usize);
                        *ck.add(2 * i) = row_y as u64;
                        *ck.add(2 * i + 1) = (row_y >> 64) as u64;
                    }
                }
                return Ok(Some(self.fast_cspace(t, nr)));
            }
        }

        // Primal u128 elimination when rho_l <= r_d (guarantees rho_l <= 64, y_w == 1).
        // Computes tv directly via `rho_l * nker` dot products against `ker_tc[..nker]`.
        debug_assert!(self.rho_l <= 64 && self.y_w == 1);
        let full_mask = if r_dim == 128 {
            u128::MAX
        } else {
            (1u128 << r_dim) - 1
        };
        let not_u_nz = full_mask & !u_nz;
        let mut lv_u = std::mem::MaybeUninit::<[u128; 64]>::uninit();
        let mut lc_u = std::mem::MaybeUninit::<[u64; 64]>::uninit();
        let mut kern_u = std::mem::MaybeUninit::<[u64; 64]>::uninit();
        let mut pidx_u = std::mem::MaybeUninit::<[i32; 128]>::uninit();
        let lv = lv_u.as_mut_ptr() as *mut u128;
        let lc = lc_u.as_mut_ptr() as *mut u64;
        let kern = kern_u.as_mut_ptr() as *mut u64;
        let pidx = pidx_u.as_mut_ptr() as *mut i32;
        let mut pmk = 0u128;
        let mut nl = 0usize;
        let mut nk = 0usize;
        unsafe {
            let gb_p = self.gb_128.as_ptr();
            let ya_p = self.y_a.as_ptr();
            if not_u_nz == 0 {
                for j in r_d..r_dim {
                    let gb = *gb_p.add(j);
                    let mut tv = 0u128;
                    for k in 0..nker {
                        let z = gb & *ker_tc_p.add(k);
                        let par = ((z as u64) ^ ((z >> 64) as u64)).count_ones() & 1;
                        tv |= (par as u128) << k;
                    }
                    let mut tc = *ya_p.add(j - r_d);
                    loop {
                        let h = tv & pmk;
                        if h == 0 {
                            break;
                        }
                        let h_lo = h as u64;
                        let bit = if h_lo != 0 {
                            h_lo.trailing_zeros() as usize
                        } else {
                            64 + ((h >> 64) as u64).trailing_zeros() as usize
                        };
                        let q = *pidx.add(bit) as usize;
                        tv ^= *lv.add(q);
                        tc ^= *lc.add(q);
                    }
                    if tv != 0 {
                        let tv_lo = tv as u64;
                        let bit = if tv_lo != 0 {
                            tv_lo.trailing_zeros() as usize
                        } else {
                            64 + ((tv >> 64) as u64).trailing_zeros() as usize
                        };
                        *lv.add(nl) = tv;
                        *lc.add(nl) = tc;
                        *pidx.add(bit) = nl as i32;
                        pmk |= 1u128 << bit;
                        nl += 1;
                    } else {
                        *kern.add(nk) = tc;
                        nk += 1;
                    }
                }
            } else {
                // Defer the `nker` dot products until `tv_out` reduces to 0 (exact by GF(2) linearity;
                // does 0 dot products whenever `tv_out` has full rank, i.e., dim C == 0).
                let mut lv_out_u = std::mem::MaybeUninit::<[u128; 64]>::uninit();
                let mut lv_gb_o_u = std::mem::MaybeUninit::<[u128; 64]>::uninit();
                let mut lc_o_u = std::mem::MaybeUninit::<[u64; 64]>::uninit();
                let mut pidx_o_u = std::mem::MaybeUninit::<[i32; 128]>::uninit();
                let lv_out = lv_out_u.as_mut_ptr() as *mut u128;
                let lv_gb_o = lv_gb_o_u.as_mut_ptr() as *mut u128;
                let lc_o = lc_o_u.as_mut_ptr() as *mut u64;
                let pidx_o = pidx_o_u.as_mut_ptr() as *mut i32;
                let mut pmk_o = 0u128;
                let mut nl_o = 0usize;
                for j in r_d..r_dim {
                    let mut gb = *gb_p.add(j);
                    let mut tv_out = gb & not_u_nz;
                    let mut tc = *ya_p.add(j - r_d);
                    loop {
                        let h = tv_out & pmk_o;
                        if h == 0 {
                            break;
                        }
                        let h_lo = h as u64;
                        let bit = if h_lo != 0 {
                            h_lo.trailing_zeros() as usize
                        } else {
                            64 + ((h >> 64) as u64).trailing_zeros() as usize
                        };
                        let q = *pidx_o.add(bit) as usize;
                        tv_out ^= *lv_out.add(q);
                        gb ^= *lv_gb_o.add(q);
                        tc ^= *lc_o.add(q);
                    }
                    if tv_out != 0 {
                        let tv_lo = tv_out as u64;
                        let bit = if tv_lo != 0 {
                            tv_lo.trailing_zeros() as usize
                        } else {
                            64 + ((tv_out >> 64) as u64).trailing_zeros() as usize
                        };
                        *lv_out.add(nl_o) = tv_out;
                        *lv_gb_o.add(nl_o) = gb;
                        *lc_o.add(nl_o) = tc;
                        *pidx_o.add(bit) = nl_o as i32;
                        pmk_o |= 1u128 << bit;
                        nl_o += 1;
                        continue;
                    }
                    let mut tv = 0u128;
                    for k in 0..nker {
                        let z = gb & *ker_tc_p.add(k);
                        let par = ((z as u64) ^ ((z >> 64) as u64)).count_ones() & 1;
                        tv |= (par as u128) << k;
                    }
                    loop {
                        let h = tv & pmk;
                        if h == 0 {
                            break;
                        }
                        let h_lo = h as u64;
                        let bit = if h_lo != 0 {
                            h_lo.trailing_zeros() as usize
                        } else {
                            64 + ((h >> 64) as u64).trailing_zeros() as usize
                        };
                        let q = *pidx.add(bit) as usize;
                        tv ^= *lv.add(q);
                        tc ^= *lc.add(q);
                    }
                    if tv != 0 {
                        let tv_lo = tv as u64;
                        let bit = if tv_lo != 0 {
                            tv_lo.trailing_zeros() as usize
                        } else {
                            64 + ((tv >> 64) as u64).trailing_zeros() as usize
                        };
                        *lv.add(nl) = tv;
                        *lc.add(nl) = tc;
                        *pidx.add(bit) = nl as i32;
                        pmk |= 1u128 << bit;
                        nl += 1;
                    } else {
                        *kern.add(nk) = tc;
                        nk += 1;
                    }
                }
            }
            if nk == 0 {
                return Ok(Some(0));
            }
            let mut pidx64_u = std::mem::MaybeUninit::<[i32; 64]>::uninit();
            let mut ord64_u = std::mem::MaybeUninit::<[i32; 64]>::uninit();
            let kern_sl = std::slice::from_raw_parts_mut(kern, nk);
            let pidx64 = &mut *pidx64_u.as_mut_ptr();
            let ord64 = &mut *ord64_u.as_mut_ptr();
            let (nr, pm) = rref_high64(kern_sl, nk, pidx64);
            rows_desc(&[pm], 1, pidx64, ord64);
            t.ckey.resize(nr, 0);
            let ck = t.ckey.as_mut_ptr();
            for i in 0..nr {
                *ck.add(i) = *kern.add(*ord64.get_unchecked(i) as usize);
            }
            Ok(Some(self.fast_cspace(t, nr)))
        }
    }

    /// `O(m^2 * cw + m^3/64)` dual `m`-space graph-state solver for `1 <= m <= 64` and `cw >= 2`.
    /// Expects `t.odd[..m]` and `t.mws[0..cw]` (`zg` from exponent-2 `phi` axes) already drained.
    /// Samples from the exact same Born distribution `(dets, obs, cspace)` as `post_multi` while
    /// avoiding `O(R^2 * cw)` matrix assembly and elimination when `m << R`.
    pub(crate) fn post_dual_m<const NW: usize, const PS: bool>(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        m: usize,
        cpos: Option<&mut u64>,
        zt: Option<&XdemSpanTest>,
    ) -> Result<Option<usize>> {
        let cw = if NW != 0 { NW } else { self.cw };
        let r_dim = self.rho;
        let mws = t.mws.as_mut_slice();
        let (zg, rest) = mws.split_at_mut(cw);
        let (tv, rest) = rest.split_at_mut(cw);
        let (tc_w, rest) = rest.split_at_mut(cw);
        let (_d0, rest) = rest.split_at_mut(cw);
        let (_d1, rest) = rest.split_at_mut(cw);
        let (_lin, rest) = rest.split_at_mut(cw);
        let (pmk, rest) = rest.split_at_mut(cw);
        let (pv_v, rest) = rest.split_at_mut(r_dim * cw);
        let (pvv2, rest) = rest.split_at_mut(r_dim * cw);
        let (kern, _) = rest.split_at_mut(r_dim * cw);

        let mwi = t.mwi.as_mut_slice();
        let (_depj, irest) = mwi.split_at_mut(r_dim);
        let (_pcol, irest) = irest.split_at_mut(r_dim);
        let (ord, irest) = irest.split_at_mut(r_dim);
        let (pidx, _) = irest.split_at_mut(64 * cw);

        // Step 1: Row-reduce K (m x r) to obtain ker(K^T) and a basis u_0..u_{npv_k-1} of im(K).
        pmk.fill(0);
        let mut pv_c = [0u64; 64];
        let mut pcol_k = [0u8; 64];
        let mut dep_k = [0u8; 64];
        let mut ker_k = [0u64; 64];
        let mut kt_m = [0u64; 64];
        let mut npv_k = 0usize;
        let mut nker_k = 0usize;
        let mut b_mask = 0u64;
        let odd = &t.odd[..m];

        for i in 0..m {
            let a = odd[i] as usize;
            if self.bb[a] != 0 {
                b_mask |= 1u64 << i;
            }
            tv[..cw].copy_from_slice(&self.kg_w[a * cw..(a + 1) * cw]);
            let mut tc = 1u64 << i;
            let mut u = 0usize;
            while u < cw {
                let h = tv[u] & pmk[u];
                if h == 0 {
                    u += 1;
                    continue;
                }
                let q = pidx[u * 64 + h.trailing_zeros() as usize] as usize;
                let pv = &pv_v[q * cw..(q + 1) * cw];
                for w in u..cw {
                    tv[w] ^= pv[w];
                }
                tc ^= pv_c[q];
            }
            let mut lw = None;
            for q in 0..cw {
                if tv[q] != 0 {
                    lw = Some(q);
                    break;
                }
            }
            if let Some(lw_q) = lw {
                pv_v[npv_k * cw..(npv_k + 1) * cw].copy_from_slice(&tv[..cw]);
                pv_c[npv_k] = tc;
                pidx[lw_q * 64 + tv[lw_q].trailing_zeros() as usize] = npv_k as i32;
                pmk[lw_q] |= tv[lw_q] & tv[lw_q].wrapping_neg();
                pcol_k[npv_k] = i as u8;
                npv_k += 1;
            } else {
                ker_k[nker_k] = tc;
                dep_k[nker_k] = i as u8;
                let kbit = 1u64 << nker_k;
                let mut y = tc;
                while y != 0 {
                    kt_m[y.trailing_zeros() as usize] |= kbit;
                    y &= y - 1;
                }
                nker_k += 1;
            }
        }

        // Step 2: Solve W-phase offset y_m in F_2^m on V = ker(K^T) \cap im(T).
        let mut y_m = 0u64;
        if nker_k != 0 {
            let mut ker_t = [0u64; 64];
            let nker_t = if self.gc_eq_kg {
                ker_t[..nker_k].copy_from_slice(&ker_k[..nker_k]);
                nker_k
            } else {
                pmk.fill(0);
                let mut npv_t = 0usize;
                let mut nt = 0usize;
                for i in 0..m {
                    let a = odd[i] as usize;
                    tv[..cw].copy_from_slice(&self.gc_w[a * cw..(a + 1) * cw]);
                    let mut tc = 1u64 << i;
                    let mut u = 0usize;
                    while u < cw {
                        let h = tv[u] & pmk[u];
                        if h == 0 {
                            u += 1;
                            continue;
                        }
                        let q = pidx[u * 64 + h.trailing_zeros() as usize] as usize;
                        let pv = &pv_v[q * cw..(q + 1) * cw];
                        for w in u..cw {
                            tv[w] ^= pv[w];
                        }
                        tc ^= pv_c[q];
                    }
                    let mut lw = None;
                    for q in 0..cw {
                        if tv[q] != 0 {
                            lw = Some(q);
                            break;
                        }
                    }
                    if let Some(lw_q) = lw {
                        pv_v[npv_t * cw..(npv_t + 1) * cw].copy_from_slice(&tv[..cw]);
                        pv_c[npv_t] = tc;
                        pidx[lw_q * 64 + tv[lw_q].trailing_zeros() as usize] = npv_t as i32;
                        pmk[lw_q] |= tv[lw_q] & tv[lw_q].wrapping_neg();
                        npv_t += 1;
                    } else {
                        ker_t[nt] = tc;
                        nt += 1;
                    }
                }
                nt
            };

            let mut hv = [0u64; 64];
            let mut hc = [0u64; 64];
            let mut h_pidx = [0i32; 64];
            let mut h_pmask = 0u64;
            let mut nh = 0usize;

            let mut ev = [0u64; 64];
            let mut ev_piv = [0u8; 64];
            let mut ev_rhs = [0u8; 64];
            let mut e_pidx = [0i32; 64];
            let mut e_pmask = 0u64;
            let mut dv = 0usize;

            for p in 0..nker_k {
                let mut c = ker_k[p];
                let mut h = 0u64;
                for q in 0..nker_t {
                    h |= (parity64(c & ker_t[q]) as u64) << q;
                }
                loop {
                    let mh = h & h_pmask;
                    if mh == 0 {
                        break;
                    }
                    let q = h_pidx[mh.trailing_zeros() as usize] as usize;
                    h ^= hv[q];
                    c ^= hc[q];
                }
                if h != 0 {
                    hv[nh] = h;
                    hc[nh] = c;
                    h_pidx[h.trailing_zeros() as usize] = nh as i32;
                    h_pmask |= h & h.wrapping_neg();
                    nh += 1;
                } else if c != 0 {
                    debug_assert_eq!(c.count_ones() & 1, 0);
                    let mut rhs = (((c.count_ones() >> 1) ^ (c & b_mask).count_ones()) & 1) as u8;
                    let mut v = c;
                    loop {
                        let me = v & e_pmask;
                        if me == 0 {
                            break;
                        }
                        let q = e_pidx[me.trailing_zeros() as usize] as usize;
                        v ^= ev[q];
                        rhs ^= ev_rhs[q];
                    }
                    if v != 0 {
                        let piv = v.trailing_zeros() as usize;
                        ev[dv] = v;
                        ev_piv[dv] = piv as u8;
                        ev_rhs[dv] = rhs;
                        e_pidx[piv] = dv as i32;
                        e_pmask |= 1u64 << piv;
                        dv += 1;
                    } else {
                        debug_assert_eq!(rhs, 0);
                    }
                }
            }
            for l in (0..dv).rev() {
                if (parity64(y_m & ev[l]) as u8) != ev_rhs[l] {
                    y_m |= 1u64 << ev_piv[l];
                }
            }
        }

        // Step 3: Build basis u_0..u_{npv_k-1} of im(K), sample random coin, apply T^T (y_m ^ u_rand).
        let mut u_basis = [0u64; 64];
        for q in 0..npv_k {
            let p = pcol_k[q] as usize;
            let mut u = 1u64 << p;
            let mut k = kt_m[p];
            while k != 0 {
                let l = k.trailing_zeros() as usize;
                k &= k - 1;
                u |= 1u64 << dep_k[l];
            }
            u_basis[q] = u;
        }
        let mut u_rand = 0u64;
        if npv_k != 0 {
            if let Some(cp) = cpos {
                t.coin_shots += 1;
                let mut bits = next_word(cp);
                if npv_k < 64 {
                    bits &= (1u64 << npv_k) - 1;
                }
                while bits != 0 {
                    u_rand ^= u_basis[bits.trailing_zeros() as usize];
                    bits &= bits - 1;
                }
            }
        }
        let mut z_m = y_m ^ u_rand;
        while z_m != 0 {
            let i = z_m.trailing_zeros() as usize;
            z_m &= z_m - 1;
            let a = odd[i] as usize;
            let g = &self.gc_w[a * cw..(a + 1) * cw];
            for w in 0..cw {
                zg[w] ^= g[w];
            }
        }
        self.xor_gamma(row, zg);
        if PS && !zt.unwrap().zero(row) {
            return Ok(None);
        }
        if !self.compute_cspace || self.rho_l == 0 || npv_k == 0 {
            return Ok(Some(0));
        }

        // Step 4: Exact canonical Status C from spanning set {gamma(T^T u_q) : q in 0..npv_k}.
        let y_w = self.y_w;
        let ax_dw = self.ax_dw;
        let mut nk = 0usize;
        if ax_dw == 0 {
            for q in 0..npv_k {
                tc_w[..y_w].fill(0);
                let mut u = u_basis[q];
                while u != 0 {
                    let a = odd[u.trailing_zeros() as usize] as usize;
                    u &= u - 1;
                    let gy = &self.ax_gy[a * y_w..(a + 1) * y_w];
                    for w in 0..y_w {
                        tc_w[w] ^= gy[w];
                    }
                }
                if tc_w[..y_w].iter().any(|&w| w != 0) {
                    kern[nk * y_w..(nk + 1) * y_w].copy_from_slice(&tc_w[..y_w]);
                    nk += 1;
                }
            }
        } else if ax_dw == 1 {
            let mut dv = [0u64; 64];
            let mut d_pidx = [0i32; 64];
            let mut d_pmask = 0u64;
            let mut nd = 0usize;
            for q in 0..npv_k {
                let mut d = 0u64;
                tc_w[..y_w].fill(0);
                let mut u = u_basis[q];
                while u != 0 {
                    let a = odd[u.trailing_zeros() as usize] as usize;
                    u &= u - 1;
                    d ^= self.ax_gd[a];
                    let gy = &self.ax_gy[a * y_w..(a + 1) * y_w];
                    for w in 0..y_w {
                        tc_w[w] ^= gy[w];
                    }
                }
                loop {
                    let h = d & d_pmask;
                    if h == 0 {
                        break;
                    }
                    let idx = d_pidx[h.trailing_zeros() as usize] as usize;
                    d ^= dv[idx];
                    let dy = &pvv2[idx * y_w..(idx + 1) * y_w];
                    for w in 0..y_w {
                        tc_w[w] ^= dy[w];
                    }
                }
                if d != 0 {
                    dv[nd] = d;
                    pvv2[nd * y_w..(nd + 1) * y_w].copy_from_slice(&tc_w[..y_w]);
                    d_pidx[d.trailing_zeros() as usize] = nd as i32;
                    d_pmask |= d & d.wrapping_neg();
                    nd += 1;
                } else if tc_w[..y_w].iter().any(|&w| w != 0) {
                    kern[nk * y_w..(nk + 1) * y_w].copy_from_slice(&tc_w[..y_w]);
                    nk += 1;
                }
            }
        } else {
            pmk[..ax_dw].fill(0);
            let mut nd = 0usize;
            for q in 0..npv_k {
                tv[..ax_dw].fill(0);
                tc_w[..y_w].fill(0);
                let mut u = u_basis[q];
                while u != 0 {
                    let a = odd[u.trailing_zeros() as usize] as usize;
                    u &= u - 1;
                    let gd = &self.ax_gd[a * ax_dw..(a + 1) * ax_dw];
                    for w in 0..ax_dw {
                        tv[w] ^= gd[w];
                    }
                    let gy = &self.ax_gy[a * y_w..(a + 1) * y_w];
                    for w in 0..y_w {
                        tc_w[w] ^= gy[w];
                    }
                }
                let mut wi = 0usize;
                while wi < ax_dw {
                    let h = tv[wi] & pmk[wi];
                    if h == 0 {
                        wi += 1;
                        continue;
                    }
                    let idx = pidx[wi * 64 + h.trailing_zeros() as usize] as usize;
                    let dv_r = &pv_v[idx * ax_dw..(idx + 1) * ax_dw];
                    for w in wi..ax_dw {
                        tv[w] ^= dv_r[w];
                    }
                    let dy_r = &pvv2[idx * y_w..(idx + 1) * y_w];
                    for w in 0..y_w {
                        tc_w[w] ^= dy_r[w];
                    }
                }
                let mut lw = None;
                for w in 0..ax_dw {
                    if tv[w] != 0 {
                        lw = Some(w);
                        break;
                    }
                }
                if let Some(lw_q) = lw {
                    pv_v[nd * ax_dw..(nd + 1) * ax_dw].copy_from_slice(&tv[..ax_dw]);
                    pvv2[nd * y_w..(nd + 1) * y_w].copy_from_slice(&tc_w[..y_w]);
                    pidx[lw_q * 64 + tv[lw_q].trailing_zeros() as usize] = nd as i32;
                    pmk[lw_q] |= tv[lw_q] & tv[lw_q].wrapping_neg();
                    nd += 1;
                } else if tc_w[..y_w].iter().any(|&w| w != 0) {
                    kern[nk * y_w..(nk + 1) * y_w].copy_from_slice(&tc_w[..y_w]);
                    nk += 1;
                }
            }
        }
        if nk == 0 {
            return Ok(Some(0));
        }
        let nr = rref_high::<0>(kern, nk, y_w, &mut pmk[..y_w], pidx);
        rows_desc(&pmk[..y_w], y_w, pidx, ord);
        t.ckey.resize(nr * y_w, 0);
        for i in 0..nr {
            let oi = ord[i] as usize;
            t.ckey[i * y_w..(i + 1) * y_w].copy_from_slice(&kern[oi * y_w..(oi + 1) * y_w]);
        }
        Ok(Some(self.fast_cspace(t, nr)))
    }

    pub(crate) fn post_mw<const PS: bool, const LAW: bool>(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        cpos: Option<&mut u64>,
        coins_out: Option<&mut Vec<u64>>,
        zt: Option<&XdemSpanTest>,
    ) -> Result<Option<usize>> {
        match self.cw {
            2 => self.post_multi128::<PS, LAW>(t, row, cpos, coins_out, zt),
            3 => self.post_multi::<3, PS, LAW>(t, row, cpos, coins_out, zt),
            4 => self.post_multi::<4, PS, LAW>(t, row, cpos, coins_out, zt),
            6 => self.post_multi::<6, PS, LAW>(t, row, cpos, coins_out, zt),
            8 => self.post_multi::<8, PS, LAW>(t, row, cpos, coins_out, zt),
            _ => self.post_multi::<0, PS, LAW>(t, row, cpos, coins_out, zt),
        }
    }

    pub(crate) fn law_row(&self, t: &mut ThreadState, row: &mut [u64]) -> Result<i32> {
        let kind = if self.cw != 0 {
            self.post_mw::<false, true>(t, row, None, None, None)?.unwrap() as i32
        } else {
            self.post_fast::<false, true>(t, row, None, None)?.unwrap() as i32
        };
        if kind == 0 {
            t.lnpv = 0;
            t.lnpv_d = 0;
        }
        Ok(kind)
    }

    pub(crate) fn law_dim(&self, t: &ThreadState, kind: i32) -> usize {
        match kind {
            0 => 0,
            1 => {
                if self.rho_l != 0 {
                    t.lnpv - t.lnpv_d
                } else {
                    0
                }
            }
            3 => t.lnpv,
            _ => 0,
        }
    }

    pub(crate) fn law_coins(
        &self,
        t: &mut ThreadState,
        row: &mut [u64],
        rows: &mut Vec<u64>,
    ) -> Result<i32> {
        rows.clear();
        let mut z = vec![0u64; self.wf + 1];
        if self.cw != 0 {
            let mut cc = Vec::new();
            let kind = self
                .post_mw::<false, true>(t, row, None, Some(&mut cc), None)?
                .unwrap() as i32;
            if kind == 0 {
                t.lnpv = 0;
                t.lnpv_d = 0;
            }
            for chunk in cc.chunks_exact(self.cw) {
                z[..self.wf].fill(0);
                self.xor_gamma(&mut z[..self.wf], chunk);
                rows.extend_from_slice(&z[..self.wf]);
            }
            return Ok(kind);
        }
        let kind = self.law_row(t, row)?;
        if kind == 1 {
            let mut pv = [0u64; 64];
            let mut pc = [0u64; 64];
            let mut pl = [0u64; 64];
            let mut np = 0usize;
            for j in 0..self.rho {
                let mut v = t.lkt[j];
                let mut c = 1u64 << j;
                for q in 0..np {
                    if (v & pl[q]) != 0 {
                        v ^= pv[q];
                        c ^= pc[q];
                    }
                }
                if v != 0 {
                    pv[np] = v;
                    pc[np] = c;
                    pl[np] = v & v.wrapping_neg();
                    np += 1;
                    continue;
                }
                z[..self.wf].fill(0);
                self.xor_beta(&mut z[..self.wf], c);
                rows.extend_from_slice(&z[..self.wf]);
            }
        }
        Ok(kind)
    }

    #[inline(always)]
    fn walk_chains<F: FnMut(&Chain, usize, usize)>(&self, seed: u64, block: u64, mut fire: F) {
        let mut pos = block_pos(seed, TAG_NOISE, block);
        for ch in &self.chains {
            let s_total = (ch.mem.len() as u64) * (BLOCK_SHOTS as u64);
            if ch.always {
                for t in 0..s_total {
                    fire(ch, (t >> 10) as usize, (t & 1023) as usize);
                }
                continue;
            }
            pos = pos.wrapping_add(GAMMA);
            let w0 = (mix(pos) >> 11) + 1;
            if w0 <= ch.w_skip {
                continue;
            }
            let lim0 = s_total as f64;
            let mut g = fast_geom_skip_raw(w0, ch.inv_lp, ch.lp, lim0, ch.w_zero);
            if !(g < lim0) {
                continue;
            }
            let mut t = g as u64;
            loop {
                fire(ch, (t >> 10) as usize, (t & 1023) as usize);
                if t + 1 == s_total {
                    // Exact RNG advancement: lim == 0.0 always breaks after 1 draw.
                    pos = pos.wrapping_add(GAMMA);
                    break;
                }
                let lim = (s_total - t - 1) as f64;
                pos = pos.wrapping_add(GAMMA);
                let w = (mix(pos) >> 11) + 1;
                g = fast_geom_skip_raw(w, ch.inv_lp, ch.lp, lim, ch.w_zero);
                if !(g < lim) {
                    break;
                }
                t += 1 + g as u64;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_one_block<const PS: bool, const KEEP: bool>(
        &self,
        t: &mut ThreadState,
        seed: u64,
        block: u64,
        n: usize,
        dets: &mut [u8],
        obs: &mut [u8],
        cspace: &mut [i32],
        mut foff_out: Option<&mut [i64]>,
        ps: Option<&XdemSpanTest>,
        kept: &mut usize,
    ) -> Result<()> {
        let w = self.w;
        if t.buf.len() < n * w + 1 {
            t.buf.resize(n * w + 1, 0);
        }
        t.buf[..n * w].fill(0);

        let le = self.lent.as_ptr();
        let has_ext = self.xa.len() > 1 || self.xa_dense_vn != 0;
        if t.epair.len() < BLOCK_SHOTS {
            t.epair.resize(BLOCK_SHOTS, 0);
        }
        if KEEP && t.fpair.len() < 2 * BLOCK_SHOTS {
            t.fpair.resize(2 * BLOCK_SHOTS, 0);
        }

        // Exact branching fire_line: never executes dummy RMWs on unrelated adjacent lines' `ent.word`,
        // eliminating spurious L1/L2 cache misses and store-to-load stalls for `c <= 2` lines.
        #[inline(always)]
        unsafe fn fire_line(d: *mut u64, p: *const LineEnt, c: u64) {
            if c == 0 {
                return;
            }
            let e0 = *p;
            *d.add(e0.word as usize) ^= e0.mask;
            if c == 1 {
                return;
            }
            let e1 = *p.add(1);
            *d.add(e1.word as usize) ^= e1.mask;
            if c == 2 {
                return;
            }
            let mut k = 2usize;
            let cn = c as usize;
            while k < cn {
                let ent = *p.add(k);
                *d.add(ent.word as usize) ^= ent.mask;
                k += 1;
            }
        }

        let buf_ptr = t.buf.as_mut_ptr();
        let mut np_ext = 0usize;
        let mut np_fired = 0usize;
        let full_blk = n == BLOCK_SHOTS;

        if KEEP {
            let epair = &mut t.epair;
            let fpair = &mut t.fpair;
            self.walk_chains(seed, block, |ch, m, s| {
                if !full_blk && s >= n {
                    return;
                }
                let mb = unsafe { *ch.mem.get_unchecked(m) };
                unsafe {
                    fire_line(buf_ptr.add(s * w), le.add(mb.beg as usize), mb.cnt as u64);
                }
                if PS && has_ext {
                    if np_ext == epair.len() {
                        epair.resize(epair.len() * 2, 0);
                    }
                    unsafe {
                        *epair.get_unchecked_mut(np_ext) = ((s as u64) << 32) | (mb.ext_ord as u64);
                    }
                    np_ext += usize::from(mb.ext_ord != 0);
                }
                if np_fired == fpair.len() {
                    fpair.resize(fpair.len() * 2, 0);
                }
                unsafe {
                    *fpair.get_unchecked_mut(np_fired) =
                        ((s as u64) << 32) | (*ch.lines.get_unchecked(m) as u32 as u64);
                }
                np_fired += 1;
            });
        } else if has_ext {
            let epair = &mut t.epair;
            if full_blk {
                self.walk_chains(seed, block, |ch, m, s| {
                    let mb = unsafe { *ch.mem.get_unchecked(m) };
                    unsafe {
                        fire_line(buf_ptr.add(s * w), le.add(mb.beg as usize), mb.cnt as u64);
                    }
                    if np_ext == epair.len() {
                        epair.resize(epair.len() * 2, 0);
                    }
                    unsafe {
                        *epair.get_unchecked_mut(np_ext) = ((s as u64) << 32) | (mb.ext_ord as u64);
                    }
                    np_ext += usize::from(mb.ext_ord != 0);
                });
            } else {
                self.walk_chains(seed, block, |ch, m, s| {
                    if s >= n {
                        return;
                    }
                    let mb = unsafe { *ch.mem.get_unchecked(m) };
                    unsafe {
                        fire_line(buf_ptr.add(s * w), le.add(mb.beg as usize), mb.cnt as u64);
                    }
                    if np_ext == epair.len() {
                        epair.resize(epair.len() * 2, 0);
                    }
                    unsafe {
                        *epair.get_unchecked_mut(np_ext) = ((s as u64) << 32) | (mb.ext_ord as u64);
                    }
                    np_ext += usize::from(mb.ext_ord != 0);
                });
            }
        } else if full_blk {
            self.walk_chains(seed, block, |ch, m, s| {
                let mb = unsafe { *ch.mem.get_unchecked(m) };
                unsafe {
                    fire_line(buf_ptr.add(s * w), le.add(mb.beg as usize), mb.cnt as u64);
                }
            });
        } else {
            self.walk_chains(seed, block, |ch, m, s| {
                if s >= n {
                    return;
                }
                let mb = unsafe { *ch.mem.get_unchecked(m) };
                unsafe {
                    fire_line(buf_ptr.add(s * w), le.add(mb.beg as usize), mb.cnt as u64);
                }
            });
        }

        // Build per-shot fired CSR when KEEP is true.
        let mut kid_base = 0usize;
        if KEEP {
            t.fpos.clear();
            t.fpos.resize(n + 1, 0);
            if t.fmulti.len() < n + 1 {
                t.fmulti.resize(n + 1, 0);
            }
            let mut nm = 0usize;
            for i in 0..np_fired {
                let sh = (t.fpair[i] >> 32) as usize;
                t.fmulti[nm] = sh as u32;
                t.fpos[sh] += 1;
                nm += usize::from(t.fpos[sh] == 2);
            }
            let kid: &mut [i32] = if PS {
                t.fsort.resize(np_fired, 0);
                &mut t.fsort[..np_fired]
            } else {
                kid_base = t.fids.len();
                t.fids.resize(kid_base + np_fired, 0);
                &mut t.fids[kid_base..kid_base + np_fired]
            };
            let mut acc = 0u32;
            if PS {
                for s in 0..n {
                    acc += t.fpos[s];
                    t.fpos[s] = acc;
                }
            } else {
                let o = foff_out.as_deref_mut().unwrap();
                for s in 0..n {
                    acc += t.fpos[s];
                    t.fpos[s] = acc;
                    o[s] = (kid_base + acc as usize) as i64;
                }
            }
            t.fpos[n] = acc;
            for i in (0..np_fired).rev() {
                let pr = t.fpair[i];
                let sh = (pr >> 32) as usize;
                t.fpos[sh] -= 1;
                kid[t.fpos[sh] as usize] = pr as u32 as i32;
            }
            if !PS {
                if !self.all_chains_sorted {
                    for k in 0..nm {
                        let sh = t.fmulti[k] as usize;
                        let a = t.fpos[sh] as usize;
                        let b = t.fpos[sh + 1] as usize;
                        sort_ids(&mut kid[a..b]);
                    }
                }
                if has_ext {
                    if t.exo.len() < np_fired + 1 {
                        t.exo.resize(np_fired + 1, 0);
                    }
                    if t.ecum.len() < np_fired + 1 {
                        t.ecum.resize(np_fired + 1, 0);
                    }
                    let mut c = 0u32;
                    for k in 0..np_fired {
                        let x = self.xo_of[kid[k] as usize];
                        t.ecum[k] = c;
                        t.exo[c as usize] = x;
                        c += u32::from(x != 0);
                    }
                    t.ecum[np_fired] = c;
                }
            }
        }

        if (!KEEP || PS) && has_ext {
            self.sort_ext(t, np_ext, n);
        }

        let mut cpos = block_pos(seed, TAG_COIN, block);
        let nb_d = self.nb_d;
        let nb_o = self.nb_o;
        let off_o = self.wd * 8;
        let multi = self.cw != 0;

        t.stamp_ctr = t.stamp_ctr.wrapping_add(1);
        if t.stamp_ctr == 0 {
            t.stamp.fill(0);
            t.stamp_ctr = 1;
        }
        let stamp_ctr = t.stamp_ctr;

        if !PS {
            if has_ext && self.has_bitsliced && !self.fast_dual_m {
                let mut bs_shots = std::mem::take(&mut t.bs_shots);
                bs_shots.clear();
                for s in 0..n {
                    let (e0, e1) = if KEEP {
                        (
                            t.ecum[t.fpos[s] as usize] as usize,
                            t.ecum[t.fpos[s + 1] as usize] as usize,
                        )
                    } else {
                        (t.epos[s] as usize, t.epos[s + 1] as usize)
                    };
                    if e1 > e0 {
                        bs_shots.push(s as u32);
                    } else {
                        let rb = unsafe { t.buf.as_ptr().add(s * w) as *const u8 };
                        unsafe {
                            put_row(dets.as_mut_ptr().add(s * nb_d), rb, nb_d);
                            put_row(obs.as_mut_ptr().add(s * nb_o), rb.add(off_o), nb_o);
                        }
                        cspace[s] = 0;
                    }
                }
                let n_ext = bs_shots.len();
                t.ext_shots += n_ext as u64;
                let wa = self.wa;
                let wa_stride = wa.max(2 * self.xa_dense_vn);
                let r_dim = self.rho;
                let col_stride = r_dim | 1;
                let mut idx = 0usize;
                let mut pdirty_dummy = [0u64; 2];

                while idx + 64 <= n_ext {
                    let batch_len = (n_ext - idx).min(128);
                    let chunk = &bs_shots[idx..idx + batch_len];
                    idx += batch_len;

                    let mut bs_plo = std::mem::take(&mut t.bs_plo);
                    let mut bs_phi = std::mem::take(&mut t.bs_phi);
                    if self.xa_dense_vn == 0 {
                        bs_plo.as_mut_slice().fill(0);
                        bs_phi.as_mut_slice().fill(0);
                    } else if batch_len < 128 {
                        bs_plo.as_mut_slice()[batch_len * wa_stride..128 * wa_stride].fill(0);
                        bs_phi.as_mut_slice()[batch_len * wa_stride..128 * wa_stride].fill(0);
                    }
                    let mut batch_m_sum = 0usize;
                    for (b, &sh) in chunk.iter().enumerate() {
                        let s = sh as usize;
                        let (e0, e1) = if KEEP {
                            (
                                t.ecum[t.fpos[s] as usize] as usize,
                                t.ecum[t.fpos[s + 1] as usize] as usize,
                            )
                        } else {
                            (t.epos[s] as usize, t.epos[s + 1] as usize)
                        };
                        let ne = e1 - e0;
                        if ne > 1 && !KEEP && !self.ext_chains_sorted {
                            sort_ids(&mut t.exo[e0..e1]);
                        }
                        let off = b * wa_stride;
                        let lo_sl = &mut bs_plo.as_mut_slice()[off..off + wa_stride];
                        let hi_sl = &mut bs_phi.as_mut_slice()[off..off + wa_stride];
                        if KEEP {
                            self.compose_ext_slices::<false>(
                                &t.exo[e0..e1],
                                lo_sl,
                                hi_sl,
                                &mut pdirty_dummy,
                                t.sgn.as_mut_slice(),
                            );
                        } else {
                            self.compose_ext_slices::<true>(
                                &t.exo[e0..e1],
                                lo_sl,
                                hi_sl,
                                &mut pdirty_dummy,
                                t.sgn.as_mut_slice(),
                            );
                        }
                        for ww in 0..wa {
                            batch_m_sum +=
                                unsafe { *lo_sl.get_unchecked(ww) }.count_ones() as usize;
                        }
                    }

                    if batch_m_sum >= self.bs_min_m_sum {
                        let mut row_tmp = std::mem::take(&mut t.buf);
                        if !multi {
                            let mut d1_out = [0u64; 128];
                            let mut lin_out = [0u64; 128];
                            let mut u_out = [0u64; 128];
                            let mut zhi_out = [0u64; 128];
                            let mut bs_col64 = std::mem::take(&mut t.bs_col64);
                            unsafe {
                                build_g64_bitsliced128(
                                    wa,
                                    wa_stride,
                                    r_dim,
                                    bs_plo.as_ptr(),
                                    bs_phi.as_ptr(),
                                    self.bs_sj_off.as_ptr(),
                                    self.bs_sj_ax.as_ptr(),
                                    self.bs_bb_off.as_ptr(),
                                    self.bs_bb_ax.as_ptr(),
                                    &self.bs_p1,
                                    &self.bs_p2,
                                    &self.bs_p3,
                                    &self.bs_p4_ij,
                                    &self.bs_p4_off,
                                    &self.bs_p4_ax,
                                    self.bs_row_blk_mask.as_ptr(),
                                    t.bs_p.as_mut_ptr(),
                                    t.bs_h.as_mut_ptr(),
                                    t.bs_g.as_mut_ptr(),
                                    bs_col64.as_mut_ptr(),
                                    col_stride,
                                    d1_out.as_mut_ptr(),
                                    lin_out.as_mut_ptr(),
                                    u_out.as_mut_ptr(),
                                    zhi_out.as_mut_ptr(),
                                );
                            }
                            for (b, &sh) in chunk.iter().enumerate() {
                                let s = sh as usize;
                                let row = &mut row_tmp[s * w..(s + 1) * w];
                                let tuid = if u_out[b] == 0 {
                                    self.xor_beta(row, zhi_out[b]);
                                    0usize
                                } else {
                                    let col = &bs_col64[b * col_stride..b * col_stride + r_dim];
                                    match self.post_fast_from_g::<false, true>(
                                        t,
                                        row,
                                        col,
                                        d1_out[b],
                                        lin_out[b],
                                        zhi_out[b],
                                        0,
                                        Some(&mut cpos),
                                        None,
                                    ) {
                                        Ok(Some(id)) => id,
                                        Ok(None) => unreachable!(),
                                        Err(e) => {
                                            t.bs_col64 = bs_col64;
                                            t.buf = row_tmp;
                                            t.bs_plo = bs_plo;
                                            t.bs_phi = bs_phi;
                                            t.bs_shots = bs_shots;
                                            return Err(e);
                                        }
                                    }
                                };
                                let rb = row.as_ptr() as *const u8;
                                unsafe {
                                    put_row(dets.as_mut_ptr().add(s * nb_d), rb, nb_d);
                                    put_row(obs.as_mut_ptr().add(s * nb_o), rb.add(off_o), nb_o);
                                }
                                cspace[s] = tuid as i32;
                                if tuid != 0 && t.stamp[tuid] != stamp_ctr {
                                    t.stamp[tuid] = stamp_ctr;
                                    t.first_ids.push(tuid);
                                }
                            }
                            t.bs_col64 = bs_col64;
                        } else {
                            let mut d1_out = [0u128; 128];
                            let mut lin_out = [0u128; 128];
                            let mut u_out = [0u128; 128];
                            let mut zg_out = [0u128; 128];
                            let mut bs_col128 = std::mem::take(&mut t.bs_col128);
                            unsafe {
                                build_g128_bitsliced128(
                                    wa,
                                    wa_stride,
                                    r_dim,
                                    bs_plo.as_ptr(),
                                    bs_phi.as_ptr(),
                                    self.bs_sj_off.as_ptr(),
                                    self.bs_sj_ax.as_ptr(),
                                    self.bs_bb_off.as_ptr(),
                                    self.bs_bb_ax.as_ptr(),
                                    &self.bs_p1,
                                    &self.bs_p2,
                                    &self.bs_p3,
                                    &self.bs_p4_ij,
                                    &self.bs_p4_off,
                                    &self.bs_p4_ax,
                                    self.bs_row_blk_mask.as_ptr(),
                                    t.bs_p.as_mut_ptr(),
                                    t.bs_h.as_mut_ptr(),
                                    t.bs_g.as_mut_ptr(),
                                    bs_col128.as_mut_ptr(),
                                    col_stride,
                                    d1_out.as_mut_ptr(),
                                    lin_out.as_mut_ptr(),
                                    u_out.as_mut_ptr(),
                                    zg_out.as_mut_ptr(),
                                );
                            }
                            for (b, &sh) in chunk.iter().enumerate() {
                                let s = sh as usize;
                                let row = &mut row_tmp[s * w..(s + 1) * w];
                                let tuid = if u_out[b] == 0 {
                                    self.xor_gamma128(row, zg_out[b]);
                                    0usize
                                } else {
                                    let col = &bs_col128[b * col_stride..b * col_stride + r_dim];
                                    match self.post_multi128_from_g::<false>(
                                        t,
                                        row,
                                        col,
                                        d1_out[b],
                                        lin_out[b],
                                        u_out[b],
                                        zg_out[b],
                                        Some(&mut cpos),
                                        None,
                                    ) {
                                        Ok(Some(id)) => id,
                                        Ok(None) => unreachable!(),
                                        Err(e) => {
                                            t.bs_col128 = bs_col128;
                                            t.buf = row_tmp;
                                            t.bs_plo = bs_plo;
                                            t.bs_phi = bs_phi;
                                            t.bs_shots = bs_shots;
                                            return Err(e);
                                        }
                                    }
                                };
                                let rb = row.as_ptr() as *const u8;
                                unsafe {
                                    put_row(dets.as_mut_ptr().add(s * nb_d), rb, nb_d);
                                    put_row(obs.as_mut_ptr().add(s * nb_o), rb.add(off_o), nb_o);
                                }
                                cspace[s] = tuid as i32;
                                if tuid != 0 && t.stamp[tuid] != stamp_ctr {
                                    t.stamp[tuid] = stamp_ctr;
                                    t.first_ids.push(tuid);
                                }
                            }
                            t.bs_col128 = bs_col128;
                        }
                        t.buf = row_tmp;
                    } else {
                        let pdirty_mask = (1u64 << wa) - 1;
                        let mut row_tmp = std::mem::take(&mut t.buf);
                        for (b, &sh) in chunk.iter().enumerate() {
                            let s = sh as usize;
                            let off = b * wa_stride;
                            t.plo.as_mut_slice()[..wa]
                                .copy_from_slice(&bs_plo.as_slice()[off..off + wa]);
                            t.phi.as_mut_slice()[..wa]
                                .copy_from_slice(&bs_phi.as_slice()[off..off + wa]);
                            t.pdirty[0] = pdirty_mask;
                            let row = &mut row_tmp[s * w..(s + 1) * w];
                            let res = if multi {
                                self.post_multi128::<false, false>(
                                    t,
                                    row,
                                    Some(&mut cpos),
                                    None,
                                    None,
                                )
                            } else {
                                self.post_fast::<false, false>(t, row, Some(&mut cpos), None)
                            };
                            let tuid = match res {
                                Ok(Some(id)) => id,
                                Ok(None) => unreachable!(),
                                Err(e) => {
                                    t.buf = row_tmp;
                                    t.bs_plo = bs_plo;
                                    t.bs_phi = bs_phi;
                                    t.bs_shots = bs_shots;
                                    return Err(e);
                                }
                            };
                            let rb = row.as_ptr() as *const u8;
                            unsafe {
                                put_row(dets.as_mut_ptr().add(s * nb_d), rb, nb_d);
                                put_row(obs.as_mut_ptr().add(s * nb_o), rb.add(off_o), nb_o);
                            }
                            cspace[s] = tuid as i32;
                            if tuid != 0 && t.stamp[tuid] != stamp_ctr {
                                t.stamp[tuid] = stamp_ctr;
                                t.first_ids.push(tuid);
                            }
                        }
                        t.buf = row_tmp;
                    }
                    t.bs_plo = bs_plo;
                    t.bs_phi = bs_phi;
                }

                while idx < n_ext {
                    let s = bs_shots[idx] as usize;
                    idx += 1;
                    let (e0, e1) = if KEEP {
                        (
                            t.ecum[t.fpos[s] as usize] as usize,
                            t.ecum[t.fpos[s + 1] as usize] as usize,
                        )
                    } else {
                        (t.epos[s] as usize, t.epos[s + 1] as usize)
                    };
                    let ne = e1 - e0;
                    if ne > 1 && !KEEP && !self.ext_chains_sorted {
                        sort_ids(&mut t.exo[e0..e1]);
                    }
                    let mut row_tmp = std::mem::take(&mut t.buf);
                    let row = &mut row_tmp[s * w..(s + 1) * w];
                    if KEEP {
                        self.compose_ext_range::<false>(t, e0, ne);
                    } else {
                        self.compose_ext_range::<true>(t, e0, ne);
                    }
                    let res = if multi {
                        self.post_multi128::<false, false>(t, row, Some(&mut cpos), None, None)
                    } else {
                        self.post_fast::<false, false>(t, row, Some(&mut cpos), None)
                    };
                    t.buf = row_tmp;
                    let tuid = match res {
                        Ok(Some(id)) => id,
                        Ok(None) => unreachable!(),
                        Err(e) => {
                            t.bs_shots = bs_shots;
                            return Err(e);
                        }
                    };
                    let rb = unsafe { t.buf.as_ptr().add(s * w) as *const u8 };
                    unsafe {
                        put_row(dets.as_mut_ptr().add(s * nb_d), rb, nb_d);
                        put_row(obs.as_mut_ptr().add(s * nb_o), rb.add(off_o), nb_o);
                    }
                    cspace[s] = tuid as i32;
                    if tuid != 0 && t.stamp[tuid] != stamp_ctr {
                        t.stamp[tuid] = stamp_ctr;
                        t.first_ids.push(tuid);
                    }
                }
                t.bs_shots = bs_shots;
                t.shots += n as u64;
                return Ok(());
            }

            for s in 0..n {
                let (e0, e1) = if !has_ext {
                    (0usize, 0usize)
                } else if KEEP {
                    (
                        t.ecum[t.fpos[s] as usize] as usize,
                        t.ecum[t.fpos[s + 1] as usize] as usize,
                    )
                } else {
                    (t.epos[s] as usize, t.epos[s + 1] as usize)
                };
                let ne = e1 - e0;
                let mut tuid = 0usize;
                if ne != 0 {
                    t.ext_shots += 1;
                    if ne > 1 && !KEEP && !self.ext_chains_sorted {
                        sort_ids(&mut t.exo[e0..e1]);
                    }
                    // Take buf out so row slice and t are disjointly borrowed (zero-cost move).
                    let mut row_tmp = std::mem::take(&mut t.buf);
                    let row = &mut row_tmp[s * w..(s + 1) * w];
                    if KEEP {
                        self.compose_ext_range::<false>(t, e0, ne);
                    } else {
                        self.compose_ext_range::<true>(t, e0, ne);
                    }
                    let res = if multi {
                        self.post_mw::<false, false>(t, row, Some(&mut cpos), None, None)
                    } else {
                        self.post_fast::<false, false>(t, row, Some(&mut cpos), None)
                    };
                    t.buf = row_tmp;
                    tuid = res?.unwrap();
                }
                let rb = unsafe { t.buf.as_ptr().add(s * w) as *const u8 };
                unsafe {
                    put_row(dets.as_mut_ptr().add(s * nb_d), rb, nb_d);
                    put_row(obs.as_mut_ptr().add(s * nb_o), rb.add(off_o), nb_o);
                }
                cspace[s] = tuid as i32;
                if tuid != 0 && t.stamp[tuid] != stamp_ctr {
                    t.stamp[tuid] = stamp_ctr;
                    t.first_ids.push(tuid);
                }
            }
            t.shots += n as u64;
            return Ok(());
        }

        // Post-selected path.
        let ps = ps.unwrap();
        if t.ps_scratch.len() < ps.words() {
            t.ps_scratch.resize(ps.words(), 0);
        }
        let znw = ps.words();
        let zw = ps.word_index();
        let zm = ps.word_mask();
        let zw0 = if znw > 0 { zw[0] as usize } else { 0 };
        let zm0 = if znw > 0 { zm[0] } else { 0 };
        let mut k = 0usize;
        let fid0 = if KEEP { t.fids.len() } else { 0 };

        for s in 0..n {
            let (e0, e1) = if !has_ext {
                (0usize, 0usize)
            } else {
                (t.epos[s] as usize, t.epos[s + 1] as usize)
            };
            let ne = e1 - e0;
            let tuid: usize;
            if ne == 0 {
                let row = &t.buf[s * w..(s + 1) * w];
                let pass = if znw <= 1 {
                    (row[zw0] & zm0) == 0
                } else {
                    let mut acc = 0u64;
                    for zi in 0..znw {
                        acc |= row[zw[zi] as usize] & zm[zi];
                    }
                    acc == 0
                };
                if !pass {
                    continue;
                }
                tuid = 0;
            } else {
                t.ext_shots += 1;
                if !ps.in_span(&t.buf[s * w..(s + 1) * w], &mut t.ps_scratch) {
                    t.ps_early += 1;
                    continue;
                }
                if ne > 1 && !self.ext_chains_sorted {
                    sort_ids(&mut t.exo[e0..e1]);
                }
                let mut row_tmp = std::mem::take(&mut t.buf);
                let row = &mut row_tmp[s * w..(s + 1) * w];
                self.compose_ext_range::<true>(t, e0, ne);
                let res = if multi {
                    self.post_mw::<true, false>(t, row, Some(&mut cpos), None, Some(ps))
                } else {
                    self.post_fast::<true, false>(t, row, Some(&mut cpos), Some(ps))
                };
                t.buf = row_tmp;
                let Some(id) = res? else {
                    continue;
                };
                tuid = id;
            }
            let rb = unsafe { t.buf.as_ptr().add(s * w) as *const u8 };
            unsafe {
                put_row(dets.as_mut_ptr().add(k * nb_d), rb, nb_d);
                put_row(obs.as_mut_ptr().add(k * nb_o), rb.add(off_o), nb_o);
            }
            cspace[k] = tuid as i32;
            k += 1;
            if KEEP {
                let fa = t.fpos[s] as usize;
                let fb = t.fpos[s + 1] as usize;
                if fb - fa > 1 && !self.all_chains_sorted {
                    sort_ids(&mut t.fsort[fa..fb]);
                }
                t.fids.extend_from_slice(&t.fsort[fa..fb]);
                t.fcnt.push((t.fids.len() - fid0) as u32);
            }
            if tuid != 0 && t.stamp[tuid] != stamp_ctr {
                t.stamp[tuid] = stamp_ctr;
                t.first_ids.push(tuid);
            }
        }
        *kept = k;
        t.shots += n as u64;
        Ok(())
    }
}

pub(crate) fn to_file_bits(row: &[u64], d: usize, o: usize, wd: usize, wf: usize) -> Bits {
    let mut b = Bits::zeros(d + o);
    for w in 0..wd {
        let mut x = row[w];
        while x != 0 {
            let j = w * 64 + x.trailing_zeros() as usize;
            x &= x - 1;
            b.w[j >> 6] |= 1u64 << (j & 63);
        }
    }
    for w in wd..wf {
        let mut x = row[w];
        while x != 0 {
            let j = d + (w - wd) * 64 + x.trailing_zeros() as usize;
            x &= x - 1;
            b.w[j >> 6] |= 1u64 << (j & 63);
        }
    }
    b
}

/// Score plain bit-packed observables against `flips` (`shots * O` bytes of 0/1).
pub fn score_plain(shots: usize, o: usize, obs: &[u8], flips: &[u8], out: &mut [f64]) -> Result<()> {
    let nb_o = (o + 7) / 8;
    if obs.len() < shots * nb_o || flips.len() < shots * o || out.len() < shots {
        return Err(XtimError::InvalidArg(
            "score_plain: input/output slice too small".to_string(),
        ));
    }
    for s in 0..shots {
        let mut ok = true;
        let f = &flips[s * o..(s + 1) * o];
        for (oi, &fv) in f.iter().enumerate() {
            if fv > 1 {
                return Err(XtimError::InvalidArg(
                    "score_plain: flips must be 0 or 1".to_string(),
                ));
            }
            let v = (obs[s * nb_o + (oi >> 3)] >> (oi & 7)) & 1;
            ok &= v == fv;
        }
        out[s] = if ok { 1.0 } else { 0.0 };
    }
    Ok(())
}

#[cfg(test)]
mod cw2_tests {
    use super::*;
    use crate::compiler::{compile_stim_to_xdem_file, CompileOptions};

    fn make_cw2_circuit(n_det: usize, n_obs: usize) -> String {
        let n = n_det + n_obs;
        let mut s = String::new();
        for q in 0..n {
            s.push_str(&format!("H {q}\n"));
        }
        for q in 0..n {
            s.push_str(&format!("T {q}\n"));
        }
        for q in 0..n {
            s.push_str(&format!("DEPOLARIZE1(0.08) {q}\n"));
        }
        // Entangle and unentangle around mid-circuit noise so T/T_DAG cancel noiselessly
        // while generating rich multi-axis tau/rot interactions and coupled D/O images.
        for q in 0..n.saturating_sub(1) {
            s.push_str(&format!("CNOT {q} {}\n", q + 1));
        }
        for q in 0..n {
            s.push_str(&format!("DEPOLARIZE1(0.08) {q}\n"));
        }
        for q in (0..n.saturating_sub(1)).rev() {
            s.push_str(&format!("CNOT {q} {}\n", q + 1));
        }
        for q in 0..n {
            s.push_str(&format!("T_DAG {q}\n"));
        }
        for q in 0..n {
            s.push_str(&format!("H {q}\n"));
        }
        for q in 0..n.saturating_sub(1) {
            s.push_str(&format!("CNOT {q} {}\n", q + 1));
        }
        for q in 0..n {
            s.push_str(&format!("M {q}\n"));
        }
        for d in 0..n_det {
            let rec = -(n as isize) + d as isize;
            s.push_str(&format!("DETECTOR rec[{rec}]\n"));
        }
        for o in 0..n_obs {
            let rec = -(n_obs as isize) + o as isize;
            s.push_str(&format!("OBSERVABLE_INCLUDE({o}) rec[{rec}]\n"));
        }
        s
    }

    fn verify_parity_for_circuit(stim: &str, expect_dual: bool) {
        let f = compile_stim_to_xdem_file(stim, CompileOptions::default()).unwrap();
        let mut sampler = XdemSampler::new(f, DEFAULT_CACHE_CAP).unwrap();
        let d = &sampler.d;
        assert_eq!(d.cw, 2);
        assert!(d.xa_compact);
        assert_eq!((d.rho - d.rho_l) < d.rho_l, expect_dual);

        let mut ts_ref = ThreadState::new(d);
        let mut ts_128 = ThreadState::new(d);
        let mut row_ref = vec![0u64; d.wf];
        let mut row_128 = vec![0u64; d.wf];
        let mut cpos_ref = block_pos(7, TAG_COIN, 0);
        let mut cpos_128 = block_pos(7, TAG_COIN, 0);
        let mut np = 0usize;
        ts_ref.epair.resize(BLOCK_SHOTS, 0);
        d.walk_chains(7, 0, |ch, m, sh| {
            let mb = ch.mem[m];
            if mb.ext_ord != 0 {
                if np == ts_ref.epair.len() {
                    ts_ref.epair.resize(np * 2, 0);
                }
                ts_ref.epair[np] = ((sh as u64) << 32) | (mb.ext_ord as u64);
                np += 1;
            }
        });
        d.sort_ext(&mut ts_ref, np, BLOCK_SHOTS);
        ts_128.exo = ts_ref.exo.clone();
        ts_128.epos = ts_ref.epos.clone();

        let mut checked = 0usize;
        for sh in 0..BLOCK_SHOTS.min(128) {
            let e0 = ts_ref.epos[sh] as usize;
            let e1 = ts_ref.epos[sh + 1] as usize;
            if e0 == e1 {
                continue;
            }
            sort_ids(&mut ts_ref.exo[e0..e1]);
            ts_128.exo[e0..e1].copy_from_slice(&ts_ref.exo[e0..e1]);
            // Sample mode exact parity
            d.compose_ext_range::<true>(&mut ts_ref, e0, e1 - e0);
            d.compose_ext_range::<true>(&mut ts_128, e0, e1 - e0);
            row_ref.fill(0);
            row_128.fill(0);
            let id_ref = d
                .post_multi::<2, false, false>(&mut ts_ref, &mut row_ref, Some(&mut cpos_ref), None, None)
                .unwrap();
            let id_128 = d
                .post_multi128::<false, false>(&mut ts_128, &mut row_128, Some(&mut cpos_128), None, None)
                .unwrap();
            assert_eq!(id_ref, id_128);
            assert_eq!(row_ref, row_128);
            assert_eq!(cpos_ref, cpos_128);
            if let Some(id) = id_ref {
                assert_eq!(ts_ref.local_val(id, d.y_is_id), ts_128.local_val(id, d.y_is_id));
            }
            // LAW mode + coins_out exact parity
            d.compose_ext_range::<true>(&mut ts_ref, e0, e1 - e0);
            d.compose_ext_range::<true>(&mut ts_128, e0, e1 - e0);
            row_ref.fill(0);
            row_128.fill(0);
            let mut co_ref = Vec::new();
            let mut co_128 = Vec::new();
            let k_ref = d
                .post_multi::<2, false, true>(&mut ts_ref, &mut row_ref, None, Some(&mut co_ref), None)
                .unwrap();
            let k_128 = d
                .post_multi128::<false, true>(&mut ts_128, &mut row_128, None, Some(&mut co_128), None)
                .unwrap();
            assert_eq!(k_ref, k_128);
            assert_eq!(row_ref, row_128);
            assert_eq!(co_ref, co_128);
            assert_eq!(ts_ref.lnpv, ts_128.lnpv);
            assert_eq!(ts_ref.lnk, ts_128.lnk);
            assert_eq!(ts_ref.lkt_w[..d.rho * 2], ts_128.lkt_w[..d.rho * 2]);
            checked += 1;
        }
        assert!(checked > 32);

        // Also exercise full sample() + score() (including wo == 2 without eager cpiv).
        let out = sampler.sample(256, 42, 2, 0, false).unwrap();
        let flips = vec![0u8; 256 * sampler.num_observables()];
        let mut probs = vec![0.0f64; 256];
        sampler
            .score(256, &out.obs, &out.cspace, &flips, &mut probs)
            .unwrap();
        assert!(probs.iter().all(|&p| (0.0..=1.0).contains(&p)));
    }

    #[test]
    fn post_multi128_dual_and_primal_exact_parity() {
        // Dual path: r_d < rho_l (cw == 2, y_w == 2, wo == 2).
        verify_parity_for_circuit(&make_cw2_circuit(3, 68), true);
        // Primal path: r_d >= rho_l (cw == 2, y_w == 1, wo == 1).
        verify_parity_for_circuit(&make_cw2_circuit(68, 3), false);
    }

    fn verify_dual_m_law(mut sampler: XdemSampler, expect_cw: usize) {
        assert_eq!(sampler.d.cw, expect_cw);
        sampler.set_fast_dual_m(true);
        let d = &sampler.d;
        let cw = d.cw;
        let mut ts_ref = ThreadState::new(d);
        let mut ts_dm = ThreadState::new(d);
        let mut row_ref = vec![0u64; d.wf];
        let mut row_dm = vec![0u64; d.wf];
        let mut co_ref = Vec::<u64>::new();
        let mut np = 0usize;
        ts_ref.epair.resize(BLOCK_SHOTS, 0);
        d.walk_chains(11, 0, |ch, m, sh| {
            let mb = ch.mem[m];
            if mb.ext_ord != 0 {
                if np == ts_ref.epair.len() {
                    ts_ref.epair.resize(np * 2, 0);
                }
                ts_ref.epair[np] = ((sh as u64) << 32) | (mb.ext_ord as u64);
                np += 1;
            }
        });
        d.sort_ext(&mut ts_ref, np, BLOCK_SHOTS);
        ts_dm.exo = ts_ref.exo.clone();
        ts_dm.epos = ts_ref.epos.clone();

        let mut checked = 0usize;
        for sh in 0..BLOCK_SHOTS.min(256) {
            let e0 = ts_ref.epos[sh] as usize;
            let e1 = ts_ref.epos[sh + 1] as usize;
            if e0 == e1 {
                continue;
            }
            sort_ids(&mut ts_ref.exo[e0..e1]);
            ts_dm.exo[e0..e1].copy_from_slice(&ts_ref.exo[e0..e1]);

            // 1. Reference law: W-phase offset (no coins) + coin basis `co_ref` + canonical cspace.
            d.compose_ext_range::<true>(&mut ts_ref, e0, e1 - e0);
            row_ref.fill(0);
            co_ref.clear();
            let id_ref = match cw {
                2 => d.post_multi::<2, false, false>(&mut ts_ref, &mut row_ref, None, Some(&mut co_ref), None),
                3 => d.post_multi::<3, false, false>(&mut ts_ref, &mut row_ref, None, Some(&mut co_ref), None),
                4 => d.post_multi::<4, false, false>(&mut ts_ref, &mut row_ref, None, Some(&mut co_ref), None),
                _ => d.post_multi::<0, false, false>(&mut ts_ref, &mut row_ref, None, Some(&mut co_ref), None),
            }
            .unwrap()
            .unwrap();

            // 2. Dual m-space law (with cpos = None to compare pure affine offset z0 + canonical cspace).
            d.compose_ext_range::<true>(&mut ts_dm, e0, e1 - e0);
            row_dm.fill(0);
            let id_dm = d
                .post_mw::<false, false>(&mut ts_dm, &mut row_dm, None, None, None)
                .unwrap()
                .unwrap();

            // Canonical status C subspace must match bit-for-bit!
            assert_eq!(
                ts_ref.local_val(id_ref, d.y_is_id),
                ts_dm.local_val(id_dm, d.y_is_id),
                "sh={sh}: cspace mismatch"
            );

            // Check affine coset equivalence: row_dm ^ row_ref MUST lie in span(gamma(co_ref))!
            let mut diff: Vec<u64> = row_ref.iter().zip(&row_dm).map(|(a, b)| a ^ b).collect();
            let n_coins = co_ref.len() / cw;
            let mut basis = vec![0u64; n_coins * d.wf];
            for c in 0..n_coins {
                d.xor_gamma(&mut basis[c * d.wf..(c + 1) * d.wf], &co_ref[c * cw..(c + 1) * cw]);
            }
            let mut pm = vec![0u64; d.wf];
            let mut pidx = vec![0i32; d.wf * 64];
            let rk = rref_high::<0>(&mut basis, n_coins, d.wf, &mut pm, &mut pidx);
            for i in 0..rk {
                let row_b = &basis[i * d.wf..(i + 1) * d.wf];
                let p = highest(row_b).unwrap();
                if ((diff[p >> 6] >> (p & 63)) & 1) != 0 {
                    for w in 0..d.wf {
                        diff[w] ^= row_b[w];
                    }
                }
            }
            assert!(
                diff.iter().all(|&w| w == 0),
                "sh={sh}: W-phase offset not in coin coset (diff != 0)"
            );
            checked += 1;
        }
        assert!(checked > 20);
    }

    #[test]
    fn post_dual_m_exact_law_equivalence() {
        // cw == 2 dual (r_d < rho_l) and primal (r_d >= rho_l)
        let f2d = compile_stim_to_xdem_file(&make_cw2_circuit(3, 68), CompileOptions::default()).unwrap();
        verify_dual_m_law(XdemSampler::new_sampler_only(f2d, DEFAULT_CACHE_CAP).unwrap(), 2);
        let f2p = compile_stim_to_xdem_file(&make_cw2_circuit(68, 3), CompileOptions::default()).unwrap();
        verify_dual_m_law(XdemSampler::new_sampler_only(f2p, DEFAULT_CACHE_CAP).unwrap(), 2);

        // cw == 4 dual (r_d < rho_l) and primal (r_d >= rho_l) with low m << R = 204
        let make_sparse_cw4 = |nd: usize, no: usize| -> String {
            let n = nd + no;
            let mut s = String::new();
            for q in 0..n { s.push_str(&format!("H {q}\n")); }
            for q in 0..n { s.push_str(&format!("T {q}\n")); }
            for q in 0..n { s.push_str(&format!("DEPOLARIZE1(0.02) {q}\n")); }
            for q in (0..n - 1).step_by(2) { s.push_str(&format!("CNOT {q} {}\n", q + 1)); }
            for q in 0..n { s.push_str(&format!("DEPOLARIZE1(0.02) {q}\n")); }
            for q in (0..n - 1).step_by(2).rev() { s.push_str(&format!("CNOT {q} {}\n", q + 1)); }
            for q in 0..n { s.push_str(&format!("T_DAG {q}\n")); }
            for q in 0..n { s.push_str(&format!("H {q}\n")); }
            for q in 0..n - 1 { s.push_str(&format!("CNOT {q} {}\n", q + 1)); }
            for q in 0..n { s.push_str(&format!("M {q}\n")); }
            for d in 0..nd { s.push_str(&format!("DETECTOR rec[{}]\n", -(n as isize) + d as isize)); }
            for o in 0..no { s.push_str(&format!("OBSERVABLE_INCLUDE({o}) rec[{}]\n", -(no as isize) + o as isize)); }
            s
        };
        let f4d = compile_stim_to_xdem_file(&make_sparse_cw4(4, 200), CompileOptions::default()).unwrap();
        verify_dual_m_law(XdemSampler::new_sampler_only(f4d, DEFAULT_CACHE_CAP).unwrap(), 4);
        let f4p = compile_stim_to_xdem_file(&make_sparse_cw4(200, 4), CompileOptions::default()).unwrap();
        verify_dual_m_law(XdemSampler::new_sampler_only(f4p, DEFAULT_CACHE_CAP).unwrap(), 4);

        // Synthetic cw == 2 xdem with r > rho (non-empty completing gauge, gc_eq_kg == false),
        // non-trivial sign `-` (b == 1), AND duplicate-image axes (t_0 == t_1 with distinct kappa)!
        let mut xdem = String::from("xdem 1 detectors 66 observables 4 gauge 75 hidden 0 tc 1\n");
        for a in 0..66 {
            let sign = if (a & 1) == 1 { " sign -" } else { "" };
            xdem.push_str(&format!("axis Q{a}{sign} img D{a} gauge g{a}\n"));
        }
        for a in 0..4 {
            let q = 66 + a;
            xdem.push_str(&format!("axis Q{q} sign - img L{a} gauge g{q}\n"));
        }
        // Extra 5 axes with duplicate images (matching D0..D4) and completing gauge g70..g74!
        for k in 0..5 {
            let q = 70 + k;
            xdem.push_str(&format!("axis Q{q} sign - img D{k} gauge g{k} g{q}\n"));
        }
        // Error lines exciting subsets including duplicate-image axes + non-trivial tau.
        for a in 0..75 {
            let b = (a + 1) % 75;
            let c = (a + 7) % 75;
            let mut r = vec![a, b, c];
            r.sort_unstable();
            r.dedup();
            let mut line = format!("error(0.08) D{} x Q{} rot", a % 66, (a + 3) % 75);
            for (idx, ax) in r.iter().enumerate() {
                let sgn = if (idx & 1) == 0 { '+' } else { '-' };
                line.push_str(&format!(" {sgn}Q{ax}"));
            }
            line.push('\n');
            xdem.push_str(&line);
        }
        let fx = crate::xdem::parse(&xdem).unwrap();
        let sx = XdemSampler::new(fx, DEFAULT_CACHE_CAP).unwrap();
        assert!(!sx.d.gc_eq_kg, "expected r > rho with gc != kg");
        verify_dual_m_law(sx, 2);

        // Also test streaming sampler-only against full XdemSampler::new on the same synthetic xdem
        // (including an extra unrotated axis Q75 to exercise the EOF post-filter!).
        let mut xdem_unrot = xdem.replace("gauge 75", "gauge 76");
        let insert_at = xdem_unrot.find("error(").unwrap();
        xdem_unrot.insert_str(insert_at, "axis Q75 img D0 gauge g75\n");
        let f_full = crate::xdem::parse(&xdem_unrot).unwrap();
        let mut s_full = XdemSampler::new(f_full, DEFAULT_CACHE_CAP).unwrap();
        let mut s_stream = XdemSampler::from_xdem_reader_sampler_only_inner(
            std::io::Cursor::new(xdem_unrot.as_bytes()),
            DEFAULT_CACHE_CAP,
        )
        .unwrap()
        .unwrap();
        let o1 = s_full.sample(512, 99, 2, 0, false).unwrap();
        let o2 = s_stream.sample(512, 99, 2, 0, false).unwrap();
        assert_eq!(o1.dets, o2.dets);
        assert_eq!(o1.obs, o2.obs);
        assert_eq!(o1.cspace, o2.cspace);
        assert_eq!(s_full.cspaces(), s_stream.cspaces());
        assert_eq!(s_full.counters().ext_shots, s_stream.counters().ext_shots);
        assert_eq!(s_full.counters().coin_shots, s_stream.counters().coin_shots);
        assert!(s_stream.k_optimal(&[], &[0, 0]).is_err());
    }

    #[test]
    fn cspace_storage_bounded_over_repeated_calls() {
        // Test both cw == 0 (fast1) and cw == 2 with both 1T and 4T across 250 repeated calls
        // to ensure C-space chunk storage never leaks recurring arenas.
        for &(r_d, rho_l) in &[(12usize, 10usize), (66usize, 8usize)] {
            let mut xdem = format!(
                "xdem 1 detectors {r_d} observables {rho_l} gauge {} hidden 0 tc 120\n",
                r_d + rho_l
            );
            for a in 0..r_d {
                xdem.push_str(&format!("axis Q{a} img D{a} gauge g{a}\n"));
            }
            for a in 0..rho_l {
                let q = r_d + a;
                xdem.push_str(&format!("axis Q{q} img L{a} gauge g{q}\n"));
            }
            let tot = r_d + rho_l;
            for i in 0..120usize {
                let mut r = vec![i % tot, (i * 7 + 3) % tot];
                r.sort_unstable();
                r.dedup();
                let c = (i * 11 + 5) % tot;
                let d_id = i % r_d;
                let mut line = format!("error(0.06) D{d_id} x Q{c} rot");
                for (k, ax) in r.iter().enumerate() {
                    let sgn = if (k & 1) == 0 { '+' } else { '-' };
                    line.push_str(&format!(" {sgn}Q{ax}"));
                }
                line.push('\n');
                xdem.push_str(&line);
            }
            for &threads in &[1usize, 4usize] {
                let f = crate::xdem::parse(&xdem).unwrap();
                let mut s = XdemSampler::new(f, DEFAULT_CACHE_CAP).unwrap();
                let mut ref_scores = Vec::new();
                for call in 0..250u64 {
                    let out = s.sample(128, 1000 + (call % 7), threads, 0, false).unwrap();
                    let st = s.cspace_storage();
                    assert!(
                        st.stored_words <= 2 * st.entry_words,
                        "C-table leaked on call {call} (threads={threads}, r_d={r_d}, rho_l={rho_l}): {:?}",
                        st
                    );
                    if call == 0 {
                        let flips = vec![0u8; 128 * rho_l];
                        ref_scores.resize(128, 0.0);
                        s.score(out.cspace.len(), &out.obs, &out.cspace, &flips, &mut ref_scores)
                            .unwrap();
                    } else if call == 245 {
                        // Seed matches call 0 (245 % 7 == 0): scores must match bit-for-bit!
                        let flips = vec![0u8; 128 * rho_l];
                        let mut sc = vec![0.0f64; 128];
                        s.score(out.cspace.len(), &out.obs, &out.cspace, &flips, &mut sc)
                            .unwrap();
                        assert_eq!(sc, ref_scores);
                    }
                }
                let st_end = s.cspace_storage();
                assert!(
                    st_end.chunks <= 24,
                    "chunk count grew unboundedly after 250 calls (threads={threads}): {:?}",
                    st_end
                );
            }
        }
    }

    #[test]
    fn parallel_dense_stream_loader_exact_parity_and_refusal() {
        // Build a > 600 KiB valid .xdem v1 file to exercise `from_xdem_file_parallel_dense`
        // (>= 512 KiB threshold), including unrotated axes, comments, unsorted/cancelling flips,
        // rot+late cancellations, and multiple distinct probabilities.
        let r_d = 70usize;
        let rho_l = 8usize;
        let n_axes = r_d + rho_l + 3; // last 3 axes are unrotated!
        let n_lines = 16_000usize;
        let mut xdem = String::with_capacity(950_000);
        xdem.push_str(&format!(
            "xdem 1 detectors {r_d} observables {rho_l} gauge {n_axes} hidden 0 tc {n_lines}\n"
        ));
        xdem.push_str("# synthetic >600KiB parallel dense loader parity fixture\n");
        for a in 0..r_d {
            let sgn = if (a & 1) == 1 { " sign -" } else { "" };
            xdem.push_str(&format!("axis Q{a}{sgn} img D{a} gauge g{a}\n"));
        }
        for a in 0..rho_l {
            let q = r_d + a;
            xdem.push_str(&format!("axis Q{q} img L{a} gauge g{q}\n"));
        }
        for u in 0..3 {
            let q = r_d + rho_l + u;
            xdem.push_str(&format!("axis Q{q} img D{u} gauge g{q}\n"));
        }
        let rot_n = r_d + rho_l;
        let probs = [0.0005, 0.001, 0.0015, 0.002, 0.0025];
        for i in 0..n_lines {
            let p = probs[i % probs.len()];
            let d0 = i % r_d;
            let d1 = (i * 3 + 1) % r_d;
            let d2 = (i * 5 + 2) % r_d;
            let l0 = i % rho_l;
            let a0 = i % rot_n;
            let a1 = (i * 7 + 1) % rot_n;
            let a2 = (i * 13 + 3) % rot_n;
            let t0 = (i * 11 + 2) % rot_n;
            let mut r3 = vec![a0, a1, a2];
            r3.sort_unstable();
            r3.dedup();
            let mut r2 = vec![a0, a1];
            r2.sort_unstable();
            r2.dedup();
            if i % 5 == 0 {
                // Unsorted + duplicate cancelling detector flip (d2 appears twice) + trailing comment.
                let mut line = format!("error({p}) D{d2} D{d1} D{d0} D{d2} L{l0} x Q{t0} rot");
                for (k, ax) in r3.iter().enumerate() {
                    let sgn = if (k & 1) == 0 { '+' } else { '-' };
                    line.push_str(&format!(" {sgn}Q{ax}"));
                }
                line.push_str(&format!(" # cmt {i}\n"));
                xdem.push_str(&line);
            } else if i % 5 == 1 {
                // tau on rotated + unrotated axes, plus late axis matching rot (tests late stripping).
                let unrot = rot_n + (i % 3);
                let mut ts = vec![t0, unrot];
                ts.sort_unstable();
                ts.dedup();
                let mut line = format!("error({p}) D{d0} x");
                for ax in ts {
                    line.push_str(&format!(" Q{ax}"));
                }
                line.push_str(&format!(" rot +Q{a1}\n"));
                xdem.push_str(&line);
            } else {
                let mut line = format!("error({p}) D{d0} D{d1} x Q{t0} rot");
                for ax in &r2 {
                    line.push_str(&format!(" +Q{ax}"));
                }
                line.push('\n');
                xdem.push_str(&line);
            }
        }
        assert!(xdem.len() >= 550 * 1024, "fixture must exceed 512 KiB parallel threshold");

        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let good_path = tmp_dir.join(format!("xtim_rs_test_par_good_{pid}.xdem"));
        let bad_path = tmp_dir.join(format!("xtim_rs_test_par_bad_{pid}.xdem"));
        std::fs::write(&good_path, &xdem).unwrap();

        let f_full = crate::xdem::parse(&xdem).unwrap();
        let mut s_full = XdemSampler::new(f_full, DEFAULT_CACHE_CAP).unwrap();
        let mut s_par =
            XdemSampler::from_xdem_file_sampler_only(&good_path, DEFAULT_CACHE_CAP).unwrap();

        for &threads in &[1usize, 4usize] {
            let o1 = s_full.sample(1024, 42 + threads as u64, threads, 0, false).unwrap();
            let o2 = s_par.sample(1024, 42 + threads as u64, threads, 0, false).unwrap();
            assert_eq!(o1.dets, o2.dets);
            assert_eq!(o1.obs, o2.obs);
            assert_eq!(o1.cspace, o2.cspace);
        }
        assert_eq!(s_full.cspaces(), s_par.cspaces());
        assert_eq!(s_full.counters().ext_shots, s_par.counters().ext_shots);
        assert_eq!(s_full.counters().coin_shots, s_par.counters().coin_shots);

        // Malformed > 600 KiB file (out-of-range detector) must be refused cleanly via fallback.
        let bad_xdem = format!("{xdem}error(0.01) D9999\n").replace(
            &format!("tc {n_lines}"),
            &format!("tc {}", n_lines + 1),
        );
        std::fs::write(&bad_path, &bad_xdem).unwrap();
        assert!(XdemSampler::from_xdem_file_sampler_only(&bad_path, DEFAULT_CACHE_CAP).is_err());

        let _ = std::fs::remove_file(&good_path);
        let _ = std::fs::remove_file(&bad_path);
    }

    #[test]
    fn score_exact_parity_wo1_wo2_wo3_and_invalid_refusal() {
        // Brute-force reference GF(2) span membership check for `score()`.
        fn ref_score(s: &XdemSampler, out: &SampleOutput, flips: &[u8]) -> Vec<f64> {
            let o = s.d.o;
            let wo = (o + 63) / 64;
            let shots = out.cspace.len();
            let mut ans = vec![0.0f64; shots];
            for k in 0..shots {
                let mut diff = vec![0u64; wo];
                for bit in 0..o {
                    let ob = out.obs[k * out.obs_bytes + (bit >> 3)] >> (bit & 7);
                    let fb = flips[k * o + bit];
                    if ((ob ^ fb) & 1) != 0 {
                        diff[bit >> 6] |= 1u64 << (bit & 63);
                    }
                }
                let id = out.cspace[k] as usize;
                let basis = s.cspace_slice(id);
                let dim = if wo == 0 { 0 } else { basis.len() / wo };
                for row in 0..dim {
                    let b = &basis[row * wo..(row + 1) * wo];
                    let p = highest(b).unwrap();
                    if ((diff[p >> 6] >> (p & 63)) & 1) != 0 {
                        for w in 0..wo {
                            diff[w] ^= b[w];
                        }
                    }
                }
                if diff.iter().all(|&w| w == 0) {
                    ans[k] = 2.0f64.powi(-(dim as i32));
                }
            }
            ans
        }

        // Test wo == 1 (O = 9), wo == 2 (O = 100), and wo == 3 (O = 150).
        for &(r_d, o_cnt) in &[(8usize, 9usize), (4usize, 100usize), (4usize, 150usize)] {
            let tot = r_d + o_cnt;
            let mut xdem = format!(
                "xdem 1 detectors {r_d} observables {o_cnt} gauge {tot} hidden 0 tc {}\n",
                tot
            );
            for a in 0..r_d {
                xdem.push_str(&format!("axis Q{a} img D{a} gauge g{a}\n"));
            }
            for a in 0..o_cnt {
                let q = r_d + a;
                xdem.push_str(&format!("axis Q{q} img L{a} gauge g{q}\n"));
            }
            for i in 0..tot {
                let mut r = vec![i, (i + 1) % tot];
                r.sort_unstable();
                r.dedup();
                let c = (i + 3) % tot;
                let mut line = format!("error(0.15) D{} x Q{c} rot", i % r_d);
                for (k, ax) in r.iter().enumerate() {
                    let sgn = if (k & 1) == 0 { '+' } else { '-' };
                    line.push_str(&format!(" {sgn}Q{ax}"));
                }
                line.push('\n');
                xdem.push_str(&line);
            }
            let f = crate::xdem::parse(&xdem).unwrap();
            let mut s = XdemSampler::new(f, DEFAULT_CACHE_CAP).unwrap();
            let shots = 256usize;
            let out = s.sample(shots, 777, 1, 0, false).unwrap();
            // Mix of zero flips, exact obs flips, and C-perturbed flips so both 0.0 and 2^{-dim} occur.
            let mut flips = vec![0u8; shots * o_cnt];
            for k in 0..shots {
                for bit in 0..o_cnt {
                    let ob = (out.obs[k * out.obs_bytes + (bit >> 3)] >> (bit & 7)) & 1;
                    flips[k * o_cnt + bit] = match k % 4 {
                        0 => ob,
                        1 => ob ^ u8::from(bit == (k % o_cnt)),
                        2 => 0,
                        _ => {
                            let id = out.cspace[k] as usize;
                            let basis = s.cspace_slice(id);
                            let pert = if !basis.is_empty() {
                                ((basis[bit >> 6] >> (bit & 63)) & 1) as u8
                            } else {
                                0
                            };
                            ob ^ pert
                        }
                    };
                }
            }
            let expected = ref_score(&s, &out, &flips);
            let mut got = vec![-1.0f64; shots];
            s.score(out.cspace.len(), &out.obs, &out.cspace, &flips, &mut got)
                .unwrap();
            assert_eq!(got, expected, "score mismatch for O={o_cnt}");
            assert!(got.iter().any(|&v| v > 0.0 && v < 1.0));
            assert!(got.iter().any(|&v| v == 0.0));

            // Invalid flip byte (> 1) must return Err for all wo = 1, 2, 3.
            let mut bad_flips = flips.clone();
            bad_flips[(shots - 1) * o_cnt + (o_cnt - 1)] = 2;
            assert!(s
                .score(out.cspace.len(), &out.obs, &out.cspace, &bad_flips, &mut got)
                .is_err());
        }
    }

    #[test]
    fn cw_ge_3_sparse_exact_parity_primal_and_dual() {
        // Verify cw == 4 (r = 210) sparse zero-kt `post_multi` path matches the reference
        // `law_kernelw` path (`coins_out = Some`) bit-for-bit for:
        // (1) primal status C with gc_eq_kg == true,
        // (2) primal status C with gc_eq_kg == false (r > rho),
        // (3) dual r_d-elimination status C (r_d < rho_l && r_d <= 64).
        let cases: &[(usize, usize, usize)] = &[
            (200, 10, 0), // primal, gc_eq_kg == true
            (200, 10, 5), // primal, gc_eq_kg == false (5 extra duplicate-image axes)
            (10, 200, 0), // dual r_d-elimination, gc_eq_kg == true
        ];
        for &(r_d, rho_l, extra) in cases {
            let n_axes = r_d + rho_l + extra;
            let mut xdem = format!(
                "xdem 1 detectors {r_d} observables {rho_l} gauge {n_axes} hidden 0 tc {n_axes}\n"
            );
            for a in 0..r_d {
                let sgn = if (a & 1) == 1 { " sign -" } else { "" };
                xdem.push_str(&format!("axis Q{a}{sgn} img D{a} gauge g{a}\n"));
            }
            for a in 0..rho_l {
                let q = r_d + a;
                let sgn = if (a & 1) == 1 { " sign -" } else { "" };
                xdem.push_str(&format!("axis Q{q}{sgn} img L{a} gauge g{q}\n"));
            }
            for k in 0..extra {
                let q = r_d + rho_l + k;
                xdem.push_str(&format!("axis Q{q} sign - img D{k} gauge g{k} g{q}\n"));
            }
            for i in 0..n_axes {
                let mut r = vec![i, (i + 1) % n_axes, (i + 17) % n_axes];
                r.sort_unstable();
                r.dedup();
                let t = (i + 5) % n_axes;
                let mut line = format!("error(0.05) D{} x Q{t} rot", i % r_d);
                for (k, ax) in r.iter().enumerate() {
                    let sgn = if (k & 1) == 0 { '+' } else { '-' };
                    line.push_str(&format!(" {sgn}Q{ax}"));
                }
                line.push('\n');
                xdem.push_str(&line);
            }
            let f = crate::xdem::parse(&xdem).unwrap();
            let s = XdemSampler::new(f, DEFAULT_CACHE_CAP).unwrap();
            assert_eq!(s.d.cw, 4);
            if extra > 0 {
                assert!(!s.d.gc_eq_kg);
            }

            let mut t_fast = ThreadState::new(&s.d);
            let mut t_ref = ThreadState::new(&s.d);
            let mut coins_tmp = Vec::<u64>::new();
            let mut rng = 0x1234_5678_9ABC_DEF0u64 ^ ((r_d as u64) << 16) ^ (extra as u64);
            let mut n_nonzero_c = 0usize;

            for shot in 0..200u64 {
                // Populate identical random plo/phi state into both ThreadStates.
                let k_active = 2 + (crate::rng::next_word(&mut rng) as usize % 28);
                for _ in 0..k_active {
                    let a = crate::rng::next_word(&mut rng) as usize % s.d.a_cnt;
                    let w = a >> 6;
                    let bit = 1u64 << (a & 63);
                    let ph = crate::rng::next_word(&mut rng) & 3;
                    if (ph & 1) != 0 {
                        t_fast.plo[w] ^= bit;
                        t_ref.plo[w] ^= bit;
                    }
                    if (ph & 2) != 0 {
                        t_fast.phi[w] ^= bit;
                        t_ref.phi[w] ^= bit;
                    }
                    t_fast.pdirty[w >> 6] |= 1u64 << (w & 63);
                    t_ref.pdirty[w >> 6] |= 1u64 << (w & 63);
                }

                let mut row_fast = vec![0u64; s.d.w];
                let mut row_ref = vec![0u64; s.d.w];
                let mut cpos_fast = block_pos(77, TAG_COIN, shot);
                let mut cpos_ref = cpos_fast;

                let cid_fast = s
                    .d
                    .post_multi::<4, false, false>(&mut t_fast, &mut row_fast, Some(&mut cpos_fast), None, None)
                    .unwrap()
                    .unwrap();
                let cid_ref = s
                    .d
                    .post_multi::<4, false, false>(
                        &mut t_ref,
                        &mut row_ref,
                        Some(&mut cpos_ref),
                        Some(&mut coins_tmp),
                        None,
                    )
                    .unwrap()
                    .unwrap();

                assert_eq!(row_fast, row_ref, "row mismatch on case ({r_d},{rho_l},{extra}) shot {shot}");
                assert_eq!(cpos_fast, cpos_ref, "cpos mismatch on shot {shot}");
                let (bf, br) = if s.d.y_is_id {
                    (
                        &t_fast.ckeys[t_fast.ckoff[cid_fast]..t_fast.ckoff[cid_fast + 1]],
                        &t_ref.ckeys[t_ref.ckoff[cid_ref]..t_ref.ckoff[cid_ref + 1]],
                    )
                } else {
                    (
                        &t_fast.cvals[t_fast.cvoff[cid_fast]..t_fast.cvoff[cid_fast + 1]],
                        &t_ref.cvals[t_ref.cvoff[cid_ref]..t_ref.cvoff[cid_ref + 1]],
                    )
                };
                assert_eq!(bf, br, "C-space RREF mismatch on case ({r_d},{rho_l},{extra}) shot {shot}");
                if !bf.is_empty() {
                    n_nonzero_c += 1;
                }
            }
            assert!(n_nonzero_c > 20, "expected non-trivial status C on case ({r_d},{rho_l},{extra})");
        }
    }

    #[test]
    fn bitsliced_sampler_exact_parity_cw0_cw2_tails_keep_and_ps() {
        // Verify 128-shot bit-sliced `buildG` path matches the per-shot path bit-for-bit across:
        // - cw == 0 (r_d = 24, rho_l = 9 -> r = 33, like bt27)
        // - cw == 2 primal (r_d = 78, rho_l = 9 -> r = 87, like bt81)
        // - cw == 2 dual (r_d = 3, rho_l = 100 -> r = 103, like merlin_bh100)
        // - partial batch tails (shots = 10, 80, 150, 300), KEEP = false/true, 1T/4T, and PS = true.
        let cases: &[(usize, usize, bool)] = &[
            (24, 9, true),   // cw == 0, dense xa
            (78, 9, true),   // cw == 2 primal, dense xa
            (3, 100, true),  // cw == 2 dual, dense xa
            (24, 9, false),  // cw == 0, non-dense xa_compact path (xa_dense_vn == 0)
        ];
        for &(r_d, rho_l, use_dense) in cases {
            let r_tot = r_d + rho_l;
            // Create extra multi-bit axes so G has rich off-diagonal pairs of len 1, 2, 3, 4+.
            let extra_ax = 60usize;
            let n_axes = r_tot + extra_ax;
            let n_lines = 40usize;
            let mut xdem = format!(
                "xdem 1 detectors {r_d} observables {rho_l} gauge {r_tot} hidden 0 tc {n_lines}\n"
            );
            let mut ax_gauge = vec![Vec::<usize>::new(); n_axes];
            for a in 0..r_d {
                ax_gauge[a].push(a);
                let sgn = if (a & 1) == 1 { " sign -" } else { "" };
                xdem.push_str(&format!("axis Q{a}{sgn} img D{a} gauge g{a}\n"));
            }
            for a in 0..rho_l {
                let q = r_d + a;
                ax_gauge[q].push(q);
                let sgn = if (a % 3) == 1 { " sign -" } else { "" };
                xdem.push_str(&format!("axis Q{q}{sgn} img L{a} gauge g{q}\n"));
            }
            for e in 0..extra_ax {
                let q = r_tot + e;
                let mut img_d = Vec::new();
                let mut img_l = Vec::new();
                let mut gs = Vec::new();
                for k in 0..5 {
                    let c = (e * 7 + k * 13) % r_tot;
                    if !gs.contains(&c) {
                        gs.push(c);
                        if c < r_d {
                            img_d.push(c);
                        } else {
                            img_l.push(c - r_d);
                        }
                    }
                }
                img_d.sort_unstable();
                img_l.sort_unstable();
                gs.sort_unstable();
                ax_gauge[q] = gs.clone();
                let sgn = if (e & 1) == 1 { " sign -" } else { "" };
                let mut line = format!("axis Q{q}{sgn} img");
                for d in img_d {
                    line.push_str(&format!(" D{d}"));
                }
                for l in img_l {
                    line.push_str(&format!(" L{l}"));
                }
                line.push_str(" gauge");
                for g in gs {
                    line.push_str(&format!(" g{g}"));
                }
                line.push('\n');
                xdem.push_str(&line);
            }
            for i in 0..n_lines {
                let mut rots = Vec::new();
                for k in 0..6 {
                    rots.push((i * 11 + k * 19) % n_axes);
                }
                rots.sort_unstable();
                rots.dedup();
                // Valid Pauli operator anticommutation support: anticommute with base gauges g0, g1.
                let g0 = (i * 5 + 3) % r_tot;
                let g1 = (i * 17 + 7) % r_tot;
                let mut taus = Vec::new();
                for (a, gs) in ax_gauge.iter().enumerate() {
                    let p0 = gs.contains(&g0) as u8;
                    let p1 = if g1 != g0 { gs.contains(&g1) as u8 } else { 0 };
                    if (p0 ^ p1) != 0 {
                        taus.push(a);
                    }
                }
                let mut line = format!("error(0.18) D{} x", i % r_d);
                for t in taus {
                    line.push_str(&format!(" Q{t}"));
                }
                line.push_str(" rot");
                for (k, r) in rots.iter().enumerate() {
                    let sgn = if (k & 1) == 0 { '+' } else { '-' };
                    line.push_str(&format!(" {sgn}Q{r}"));
                }
                line.push('\n');
                xdem.push_str(&line);
            }

            let f = crate::xdem::parse(&xdem).unwrap();
            let mut s_bs = XdemSampler::new(f.clone(), DEFAULT_CACHE_CAP).unwrap();
            let mut s_ref = XdemSampler::new(f, DEFAULT_CACHE_CAP).unwrap();
            assert!(
                s_bs.d.has_bitsliced,
                "expected has_bitsliced=true for ({r_d},{rho_l})"
            );
            if !use_dense {
                s_bs.d.xa_dense_vn = 0;
                s_ref.d.xa_dense_vn = 0;
            }
            // Force low threshold so every 64..128 batch exercises the bit-sliced path,
            // and disable bit-slicing on the reference sampler.
            s_bs.d.bs_min_m_sum = 1;
            s_ref.d.has_bitsliced = false;

            for &shots in &[10usize, 80, 150, 300] {
                for &keep in &[false, true] {
                    for &threads in &[1usize, 4] {
                        let o_bs = s_bs.sample(shots, 12345, threads, 0, keep).unwrap();
                        let o_ref = s_ref.sample(shots, 12345, threads, 0, keep).unwrap();
                        assert_eq!(
                            o_bs.dets, o_ref.dets,
                            "dets mismatch ({r_d},{rho_l},dense={use_dense}) shots={shots} keep={keep} T={threads}"
                        );
                        assert_eq!(
                            o_bs.obs, o_ref.obs,
                            "obs mismatch ({r_d},{rho_l},dense={use_dense}) shots={shots} keep={keep} T={threads}"
                        );
                        assert_eq!(
                            o_bs.cspace, o_ref.cspace,
                            "cspace mismatch ({r_d},{rho_l},dense={use_dense}) shots={shots} keep={keep} T={threads}"
                        );
                        assert_eq!(
                            o_bs.fired.as_ref().map(|fl| (&fl.off, &fl.ids)),
                            o_ref.fired.as_ref().map(|fl| (&fl.off, &fl.ids))
                        );
                    }
                }
            }
            assert_eq!(s_bs.cspaces(), s_ref.cspaces());
            assert_eq!(s_bs.counters().ext_shots, s_ref.counters().ext_shots);
            assert_eq!(s_bs.counters().coin_shots, s_ref.counters().coin_shots);

            // Post-selection (PS = true) must remain untouched and bit-exact.
            let mut flags_full = vec![0u8; r_d];
            for fl in flags_full.iter_mut().take(r_d.min(4)) {
                *fl = 1;
            }
            let p_bs = s_bs.sample_ps(256, 999, 2, &flags_full, 0, false).unwrap();
            let p_ref = s_ref.sample_ps(256, 999, 2, &flags_full, 0, false).unwrap();
            assert_eq!(p_bs.counts.passed, p_ref.counts.passed);
            assert_eq!(p_bs.counts.early, p_ref.counts.early);
            assert_eq!(p_bs.dets, p_ref.dets);
            assert_eq!(p_bs.obs, p_ref.obs);
            assert_eq!(p_bs.cspace, p_ref.cspace);
        }
    }

    #[test]
    fn test_xor_gamma_gbasis_fallback_matches_gtab() {
        // Construct a cw==2 (rho=72) xdem and verify gbasis fallback (gntab==0) matches gtab bit-for-bit.
        let r_d = 70usize;
        let rho_l = 2usize;
        let mut xdem = format!(
            "xdem 1 detectors {} observables {} gauge {} hidden 0 tc 12\n",
            r_d, rho_l, r_d + rho_l
        );
        for j in 0..r_d {
            xdem.push_str(&format!("axis Q{j} img D{j} gauge g{j}\n"));
        }
        for l in 0..rho_l {
            let a = r_d + l;
            xdem.push_str(&format!("axis Q{a} img L{l} gauge g{a}\n"));
        }
        for i in 0..12 {
            let a0 = (i * 5) % (r_d + rho_l);
            let a1 = (i * 7 + 3) % (r_d + rho_l);
            let (lo, hi) = if a0 < a1 { (a0, a1) } else { (a1, a0) };
            xdem.push_str(&format!(
                "error(0.15) D{} x Q{lo} Q{hi} rot +Q{lo} -Q{hi}\n",
                i % r_d
            ));
        }
        let f = crate::xdem::parse(&xdem).unwrap();
        let mut s_tab = XdemSampler::new(f.clone(), DEFAULT_CACHE_CAP).unwrap();
        let mut s_basis = XdemSampler::new(f, DEFAULT_CACHE_CAP).unwrap();
        assert!(s_tab.d.gntab > 0 && !s_tab.d.gtab.is_empty());

        // Populate gbasis directly from gtab single-bit entries and switch s_basis to fallback mode.
        let wf = s_basis.d.wf;
        let rho = s_basis.d.rho;
        let mut gbasis = vec![0u64; rho * wf];
        for j in 0..rho {
            let t = j >> 3;
            let bit = 1usize << (j & 7);
            let src = (t * 256 + bit) * wf;
            gbasis[j * wf..(j + 1) * wf].copy_from_slice(&s_basis.d.gtab[src..src + wf]);
        }
        s_basis.d.gbasis = gbasis;
        s_basis.d.gtab.clear();
        s_basis.d.gntab = 0;

        // Direct xor_gamma & xor_gamma128 parity check on random masks.
        for seed in 0..32u64 {
            let z0 = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_F0F0_0F0F;
            let z1 = (seed.wrapping_mul(0xBF58_476D_1CE4_E5B9)) & ((1u64 << (rho - 64)) - 1);
            let z = [z0, z1];
            let z128 = (z0 as u128) | ((z1 as u128) << 64);
            let mut r_tab = vec![0u64; wf];
            let mut r_bas = vec![0u64; wf];
            s_tab.d.xor_gamma(&mut r_tab, &z);
            s_basis.d.xor_gamma(&mut r_bas, &z);
            assert_eq!(r_tab, r_bas);

            r_tab.fill(0);
            r_bas.fill(0);
            s_tab.d.xor_gamma128(&mut r_tab, z128);
            s_basis.d.xor_gamma128(&mut r_bas, z128);
            assert_eq!(r_tab, r_bas);
        }

        // Full sampling parity check.
        let o_tab = s_tab.sample(512, 4242, 2, 0, false).unwrap();
        let o_bas = s_basis.sample(512, 4242, 2, 0, false).unwrap();
        assert_eq!(o_tab.dets, o_bas.dets);
        assert_eq!(o_tab.obs, o_bas.obs);
        assert_eq!(o_tab.cspace, o_bas.cspace);
    }
}
