//! Bit-packed linear algebra, graph-state kernel solvers, hashing, and cache-line-aligned buffers.

use std::alloc::{self, Layout};
use std::ptr::{self, NonNull};

use crate::rng::mix;

#[inline(always)]
pub const fn words_for(nbits: usize) -> usize {
    (nbits + 63) / 64
}

#[inline(always)]
pub const fn parity64(x: u64) -> u32 {
    x.count_ones() & 1
}

#[inline(always)]
pub fn bit_at(w: &[u64], j: usize) -> bool {
    ((w[j >> 6] >> (j & 63)) & 1) != 0
}

#[inline(always)]
pub fn set_bit(w: &mut [u64], j: usize) {
    w[j >> 6] |= 1u64 << (j & 63);
}

#[inline(always)]
pub fn flip_bit(w: &mut [u64], j: usize) {
    w[j >> 6] ^= 1u64 << (j & 63);
}

#[inline(always)]
pub fn any_word(w: &[u64]) -> bool {
    let mut acc = 0u64;
    for &x in w {
        acc |= x;
    }
    acc != 0
}

#[inline(always)]
pub fn parity_and(a: &[u64], b: &[u64]) -> u32 {
    let mut acc = 0u64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc ^= x & y;
    }
    acc.count_ones() & 1
}

#[inline(always)]
pub fn highest(w: &[u64]) -> Option<usize> {
    for i in (0..w.len()).rev() {
        let x = w[i];
        if x != 0 {
            return Some(i * 64 + 63 - x.leading_zeros() as usize);
        }
    }
    None
}

/// D+O column bitset (detector `d` = bit `d`, observable `o` = bit `D + o`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Bits {
    pub w: Vec<u64>,
}

impl Bits {
    pub fn zeros(nbits: usize) -> Self {
        Self {
            w: vec![0u64; words_for(nbits)],
        }
    }

    pub fn to_hex(&self) -> String {
        const DIGITS: &[u8; 16] = b"0123456789abcdef";
        let mut top = self.w.len();
        while top > 0 && self.w[top - 1] == 0 {
            top -= 1;
        }
        if top == 0 {
            return "0".to_string();
        }
        let mut s = String::with_capacity(top * 16);
        for i in (0..top).rev() {
            let word = self.w[i];
            for nib in (0..16).rev() {
                let v = ((word >> (4 * nib)) & 15) as usize;
                if s.is_empty() && v == 0 {
                    continue;
                }
                s.push(DIGITS[v] as char);
            }
        }
        s
    }
}

#[inline(always)]
pub fn hash_words(w: &[u64]) -> u64 {
    hash_c(w)
}

/// Four-lane unrolled hash for C-space and dense-table lookup keys (fast path for `n == 1`).
#[inline(always)]
pub fn hash_c(w: &[u64]) -> u64 {
    let n = w.len();
    if n == 1 {
        // SAFETY: n == 1.
        return mix(unsafe { *w.as_ptr() } ^ 0x243F_6A88_85A3_08D2);
    }
    let mut a = 0x243F_6A88_85A3_08D3u64 ^ (n as u64);
    let mut b = 0x1319_8A2E_0370_7344u64;
    let mut c = 0xA409_3822_299F_31D0u64;
    let mut d = 0x082E_FA98_EC4E_6C89u64;
    let p = w.as_ptr();
    let mut i = 0usize;
    unsafe {
        while i + 4 <= n {
            a = (a ^ *p.add(i)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            b = (b ^ *p.add(i + 1)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            c = (c ^ *p.add(i + 2)).wrapping_mul(0x94D0_49BB_1331_11EB);
            d = (d ^ *p.add(i + 3)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            a ^= a >> 29;
            b ^= b >> 29;
            c ^= c >> 29;
            d ^= d >> 29;
            i += 4;
        }
        while i + 2 <= n {
            a = (a ^ *p.add(i)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            b = (b ^ *p.add(i + 1)).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
            a ^= a >> 29;
            b ^= b >> 29;
            i += 2;
        }
        if i < n {
            a = (a ^ *p.add(i)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            a ^= a >> 29;
        }
    }
    let ab = a ^ b.wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let cd = c ^ d.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mix(ab ^ cd.rotate_left(31))
}

/// Precomputed 6-stage parallel-prefix bit-compress plan (Hacker's Delight §7-4).
/// Executes `pext(v, mask)` in O(1) (~12 cycles, zero branches) on ARM64 and all CPUs without BMI2.
#[derive(Debug, Clone, Copy, Default)]
pub struct PextPlan {
    pub mask: u64,
    pub stage: [u64; 6],
}

impl PextPlan {
    pub fn new(mut m: u64) -> Self {
        let mask = m;
        let mut stage = [0u64; 6];
        let mut mk = !m << 1;
        for i in 0..6 {
            let mut mp = mk ^ (mk << 1);
            mp ^= mp << 2;
            mp ^= mp << 4;
            mp ^= mp << 8;
            mp ^= mp << 16;
            mp ^= mp << 32;
            let mv = mp & m;
            stage[i] = mv;
            m = (m ^ mv) | (mv >> (1usize << i));
            mk &= !mp;
        }
        Self { mask, stage }
    }

    #[inline(always)]
    pub fn apply(&self, v: u64) -> u64 {
        #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
        {
            // SAFETY: bmi2 enabled at compile time.
            return unsafe { std::arch::x86_64::_pext_u64(v, self.mask) };
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
        {
            let mut x = v & self.mask;
            let mut t = x & self.stage[0];
            x = (x ^ t) | (t >> 1);
            t = x & self.stage[1];
            x = (x ^ t) | (t >> 2);
            t = x & self.stage[2];
            x = (x ^ t) | (t >> 4);
            t = x & self.stage[3];
            x = (x ^ t) | (t >> 8);
            t = x & self.stage[4];
            x = (x ^ t) | (t >> 16);
            t = x & self.stage[5];
            x = (x ^ t) | (t >> 32);
            x
        }
    }
}

#[inline(always)]
pub fn pext_bits(v: u64, m: u64) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    {
        // SAFETY: bmi2 enabled at compile time.
        unsafe { std::arch::x86_64::_pext_u64(v, m) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("bmi2") {
                #[target_feature(enable = "bmi2")]
                unsafe fn pext_bmi2(v: u64, m: u64) -> u64 {
                    std::arch::x86_64::_pext_u64(v, m)
                }
                // SAFETY: runtime checked bmi2 above.
                return unsafe { pext_bmi2(v, m) };
            }
        }
        let mut m = m;
        let mut out = 0u64;
        let mut k = 0u32;
        while m != 0 {
            let b = m.trailing_zeros();
            m &= m - 1;
            out |= ((v >> b) & 1) << k;
            k += 1;
        }
        out
    }
}

/// Small-run-friendly branchless sorting network for `sort_ids`.
#[inline(always)]
unsafe fn cswap<T: Ord + Copy>(p: *mut T, i: usize, j: usize) {
    let a = *p.add(i);
    let b = *p.add(j);
    let gt = a > b;
    *p.add(i) = if gt { b } else { a };
    *p.add(j) = if gt { a } else { b };
}

#[inline(always)]
unsafe fn sort_net4<T: Ord + Copy>(p: *mut T) {
    cswap(p, 0, 1);
    cswap(p, 2, 3);
    cswap(p, 0, 2);
    cswap(p, 1, 3);
    cswap(p, 1, 2);
}

#[inline(always)]
unsafe fn sort_net8<T: Ord + Copy>(p: *mut T) {
    // Optimal 19-comparator branchless sorting network for 8 elements.
    cswap(p, 0, 1); cswap(p, 2, 3); cswap(p, 4, 5); cswap(p, 6, 7);
    cswap(p, 0, 2); cswap(p, 1, 3); cswap(p, 4, 6); cswap(p, 5, 7);
    cswap(p, 1, 2); cswap(p, 5, 6);
    cswap(p, 0, 4); cswap(p, 1, 5); cswap(p, 2, 6); cswap(p, 3, 7);
    cswap(p, 2, 4); cswap(p, 3, 5);
    cswap(p, 1, 2); cswap(p, 3, 4); cswap(p, 5, 6);
}

#[inline]
pub fn sort_ids<T: Ord + Copy>(v: &mut [T]) {
    let len = v.len();
    if len <= 1 {
        return;
    }
    let p = v.as_mut_ptr();
    unsafe {
        match len {
            2 => {
                cswap(p, 0, 1);
            }
            3 => {
                cswap(p, 0, 1);
                cswap(p, 1, 2);
                cswap(p, 0, 1);
            }
            4 => {
                sort_net4(p);
            }
            5 => {
                cswap(p, 0, 1); cswap(p, 3, 4);
                cswap(p, 2, 4); cswap(p, 2, 3);
                cswap(p, 1, 4); cswap(p, 0, 3);
                cswap(p, 0, 2); cswap(p, 1, 3);
                cswap(p, 1, 2);
            }
            6 => {
                cswap(p, 1, 2); cswap(p, 4, 5);
                cswap(p, 0, 2); cswap(p, 3, 5);
                cswap(p, 0, 1); cswap(p, 3, 4);
                cswap(p, 2, 5); cswap(p, 0, 3);
                cswap(p, 1, 4); cswap(p, 2, 4);
                cswap(p, 1, 3); cswap(p, 2, 3);
            }
            7 => {
                cswap(p, 1, 2); cswap(p, 3, 4); cswap(p, 5, 6);
                cswap(p, 0, 2); cswap(p, 3, 5); cswap(p, 4, 6);
                cswap(p, 0, 1); cswap(p, 4, 5); cswap(p, 2, 6);
                cswap(p, 0, 4); cswap(p, 1, 5);
                cswap(p, 0, 3); cswap(p, 2, 5);
                cswap(p, 1, 3); cswap(p, 2, 4);
                cswap(p, 2, 3);
            }
            8 => {
                sort_net8(p);
            }
            9..=32 => {
                // Sort first 8 branchlessly, then insert remaining tail elements.
                sort_net8(p);
                for i in 8..len {
                    let key = *p.add(i);
                    let mut j = i;
                    while j > 0 && *p.add(j - 1) > key {
                        *p.add(j) = *p.add(j - 1);
                        j -= 1;
                    }
                    *p.add(j) = key;
                }
            }
            _ => {
                v.sort_unstable();
            }
        }
    }
}

/// Fast fixed-width copy matching `put_row` in `xdem_sampler.cpp`.
///
/// # Safety
/// `dst` and `src` must each be valid for `nb` bytes and non-overlapping.
#[inline(always)]
pub unsafe fn put_row(dst: *mut u8, src: *const u8, nb: usize) {
    if nb < 4 {
        if nb >= 2 {
            ptr::copy_nonoverlapping(src, dst, 2);
            ptr::copy_nonoverlapping(src.add(nb - 2), dst.add(nb - 2), 2);
        } else if nb == 1 {
            *dst = *src;
        }
    } else if nb < 8 {
        ptr::copy_nonoverlapping(src, dst, 4);
        ptr::copy_nonoverlapping(src.add(nb - 4), dst.add(nb - 4), 4);
    } else if nb <= 16 {
        ptr::copy_nonoverlapping(src, dst, 8);
        ptr::copy_nonoverlapping(src.add(nb - 8), dst.add(nb - 8), 8);
    } else {
        ptr::copy_nonoverlapping(src, dst, nb);
    }
}

/// Fully reduced RREF (pivot = highest bit), compacted to `rows[0..k * cw]`.
/// `NW > 0` specializes `cw = NW`; `NW == 0` uses `cw_rt`.
#[inline]
pub fn rref_high<const NW: usize>(
    rows: &mut [u64],
    n: usize,
    cw_rt: usize,
    pm: &mut [u64],
    pidx: &mut [i32],
) -> usize {
    let cw = if NW != 0 { NW } else { cw_rt };
    assert!(rows.len() >= n * cw && pm.len() >= cw && pidx.len() >= cw * 64);
    let rptr = rows.as_mut_ptr();
    let pm_ptr = pm.as_mut_ptr();
    let pidx_ptr = pidx.as_mut_ptr();
    let mut seen_stack = [0u64; 16];
    let use_seen = cw <= 16;
    unsafe {
        for q in 0..cw {
            *pm_ptr.add(q) = 0;
        }
        let mut k = 0usize;
        for j in 0..n {
            let vj = rptr.add(j * cw);
            for u in 0..cw {
                let mut y = *vj.add(u) & *pm_ptr.add(u);
                while y != 0 {
                    let bit = y.trailing_zeros() as usize;
                    y &= y - 1;
                    let c = rptr.add((*pidx_ptr.add(u * 64 + bit) as usize) * cw);
                    // Highest-bit RREF pivot row `c` has pivot in word `u`, so words > u are 0.
                    for q in 0..=u {
                        *vj.add(q) ^= *c.add(q);
                    }
                }
            }
            let mut p: isize = -1;
            for u in (0..cw).rev() {
                let w = *vj.add(u);
                if w != 0 {
                    p = (u * 64 + 63 - w.leading_zeros() as usize) as isize;
                    break;
                }
            }
            if p < 0 {
                continue;
            }
            let pu = p as usize;
            let pw = pu >> 6;
            let pb = 1u64 << (pu & 63);
            if !use_seen || (seen_stack[pw] & pb) != 0 {
                for i in 0..k {
                    let ci = rptr.add(i * cw);
                    let msk = 0u64.wrapping_sub((*ci.add(pw) >> (pu & 63)) & 1);
                    if msk != 0 {
                        // `vj` has highest set bit in word `pw`, so words > pw are 0.
                        for q in 0..=pw {
                            let nv = *ci.add(q) ^ *vj.add(q);
                            *ci.add(q) = nv;
                            if use_seen {
                                seen_stack[q] |= nv;
                            }
                        }
                    }
                }
            }
            if use_seen {
                for q in 0..=pw {
                    seen_stack[q] |= *vj.add(q);
                }
            }
            if j != k {
                let dk = rptr.add(k * cw);
                for q in 0..cw {
                    *dk.add(q) = *vj.add(q);
                }
            }
            *pidx_ptr.add(pu) = k as i32;
            *pm_ptr.add(pw) |= pb;
            k += 1;
        }
        k
    }
}

/// Emit the row indices of `rref_high`'s echelon in descending pivot order.
#[inline]
pub fn rows_desc(pm: &[u64], cw: usize, pidx: &[i32], ord: &mut [i32]) -> usize {
    let mut n = 0usize;
    for u in (0..cw).rev() {
        let mut y = pm[u];
        while y != 0 {
            let b = 63 - y.leading_zeros() as usize;
            ord[n] = pidx[u * 64 + b];
            n += 1;
            y ^= 1u64 << b;
        }
    }
    n
}

/// Pivot-indexed lowest-bit reduction of `v` (and optional combination `c`).
#[inline(always)]
pub fn reduce_low<const NW: usize>(
    v: &mut [u64],
    mut c: Option<&mut [u64]>,
    cw_rt: usize,
    pm: &[u64],
    pidx: &[i32],
    pv: &[u64],
    pc: Option<&[u64]>,
) {
    let cw = if NW != 0 { NW } else { cw_rt };
    assert!(
        v.len() >= cw && pm.len() >= cw && pidx.len() >= cw * 64,
        "reduce_low: slice too short"
    );
    let vp = v.as_mut_ptr();
    let pmp = pm.as_ptr();
    let pidxp = pidx.as_ptr();
    let pvp = pv.as_ptr();
    let cp = c.as_deref_mut().map(|s| s.as_mut_ptr());
    let pcp = pc.map(|s| s.as_ptr());
    unsafe {
        let mut u = 0usize;
        while u < cw {
            let h = *vp.add(u) & *pmp.add(u);
            if h == 0 {
                u += 1;
                continue;
            }
            let q = *pidxp.add(u * 64 + h.trailing_zeros() as usize) as usize;
            let a = pvp.add(q * cw);
            for w in u..cw {
                *vp.add(w) ^= *a.add(w);
            }
            if let (Some(c_ptr), Some(pc_ptr)) = (cp, pcp) {
                let b = pc_ptr.add(q * cw);
                for w in 0..cw {
                    *c_ptr.add(w) ^= *b.add(w);
                }
            }
        }
    }
}

#[inline(always)]
pub fn reduce_low1(
    v: &mut u64,
    c: &mut u64,
    pmask: u64,
    pidx: &[i32; 64],
    pv: &[u64; 64],
    pc: &[u64; 64],
) {
    loop {
        let h = *v & pmask;
        if h == 0 {
            break;
        }
        let q = pidx[h.trailing_zeros() as usize] as usize;
        *v ^= pv[q];
        *c ^= pc[q];
    }
}

/// Insert `x` (`n` words, modified in place) into a fully reduced lowest-bit echelon.
pub fn echelon_insert(rows: &mut Vec<u64>, piv: &mut Vec<usize>, x: &mut [u64], n: usize) -> bool {
    for (i, &p) in piv.iter().enumerate() {
        if bit_at(x, p) {
            let r = &rows[i * n..(i + 1) * n];
            for w in 0..n {
                x[w] ^= r[w];
            }
        }
    }
    let mut p_opt = None;
    for w in 0..n {
        if x[w] != 0 {
            p_opt = Some(w * 64 + x[w].trailing_zeros() as usize);
            break;
        }
    }
    let Some(p) = p_opt else {
        return false;
    };
    for i in 0..piv.len() {
        if bit_at(&rows[i * n..(i + 1) * n], p) {
            let base = i * n;
            for w in 0..n {
                rows[base + w] ^= x[w];
            }
        }
    }
    rows.extend_from_slice(&x[..n]);
    piv.push(p);
    true
}

/// Graph-state one-word kernel + W-phase solver (`law_kernel1`).
#[derive(Clone, Copy)]
pub struct Law1 {
    pub kt: [u64; 64],
    pub omega: u64,
    pub depj: [i32; 64],
    pub npv: usize,
    pub nker: usize,
    pub npv_d: usize,
}

impl Default for Law1 {
    fn default() -> Self {
        Self {
            kt: [0u64; 64],
            omega: 0,
            depj: [0i32; 64],
            npv: 0,
            nker: 0,
            npv_d: 0,
        }
    }
}

#[inline(always)]
pub fn law_kernel1(col: &[u64; 64], r_dim: usize, split: usize, d1: u64, lin: u64) -> Law1 {
    let mut pv_vec = [0u64; 64];
    let mut pv_cmb = [0u64; 64];
    let mut pidx = [0i32; 64];
    let mut pmask = 0u64;
    let mut out = Law1::default();

    for j in 0..r_dim {
        if j == split {
            out.npv_d = out.npv;
        }
        let mut v = col[j];
        let mut c = 1u64 << j;
        loop {
            let h = v & pmask;
            if h == 0 {
                break;
            }
            let q = pidx[h.trailing_zeros() as usize] as usize;
            v ^= pv_vec[q];
            c ^= pv_cmb[q];
        }
        if v != 0 {
            pv_vec[out.npv] = v;
            pv_cmb[out.npv] = c;
            pidx[v.trailing_zeros() as usize] = out.npv as i32;
            pmask |= v & v.wrapping_neg();
            out.npv += 1;
            continue;
        }
        let mut cc = c;
        let kbit = 1u64 << out.nker;
        while cc != 0 {
            out.kt[cc.trailing_zeros() as usize] |= kbit;
            cc &= cc - 1;
        }
        let mut x_acc = 2u32 * (c & d1).count_ones();
        let mut y = c;
        while y != 0 {
            x_acc += (col[y.trailing_zeros() as usize] & c).count_ones();
            y &= y - 1;
        }
        if (((x_acc >> 1) ^ (c & lin).count_ones()) & 1) != 0 {
            out.omega |= 1u64 << j;
        }
        out.depj[out.nker] = j as i32;
        out.nker += 1;
    }
    if r_dim == split {
        out.npv_d = out.npv;
    }
    out
}

/// Graph-state multi-word kernel + W-phase solver (`law_kernelw<NW>`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn law_kernelw<const NW: usize>(
    cw_rt: usize,
    r_dim: usize,
    desc: bool,
    col: &[u64],
    d1: &[u64],
    lin: &[u64],
    tv: &mut [u64],
    tc: &mut [u64],
    pmk: &mut [u64],
    pvv: &mut [u64],
    pvc: &mut [u64],
    pidx: &mut [i32],
    sw: &mut [i32],
    kt: &mut [u64],
    depj: &mut [i32],
    pcol: &mut [i32],
    om: &mut [u64],
) -> (usize, usize) {
    let cw = if NW != 0 { NW } else { cw_rt };
    assert!(
        col.len() >= r_dim * cw
            && d1.len() >= cw
            && lin.len() >= cw
            && tv.len() >= cw
            && tc.len() >= cw
            && pmk.len() >= cw
            && pvv.len() >= r_dim * cw
            && pvc.len() >= r_dim * cw
            && pidx.len() >= cw * 64
            && sw.len() >= cw
            && kt.len() >= r_dim * cw
            && depj.len() >= r_dim
            && pcol.len() >= r_dim
            && om.len() >= cw
            && r_dim <= cw * 64
    );
    let mut npv = 0usize;
    let mut nker = 0usize;
    kt[..r_dim * cw].fill(0);
    pmk[..cw].fill(0);

    let col_p = col.as_ptr();
    let d1_p = d1.as_ptr();
    let lin_p = lin.as_ptr();
    let tv_p = tv.as_mut_ptr();
    let tc_p = tc.as_mut_ptr();
    let pmk_p = pmk.as_mut_ptr();
    let pvv_p = pvv.as_mut_ptr();
    let pvc_p = pvc.as_mut_ptr();
    let pidx_p = pidx.as_mut_ptr();
    let sw_p = sw.as_mut_ptr();
    let kt_p = kt.as_mut_ptr();
    let depj_p = depj.as_mut_ptr();
    let pcol_p = pcol.as_mut_ptr();
    let om_p = om.as_mut_ptr();

    unsafe {
        for s in 0..r_dim {
            let j = if desc { r_dim - 1 - s } else { s };
            let cj = col_p.add(j * cw);
            let mut nz = 0u64;
            for w in 0..cw {
                let v = *cj.add(w);
                *tv_p.add(w) = v;
                *tc_p.add(w) = 0;
                nz |= v;
            }
            if nz == 0 {
                *kt_p.add(j * cw + (nker >> 6)) |= 1u64 << (nker & 63);
                if (((*d1_p.add(j >> 6) ^ *lin_p.add(j >> 6)) >> (j & 63)) & 1) != 0 {
                    *om_p.add(j >> 6) ^= 1u64 << (j & 63);
                }
                *depj_p.add(nker) = j as i32;
                nker += 1;
                continue;
            }
            *tc_p.add(j >> 6) = 1u64 << (j & 63);
            let mut u = 0usize;
            while u < cw {
                let h = *tv_p.add(u) & *pmk_p.add(u);
                if h == 0 {
                    u += 1;
                    continue;
                }
                let q = *pidx_p.add(u * 64 + h.trailing_zeros() as usize) as usize;
                let pv = pvv_p.add(q * cw);
                let pc = pvc_p.add(q * cw);
                for w in 0..cw {
                    *tv_p.add(w) ^= *pv.add(w);
                    *tc_p.add(w) ^= *pc.add(w);
                }
            }
            let mut lw: isize = -1;
            for q in 0..cw {
                if *tv_p.add(q) != 0 {
                    lw = q as isize;
                    break;
                }
            }
            if lw >= 0 {
                let lwu = lw as usize;
                let dst_v = pvv_p.add(npv * cw);
                let dst_c = pvc_p.add(npv * cw);
                for w in 0..cw {
                    *dst_v.add(w) = *tv_p.add(w);
                    *dst_c.add(w) = *tc_p.add(w);
                }
                let tw = *tv_p.add(lwu);
                *pidx_p.add(lwu * 64 + tw.trailing_zeros() as usize) = npv as i32;
                *pmk_p.add(lwu) |= tw & tw.wrapping_neg();
                *pcol_p.add(npv) = j as i32;
                npv += 1;
                continue;
            }
            let mut x_acc = 0u32;
            let mut l_acc = 0u32;
            let mut ns = 0usize;
            for u in 0..cw {
                let tcu = *tc_p.add(u);
                if tcu == 0 {
                    continue;
                }
                *sw_p.add(ns) = u as i32;
                ns += 1;
                x_acc += 2 * (tcu & *d1_p.add(u)).count_ones();
                l_acc += (tcu & *lin_p.add(u)).count_ones();
            }
            let kword = nker >> 6;
            let kbit = 1u64 << (nker & 63);
            for a in 0..ns {
                let u = *sw_p.add(a) as usize;
                let mut y = *tc_p.add(u);
                while y != 0 {
                    let i = u * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    *kt_p.add(i * cw + kword) |= kbit;
                    let g = col_p.add(i * cw);
                    for b in 0..ns {
                        let wu = *sw_p.add(b) as usize;
                        x_acc += (*g.add(wu) & *tc_p.add(wu)).count_ones();
                    }
                }
            }
            if (((x_acc >> 1) ^ l_acc) & 1) != 0 {
                *om_p.add(j >> 6) ^= 1u64 << (j & 63);
            }
            *depj_p.add(nker) = j as i32;
            nker += 1;
        }
    }
    (npv, nker)
}

/// Sparse zero-`kt` multi-word graph-state kernel + W-phase solver for `cw >= 3` hot sampling.
/// Iterates strictly over set bits of `u_nz` in descending order (skipping all zero columns),
/// clears any cancelled columns from `u_nz`, emits `ker_tc[..nker_nz]` directly (zero `kt`
/// fill/scatter), and computes the W-phase via mod-4 carry-save accumulation (1 popcnt pass per
/// kernel vector). Produces bit-for-bit identical `(npv, pcol, om)` and kernel span to `law_kernelw`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn law_kernelw_sparse<const NW: usize>(
    cw_rt: usize,
    r_dim: usize,
    u_nz: &mut [u64],
    col: &[u64],
    d1: &[u64],
    lin: &[u64],
    tv: &mut [u64],
    tc: &mut [u64],
    pmk: &mut [u64],
    pvv: &mut [u64],
    pvc: &mut [u64],
    pidx: &mut [i32],
    ker_tc: &mut [u64],
    depj_nz: &mut [i32],
    pcol: &mut [i32],
    om: &mut [u64],
) -> (usize, usize) {
    let cw = if NW != 0 { NW } else { cw_rt };
    assert!(
        u_nz.len() >= cw
            && col.len() >= r_dim * cw
            && d1.len() >= cw
            && lin.len() >= cw
            && tv.len() >= cw
            && tc.len() >= cw
            && pmk.len() >= cw
            && pvv.len() >= r_dim * cw
            && pvc.len() >= r_dim * cw
            && pidx.len() >= cw * 64
            && ker_tc.len() >= r_dim * cw
            && depj_nz.len() >= r_dim
            && pcol.len() >= r_dim
            && om.len() >= cw
            && r_dim <= cw * 64
    );
    pmk[..cw].fill(0);
    let mut npv = 0usize;
    let mut nker_nz = 0usize;
    let mut s1_stack = [0u64; 32];
    let mut s1_heap = if cw > 32 { vec![0u64; cw] } else { Vec::new() };
    let s1_p: *mut u64 = if cw <= 32 {
        s1_stack.as_mut_ptr()
    } else {
        s1_heap.as_mut_ptr()
    };
    let mut nz_w_stack = [0usize; 32];

    let u_nz_p = u_nz.as_mut_ptr();
    let col_p = col.as_ptr();
    let d1_p = d1.as_ptr();
    let lin_p = lin.as_ptr();
    let tv_p = tv.as_mut_ptr();
    let tc_p = tc.as_mut_ptr();
    let pmk_p = pmk.as_mut_ptr();
    let pvv_p = pvv.as_mut_ptr();
    let pvc_p = pvc.as_mut_ptr();
    let pidx_p = pidx.as_mut_ptr();
    let ker_p = ker_tc.as_mut_ptr();
    let depj_p = depj_nz.as_mut_ptr();
    let pcol_p = pcol.as_mut_ptr();
    let om_p = om.as_mut_ptr();

    unsafe {
        for uw in (0..cw).rev() {
            let mut um = *u_nz_p.add(uw);
            while um != 0 {
                let b = 63 - um.leading_zeros() as usize;
                let bit_u = 1u64 << b;
                um ^= bit_u;
                let j = uw * 64 + b;
                let cj = col_p.add(j * cw);
                let mut nz = 0u64;
                for w in 0..cw {
                    let v = *cj.add(w);
                    *tv_p.add(w) = v;
                    *tc_p.add(w) = 0;
                    nz |= v;
                }
                if nz == 0 {
                    *u_nz_p.add(uw) ^= bit_u;
                    if (((*d1_p.add(uw) ^ *lin_p.add(uw)) >> b) & 1) != 0 {
                        *om_p.add(uw) ^= bit_u;
                    }
                    continue;
                }
                *tc_p.add(uw) = bit_u;
                let mut u = 0usize;
                while u < cw {
                    let h = *tv_p.add(u) & *pmk_p.add(u);
                    if h == 0 {
                        u += 1;
                        continue;
                    }
                    let q = *pidx_p.add(u * 64 + h.trailing_zeros() as usize) as usize;
                    let pv = pvv_p.add(q * cw);
                    let pc = pvc_p.add(q * cw);
                    // pv[0..u] == 0 (pivot in word u), pc[0..uw] == 0 (descending j >= uw*64).
                    for w in u..cw {
                        *tv_p.add(w) ^= *pv.add(w);
                    }
                    for w in uw..cw {
                        *tc_p.add(w) ^= *pc.add(w);
                    }
                }
                let mut lw: isize = -1;
                for q in 0..cw {
                    if *tv_p.add(q) != 0 {
                        lw = q as isize;
                        break;
                    }
                }
                if lw >= 0 {
                    let lwu = lw as usize;
                    let dst_v = pvv_p.add(npv * cw);
                    let dst_c = pvc_p.add(npv * cw);
                    for w in 0..cw {
                        *dst_v.add(w) = *tv_p.add(w);
                        *dst_c.add(w) = *tc_p.add(w);
                    }
                    let tw = *tv_p.add(lwu);
                    *pidx_p.add(lwu * 64 + tw.trailing_zeros() as usize) = npv as i32;
                    *pmk_p.add(lwu) |= tw & tw.wrapping_neg();
                    *pcol_p.add(npv) = j as i32;
                    npv += 1;
                    continue;
                }
                // Kernel vector: emit ker_tc[nker_nz] and evaluate W-phase via mod-4 carry-save.
                // Note: tv[..cw] is already all zeros here, so reuse tv_p as s0!
                // Because tc[0..uw] == 0 and final parity masks by tc[w], only nonzero tc words matter.
                let dst_k = ker_p.add(nker_nz * cw);
                for w in 0..uw {
                    *dst_k.add(w) = 0;
                }
                if cw <= 32 {
                    let mut nnz = 0usize;
                    for w in uw..cw {
                        let tcw = *tc_p.add(w);
                        *dst_k.add(w) = tcw;
                        if tcw != 0 {
                            nz_w_stack[nnz] = w;
                            nnz += 1;
                            *s1_p.add(w) = 0;
                        }
                    }
                    for ni in 0..nnz {
                        let u = nz_w_stack[ni];
                        let mut y = *tc_p.add(u);
                        while y != 0 {
                            let i = u * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            let g = col_p.add(i * cw);
                            for nj in 0..nnz {
                                let w = nz_w_stack[nj];
                                let v = *g.add(w);
                                let s0w = *tv_p.add(w);
                                *s1_p.add(w) ^= s0w & v;
                                *tv_p.add(w) = s0w ^ v;
                            }
                        }
                    }
                    let mut par_acc = 0u64;
                    for ni in 0..nnz {
                        let w = nz_w_stack[ni];
                        debug_assert_eq!(*tv_p.add(w), 0);
                        par_acc ^= (*s1_p.add(w) ^ *d1_p.add(w) ^ *lin_p.add(w)) & *tc_p.add(w);
                    }
                    if (par_acc.count_ones() & 1) != 0 {
                        *om_p.add(uw) ^= bit_u;
                    }
                } else {
                    for w in uw..cw {
                        *dst_k.add(w) = *tc_p.add(w);
                        *s1_p.add(w) = 0;
                    }
                    for u in uw..cw {
                        let mut y = *tc_p.add(u);
                        while y != 0 {
                            let i = u * 64 + y.trailing_zeros() as usize;
                            y &= y - 1;
                            let g = col_p.add(i * cw);
                            for w in uw..cw {
                                let v = *g.add(w);
                                let s0w = *tv_p.add(w);
                                *s1_p.add(w) ^= s0w & v;
                                *tv_p.add(w) = s0w ^ v;
                            }
                        }
                    }
                    let mut par_acc = 0u64;
                    for w in uw..cw {
                        debug_assert_eq!(*tv_p.add(w), 0);
                        par_acc ^= (*s1_p.add(w) ^ *d1_p.add(w) ^ *lin_p.add(w)) & *tc_p.add(w);
                    }
                    if (par_acc.count_ones() & 1) != 0 {
                        *om_p.add(uw) ^= bit_u;
                    }
                }
                *depj_p.add(nker_nz) = j as i32;
                nker_nz += 1;
            }
        }
    }
    (npv, nker_nz)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        true
    }
    #[cfg(not(target_feature = "avx2"))]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn elim_single128_sse2<const SHUF: i32>(
    rows: *mut u128,
    len: usize,
    bmask_u32: u32,
    pv: u128,
) {
    use core::arch::x86_64::*;
    let q_pv = _mm_loadu_si128((&pv as *const u128) as *const __m128i);
    let bmask = _mm_set1_epi32(bmask_u32 as i32);
    let zero = _mm_setzero_si128();
    let base = rows as *mut __m128i;
    let mut i = 0usize;
    while i + 4 <= len {
        let p0 = base.add(i);
        let p1 = base.add(i + 1);
        let p2 = base.add(i + 2);
        let p3 = base.add(i + 3);
        let r0 = _mm_loadu_si128(p0);
        let r1 = _mm_loadu_si128(p1);
        let r2 = _mm_loadu_si128(p2);
        let r3 = _mm_loadu_si128(p3);
        let eq0 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r0, bmask), zero));
        let eq1 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r1, bmask), zero));
        let eq2 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r2, bmask), zero));
        let eq3 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r3, bmask), zero));
        _mm_storeu_si128(p0, _mm_xor_si128(r0, _mm_andnot_si128(eq0, q_pv)));
        _mm_storeu_si128(p1, _mm_xor_si128(r1, _mm_andnot_si128(eq1, q_pv)));
        _mm_storeu_si128(p2, _mm_xor_si128(r2, _mm_andnot_si128(eq2, q_pv)));
        _mm_storeu_si128(p3, _mm_xor_si128(r3, _mm_andnot_si128(eq3, q_pv)));
        i += 4;
    }
    while i < len {
        let p = base.add(i);
        let r = _mm_loadu_si128(p);
        let eq = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r, bmask), zero));
        _mm_storeu_si128(p, _mm_xor_si128(r, _mm_andnot_si128(eq, q_pv)));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn elim_single128_avx2<const SHUF: i32>(
    rows: *mut u128,
    len: usize,
    bmask_u32: u32,
    pv: u128,
) {
    use core::arch::x86_64::*;
    let q_pv = _mm_loadu_si128((&pv as *const u128) as *const __m128i);
    let y_pv = _mm256_broadcastsi128_si256(q_pv);
    let y_bm = _mm256_set1_epi32(bmask_u32 as i32);
    let y_zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 8 <= len {
        let p0 = rows.add(i) as *mut __m256i;
        let p1 = rows.add(i + 2) as *mut __m256i;
        let p2 = rows.add(i + 4) as *mut __m256i;
        let p3 = rows.add(i + 6) as *mut __m256i;
        let r0 = _mm256_loadu_si256(p0);
        let r1 = _mm256_loadu_si256(p1);
        let r2 = _mm256_loadu_si256(p2);
        let r3 = _mm256_loadu_si256(p3);
        let eq0 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(r0, y_bm), y_zero));
        let eq1 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(r1, y_bm), y_zero));
        let eq2 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(r2, y_bm), y_zero));
        let eq3 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(r3, y_bm), y_zero));
        _mm256_storeu_si256(p0, _mm256_xor_si256(r0, _mm256_andnot_si256(eq0, y_pv)));
        _mm256_storeu_si256(p1, _mm256_xor_si256(r1, _mm256_andnot_si256(eq1, y_pv)));
        _mm256_storeu_si256(p2, _mm256_xor_si256(r2, _mm256_andnot_si256(eq2, y_pv)));
        _mm256_storeu_si256(p3, _mm256_xor_si256(r3, _mm256_andnot_si256(eq3, y_pv)));
        i += 8;
    }
    while i + 2 <= len {
        let p = rows.add(i) as *mut __m256i;
        let r = _mm256_loadu_si256(p);
        let eq = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(r, y_bm), y_zero));
        _mm256_storeu_si256(p, _mm256_xor_si256(r, _mm256_andnot_si256(eq, y_pv)));
        i += 2;
    }
    if i < len {
        let p = rows.add(i) as *mut __m128i;
        let r = _mm_loadu_si128(p);
        let eq = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(
            _mm_and_si128(r, _mm_set1_epi32(bmask_u32 as i32)),
            _mm_setzero_si128(),
        ));
        _mm_storeu_si128(p, _mm_xor_si128(r, _mm_andnot_si128(eq, q_pv)));
    }
}

/// Branchless 4-way unrolled NEON / SSE2 / AVX2 / portable elimination of bit `bit` using pivot `pv`
/// across `rows[0..len]`: `if (rows[i] >> bit) & 1 != 0 { rows[i] ^= pv; }`.
#[inline(always)]
unsafe fn elim_single128(rows: *mut u128, len: usize, bit: usize, pv: u128) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let q_pv = vld1q_u64((&pv as *const u128) as *const u64);
        let base = rows as *mut u64;
        let mut i = 0usize;
        if bit < 64 {
            let bmask = vdupq_n_u64(1u64 << bit);
            while i + 4 <= len {
                let p0 = base.add(i * 2);
                let p1 = base.add((i + 1) * 2);
                let p2 = base.add((i + 2) * 2);
                let p3 = base.add((i + 3) * 2);
                let r0 = vld1q_u64(p0);
                let r1 = vld1q_u64(p1);
                let r2 = vld1q_u64(p2);
                let r3 = vld1q_u64(p3);
                let m0 = vdupq_laneq_u64::<0>(vtstq_u64(r0, bmask));
                let m1 = vdupq_laneq_u64::<0>(vtstq_u64(r1, bmask));
                let m2 = vdupq_laneq_u64::<0>(vtstq_u64(r2, bmask));
                let m3 = vdupq_laneq_u64::<0>(vtstq_u64(r3, bmask));
                vst1q_u64(p0, veorq_u64(r0, vandq_u64(q_pv, m0)));
                vst1q_u64(p1, veorq_u64(r1, vandq_u64(q_pv, m1)));
                vst1q_u64(p2, veorq_u64(r2, vandq_u64(q_pv, m2)));
                vst1q_u64(p3, veorq_u64(r3, vandq_u64(q_pv, m3)));
                i += 4;
            }
            while i < len {
                let p = base.add(i * 2);
                let r = vld1q_u64(p);
                let m = vdupq_laneq_u64::<0>(vtstq_u64(r, bmask));
                vst1q_u64(p, veorq_u64(r, vandq_u64(q_pv, m)));
                i += 1;
            }
        } else {
            let bmask = vdupq_n_u64(1u64 << (bit - 64));
            while i + 4 <= len {
                let p0 = base.add(i * 2);
                let p1 = base.add((i + 1) * 2);
                let p2 = base.add((i + 2) * 2);
                let p3 = base.add((i + 3) * 2);
                let r0 = vld1q_u64(p0);
                let r1 = vld1q_u64(p1);
                let r2 = vld1q_u64(p2);
                let r3 = vld1q_u64(p3);
                let m0 = vdupq_laneq_u64::<1>(vtstq_u64(r0, bmask));
                let m1 = vdupq_laneq_u64::<1>(vtstq_u64(r1, bmask));
                let m2 = vdupq_laneq_u64::<1>(vtstq_u64(r2, bmask));
                let m3 = vdupq_laneq_u64::<1>(vtstq_u64(r3, bmask));
                vst1q_u64(p0, veorq_u64(r0, vandq_u64(q_pv, m0)));
                vst1q_u64(p1, veorq_u64(r1, vandq_u64(q_pv, m1)));
                vst1q_u64(p2, veorq_u64(r2, vandq_u64(q_pv, m2)));
                vst1q_u64(p3, veorq_u64(r3, vandq_u64(q_pv, m3)));
                i += 4;
            }
            while i < len {
                let p = base.add(i * 2);
                let r = vld1q_u64(p);
                let m = vdupq_laneq_u64::<1>(vtstq_u64(r, bmask));
                vst1q_u64(p, veorq_u64(r, vandq_u64(q_pv, m)));
                i += 1;
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let bmask_u32 = 1u32 << (bit & 31);
        if has_avx2() {
            match bit >> 5 {
                0 => elim_single128_avx2::<0x00>(rows, len, bmask_u32, pv),
                1 => elim_single128_avx2::<0x55>(rows, len, bmask_u32, pv),
                2 => elim_single128_avx2::<0xAA>(rows, len, bmask_u32, pv),
                _ => elim_single128_avx2::<0xFF>(rows, len, bmask_u32, pv),
            }
        } else {
            match bit >> 5 {
                0 => elim_single128_sse2::<0x00>(rows, len, bmask_u32, pv),
                1 => elim_single128_sse2::<0x55>(rows, len, bmask_u32, pv),
                2 => elim_single128_sse2::<0xAA>(rows, len, bmask_u32, pv),
                _ => elim_single128_sse2::<0xFF>(rows, len, bmask_u32, pv),
            }
        }
        return;
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let pb = 1u128 << bit;
        for i in 0..len {
            let ri = rows.add(i);
            let v = *ri;
            let m = 0u128.wrapping_sub(u128::from((v & pb) != 0));
            *ri = v ^ (pv & m);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn elim_pair128_sse2<const SHUF: i32>(
    vs: *mut u128,
    cs: *mut u128,
    len: usize,
    bmask_u32: u32,
    tv: u128,
    tc: u128,
) {
    use core::arch::x86_64::*;
    let q_tv = _mm_loadu_si128((&tv as *const u128) as *const __m128i);
    let q_tc = _mm_loadu_si128((&tc as *const u128) as *const __m128i);
    let bmask = _mm_set1_epi32(bmask_u32 as i32);
    let zero = _mm_setzero_si128();
    let vb = vs as *mut __m128i;
    let cb = cs as *mut __m128i;
    let mut i = 0usize;
    while i + 4 <= len {
        let vp0 = vb.add(i);
        let vp1 = vb.add(i + 1);
        let vp2 = vb.add(i + 2);
        let vp3 = vb.add(i + 3);
        let cp0 = cb.add(i);
        let cp1 = cb.add(i + 1);
        let cp2 = cb.add(i + 2);
        let cp3 = cb.add(i + 3);
        let v0 = _mm_loadu_si128(vp0);
        let v1 = _mm_loadu_si128(vp1);
        let v2 = _mm_loadu_si128(vp2);
        let v3 = _mm_loadu_si128(vp3);
        let c0 = _mm_loadu_si128(cp0);
        let c1 = _mm_loadu_si128(cp1);
        let c2 = _mm_loadu_si128(cp2);
        let c3 = _mm_loadu_si128(cp3);
        let eq0 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v0, bmask), zero));
        let eq1 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v1, bmask), zero));
        let eq2 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v2, bmask), zero));
        let eq3 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v3, bmask), zero));
        _mm_storeu_si128(vp0, _mm_xor_si128(v0, _mm_andnot_si128(eq0, q_tv)));
        _mm_storeu_si128(vp1, _mm_xor_si128(v1, _mm_andnot_si128(eq1, q_tv)));
        _mm_storeu_si128(vp2, _mm_xor_si128(v2, _mm_andnot_si128(eq2, q_tv)));
        _mm_storeu_si128(vp3, _mm_xor_si128(v3, _mm_andnot_si128(eq3, q_tv)));
        _mm_storeu_si128(cp0, _mm_xor_si128(c0, _mm_andnot_si128(eq0, q_tc)));
        _mm_storeu_si128(cp1, _mm_xor_si128(c1, _mm_andnot_si128(eq1, q_tc)));
        _mm_storeu_si128(cp2, _mm_xor_si128(c2, _mm_andnot_si128(eq2, q_tc)));
        _mm_storeu_si128(cp3, _mm_xor_si128(c3, _mm_andnot_si128(eq3, q_tc)));
        i += 4;
    }
    while i < len {
        let vp = vb.add(i);
        let cp = cb.add(i);
        let v = _mm_loadu_si128(vp);
        let c = _mm_loadu_si128(cp);
        let eq = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v, bmask), zero));
        _mm_storeu_si128(vp, _mm_xor_si128(v, _mm_andnot_si128(eq, q_tv)));
        _mm_storeu_si128(cp, _mm_xor_si128(c, _mm_andnot_si128(eq, q_tc)));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn elim_pair128_avx2<const SHUF: i32>(
    vs: *mut u128,
    cs: *mut u128,
    len: usize,
    bmask_u32: u32,
    tv: u128,
    tc: u128,
) {
    use core::arch::x86_64::*;
    let q_tv = _mm_loadu_si128((&tv as *const u128) as *const __m128i);
    let q_tc = _mm_loadu_si128((&tc as *const u128) as *const __m128i);
    let y_tv = _mm256_broadcastsi128_si256(q_tv);
    let y_tc = _mm256_broadcastsi128_si256(q_tc);
    let y_bm = _mm256_set1_epi32(bmask_u32 as i32);
    let y_zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 8 <= len {
        let vp0 = vs.add(i) as *mut __m256i;
        let vp1 = vs.add(i + 2) as *mut __m256i;
        let vp2 = vs.add(i + 4) as *mut __m256i;
        let vp3 = vs.add(i + 6) as *mut __m256i;
        let cp0 = cs.add(i) as *mut __m256i;
        let cp1 = cs.add(i + 2) as *mut __m256i;
        let cp2 = cs.add(i + 4) as *mut __m256i;
        let cp3 = cs.add(i + 6) as *mut __m256i;
        let v0 = _mm256_loadu_si256(vp0);
        let v1 = _mm256_loadu_si256(vp1);
        let v2 = _mm256_loadu_si256(vp2);
        let v3 = _mm256_loadu_si256(vp3);
        let c0 = _mm256_loadu_si256(cp0);
        let c1 = _mm256_loadu_si256(cp1);
        let c2 = _mm256_loadu_si256(cp2);
        let c3 = _mm256_loadu_si256(cp3);
        let eq0 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(v0, y_bm), y_zero));
        let eq1 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(v1, y_bm), y_zero));
        let eq2 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(v2, y_bm), y_zero));
        let eq3 = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(v3, y_bm), y_zero));
        _mm256_storeu_si256(vp0, _mm256_xor_si256(v0, _mm256_andnot_si256(eq0, y_tv)));
        _mm256_storeu_si256(vp1, _mm256_xor_si256(v1, _mm256_andnot_si256(eq1, y_tv)));
        _mm256_storeu_si256(vp2, _mm256_xor_si256(v2, _mm256_andnot_si256(eq2, y_tv)));
        _mm256_storeu_si256(vp3, _mm256_xor_si256(v3, _mm256_andnot_si256(eq3, y_tv)));
        _mm256_storeu_si256(cp0, _mm256_xor_si256(c0, _mm256_andnot_si256(eq0, y_tc)));
        _mm256_storeu_si256(cp1, _mm256_xor_si256(c1, _mm256_andnot_si256(eq1, y_tc)));
        _mm256_storeu_si256(cp2, _mm256_xor_si256(c2, _mm256_andnot_si256(eq2, y_tc)));
        _mm256_storeu_si256(cp3, _mm256_xor_si256(c3, _mm256_andnot_si256(eq3, y_tc)));
        i += 8;
    }
    while i + 2 <= len {
        let vp = vs.add(i) as *mut __m256i;
        let cp = cs.add(i) as *mut __m256i;
        let v = _mm256_loadu_si256(vp);
        let c = _mm256_loadu_si256(cp);
        let eq = _mm256_shuffle_epi32::<SHUF>(_mm256_cmpeq_epi32(_mm256_and_si256(v, y_bm), y_zero));
        _mm256_storeu_si256(vp, _mm256_xor_si256(v, _mm256_andnot_si256(eq, y_tv)));
        _mm256_storeu_si256(cp, _mm256_xor_si256(c, _mm256_andnot_si256(eq, y_tc)));
        i += 2;
    }
    if i < len {
        let vp = vs.add(i) as *mut __m128i;
        let cp = cs.add(i) as *mut __m128i;
        let v = _mm_loadu_si128(vp);
        let c = _mm_loadu_si128(cp);
        let eq = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(
            _mm_and_si128(v, _mm_set1_epi32(bmask_u32 as i32)),
            _mm_setzero_si128(),
        ));
        _mm_storeu_si128(vp, _mm_xor_si128(v, _mm_andnot_si128(eq, q_tv)));
        _mm_storeu_si128(cp, _mm_xor_si128(c, _mm_andnot_si128(eq, q_tc)));
    }
}

/// Branchless 4-way unrolled NEON / SSE2 / AVX2 / portable paired elimination of bit `bit` using `(tv, tc)`
/// across `vs[0..len]` and `cs[0..len]`.
#[inline(always)]
unsafe fn elim_pair128(
    vs: *mut u128,
    cs: *mut u128,
    len: usize,
    bit: usize,
    tv: u128,
    tc: u128,
) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let q_tv = vld1q_u64((&tv as *const u128) as *const u64);
        let q_tc = vld1q_u64((&tc as *const u128) as *const u64);
        let vb = vs as *mut u64;
        let cb = cs as *mut u64;
        let mut i = 0usize;
        if bit < 64 {
            let bmask = vdupq_n_u64(1u64 << bit);
            while i + 4 <= len {
                let vp0 = vb.add(i * 2);
                let vp1 = vb.add((i + 1) * 2);
                let vp2 = vb.add((i + 2) * 2);
                let vp3 = vb.add((i + 3) * 2);
                let cp0 = cb.add(i * 2);
                let cp1 = cb.add((i + 1) * 2);
                let cp2 = cb.add((i + 2) * 2);
                let cp3 = cb.add((i + 3) * 2);
                let v0 = vld1q_u64(vp0);
                let v1 = vld1q_u64(vp1);
                let v2 = vld1q_u64(vp2);
                let v3 = vld1q_u64(vp3);
                let c0 = vld1q_u64(cp0);
                let c1 = vld1q_u64(cp1);
                let c2 = vld1q_u64(cp2);
                let c3 = vld1q_u64(cp3);
                let m0 = vdupq_laneq_u64::<0>(vtstq_u64(v0, bmask));
                let m1 = vdupq_laneq_u64::<0>(vtstq_u64(v1, bmask));
                let m2 = vdupq_laneq_u64::<0>(vtstq_u64(v2, bmask));
                let m3 = vdupq_laneq_u64::<0>(vtstq_u64(v3, bmask));
                vst1q_u64(vp0, veorq_u64(v0, vandq_u64(q_tv, m0)));
                vst1q_u64(vp1, veorq_u64(v1, vandq_u64(q_tv, m1)));
                vst1q_u64(vp2, veorq_u64(v2, vandq_u64(q_tv, m2)));
                vst1q_u64(vp3, veorq_u64(v3, vandq_u64(q_tv, m3)));
                vst1q_u64(cp0, veorq_u64(c0, vandq_u64(q_tc, m0)));
                vst1q_u64(cp1, veorq_u64(c1, vandq_u64(q_tc, m1)));
                vst1q_u64(cp2, veorq_u64(c2, vandq_u64(q_tc, m2)));
                vst1q_u64(cp3, veorq_u64(c3, vandq_u64(q_tc, m3)));
                i += 4;
            }
            while i < len {
                let vp = vb.add(i * 2);
                let cp = cb.add(i * 2);
                let v = vld1q_u64(vp);
                let c = vld1q_u64(cp);
                let m = vdupq_laneq_u64::<0>(vtstq_u64(v, bmask));
                vst1q_u64(vp, veorq_u64(v, vandq_u64(q_tv, m)));
                vst1q_u64(cp, veorq_u64(c, vandq_u64(q_tc, m)));
                i += 1;
            }
        } else {
            let bmask = vdupq_n_u64(1u64 << (bit - 64));
            while i + 4 <= len {
                let vp0 = vb.add(i * 2);
                let vp1 = vb.add((i + 1) * 2);
                let vp2 = vb.add((i + 2) * 2);
                let vp3 = vb.add((i + 3) * 2);
                let cp0 = cb.add(i * 2);
                let cp1 = cb.add((i + 1) * 2);
                let cp2 = cb.add((i + 2) * 2);
                let cp3 = cb.add((i + 3) * 2);
                let v0 = vld1q_u64(vp0);
                let v1 = vld1q_u64(vp1);
                let v2 = vld1q_u64(vp2);
                let v3 = vld1q_u64(vp3);
                let c0 = vld1q_u64(cp0);
                let c1 = vld1q_u64(cp1);
                let c2 = vld1q_u64(cp2);
                let c3 = vld1q_u64(cp3);
                let m0 = vdupq_laneq_u64::<1>(vtstq_u64(v0, bmask));
                let m1 = vdupq_laneq_u64::<1>(vtstq_u64(v1, bmask));
                let m2 = vdupq_laneq_u64::<1>(vtstq_u64(v2, bmask));
                let m3 = vdupq_laneq_u64::<1>(vtstq_u64(v3, bmask));
                vst1q_u64(vp0, veorq_u64(v0, vandq_u64(q_tv, m0)));
                vst1q_u64(vp1, veorq_u64(v1, vandq_u64(q_tv, m1)));
                vst1q_u64(vp2, veorq_u64(v2, vandq_u64(q_tv, m2)));
                vst1q_u64(vp3, veorq_u64(v3, vandq_u64(q_tv, m3)));
                vst1q_u64(cp0, veorq_u64(c0, vandq_u64(q_tc, m0)));
                vst1q_u64(cp1, veorq_u64(c1, vandq_u64(q_tc, m1)));
                vst1q_u64(cp2, veorq_u64(c2, vandq_u64(q_tc, m2)));
                vst1q_u64(cp3, veorq_u64(c3, vandq_u64(q_tc, m3)));
                i += 4;
            }
            while i < len {
                let vp = vb.add(i * 2);
                let cp = cb.add(i * 2);
                let v = vld1q_u64(vp);
                let c = vld1q_u64(cp);
                let m = vdupq_laneq_u64::<1>(vtstq_u64(v, bmask));
                vst1q_u64(vp, veorq_u64(v, vandq_u64(q_tv, m)));
                vst1q_u64(cp, veorq_u64(c, vandq_u64(q_tc, m)));
                i += 1;
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let bmask_u32 = 1u32 << (bit & 31);
        if has_avx2() {
            match bit >> 5 {
                0 => elim_pair128_avx2::<0x00>(vs, cs, len, bmask_u32, tv, tc),
                1 => elim_pair128_avx2::<0x55>(vs, cs, len, bmask_u32, tv, tc),
                2 => elim_pair128_avx2::<0xAA>(vs, cs, len, bmask_u32, tv, tc),
                _ => elim_pair128_avx2::<0xFF>(vs, cs, len, bmask_u32, tv, tc),
            }
        } else {
            match bit >> 5 {
                0 => elim_pair128_sse2::<0x00>(vs, cs, len, bmask_u32, tv, tc),
                1 => elim_pair128_sse2::<0x55>(vs, cs, len, bmask_u32, tv, tc),
                2 => elim_pair128_sse2::<0xAA>(vs, cs, len, bmask_u32, tv, tc),
                _ => elim_pair128_sse2::<0xFF>(vs, cs, len, bmask_u32, tv, tc),
            }
        }
        return;
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let pb = 1u128 << bit;
        for i in 0..len {
            let vi = vs.add(i);
            let ci = cs.add(i);
            let v = *vi;
            let m = 0u128.wrapping_sub(u128::from((v & pb) != 0));
            *vi = v ^ (tv & m);
            *ci ^= tc & m;
        }
    }
}

/// Branchless 4-pivot M4RI NEON / portable elimination of `{bits[0..4]}` using mutually
/// reduced pivots `(pv[0..4], pc[0..4])` across `vs[0..len]` and `cs[0..len]`.
#[inline(always)]
unsafe fn elim_m4ri4_128(
    vs: *mut u128,
    cs: *mut u128,
    len: usize,
    bits: &[usize; 4],
    pv: &[u128; 4],
    pc: &[u128; 4],
) {
    let w0 = bits[0] >> 6;
    let s0 = bits[0] & 63;
    let w1 = bits[1] >> 6;
    let s1 = bits[1] & 63;
    let w2 = bits[2] >> 6;
    let s2 = bits[2] & 63;
    let w3 = bits[3] >> 6;
    let s3 = bits[3] & 63;

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let zero = vdupq_n_u64(0);
        let v0 = vld1q_u64((&pv[0] as *const u128) as *const u64);
        let v1 = vld1q_u64((&pv[1] as *const u128) as *const u64);
        let v2 = vld1q_u64((&pv[2] as *const u128) as *const u64);
        let v3 = vld1q_u64((&pv[3] as *const u128) as *const u64);
        let v01 = veorq_u64(v0, v1);
        let v02 = veorq_u64(v0, v2);
        let v12 = veorq_u64(v1, v2);
        let v012 = veorq_u64(v01, v2);

        let tab_v: [uint64x2_t; 16] = [
            zero,
            v0,
            v1,
            v01,
            v2,
            v02,
            v12,
            v012,
            v3,
            veorq_u64(v3, v0),
            veorq_u64(v3, v1),
            veorq_u64(v3, v01),
            veorq_u64(v3, v2),
            veorq_u64(v3, v02),
            veorq_u64(v3, v12),
            veorq_u64(v3, v012),
        ];

        let c0 = vld1q_u64((&pc[0] as *const u128) as *const u64);
        let c1 = vld1q_u64((&pc[1] as *const u128) as *const u64);
        let c2 = vld1q_u64((&pc[2] as *const u128) as *const u64);
        let c3 = vld1q_u64((&pc[3] as *const u128) as *const u64);
        let c01 = veorq_u64(c0, c1);
        let c02 = veorq_u64(c0, c2);
        let c12 = veorq_u64(c1, c2);
        let c012 = veorq_u64(c01, c2);

        let tab_c: [uint64x2_t; 16] = [
            zero,
            c0,
            c1,
            c01,
            c2,
            c02,
            c12,
            c012,
            c3,
            veorq_u64(c3, c0),
            veorq_u64(c3, c1),
            veorq_u64(c3, c01),
            veorq_u64(c3, c2),
            veorq_u64(c3, c02),
            veorq_u64(c3, c12),
            veorq_u64(c3, c012),
        ];

        let vb = vs as *mut u64;
        let cb = cs as *mut u64;
        let mut i = 0usize;
        if (w0 | w1 | w2 | w3) == 0 || (w0 & w1 & w2 & w3) == 1 {
            let wo = w0;
            while i + 4 <= len {
                let vp0 = vb.add(i * 2);
                let vp1 = vb.add((i + 1) * 2);
                let vp2 = vb.add((i + 2) * 2);
                let vp3 = vb.add((i + 3) * 2);
                let cp0 = cb.add(i * 2);
                let cp1 = cb.add((i + 1) * 2);
                let cp2 = cb.add((i + 2) * 2);
                let cp3 = cb.add((i + 3) * 2);
                let x0 = *vp0.add(wo);
                let x1 = *vp1.add(wo);
                let x2 = *vp2.add(wo);
                let x3 = *vp3.add(wo);
                let k0 = (((x0 >> s0) & 1)
                    | (((x0 >> s1) & 1) << 1)
                    | (((x0 >> s2) & 1) << 2)
                    | (((x0 >> s3) & 1) << 3)) as usize;
                let k1 = (((x1 >> s0) & 1)
                    | (((x1 >> s1) & 1) << 1)
                    | (((x1 >> s2) & 1) << 2)
                    | (((x1 >> s3) & 1) << 3)) as usize;
                let k2 = (((x2 >> s0) & 1)
                    | (((x2 >> s1) & 1) << 1)
                    | (((x2 >> s2) & 1) << 2)
                    | (((x2 >> s3) & 1) << 3)) as usize;
                let k3 = (((x3 >> s0) & 1)
                    | (((x3 >> s1) & 1) << 1)
                    | (((x3 >> s2) & 1) << 2)
                    | (((x3 >> s3) & 1) << 3)) as usize;
                vst1q_u64(vp0, veorq_u64(vld1q_u64(vp0), *tab_v.get_unchecked(k0)));
                vst1q_u64(cp0, veorq_u64(vld1q_u64(cp0), *tab_c.get_unchecked(k0)));
                vst1q_u64(vp1, veorq_u64(vld1q_u64(vp1), *tab_v.get_unchecked(k1)));
                vst1q_u64(cp1, veorq_u64(vld1q_u64(cp1), *tab_c.get_unchecked(k1)));
                vst1q_u64(vp2, veorq_u64(vld1q_u64(vp2), *tab_v.get_unchecked(k2)));
                vst1q_u64(cp2, veorq_u64(vld1q_u64(cp2), *tab_c.get_unchecked(k2)));
                vst1q_u64(vp3, veorq_u64(vld1q_u64(vp3), *tab_v.get_unchecked(k3)));
                vst1q_u64(cp3, veorq_u64(vld1q_u64(cp3), *tab_c.get_unchecked(k3)));
                i += 4;
            }
            while i < len {
                let vp = vb.add(i * 2);
                let cp = cb.add(i * 2);
                let x = *vp.add(wo);
                let k = (((x >> s0) & 1)
                    | (((x >> s1) & 1) << 1)
                    | (((x >> s2) & 1) << 2)
                    | (((x >> s3) & 1) << 3)) as usize;
                vst1q_u64(vp, veorq_u64(vld1q_u64(vp), *tab_v.get_unchecked(k)));
                vst1q_u64(cp, veorq_u64(vld1q_u64(cp), *tab_c.get_unchecked(k)));
                i += 1;
            }
        } else {
            while i + 2 <= len {
                let vp0 = vb.add(i * 2);
                let vp1 = vb.add((i + 1) * 2);
                let cp0 = cb.add(i * 2);
                let cp1 = cb.add((i + 1) * 2);
                let lo0 = *vp0;
                let hi0 = *vp0.add(1);
                let lo1 = *vp1;
                let hi1 = *vp1.add(1);
                let k0 = ((((if w0 == 0 { lo0 } else { hi0 }) >> s0) & 1)
                    | ((((if w1 == 0 { lo0 } else { hi0 }) >> s1) & 1) << 1)
                    | ((((if w2 == 0 { lo0 } else { hi0 }) >> s2) & 1) << 2)
                    | ((((if w3 == 0 { lo0 } else { hi0 }) >> s3) & 1) << 3))
                    as usize;
                let k1 = ((((if w0 == 0 { lo1 } else { hi1 }) >> s0) & 1)
                    | ((((if w1 == 0 { lo1 } else { hi1 }) >> s1) & 1) << 1)
                    | ((((if w2 == 0 { lo1 } else { hi1 }) >> s2) & 1) << 2)
                    | ((((if w3 == 0 { lo1 } else { hi1 }) >> s3) & 1) << 3))
                    as usize;
                vst1q_u64(vp0, veorq_u64(vld1q_u64(vp0), *tab_v.get_unchecked(k0)));
                vst1q_u64(cp0, veorq_u64(vld1q_u64(cp0), *tab_c.get_unchecked(k0)));
                vst1q_u64(vp1, veorq_u64(vld1q_u64(vp1), *tab_v.get_unchecked(k1)));
                vst1q_u64(cp1, veorq_u64(vld1q_u64(cp1), *tab_c.get_unchecked(k1)));
                i += 2;
            }
            if i < len {
                let vp = vb.add(i * 2);
                let cp = cb.add(i * 2);
                let lo = *vp;
                let hi = *vp.add(1);
                let k = ((((if w0 == 0 { lo } else { hi }) >> s0) & 1)
                    | ((((if w1 == 0 { lo } else { hi }) >> s1) & 1) << 1)
                    | ((((if w2 == 0 { lo } else { hi }) >> s2) & 1) << 2)
                    | ((((if w3 == 0 { lo } else { hi }) >> s3) & 1) << 3))
                    as usize;
                vst1q_u64(vp, veorq_u64(vld1q_u64(vp), *tab_v.get_unchecked(k)));
                vst1q_u64(cp, veorq_u64(vld1q_u64(cp), *tab_c.get_unchecked(k)));
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn elim_m4ri4_128_avx2(
            vs: *mut u128,
            cs: *mut u128,
            len: usize,
            w0: usize,
            s0: usize,
            w1: usize,
            s1: usize,
            w2: usize,
            s2: usize,
            w3: usize,
            s3: usize,
            pv: &[u128; 4],
            pc: &[u128; 4],
        ) {
            use core::arch::x86_64::*;
            let zero = _mm_setzero_si128();
            let v0 = _mm_loadu_si128((&pv[0] as *const u128) as *const __m128i);
            let v1 = _mm_loadu_si128((&pv[1] as *const u128) as *const __m128i);
            let v2 = _mm_loadu_si128((&pv[2] as *const u128) as *const __m128i);
            let v3 = _mm_loadu_si128((&pv[3] as *const u128) as *const __m128i);
            let v01 = _mm_xor_si128(v0, v1);
            let v02 = _mm_xor_si128(v0, v2);
            let v12 = _mm_xor_si128(v1, v2);
            let v012 = _mm_xor_si128(v01, v2);
            let tab_v: [__m128i; 16] = [
                zero,
                v0,
                v1,
                v01,
                v2,
                v02,
                v12,
                v012,
                v3,
                _mm_xor_si128(v3, v0),
                _mm_xor_si128(v3, v1),
                _mm_xor_si128(v3, v01),
                _mm_xor_si128(v3, v2),
                _mm_xor_si128(v3, v02),
                _mm_xor_si128(v3, v12),
                _mm_xor_si128(v3, v012),
            ];

            let c0 = _mm_loadu_si128((&pc[0] as *const u128) as *const __m128i);
            let c1 = _mm_loadu_si128((&pc[1] as *const u128) as *const __m128i);
            let c2 = _mm_loadu_si128((&pc[2] as *const u128) as *const __m128i);
            let c3 = _mm_loadu_si128((&pc[3] as *const u128) as *const __m128i);
            let c01 = _mm_xor_si128(c0, c1);
            let c02 = _mm_xor_si128(c0, c2);
            let c12 = _mm_xor_si128(c1, c2);
            let c012 = _mm_xor_si128(c01, c2);
            let tab_c: [__m128i; 16] = [
                zero,
                c0,
                c1,
                c01,
                c2,
                c02,
                c12,
                c012,
                c3,
                _mm_xor_si128(c3, c0),
                _mm_xor_si128(c3, c1),
                _mm_xor_si128(c3, c01),
                _mm_xor_si128(c3, c2),
                _mm_xor_si128(c3, c02),
                _mm_xor_si128(c3, c12),
                _mm_xor_si128(c3, c012),
            ];

            let vb = vs as *mut u64;
            let v128 = vs as *mut __m128i;
            let c128 = cs as *mut __m128i;
            let mut i = 0usize;
            if (w0 | w1 | w2 | w3) == 0 || (w0 & w1 & w2 & w3) == 1 {
                let wo = w0;
                while i + 4 <= len {
                    let x0 = *vb.add(i * 2 + wo);
                    let x1 = *vb.add((i + 1) * 2 + wo);
                    let x2 = *vb.add((i + 2) * 2 + wo);
                    let x3 = *vb.add((i + 3) * 2 + wo);
                    let k0 = (((x0 >> s0) & 1)
                        | (((x0 >> s1) & 1) << 1)
                        | (((x0 >> s2) & 1) << 2)
                        | (((x0 >> s3) & 1) << 3)) as usize;
                    let k1 = (((x1 >> s0) & 1)
                        | (((x1 >> s1) & 1) << 1)
                        | (((x1 >> s2) & 1) << 2)
                        | (((x1 >> s3) & 1) << 3)) as usize;
                    let k2 = (((x2 >> s0) & 1)
                        | (((x2 >> s1) & 1) << 1)
                        | (((x2 >> s2) & 1) << 2)
                        | (((x2 >> s3) & 1) << 3)) as usize;
                    let k3 = (((x3 >> s0) & 1)
                        | (((x3 >> s1) & 1) << 1)
                        | (((x3 >> s2) & 1) << 2)
                        | (((x3 >> s3) & 1) << 3)) as usize;
                    let tv01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_v.get_unchecked(k0)),
                        *tab_v.get_unchecked(k1),
                    );
                    let tc01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_c.get_unchecked(k0)),
                        *tab_c.get_unchecked(k1),
                    );
                    let tv23 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_v.get_unchecked(k2)),
                        *tab_v.get_unchecked(k3),
                    );
                    let tc23 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_c.get_unchecked(k2)),
                        *tab_c.get_unchecked(k3),
                    );
                    let vp0 = vs.add(i) as *mut __m256i;
                    let cp0 = cs.add(i) as *mut __m256i;
                    let vp1 = vs.add(i + 2) as *mut __m256i;
                    let cp1 = cs.add(i + 2) as *mut __m256i;
                    _mm256_storeu_si256(vp0, _mm256_xor_si256(_mm256_loadu_si256(vp0), tv01));
                    _mm256_storeu_si256(cp0, _mm256_xor_si256(_mm256_loadu_si256(cp0), tc01));
                    _mm256_storeu_si256(vp1, _mm256_xor_si256(_mm256_loadu_si256(vp1), tv23));
                    _mm256_storeu_si256(cp1, _mm256_xor_si256(_mm256_loadu_si256(cp1), tc23));
                    i += 4;
                }
                while i + 2 <= len {
                    let x0 = *vb.add(i * 2 + wo);
                    let x1 = *vb.add((i + 1) * 2 + wo);
                    let k0 = (((x0 >> s0) & 1)
                        | (((x0 >> s1) & 1) << 1)
                        | (((x0 >> s2) & 1) << 2)
                        | (((x0 >> s3) & 1) << 3)) as usize;
                    let k1 = (((x1 >> s0) & 1)
                        | (((x1 >> s1) & 1) << 1)
                        | (((x1 >> s2) & 1) << 2)
                        | (((x1 >> s3) & 1) << 3)) as usize;
                    let tv01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_v.get_unchecked(k0)),
                        *tab_v.get_unchecked(k1),
                    );
                    let tc01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_c.get_unchecked(k0)),
                        *tab_c.get_unchecked(k1),
                    );
                    let vp = vs.add(i) as *mut __m256i;
                    let cp = cs.add(i) as *mut __m256i;
                    _mm256_storeu_si256(vp, _mm256_xor_si256(_mm256_loadu_si256(vp), tv01));
                    _mm256_storeu_si256(cp, _mm256_xor_si256(_mm256_loadu_si256(cp), tc01));
                    i += 2;
                }
                if i < len {
                    let x = *vb.add(i * 2 + wo);
                    let k = (((x >> s0) & 1)
                        | (((x >> s1) & 1) << 1)
                        | (((x >> s2) & 1) << 2)
                        | (((x >> s3) & 1) << 3)) as usize;
                    _mm_storeu_si128(v128.add(i), _mm_xor_si128(_mm_loadu_si128(v128.add(i)), *tab_v.get_unchecked(k)));
                    _mm_storeu_si128(c128.add(i), _mm_xor_si128(_mm_loadu_si128(c128.add(i)), *tab_c.get_unchecked(k)));
                }
            } else {
                while i + 2 <= len {
                    let lo0 = *vb.add(i * 2);
                    let hi0 = *vb.add(i * 2 + 1);
                    let lo1 = *vb.add((i + 1) * 2);
                    let hi1 = *vb.add((i + 1) * 2 + 1);
                    let k0 = ((((if w0 == 0 { lo0 } else { hi0 }) >> s0) & 1)
                        | ((((if w1 == 0 { lo0 } else { hi0 }) >> s1) & 1) << 1)
                        | ((((if w2 == 0 { lo0 } else { hi0 }) >> s2) & 1) << 2)
                        | ((((if w3 == 0 { lo0 } else { hi0 }) >> s3) & 1) << 3))
                        as usize;
                    let k1 = ((((if w0 == 0 { lo1 } else { hi1 }) >> s0) & 1)
                        | ((((if w1 == 0 { lo1 } else { hi1 }) >> s1) & 1) << 1)
                        | ((((if w2 == 0 { lo1 } else { hi1 }) >> s2) & 1) << 2)
                        | ((((if w3 == 0 { lo1 } else { hi1 }) >> s3) & 1) << 3))
                        as usize;
                    let tv01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_v.get_unchecked(k0)),
                        *tab_v.get_unchecked(k1),
                    );
                    let tc01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(*tab_c.get_unchecked(k0)),
                        *tab_c.get_unchecked(k1),
                    );
                    let vp = vs.add(i) as *mut __m256i;
                    let cp = cs.add(i) as *mut __m256i;
                    _mm256_storeu_si256(vp, _mm256_xor_si256(_mm256_loadu_si256(vp), tv01));
                    _mm256_storeu_si256(cp, _mm256_xor_si256(_mm256_loadu_si256(cp), tc01));
                    i += 2;
                }
                if i < len {
                    let lo = *vb.add(i * 2);
                    let hi = *vb.add(i * 2 + 1);
                    let k = ((((if w0 == 0 { lo } else { hi }) >> s0) & 1)
                        | ((((if w1 == 0 { lo } else { hi }) >> s1) & 1) << 1)
                        | ((((if w2 == 0 { lo } else { hi }) >> s2) & 1) << 2)
                        | ((((if w3 == 0 { lo } else { hi }) >> s3) & 1) << 3))
                        as usize;
                    _mm_storeu_si128(v128.add(i), _mm_xor_si128(_mm_loadu_si128(v128.add(i)), *tab_v.get_unchecked(k)));
                    _mm_storeu_si128(c128.add(i), _mm_xor_si128(_mm_loadu_si128(c128.add(i)), *tab_c.get_unchecked(k)));
                }
            }
        }

        if has_avx2() {
            elim_m4ri4_128_avx2(vs, cs, len, w0, s0, w1, s1, w2, s2, w3, s3, pv, pc);
            return;
        }
        use core::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let v0 = _mm_loadu_si128((&pv[0] as *const u128) as *const __m128i);
        let v1 = _mm_loadu_si128((&pv[1] as *const u128) as *const __m128i);
        let v2 = _mm_loadu_si128((&pv[2] as *const u128) as *const __m128i);
        let v3 = _mm_loadu_si128((&pv[3] as *const u128) as *const __m128i);
        let v01 = _mm_xor_si128(v0, v1);
        let v02 = _mm_xor_si128(v0, v2);
        let v12 = _mm_xor_si128(v1, v2);
        let v012 = _mm_xor_si128(v01, v2);
        let tab_v: [__m128i; 16] = [
            zero,
            v0,
            v1,
            v01,
            v2,
            v02,
            v12,
            v012,
            v3,
            _mm_xor_si128(v3, v0),
            _mm_xor_si128(v3, v1),
            _mm_xor_si128(v3, v01),
            _mm_xor_si128(v3, v2),
            _mm_xor_si128(v3, v02),
            _mm_xor_si128(v3, v12),
            _mm_xor_si128(v3, v012),
        ];

        let c0 = _mm_loadu_si128((&pc[0] as *const u128) as *const __m128i);
        let c1 = _mm_loadu_si128((&pc[1] as *const u128) as *const __m128i);
        let c2 = _mm_loadu_si128((&pc[2] as *const u128) as *const __m128i);
        let c3 = _mm_loadu_si128((&pc[3] as *const u128) as *const __m128i);
        let c01 = _mm_xor_si128(c0, c1);
        let c02 = _mm_xor_si128(c0, c2);
        let c12 = _mm_xor_si128(c1, c2);
        let c012 = _mm_xor_si128(c01, c2);
        let tab_c: [__m128i; 16] = [
            zero,
            c0,
            c1,
            c01,
            c2,
            c02,
            c12,
            c012,
            c3,
            _mm_xor_si128(c3, c0),
            _mm_xor_si128(c3, c1),
            _mm_xor_si128(c3, c01),
            _mm_xor_si128(c3, c2),
            _mm_xor_si128(c3, c02),
            _mm_xor_si128(c3, c12),
            _mm_xor_si128(c3, c012),
        ];

        let vb = vs as *mut u64;
        let v128 = vs as *mut __m128i;
        let c128 = cs as *mut __m128i;
        let mut i = 0usize;
        if (w0 | w1 | w2 | w3) == 0 || (w0 & w1 & w2 & w3) == 1 {
            let wo = w0;
            while i + 4 <= len {
                let x0 = *vb.add(i * 2 + wo);
                let x1 = *vb.add((i + 1) * 2 + wo);
                let x2 = *vb.add((i + 2) * 2 + wo);
                let x3 = *vb.add((i + 3) * 2 + wo);
                let k0 = (((x0 >> s0) & 1)
                    | (((x0 >> s1) & 1) << 1)
                    | (((x0 >> s2) & 1) << 2)
                    | (((x0 >> s3) & 1) << 3)) as usize;
                let k1 = (((x1 >> s0) & 1)
                    | (((x1 >> s1) & 1) << 1)
                    | (((x1 >> s2) & 1) << 2)
                    | (((x1 >> s3) & 1) << 3)) as usize;
                let k2 = (((x2 >> s0) & 1)
                    | (((x2 >> s1) & 1) << 1)
                    | (((x2 >> s2) & 1) << 2)
                    | (((x2 >> s3) & 1) << 3)) as usize;
                let k3 = (((x3 >> s0) & 1)
                    | (((x3 >> s1) & 1) << 1)
                    | (((x3 >> s2) & 1) << 2)
                    | (((x3 >> s3) & 1) << 3)) as usize;
                _mm_storeu_si128(v128.add(i), _mm_xor_si128(_mm_loadu_si128(v128.add(i)), *tab_v.get_unchecked(k0)));
                _mm_storeu_si128(c128.add(i), _mm_xor_si128(_mm_loadu_si128(c128.add(i)), *tab_c.get_unchecked(k0)));
                _mm_storeu_si128(v128.add(i + 1), _mm_xor_si128(_mm_loadu_si128(v128.add(i + 1)), *tab_v.get_unchecked(k1)));
                _mm_storeu_si128(c128.add(i + 1), _mm_xor_si128(_mm_loadu_si128(c128.add(i + 1)), *tab_c.get_unchecked(k1)));
                _mm_storeu_si128(v128.add(i + 2), _mm_xor_si128(_mm_loadu_si128(v128.add(i + 2)), *tab_v.get_unchecked(k2)));
                _mm_storeu_si128(c128.add(i + 2), _mm_xor_si128(_mm_loadu_si128(c128.add(i + 2)), *tab_c.get_unchecked(k2)));
                _mm_storeu_si128(v128.add(i + 3), _mm_xor_si128(_mm_loadu_si128(v128.add(i + 3)), *tab_v.get_unchecked(k3)));
                _mm_storeu_si128(c128.add(i + 3), _mm_xor_si128(_mm_loadu_si128(c128.add(i + 3)), *tab_c.get_unchecked(k3)));
                i += 4;
            }
            while i < len {
                let x = *vb.add(i * 2 + wo);
                let k = (((x >> s0) & 1)
                    | (((x >> s1) & 1) << 1)
                    | (((x >> s2) & 1) << 2)
                    | (((x >> s3) & 1) << 3)) as usize;
                _mm_storeu_si128(v128.add(i), _mm_xor_si128(_mm_loadu_si128(v128.add(i)), *tab_v.get_unchecked(k)));
                _mm_storeu_si128(c128.add(i), _mm_xor_si128(_mm_loadu_si128(c128.add(i)), *tab_c.get_unchecked(k)));
                i += 1;
            }
        } else {
            while i + 2 <= len {
                let lo0 = *vb.add(i * 2);
                let hi0 = *vb.add(i * 2 + 1);
                let lo1 = *vb.add((i + 1) * 2);
                let hi1 = *vb.add((i + 1) * 2 + 1);
                let k0 = ((((if w0 == 0 { lo0 } else { hi0 }) >> s0) & 1)
                    | ((((if w1 == 0 { lo0 } else { hi0 }) >> s1) & 1) << 1)
                    | ((((if w2 == 0 { lo0 } else { hi0 }) >> s2) & 1) << 2)
                    | ((((if w3 == 0 { lo0 } else { hi0 }) >> s3) & 1) << 3))
                    as usize;
                let k1 = ((((if w0 == 0 { lo1 } else { hi1 }) >> s0) & 1)
                    | ((((if w1 == 0 { lo1 } else { hi1 }) >> s1) & 1) << 1)
                    | ((((if w2 == 0 { lo1 } else { hi1 }) >> s2) & 1) << 2)
                    | ((((if w3 == 0 { lo1 } else { hi1 }) >> s3) & 1) << 3))
                    as usize;
                _mm_storeu_si128(v128.add(i), _mm_xor_si128(_mm_loadu_si128(v128.add(i)), *tab_v.get_unchecked(k0)));
                _mm_storeu_si128(c128.add(i), _mm_xor_si128(_mm_loadu_si128(c128.add(i)), *tab_c.get_unchecked(k0)));
                _mm_storeu_si128(v128.add(i + 1), _mm_xor_si128(_mm_loadu_si128(v128.add(i + 1)), *tab_v.get_unchecked(k1)));
                _mm_storeu_si128(c128.add(i + 1), _mm_xor_si128(_mm_loadu_si128(c128.add(i + 1)), *tab_c.get_unchecked(k1)));
                i += 2;
            }
            if i < len {
                let lo = *vb.add(i * 2);
                let hi = *vb.add(i * 2 + 1);
                let k = ((((if w0 == 0 { lo } else { hi }) >> s0) & 1)
                    | ((((if w1 == 0 { lo } else { hi }) >> s1) & 1) << 1)
                    | ((((if w2 == 0 { lo } else { hi }) >> s2) & 1) << 2)
                    | ((((if w3 == 0 { lo } else { hi }) >> s3) & 1) << 3))
                    as usize;
                _mm_storeu_si128(v128.add(i), _mm_xor_si128(_mm_loadu_si128(v128.add(i)), *tab_v.get_unchecked(k)));
                _mm_storeu_si128(c128.add(i), _mm_xor_si128(_mm_loadu_si128(c128.add(i)), *tab_c.get_unchecked(k)));
            }
        }
        return;
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let mut tab_v = [0u128; 16];
        let mut tab_c = [0u128; 16];
        for m in 1..16usize {
            let b = m.trailing_zeros() as usize;
            let p = m & (m - 1);
            tab_v[m] = tab_v[p] ^ pv[b];
            tab_c[m] = tab_c[p] ^ pc[b];
        }
        let vb = vs as *mut u64;
        for i in 0..len {
            let vp = vb.add(i * 2);
            let a = [*vp, *vp.add(1)];
            let k = (((a[w0] >> s0) & 1)
                | (((a[w1] >> s1) & 1) << 1)
                | (((a[w2] >> s2) & 1) << 2)
                | (((a[w3] >> s3) & 1) << 3)) as usize;
            *vs.add(i) ^= tab_v[k];
            *cs.add(i) ^= tab_c[k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn elim_single64_sse2<const SHUF: i32>(rows: *mut u64, len: usize, pb: u64, pv: u64) {
    use core::arch::x86_64::*;
    let q_pv = _mm_set1_epi64x(pv as i64);
    let bmask = _mm_set1_epi64x(pb as i64);
    let zero = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 8 <= len {
        let p0 = rows.add(i) as *mut __m128i;
        let p1 = rows.add(i + 2) as *mut __m128i;
        let p2 = rows.add(i + 4) as *mut __m128i;
        let p3 = rows.add(i + 6) as *mut __m128i;
        let r0 = _mm_loadu_si128(p0);
        let r1 = _mm_loadu_si128(p1);
        let r2 = _mm_loadu_si128(p2);
        let r3 = _mm_loadu_si128(p3);
        let eq0 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r0, bmask), zero));
        let eq1 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r1, bmask), zero));
        let eq2 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r2, bmask), zero));
        let eq3 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r3, bmask), zero));
        _mm_storeu_si128(p0, _mm_xor_si128(r0, _mm_andnot_si128(eq0, q_pv)));
        _mm_storeu_si128(p1, _mm_xor_si128(r1, _mm_andnot_si128(eq1, q_pv)));
        _mm_storeu_si128(p2, _mm_xor_si128(r2, _mm_andnot_si128(eq2, q_pv)));
        _mm_storeu_si128(p3, _mm_xor_si128(r3, _mm_andnot_si128(eq3, q_pv)));
        i += 8;
    }
    while i + 2 <= len {
        let p = rows.add(i) as *mut __m128i;
        let r = _mm_loadu_si128(p);
        let eq = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(r, bmask), zero));
        _mm_storeu_si128(p, _mm_xor_si128(r, _mm_andnot_si128(eq, q_pv)));
        i += 2;
    }
    if i < len {
        let v = *rows.add(i);
        *rows.add(i) = v ^ (pv & 0u64.wrapping_sub(u64::from((v & pb) != 0)));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn elim_single64_avx2(rows: *mut u64, len: usize, pb: u64, pv: u64) {
    use core::arch::x86_64::*;
    let y_pv = _mm256_set1_epi64x(pv as i64);
    let y_bm = _mm256_set1_epi64x(pb as i64);
    let y_zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= len {
        let p0 = rows.add(i) as *mut __m256i;
        let p1 = rows.add(i + 4) as *mut __m256i;
        let p2 = rows.add(i + 8) as *mut __m256i;
        let p3 = rows.add(i + 12) as *mut __m256i;
        let r0 = _mm256_loadu_si256(p0);
        let r1 = _mm256_loadu_si256(p1);
        let r2 = _mm256_loadu_si256(p2);
        let r3 = _mm256_loadu_si256(p3);
        let eq0 = _mm256_cmpeq_epi64(_mm256_and_si256(r0, y_bm), y_zero);
        let eq1 = _mm256_cmpeq_epi64(_mm256_and_si256(r1, y_bm), y_zero);
        let eq2 = _mm256_cmpeq_epi64(_mm256_and_si256(r2, y_bm), y_zero);
        let eq3 = _mm256_cmpeq_epi64(_mm256_and_si256(r3, y_bm), y_zero);
        _mm256_storeu_si256(p0, _mm256_xor_si256(r0, _mm256_andnot_si256(eq0, y_pv)));
        _mm256_storeu_si256(p1, _mm256_xor_si256(r1, _mm256_andnot_si256(eq1, y_pv)));
        _mm256_storeu_si256(p2, _mm256_xor_si256(r2, _mm256_andnot_si256(eq2, y_pv)));
        _mm256_storeu_si256(p3, _mm256_xor_si256(r3, _mm256_andnot_si256(eq3, y_pv)));
        i += 16;
    }
    while i + 4 <= len {
        let p = rows.add(i) as *mut __m256i;
        let r = _mm256_loadu_si256(p);
        let eq = _mm256_cmpeq_epi64(_mm256_and_si256(r, y_bm), y_zero);
        _mm256_storeu_si256(p, _mm256_xor_si256(r, _mm256_andnot_si256(eq, y_pv)));
        i += 4;
    }
    while i < len {
        let v = *rows.add(i);
        *rows.add(i) = v ^ (pv & 0u64.wrapping_sub(u64::from((v & pb) != 0)));
        i += 1;
    }
}

/// Branchless 2-wide NEON / SSE2 / 4-wide AVX2 / portable elimination of `bit` using `pv` across `rows[0..len]` (`u64`).
#[inline(always)]
unsafe fn elim_single64(rows: *mut u64, len: usize, bit: usize, pv: u64) {
    let pb = 1u64 << bit;
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let q_pv = vdupq_n_u64(pv);
        let bmask = vdupq_n_u64(pb);
        let mut i = 0usize;
        while i + 8 <= len {
            let p0 = rows.add(i);
            let p1 = rows.add(i + 2);
            let p2 = rows.add(i + 4);
            let p3 = rows.add(i + 6);
            let r0 = vld1q_u64(p0);
            let r1 = vld1q_u64(p1);
            let r2 = vld1q_u64(p2);
            let r3 = vld1q_u64(p3);
            vst1q_u64(p0, veorq_u64(r0, vandq_u64(q_pv, vtstq_u64(r0, bmask))));
            vst1q_u64(p1, veorq_u64(r1, vandq_u64(q_pv, vtstq_u64(r1, bmask))));
            vst1q_u64(p2, veorq_u64(r2, vandq_u64(q_pv, vtstq_u64(r2, bmask))));
            vst1q_u64(p3, veorq_u64(r3, vandq_u64(q_pv, vtstq_u64(r3, bmask))));
            i += 8;
        }
        while i + 2 <= len {
            let p = rows.add(i);
            let r = vld1q_u64(p);
            vst1q_u64(p, veorq_u64(r, vandq_u64(q_pv, vtstq_u64(r, bmask))));
            i += 2;
        }
        if i < len {
            let v = *rows.add(i);
            *rows.add(i) = v ^ (pv & 0u64.wrapping_sub(u64::from((v & pb) != 0)));
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            elim_single64_avx2(rows, len, pb, pv);
        } else if bit < 32 {
            elim_single64_sse2::<0xA0>(rows, len, pb, pv);
        } else {
            elim_single64_sse2::<0xF5>(rows, len, pb, pv);
        }
        return;
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        for i in 0..len {
            let v = *rows.add(i);
            *rows.add(i) = v ^ (pv & 0u64.wrapping_sub(u64::from((v & pb) != 0)));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn elim_pair64_sse2<const SHUF: i32>(
    vs: *mut u64,
    cs: *mut u64,
    len: usize,
    pb: u64,
    tv: u64,
    tc: u64,
) {
    use core::arch::x86_64::*;
    let q_tv = _mm_set1_epi64x(tv as i64);
    let q_tc = _mm_set1_epi64x(tc as i64);
    let bmask = _mm_set1_epi64x(pb as i64);
    let zero = _mm_setzero_si128();
    let mut i = 0usize;
    while i + 8 <= len {
        let vp0 = vs.add(i) as *mut __m128i;
        let vp1 = vs.add(i + 2) as *mut __m128i;
        let vp2 = vs.add(i + 4) as *mut __m128i;
        let vp3 = vs.add(i + 6) as *mut __m128i;
        let cp0 = cs.add(i) as *mut __m128i;
        let cp1 = cs.add(i + 2) as *mut __m128i;
        let cp2 = cs.add(i + 4) as *mut __m128i;
        let cp3 = cs.add(i + 6) as *mut __m128i;
        let v0 = _mm_loadu_si128(vp0);
        let v1 = _mm_loadu_si128(vp1);
        let v2 = _mm_loadu_si128(vp2);
        let v3 = _mm_loadu_si128(vp3);
        let c0 = _mm_loadu_si128(cp0);
        let c1 = _mm_loadu_si128(cp1);
        let c2 = _mm_loadu_si128(cp2);
        let c3 = _mm_loadu_si128(cp3);
        let eq0 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v0, bmask), zero));
        let eq1 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v1, bmask), zero));
        let eq2 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v2, bmask), zero));
        let eq3 = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v3, bmask), zero));
        _mm_storeu_si128(vp0, _mm_xor_si128(v0, _mm_andnot_si128(eq0, q_tv)));
        _mm_storeu_si128(vp1, _mm_xor_si128(v1, _mm_andnot_si128(eq1, q_tv)));
        _mm_storeu_si128(vp2, _mm_xor_si128(v2, _mm_andnot_si128(eq2, q_tv)));
        _mm_storeu_si128(vp3, _mm_xor_si128(v3, _mm_andnot_si128(eq3, q_tv)));
        _mm_storeu_si128(cp0, _mm_xor_si128(c0, _mm_andnot_si128(eq0, q_tc)));
        _mm_storeu_si128(cp1, _mm_xor_si128(c1, _mm_andnot_si128(eq1, q_tc)));
        _mm_storeu_si128(cp2, _mm_xor_si128(c2, _mm_andnot_si128(eq2, q_tc)));
        _mm_storeu_si128(cp3, _mm_xor_si128(c3, _mm_andnot_si128(eq3, q_tc)));
        i += 8;
    }
    while i + 2 <= len {
        let vp = vs.add(i) as *mut __m128i;
        let cp = cs.add(i) as *mut __m128i;
        let v = _mm_loadu_si128(vp);
        let c = _mm_loadu_si128(cp);
        let eq = _mm_shuffle_epi32::<SHUF>(_mm_cmpeq_epi32(_mm_and_si128(v, bmask), zero));
        _mm_storeu_si128(vp, _mm_xor_si128(v, _mm_andnot_si128(eq, q_tv)));
        _mm_storeu_si128(cp, _mm_xor_si128(c, _mm_andnot_si128(eq, q_tc)));
        i += 2;
    }
    if i < len {
        let v = *vs.add(i);
        let m = 0u64.wrapping_sub(u64::from((v & pb) != 0));
        *vs.add(i) = v ^ (tv & m);
        *cs.add(i) ^= tc & m;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn elim_pair64_avx2(vs: *mut u64, cs: *mut u64, len: usize, pb: u64, tv: u64, tc: u64) {
    use core::arch::x86_64::*;
    let y_tv = _mm256_set1_epi64x(tv as i64);
    let y_tc = _mm256_set1_epi64x(tc as i64);
    let y_bm = _mm256_set1_epi64x(pb as i64);
    let y_zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 16 <= len {
        let vp0 = vs.add(i) as *mut __m256i;
        let vp1 = vs.add(i + 4) as *mut __m256i;
        let vp2 = vs.add(i + 8) as *mut __m256i;
        let vp3 = vs.add(i + 12) as *mut __m256i;
        let cp0 = cs.add(i) as *mut __m256i;
        let cp1 = cs.add(i + 4) as *mut __m256i;
        let cp2 = cs.add(i + 8) as *mut __m256i;
        let cp3 = cs.add(i + 12) as *mut __m256i;
        let v0 = _mm256_loadu_si256(vp0);
        let v1 = _mm256_loadu_si256(vp1);
        let v2 = _mm256_loadu_si256(vp2);
        let v3 = _mm256_loadu_si256(vp3);
        let c0 = _mm256_loadu_si256(cp0);
        let c1 = _mm256_loadu_si256(cp1);
        let c2 = _mm256_loadu_si256(cp2);
        let c3 = _mm256_loadu_si256(cp3);
        let eq0 = _mm256_cmpeq_epi64(_mm256_and_si256(v0, y_bm), y_zero);
        let eq1 = _mm256_cmpeq_epi64(_mm256_and_si256(v1, y_bm), y_zero);
        let eq2 = _mm256_cmpeq_epi64(_mm256_and_si256(v2, y_bm), y_zero);
        let eq3 = _mm256_cmpeq_epi64(_mm256_and_si256(v3, y_bm), y_zero);
        _mm256_storeu_si256(vp0, _mm256_xor_si256(v0, _mm256_andnot_si256(eq0, y_tv)));
        _mm256_storeu_si256(vp1, _mm256_xor_si256(v1, _mm256_andnot_si256(eq1, y_tv)));
        _mm256_storeu_si256(vp2, _mm256_xor_si256(v2, _mm256_andnot_si256(eq2, y_tv)));
        _mm256_storeu_si256(vp3, _mm256_xor_si256(v3, _mm256_andnot_si256(eq3, y_tv)));
        _mm256_storeu_si256(cp0, _mm256_xor_si256(c0, _mm256_andnot_si256(eq0, y_tc)));
        _mm256_storeu_si256(cp1, _mm256_xor_si256(c1, _mm256_andnot_si256(eq1, y_tc)));
        _mm256_storeu_si256(cp2, _mm256_xor_si256(c2, _mm256_andnot_si256(eq2, y_tc)));
        _mm256_storeu_si256(cp3, _mm256_xor_si256(c3, _mm256_andnot_si256(eq3, y_tc)));
        i += 16;
    }
    while i + 4 <= len {
        let vp = vs.add(i) as *mut __m256i;
        let cp = cs.add(i) as *mut __m256i;
        let v = _mm256_loadu_si256(vp);
        let c = _mm256_loadu_si256(cp);
        let eq = _mm256_cmpeq_epi64(_mm256_and_si256(v, y_bm), y_zero);
        _mm256_storeu_si256(vp, _mm256_xor_si256(v, _mm256_andnot_si256(eq, y_tv)));
        _mm256_storeu_si256(cp, _mm256_xor_si256(c, _mm256_andnot_si256(eq, y_tc)));
        i += 4;
    }
    while i < len {
        let v = *vs.add(i);
        let m = 0u64.wrapping_sub(u64::from((v & pb) != 0));
        *vs.add(i) = v ^ (tv & m);
        *cs.add(i) ^= tc & m;
        i += 1;
    }
}

/// Branchless 2-wide NEON / SSE2 / 4-wide AVX2 / portable paired elimination of `bit` across `vs[0..len]` and `cs[0..len]` (`u64`).
#[inline(always)]
unsafe fn elim_pair64(vs: *mut u64, cs: *mut u64, len: usize, bit: usize, tv: u64, tc: u64) {
    let pb = 1u64 << bit;
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let q_tv = vdupq_n_u64(tv);
        let q_tc = vdupq_n_u64(tc);
        let bmask = vdupq_n_u64(pb);
        let mut i = 0usize;
        while i + 8 <= len {
            let vp0 = vs.add(i);
            let vp1 = vs.add(i + 2);
            let vp2 = vs.add(i + 4);
            let vp3 = vs.add(i + 6);
            let cp0 = cs.add(i);
            let cp1 = cs.add(i + 2);
            let cp2 = cs.add(i + 4);
            let cp3 = cs.add(i + 6);
            let v0 = vld1q_u64(vp0);
            let v1 = vld1q_u64(vp1);
            let v2 = vld1q_u64(vp2);
            let v3 = vld1q_u64(vp3);
            let c0 = vld1q_u64(cp0);
            let c1 = vld1q_u64(cp1);
            let c2 = vld1q_u64(cp2);
            let c3 = vld1q_u64(cp3);
            let m0 = vtstq_u64(v0, bmask);
            let m1 = vtstq_u64(v1, bmask);
            let m2 = vtstq_u64(v2, bmask);
            let m3 = vtstq_u64(v3, bmask);
            vst1q_u64(vp0, veorq_u64(v0, vandq_u64(q_tv, m0)));
            vst1q_u64(vp1, veorq_u64(v1, vandq_u64(q_tv, m1)));
            vst1q_u64(vp2, veorq_u64(v2, vandq_u64(q_tv, m2)));
            vst1q_u64(vp3, veorq_u64(v3, vandq_u64(q_tv, m3)));
            vst1q_u64(cp0, veorq_u64(c0, vandq_u64(q_tc, m0)));
            vst1q_u64(cp1, veorq_u64(c1, vandq_u64(q_tc, m1)));
            vst1q_u64(cp2, veorq_u64(c2, vandq_u64(q_tc, m2)));
            vst1q_u64(cp3, veorq_u64(c3, vandq_u64(q_tc, m3)));
            i += 8;
        }
        while i + 2 <= len {
            let vp = vs.add(i);
            let cp = cs.add(i);
            let v = vld1q_u64(vp);
            let c = vld1q_u64(cp);
            let m = vtstq_u64(v, bmask);
            vst1q_u64(vp, veorq_u64(v, vandq_u64(q_tv, m)));
            vst1q_u64(cp, veorq_u64(c, vandq_u64(q_tc, m)));
            i += 2;
        }
        if i < len {
            let v = *vs.add(i);
            let m = 0u64.wrapping_sub(u64::from((v & pb) != 0));
            *vs.add(i) = v ^ (tv & m);
            *cs.add(i) ^= tc & m;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            elim_pair64_avx2(vs, cs, len, pb, tv, tc);
        } else if bit < 32 {
            elim_pair64_sse2::<0xA0>(vs, cs, len, pb, tv, tc);
        } else {
            elim_pair64_sse2::<0xF5>(vs, cs, len, pb, tv, tc);
        }
        return;
    }
    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        for i in 0..len {
            let v = *vs.add(i);
            let m = 0u64.wrapping_sub(u64::from((v & pb) != 0));
            *vs.add(i) = v ^ (tv & m);
            *cs.add(i) ^= tc & m;
        }
    }
}

/// Native `u64` fully reduced RREF (pivot = highest bit), compacted to `rows[0..k]`.
/// Uses `seen_mask` to skip back-reduction when no earlier row contains `pu`, and 2-wide NEON otherwise.
#[inline]
pub fn rref_high64(rows: &mut [u64], n: usize, pidx: &mut [i32; 64]) -> (usize, u64) {
    assert!(rows.len() >= n, "rref_high64: rows too short");
    let mut pm = 0u64;
    let mut seen_mask = 0u64;
    let mut k = 0usize;
    let base = rows.as_mut_ptr();
    unsafe {
        for j in 0..n {
            let mut vj = *base.add(j);
            let mut y = vj & pm;
            while y != 0 {
                let bit = y.trailing_zeros() as usize;
                y &= y - 1;
                vj ^= *base.add(*pidx.get_unchecked(bit) as usize);
            }
            if vj == 0 {
                continue;
            }
            let pu = 63 - vj.leading_zeros() as usize;
            let pb = 1u64 << pu;
            if k > 0 && (seen_mask & pb) != 0 {
                elim_single64(base, k, pu, vj);
            }
            *base.add(k) = vj;
            *pidx.get_unchecked_mut(pu) = k as i32;
            pm |= pb;
            seen_mask |= vj;
            k += 1;
        }
    }
    (k, pm)
}

/// Right-looking 2-wide NEON `u64` graph-state kernel + W-phase solver (`law_kernel1` fast path).
/// Skips zero columns, skips zero-hit pivots via `suf_or | piv_or`, and emits `ker_tc[..nker_nz]`
/// directly (no `kt[64]` scatter). Returns `(npv, npv_d, nker_nz, omega)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn law_kernel1_rl(
    col: &[u64],
    r_dim: usize,
    split: usize,
    d1: u64,
    lin: u64,
    ker_tc: &mut [u64; 64],
    depj_nz: &mut [i32; 64],
    pcol: &mut [i32; 64],
) -> (usize, usize, usize, u64) {
    assert!(r_dim <= 64 && col.len() >= r_dim, "law_kernel1_rl: bad r_dim/col");
    let mut vs_buf = std::mem::MaybeUninit::<[u64; 64]>::uninit();
    let mut cs_buf = std::mem::MaybeUninit::<[u64; 64]>::uninit();
    let mut js_buf = std::mem::MaybeUninit::<[i32; 64]>::uninit();
    let mut suf_buf = std::mem::MaybeUninit::<[u64; 65]>::uninit();
    let vs_p = vs_buf.as_mut_ptr() as *mut u64;
    let cs_p = cs_buf.as_mut_ptr() as *mut u64;
    let js_p = js_buf.as_mut_ptr() as *mut i32;
    let suf_p = suf_buf.as_mut_ptr() as *mut u64;

    let d1_xor_lin = d1 ^ lin;
    let mut omega = 0u64;
    let mut nc = 0usize;
    let mut nc_d = 0usize;

    unsafe {
        let col_p = col.as_ptr();
        for j in 0..r_dim {
            if j == split {
                nc_d = nc;
            }
            let v = *col_p.add(j);
            if v == 0 {
                if ((d1_xor_lin >> j) & 1) != 0 {
                    omega |= 1u64 << j;
                }
            } else {
                *vs_p.add(nc) = v;
                *cs_p.add(nc) = 1u64 << j;
                *js_p.add(nc) = j as i32;
                nc += 1;
            }
        }
        if split >= r_dim {
            nc_d = nc;
        }

        let mut s_or = 0u64;
        *suf_p.add(nc) = 0;
        let mut i = nc;
        while i > 0 {
            i -= 1;
            s_or |= *vs_p.add(i);
            *suf_p.add(i) = s_or;
        }

        let mut npv = 0usize;
        let mut npv_d = 0usize;
        let mut nker_nz = 0usize;
        let mut piv_or = 0u64;
        let ker_tc_p = ker_tc.as_mut_ptr();
        let depj_p = depj_nz.as_mut_ptr();
        let pcol_p = pcol.as_mut_ptr();

        for idx in 0..nc {
            if idx == nc_d {
                npv_d = npv;
            }
            let tv = *vs_p.add(idx);
            let tc = *cs_p.add(idx);
            let j = *js_p.add(idx) as usize;
            if tv != 0 {
                *pcol_p.add(npv) = j as i32;
                npv += 1;
                let rem = nc - (idx + 1);
                if rem != 0 {
                    let bit = tv.trailing_zeros() as usize;
                    if (((*suf_p.add(idx + 1) | piv_or) >> bit) & 1) != 0 {
                        elim_pair64(vs_p.add(idx + 1), cs_p.add(idx + 1), rem, bit, tv, tc);
                        piv_or |= tv;
                    }
                }
            } else {
                *ker_tc_p.add(nker_nz) = tc;
                *depj_p.add(nker_nz) = j as i32;
                // Mod-4 carry-save sum of col[i] over i in tc: since XOR_{i in tc} col[i] == 0,
                // s0 == 0 at loop end and s1[b] == (count_b / 2) mod 2, so
                // ((sum_{i in tc} popcnt(col[i] & tc)) / 2) mod 2 == popcnt(s1 & tc) mod 2.
                let mut s0 = 0u64;
                let mut s1 = 0u64;
                let mut y = tc;
                while y != 0 {
                    let v = *col_p.add(y.trailing_zeros() as usize);
                    y &= y - 1;
                    s1 ^= s0 & v;
                    s0 ^= v;
                }
                debug_assert_eq!(s0, 0);
                if (((s1 ^ d1_xor_lin) & tc).count_ones() & 1) != 0 {
                    omega |= 1u64 << j;
                }
                nker_nz += 1;
            }
        }
        if nc_d == nc {
            npv_d = npv;
        }
        (npv, npv_d, nker_nz, omega)
    }
}

/// Branchless 2-wide NEON Pass 1 (`active_kv64` + `d1/lin/zhi`) and Pass 2 (4-accumulator L1
/// gather over CSR `S_j`, iterating strictly over set bits of `u_mask`) for `cw == 0` (`post_fast`).
/// Returns `(d1, lin, zhi)`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn build_g64_gather(
    wa: usize,
    r_dim: usize,
    tc_eq_kg: bool,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    akv: *mut u64,
    tc_p: *const u64,
    kg_p: *const u64,
    bb_p: *const u64,
    sj_off: *const u32,
    sj_ax: *const u16,
    col_p: *mut u64,
) -> (u64, u64, u64) {
    if tc_eq_kg {
        build_g64_gather_inner::<true>(
            wa, r_dim, plo, phi, pdirty, akv, tc_p, kg_p, bb_p, sj_off, sj_ax, col_p,
        )
    } else {
        build_g64_gather_inner::<false>(
            wa, r_dim, plo, phi, pdirty, akv, tc_p, kg_p, bb_p, sj_off, sj_ax, col_p,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn build_g64_gather_inner<const TC_EQ_KG: bool>(
    wa: usize,
    r_dim: usize,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    akv: *mut u64,
    tc_p: *const u64,
    kg_p: *const u64,
    bb_p: *const u64,
    sj_off: *const u32,
    sj_ax: *const u16,
    col_p: *mut u64,
) -> (u64, u64, u64) {
    let mut di = 0usize;
    while di * 64 < wa {
        *pdirty.add(di) = 0;
        di += 1;
    }
    let mut lin = 0u64;

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let b01_arr = [1u64, 2u64];
        let b23_arr = [4u64, 8u64];
        let b01 = vld1q_u64(b01_arr.as_ptr());
        let b23 = vld1q_u64(b23_arr.as_ptr());
        let zero = vdupq_n_u64(0);
        let mut d0_a = zero;
        let mut d1_a = zero;
        let mut d0_b = zero;
        let mut d1_b = zero;
        let mut u_a = zero;
        let mut u_b = zero;
        let mut z_a = zero;
        let mut z_b = zero;

        for w in 0..wa {
            let lo_w = *plo.add(w);
            let hi_w = *phi.add(w);
            *plo.add(w) = 0;
            *phi.add(w) = 0;
            let base = w * 64;
            if lo_w == 0 {
                std::ptr::write_bytes(akv.add(base), 0, 64);
                let mut hw = hi_w;
                while hw != 0 {
                    let a = base + hw.trailing_zeros() as usize;
                    hw &= hw - 1;
                    z_a = veorq_u64(z_a, vcombine_u64(vdup_n_u64(*tc_p.add(a)), vdup_n_u64(0)));
                }
                continue;
            }
            let mut bw = lo_w & *bb_p.add(w);
            while bw != 0 {
                lin ^= *tc_p.add(base + bw.trailing_zeros() as usize);
                bw &= bw - 1;
            }
            let mut lw = lo_w;
            let mut hw = hi_w;
            let mut tp = tc_p.add(base);
            let mut ap = akv.add(base);
            if TC_EQ_KG {
                for _ in 0..16 {
                    let v_lw = vdupq_n_u64(lw);
                    lw >>= 4;
                    let m01 = vtstq_u64(v_lw, b01);
                    let m23 = vtstq_u64(v_lw, b23);

                    let v_hw = vdupq_n_u64(hw);
                    hw >>= 4;
                    let h01 = vtstq_u64(v_hw, b01);
                    let h23 = vtstq_u64(v_hw, b23);

                    let g01 = vld1q_u64(tp);
                    let g23 = vld1q_u64(tp.add(2));
                    tp = tp.add(4);

                    let a01 = vandq_u64(g01, m01);
                    let a23 = vandq_u64(g23, m23);
                    vst1q_u64(ap, a01);
                    vst1q_u64(ap.add(2), a23);
                    ap = ap.add(4);

                    d1_a = veorq_u64(d1_a, vandq_u64(d0_a, a01));
                    d0_a = veorq_u64(d0_a, a01);
                    d1_b = veorq_u64(d1_b, vandq_u64(d0_b, a23));
                    d0_b = veorq_u64(d0_b, a23);

                    u_a = vorrq_u64(u_a, a01);
                    u_b = vorrq_u64(u_b, a23);
                    z_a = veorq_u64(z_a, vandq_u64(g01, h01));
                    z_b = veorq_u64(z_b, vandq_u64(g23, h23));
                }
            } else {
                let mut kp = kg_p.add(base);
                for _ in 0..16 {
                    let v_lw = vdupq_n_u64(lw);
                    lw >>= 4;
                    let m01 = vtstq_u64(v_lw, b01);
                    let m23 = vtstq_u64(v_lw, b23);

                    let v_hw = vdupq_n_u64(hw);
                    hw >>= 4;
                    let h01 = vtstq_u64(v_hw, b01);
                    let h23 = vtstq_u64(v_hw, b23);

                    let g01 = vld1q_u64(tp);
                    let g23 = vld1q_u64(tp.add(2));
                    tp = tp.add(4);

                    let a01 = vandq_u64(g01, m01);
                    let a23 = vandq_u64(g23, m23);
                    vst1q_u64(ap, vandq_u64(vld1q_u64(kp), m01));
                    vst1q_u64(ap.add(2), vandq_u64(vld1q_u64(kp.add(2)), m23));
                    kp = kp.add(4);
                    ap = ap.add(4);

                    d1_a = veorq_u64(d1_a, vandq_u64(d0_a, a01));
                    d0_a = veorq_u64(d0_a, a01);
                    d1_b = veorq_u64(d1_b, vandq_u64(d0_b, a23));
                    d0_b = veorq_u64(d0_b, a23);

                    u_a = vorrq_u64(u_a, a01);
                    u_b = vorrq_u64(u_b, a23);
                    z_a = veorq_u64(z_a, vandq_u64(g01, h01));
                    z_b = veorq_u64(z_b, vandq_u64(g23, h23));
                }
            }
        }
        // Combine 4 lanes (d0_a[0], d0_a[1], d0_b[0], d0_b[1]) mod 4:
        let s0_ab = veorq_u64(d0_a, d0_b);
        let s1_ab = veorq_u64(veorq_u64(d1_a, d1_b), vandq_u64(d0_a, d0_b));
        let s0_0 = vgetq_lane_u64::<0>(s0_ab);
        let s0_1 = vgetq_lane_u64::<1>(s0_ab);
        let s1_0 = vgetq_lane_u64::<0>(s1_ab);
        let s1_1 = vgetq_lane_u64::<1>(s1_ab);
        let d1 = s1_0 ^ s1_1 ^ (s0_0 & s0_1);

        let u_ab = vorrq_u64(u_a, u_b);
        let u_mask = vgetq_lane_u64::<0>(u_ab) | vgetq_lane_u64::<1>(u_ab);
        let z_ab = veorq_u64(z_a, z_b);
        let zhi = vgetq_lane_u64::<0>(z_ab) ^ vgetq_lane_u64::<1>(z_ab);

        for j in 0..r_dim {
            if ((u_mask >> j) & 1) == 0 {
                *col_p.add(j) = 0;
                continue;
            }
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut acc0 = 0u64;
            let mut acc1 = 0u64;
            let mut acc2 = 0u64;
            let mut acc3 = 0u64;
            while k + 4 <= end {
                acc0 ^= *akv.add(*sj_ax.add(k) as usize);
                acc1 ^= *akv.add(*sj_ax.add(k + 1) as usize);
                acc2 ^= *akv.add(*sj_ax.add(k + 2) as usize);
                acc3 ^= *akv.add(*sj_ax.add(k + 3) as usize);
                k += 4;
            }
            let mut acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
            while k < end {
                acc ^= *akv.add(*sj_ax.add(k) as usize);
                k += 1;
            }
            *col_p.add(j) = acc;
        }
        return (d1, lin, zhi);
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn pass1_avx2<const TC_EQ_KG: bool>(
            wa: usize,
            plo: *mut u64,
            phi: *mut u64,
            akv: *mut u64,
            tc_p: *const u64,
            kg_p: *const u64,
            bb_p: *const u64,
        ) -> (u64, u64, u64, u64) {
            use core::arch::x86_64::*;
            let b0123 = _mm256_set_epi64x(8, 4, 2, 1);
            let zero = _mm256_setzero_si256();
            let mut d0_v = zero;
            let mut d1_v = zero;
            let mut u_v = zero;
            let mut z_v = zero;
            let mut lin = 0u64;
            let mut zhi_extra = 0u64;
            for w in 0..wa {
                let lo_w = *plo.add(w);
                let hi_w = *phi.add(w);
                *plo.add(w) = 0;
                *phi.add(w) = 0;
                let base = w * 64;
                if lo_w == 0 {
                    std::ptr::write_bytes(akv.add(base), 0, 64);
                    let mut hw = hi_w;
                    while hw != 0 {
                        zhi_extra ^= *tc_p.add(base + hw.trailing_zeros() as usize);
                        hw &= hw - 1;
                    }
                    continue;
                }
                let mut bw = lo_w & *bb_p.add(w);
                while bw != 0 {
                    lin ^= *tc_p.add(base + bw.trailing_zeros() as usize);
                    bw &= bw - 1;
                }
                let mut lw = lo_w;
                let mut hw = hi_w;
                let mut tp = tc_p.add(base);
                let mut ap = akv.add(base);
                if TC_EQ_KG {
                    for _ in 0..16 {
                        let eq_l = _mm256_cmpeq_epi64(
                            _mm256_and_si256(_mm256_set1_epi64x(lw as i64), b0123),
                            zero,
                        );
                        lw >>= 4;
                        let eq_h = _mm256_cmpeq_epi64(
                            _mm256_and_si256(_mm256_set1_epi64x(hw as i64), b0123),
                            zero,
                        );
                        hw >>= 4;
                        let g = _mm256_loadu_si256(tp as *const __m256i);
                        tp = tp.add(4);
                        let a = _mm256_andnot_si256(eq_l, g);
                        _mm256_storeu_si256(ap as *mut __m256i, a);
                        ap = ap.add(4);
                        d1_v = _mm256_xor_si256(d1_v, _mm256_and_si256(d0_v, a));
                        d0_v = _mm256_xor_si256(d0_v, a);
                        u_v = _mm256_or_si256(u_v, a);
                        z_v = _mm256_xor_si256(z_v, _mm256_andnot_si256(eq_h, g));
                    }
                } else {
                    let mut kp = kg_p.add(base);
                    for _ in 0..16 {
                        let eq_l = _mm256_cmpeq_epi64(
                            _mm256_and_si256(_mm256_set1_epi64x(lw as i64), b0123),
                            zero,
                        );
                        lw >>= 4;
                        let eq_h = _mm256_cmpeq_epi64(
                            _mm256_and_si256(_mm256_set1_epi64x(hw as i64), b0123),
                            zero,
                        );
                        hw >>= 4;
                        let g = _mm256_loadu_si256(tp as *const __m256i);
                        let k = _mm256_loadu_si256(kp as *const __m256i);
                        tp = tp.add(4);
                        kp = kp.add(4);
                        let a = _mm256_andnot_si256(eq_l, g);
                        _mm256_storeu_si256(ap as *mut __m256i, _mm256_andnot_si256(eq_l, k));
                        ap = ap.add(4);
                        d1_v = _mm256_xor_si256(d1_v, _mm256_and_si256(d0_v, a));
                        d0_v = _mm256_xor_si256(d0_v, a);
                        u_v = _mm256_or_si256(u_v, a);
                        z_v = _mm256_xor_si256(z_v, _mm256_andnot_si256(eq_h, g));
                    }
                }
            }
            let d0_lo = _mm256_castsi256_si128(d0_v);
            let d0_hi = _mm256_extracti128_si256::<1>(d0_v);
            let d1_lo = _mm256_castsi256_si128(d1_v);
            let d1_hi = _mm256_extracti128_si256::<1>(d1_v);
            let s0_ab = _mm_xor_si128(d0_lo, d0_hi);
            let s1_ab = _mm_xor_si128(_mm_xor_si128(d1_lo, d1_hi), _mm_and_si128(d0_lo, d0_hi));
            let s0_0 = _mm_cvtsi128_si64(s0_ab) as u64;
            let s0_1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(s0_ab, s0_ab)) as u64;
            let s1_0 = _mm_cvtsi128_si64(s1_ab) as u64;
            let s1_1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(s1_ab, s1_ab)) as u64;
            let d1 = s1_0 ^ s1_1 ^ (s0_0 & s0_1);
            let u_ab = _mm_or_si128(_mm256_castsi256_si128(u_v), _mm256_extracti128_si256::<1>(u_v));
            let u_mask = (_mm_cvtsi128_si64(u_ab) as u64)
                | (_mm_cvtsi128_si64(_mm_unpackhi_epi64(u_ab, u_ab)) as u64);
            let z_ab = _mm_xor_si128(_mm256_castsi256_si128(z_v), _mm256_extracti128_si256::<1>(z_v));
            let zhi = zhi_extra
                ^ (_mm_cvtsi128_si64(z_ab) as u64)
                ^ (_mm_cvtsi128_si64(_mm_unpackhi_epi64(z_ab, z_ab)) as u64);
            (d1, lin, u_mask, zhi)
        }

        let (d1, lin_out, u_mask, zhi) = if has_avx2() {
            pass1_avx2::<TC_EQ_KG>(wa, plo, phi, akv, tc_p, kg_p, bb_p)
        } else {
            use core::arch::x86_64::*;
            let b01 = _mm_set_epi64x(2, 1);
            let b23 = _mm_set_epi64x(8, 4);
            let zero = _mm_setzero_si128();
            let mut d0_a = zero;
            let mut d1_a = zero;
            let mut d0_b = zero;
            let mut d1_b = zero;
            let mut u_a = zero;
            let mut u_b = zero;
            let mut z_a = zero;
            let mut z_b = zero;
            let mut zhi_extra = 0u64;
            for w in 0..wa {
                let lo_w = *plo.add(w);
                let hi_w = *phi.add(w);
                *plo.add(w) = 0;
                *phi.add(w) = 0;
                let base = w * 64;
                if lo_w == 0 {
                    std::ptr::write_bytes(akv.add(base), 0, 64);
                    let mut hw = hi_w;
                    while hw != 0 {
                        zhi_extra ^= *tc_p.add(base + hw.trailing_zeros() as usize);
                        hw &= hw - 1;
                    }
                    continue;
                }
                let mut bw = lo_w & *bb_p.add(w);
                while bw != 0 {
                    lin ^= *tc_p.add(base + bw.trailing_zeros() as usize);
                    bw &= bw - 1;
                }
                let mut lw = lo_w;
                let mut hw = hi_w;
                let mut tp = tc_p.add(base);
                let mut ap = akv.add(base);
                if TC_EQ_KG {
                    for _ in 0..16 {
                        let v_lw = _mm_set1_epi64x(lw as i64);
                        lw >>= 4;
                        let eq01 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_lw, b01), zero));
                        let eq23 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_lw, b23), zero));
                        let v_hw = _mm_set1_epi64x(hw as i64);
                        hw >>= 4;
                        let heq01 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_hw, b01), zero));
                        let heq23 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_hw, b23), zero));
                        let g01 = _mm_loadu_si128(tp as *const __m128i);
                        let g23 = _mm_loadu_si128(tp.add(2) as *const __m128i);
                        tp = tp.add(4);
                        let a01 = _mm_andnot_si128(eq01, g01);
                        let a23 = _mm_andnot_si128(eq23, g23);
                        _mm_storeu_si128(ap as *mut __m128i, a01);
                        _mm_storeu_si128(ap.add(2) as *mut __m128i, a23);
                        ap = ap.add(4);
                        d1_a = _mm_xor_si128(d1_a, _mm_and_si128(d0_a, a01));
                        d0_a = _mm_xor_si128(d0_a, a01);
                        d1_b = _mm_xor_si128(d1_b, _mm_and_si128(d0_b, a23));
                        d0_b = _mm_xor_si128(d0_b, a23);
                        u_a = _mm_or_si128(u_a, a01);
                        u_b = _mm_or_si128(u_b, a23);
                        z_a = _mm_xor_si128(z_a, _mm_andnot_si128(heq01, g01));
                        z_b = _mm_xor_si128(z_b, _mm_andnot_si128(heq23, g23));
                    }
                } else {
                    let mut kp = kg_p.add(base);
                    for _ in 0..16 {
                        let v_lw = _mm_set1_epi64x(lw as i64);
                        lw >>= 4;
                        let eq01 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_lw, b01), zero));
                        let eq23 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_lw, b23), zero));
                        let v_hw = _mm_set1_epi64x(hw as i64);
                        hw >>= 4;
                        let heq01 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_hw, b01), zero));
                        let heq23 = _mm_shuffle_epi32::<0xA0>(_mm_cmpeq_epi32(_mm_and_si128(v_hw, b23), zero));
                        let g01 = _mm_loadu_si128(tp as *const __m128i);
                        let g23 = _mm_loadu_si128(tp.add(2) as *const __m128i);
                        tp = tp.add(4);
                        let a01 = _mm_andnot_si128(eq01, g01);
                        let a23 = _mm_andnot_si128(eq23, g23);
                        _mm_storeu_si128(ap as *mut __m128i, _mm_andnot_si128(eq01, _mm_loadu_si128(kp as *const __m128i)));
                        _mm_storeu_si128(ap.add(2) as *mut __m128i, _mm_andnot_si128(eq23, _mm_loadu_si128(kp.add(2) as *const __m128i)));
                        kp = kp.add(4);
                        ap = ap.add(4);
                        d1_a = _mm_xor_si128(d1_a, _mm_and_si128(d0_a, a01));
                        d0_a = _mm_xor_si128(d0_a, a01);
                        d1_b = _mm_xor_si128(d1_b, _mm_and_si128(d0_b, a23));
                        d0_b = _mm_xor_si128(d0_b, a23);
                        u_a = _mm_or_si128(u_a, a01);
                        u_b = _mm_or_si128(u_b, a23);
                        z_a = _mm_xor_si128(z_a, _mm_andnot_si128(heq01, g01));
                        z_b = _mm_xor_si128(z_b, _mm_andnot_si128(heq23, g23));
                    }
                }
            }
            let s0_ab = _mm_xor_si128(d0_a, d0_b);
            let s1_ab = _mm_xor_si128(_mm_xor_si128(d1_a, d1_b), _mm_and_si128(d0_a, d0_b));
            let s0_0 = _mm_cvtsi128_si64(s0_ab) as u64;
            let s0_1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(s0_ab, s0_ab)) as u64;
            let s1_0 = _mm_cvtsi128_si64(s1_ab) as u64;
            let s1_1 = _mm_cvtsi128_si64(_mm_unpackhi_epi64(s1_ab, s1_ab)) as u64;
            let d1 = s1_0 ^ s1_1 ^ (s0_0 & s0_1);
            let u_ab = _mm_or_si128(u_a, u_b);
            let u_mask = (_mm_cvtsi128_si64(u_ab) as u64)
                | (_mm_cvtsi128_si64(_mm_unpackhi_epi64(u_ab, u_ab)) as u64);
            let z_ab = _mm_xor_si128(z_a, z_b);
            let zhi = zhi_extra
                ^ (_mm_cvtsi128_si64(z_ab) as u64)
                ^ (_mm_cvtsi128_si64(_mm_unpackhi_epi64(z_ab, z_ab)) as u64);
            (d1, lin, u_mask, zhi)
        };
        for j in 0..r_dim {
            if ((u_mask >> j) & 1) == 0 {
                *col_p.add(j) = 0;
                continue;
            }
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut acc0 = 0u64;
            let mut acc1 = 0u64;
            let mut acc2 = 0u64;
            let mut acc3 = 0u64;
            while k + 4 <= end {
                acc0 ^= *akv.add(*sj_ax.add(k) as usize);
                acc1 ^= *akv.add(*sj_ax.add(k + 1) as usize);
                acc2 ^= *akv.add(*sj_ax.add(k + 2) as usize);
                acc3 ^= *akv.add(*sj_ax.add(k + 3) as usize);
                k += 4;
            }
            let mut acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
            while k < end {
                acc ^= *akv.add(*sj_ax.add(k) as usize);
                k += 1;
            }
            *col_p.add(j) = acc;
        }
        return (d1, lin_out, zhi);
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let mut d0 = 0u64;
        let mut d1 = 0u64;
        let mut u_mask = 0u64;
        let mut zhi = 0u64;
        for w in 0..wa {
            let lo_w = *plo.add(w);
            let hi_w = *phi.add(w);
            *plo.add(w) = 0;
            *phi.add(w) = 0;
            let base = w * 64;
            if lo_w == 0 {
                std::ptr::write_bytes(akv.add(base), 0, 64);
                let mut hw = hi_w;
                while hw != 0 {
                    zhi ^= *tc_p.add(base + hw.trailing_zeros() as usize);
                    hw &= hw - 1;
                }
                continue;
            }
            let mut bw = lo_w & *bb_p.add(w);
            while bw != 0 {
                lin ^= *tc_p.add(base + bw.trailing_zeros() as usize);
                bw &= bw - 1;
            }
            let mut lw = lo_w;
            let mut hw = hi_w;
            for b in 0..64 {
                let idx = base + b;
                let m = 0u64.wrapping_sub(lw & 1);
                let h = 0u64.wrapping_sub(hw & 1);
                lw >>= 1;
                hw >>= 1;
                let g = *tc_p.add(idx);
                let a = g & m;
                *akv.add(idx) = if TC_EQ_KG { a } else { *kg_p.add(idx) & m };
                d1 ^= d0 & a;
                d0 ^= a;
                u_mask |= a;
                zhi ^= g & h;
            }
        }
        std::ptr::write_bytes(col_p, 0, r_dim);
        let mut u_rem = u_mask;
        while u_rem != 0 {
            let j = u_rem.trailing_zeros() as usize;
            u_rem &= u_rem - 1;
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut acc0 = 0u64;
            let mut acc1 = 0u64;
            let mut acc2 = 0u64;
            let mut acc3 = 0u64;
            while k + 4 <= end {
                acc0 ^= *akv.add(*sj_ax.add(k) as usize);
                acc1 ^= *akv.add(*sj_ax.add(k + 1) as usize);
                acc2 ^= *akv.add(*sj_ax.add(k + 2) as usize);
                acc3 ^= *akv.add(*sj_ax.add(k + 3) as usize);
                k += 4;
            }
            let mut acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
            while k < end {
                acc ^= *akv.add(*sj_ax.add(k) as usize);
                k += 1;
            }
            *col_p.add(j) = acc;
        }
        (d1, lin, zhi)
    }
}

/// Dense register-resident NEON `compose_ext` for `wa <= 16` (`VN = ceil(wa / 2) in 1..=8`)
/// using split deduplicated `(xa_e, xa_t)` tables (`packed = (t_id << 16) | e_id`).
/// Keeps `lo[VN]`, `hi[VN]`, and `sg[VN]` strictly in NEON registers across the entire shot's
/// fired-line sequence (zero `tzcnt`, zero `sdirty`, zero L1 load/stores between lines).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn compose_ext_dense<const VN: usize, const BY_ORD: bool>(
    seq: &[u32],
    wa: usize,
    xa_e: *const u128,
    xa_t: *const u128,
    ext_xo: *const u32,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
) {
    if seq.is_empty() {
        return;
    }
    let seq_p = seq.as_ptr();
    let n = seq.len();

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let e_base = xa_e as *const u64;
        let t_base = xa_t as *const u64;
        let e_stride = 4 * VN;
        let t_stride = 2 * VN;
        let zero = vdupq_n_u64(0);
        let idx0 = *seq_p as usize;
        let p0 = if BY_ORD { *ext_xo.add(idx0) } else { idx0 as u32 };
        let eid0 = (p0 & 0xffff) as usize;
        let mut prev_tid = (p0 >> 16) as usize;
        let mut lo = [zero; VN];
        let mut hi = [zero; VN];
        let mut sg = [zero; VN];
        if eid0 != 0 {
            let e0_ptr = e_base.add(eid0 * e_stride);
            for k in 0..VN {
                lo[k] = vld1q_u64(e0_ptr.add(k * 2));
                hi[k] = vld1q_u64(e0_ptr.add((VN + k) * 2));
            }
        }
        for s in 1..n {
            let idx = *seq_p.add(s) as usize;
            let pk = if BY_ORD { *ext_xo.add(idx) } else { idx as u32 };
            let eid = (pk & 0xffff) as usize;
            let cur_tid = prev_tid;
            prev_tid = (pk >> 16) as usize;
            // Software prefetch next fired line's non-zero (xa_e, xa_t) into L1 when working set exceeds L1.
            if VN >= 4 && s + 1 < n {
                let nidx = *seq_p.add(s + 1) as usize;
                let npk = if BY_ORD { *ext_xo.add(nidx) } else { nidx as u32 };
                let neid = (npk & 0xffff) as usize;
                let step = if cfg!(target_os = "macos") { 128 } else { 64 };
                if neid != 0 {
                    let nep = e_base.add(neid * e_stride) as *const u8;
                    let e_bytes = e_stride * 8;
                    let mut off = 0usize;
                    while off < e_bytes {
                        core::arch::asm!(
                            "prfm pldl1keep, [{p}]",
                            p = in(reg) nep.add(off),
                            options(nostack, readonly, preserves_flags)
                        );
                        off += step;
                    }
                }
                if prev_tid != 0 {
                    let ntp = t_base.add(prev_tid * t_stride) as *const u8;
                    let t_bytes = t_stride * 8;
                    let mut toff = 0usize;
                    while toff < t_bytes {
                        core::arch::asm!(
                            "prfm pldl1keep, [{p}]",
                            p = in(reg) ntp.add(toff),
                            options(nostack, readonly, preserves_flags)
                        );
                        toff += step;
                    }
                }
            }
            if cur_tid != 0 {
                let tp = t_base.add(cur_tid * t_stride);
                for k in 0..VN {
                    sg[k] = veorq_u64(sg[k], vld1q_u64(tp.add(k * 2)));
                }
            }
            if eid != 0 {
                let ep = e_base.add(eid * e_stride);
                for k in 0..VN {
                    let e0 = vld1q_u64(ep.add(k * 2));
                    let e1 = veorq_u64(vld1q_u64(ep.add((VN + k) * 2)), vandq_u64(e0, sg[k]));
                    let c = vandq_u64(lo[k], e0);
                    lo[k] = veorq_u64(lo[k], e0);
                    hi[k] = veorq_u64(hi[k], veorq_u64(e1, c));
                }
            }
        }
        for k in 0..VN {
            vst1q_u64(plo.add(k * 2), lo[k]);
            vst1q_u64(phi.add(k * 2), hi[k]);
        }
        *pdirty |= (1u64 << wa) - 1;
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        let e_base = xa_e as *const u64;
        let t_base = xa_t as *const u64;
        let e_stride = 4 * VN;
        let t_stride = 2 * VN;
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn compose_avx2<const VN: usize, const BY_ORD: bool>(
            seq_p: *const u32,
            n: usize,
            wa: usize,
            e_base: *const u64,
            t_base: *const u64,
            e_stride: usize,
            t_stride: usize,
            ext_xo: *const u32,
            plo: *mut u64,
            phi: *mut u64,
            pdirty: *mut u64,
        ) {
            use core::arch::x86_64::*;
            let zero256 = _mm256_setzero_si256();
            let zero128 = _mm_setzero_si128();
            let pairs = VN / 2;
            let has_tail = (VN & 1) != 0;
            let idx0 = *seq_p as usize;
            let p0 = if BY_ORD { *ext_xo.add(idx0) } else { idx0 as u32 };
            let eid0 = (p0 & 0xffff) as usize;
            let mut prev_tid = (p0 >> 16) as usize;
            let mut lo_y = [zero256; 4];
            let mut hi_y = [zero256; 4];
            let mut sg_y = [zero256; 4];
            let mut lo_t = zero128;
            let mut hi_t = zero128;
            let mut sg_t = zero128;
            if eid0 != 0 {
                let e0_ptr = e_base.add(eid0 * e_stride);
                for p in 0..pairs {
                    lo_y[p] = _mm256_loadu_si256(e0_ptr.add(p * 4) as *const __m256i);
                    hi_y[p] = _mm256_loadu_si256(e0_ptr.add(VN * 2 + p * 4) as *const __m256i);
                }
                if has_tail {
                    lo_t = _mm_loadu_si128(e0_ptr.add(pairs * 4) as *const __m128i);
                    hi_t = _mm_loadu_si128(e0_ptr.add(VN * 2 + pairs * 4) as *const __m128i);
                }
            }
            for s in 1..n {
                let idx = *seq_p.add(s) as usize;
                let pk = if BY_ORD { *ext_xo.add(idx) } else { idx as u32 };
                let eid = (pk & 0xffff) as usize;
                let cur_tid = prev_tid;
                prev_tid = (pk >> 16) as usize;
                if VN >= 4 && s + 1 < n {
                    let nidx = *seq_p.add(s + 1) as usize;
                    let npk = if BY_ORD { *ext_xo.add(nidx) } else { nidx as u32 };
                    let neid = (npk & 0xffff) as usize;
                    if neid != 0 {
                        let nep = e_base.add(neid * e_stride) as *const i8;
                        let e_bytes = e_stride * 8;
                        let mut off = 0usize;
                        while off < e_bytes {
                            _mm_prefetch::<_MM_HINT_T0>(nep.add(off));
                            off += 64;
                        }
                    }
                    if prev_tid != 0 {
                        let ntp = t_base.add(prev_tid * t_stride) as *const i8;
                        let t_bytes = t_stride * 8;
                        let mut toff = 0usize;
                        while toff < t_bytes {
                            _mm_prefetch::<_MM_HINT_T0>(ntp.add(toff));
                            toff += 64;
                        }
                    }
                }
                if cur_tid != 0 {
                    let tp = t_base.add(cur_tid * t_stride);
                    for p in 0..pairs {
                        sg_y[p] = _mm256_xor_si256(
                            sg_y[p],
                            _mm256_loadu_si256(tp.add(p * 4) as *const __m256i),
                        );
                    }
                    if has_tail {
                        sg_t = _mm_xor_si128(
                            sg_t,
                            _mm_loadu_si128(tp.add(pairs * 4) as *const __m128i),
                        );
                    }
                }
                if eid != 0 {
                    let ep = e_base.add(eid * e_stride);
                    for p in 0..pairs {
                        let e0 = _mm256_loadu_si256(ep.add(p * 4) as *const __m256i);
                        let e1 = _mm256_xor_si256(
                            _mm256_loadu_si256(ep.add(VN * 2 + p * 4) as *const __m256i),
                            _mm256_and_si256(e0, sg_y[p]),
                        );
                        let c = _mm256_and_si256(lo_y[p], e0);
                        lo_y[p] = _mm256_xor_si256(lo_y[p], e0);
                        hi_y[p] = _mm256_xor_si256(hi_y[p], _mm256_xor_si256(e1, c));
                    }
                    if has_tail {
                        let e0 = _mm_loadu_si128(ep.add(pairs * 4) as *const __m128i);
                        let e1 = _mm_xor_si128(
                            _mm_loadu_si128(ep.add(VN * 2 + pairs * 4) as *const __m128i),
                            _mm_and_si128(e0, sg_t),
                        );
                        let c = _mm_and_si128(lo_t, e0);
                        lo_t = _mm_xor_si128(lo_t, e0);
                        hi_t = _mm_xor_si128(hi_t, _mm_xor_si128(e1, c));
                    }
                }
            }
            for p in 0..pairs {
                _mm256_storeu_si256(plo.add(p * 4) as *mut __m256i, lo_y[p]);
                _mm256_storeu_si256(phi.add(p * 4) as *mut __m256i, hi_y[p]);
            }
            if has_tail {
                _mm_storeu_si128(plo.add(pairs * 4) as *mut __m128i, lo_t);
                _mm_storeu_si128(phi.add(pairs * 4) as *mut __m128i, hi_t);
            }
            *pdirty |= (1u64 << wa) - 1;
        }

        if (2..=8).contains(&VN) && has_avx2() {
            compose_avx2::<VN, BY_ORD>(
                seq_p, n, wa, e_base, t_base, e_stride, t_stride, ext_xo, plo, phi, pdirty,
            );
            return;
        }
        use core::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let idx0 = *seq_p as usize;
        let p0 = if BY_ORD { *ext_xo.add(idx0) } else { idx0 as u32 };
        let eid0 = (p0 & 0xffff) as usize;
        let mut prev_tid = (p0 >> 16) as usize;
        let mut lo = [zero; VN];
        let mut hi = [zero; VN];
        let mut sg = [zero; VN];
        if eid0 != 0 {
            let e0_ptr = e_base.add(eid0 * e_stride);
            for k in 0..VN {
                lo[k] = _mm_loadu_si128(e0_ptr.add(k * 2) as *const __m128i);
                hi[k] = _mm_loadu_si128(e0_ptr.add((VN + k) * 2) as *const __m128i);
            }
        }
        for s in 1..n {
            let idx = *seq_p.add(s) as usize;
            let pk = if BY_ORD { *ext_xo.add(idx) } else { idx as u32 };
            let eid = (pk & 0xffff) as usize;
            let cur_tid = prev_tid;
            prev_tid = (pk >> 16) as usize;
            if VN >= 4 && s + 1 < n {
                let nidx = *seq_p.add(s + 1) as usize;
                let npk = if BY_ORD { *ext_xo.add(nidx) } else { nidx as u32 };
                let neid = (npk & 0xffff) as usize;
                if neid != 0 {
                    let nep = e_base.add(neid * e_stride) as *const i8;
                    let e_bytes = e_stride * 8;
                    let mut off = 0usize;
                    while off < e_bytes {
                        _mm_prefetch::<_MM_HINT_T0>(nep.add(off));
                        off += 64;
                    }
                }
                if prev_tid != 0 {
                    let ntp = t_base.add(prev_tid * t_stride) as *const i8;
                    let t_bytes = t_stride * 8;
                    let mut toff = 0usize;
                    while toff < t_bytes {
                        _mm_prefetch::<_MM_HINT_T0>(ntp.add(toff));
                        toff += 64;
                    }
                }
            }
            if cur_tid != 0 {
                let tp = t_base.add(cur_tid * t_stride);
                for k in 0..VN {
                    sg[k] = _mm_xor_si128(sg[k], _mm_loadu_si128(tp.add(k * 2) as *const __m128i));
                }
            }
            if eid != 0 {
                let ep = e_base.add(eid * e_stride);
                for k in 0..VN {
                    let e0 = _mm_loadu_si128(ep.add(k * 2) as *const __m128i);
                    let e1 = _mm_xor_si128(
                        _mm_loadu_si128(ep.add((VN + k) * 2) as *const __m128i),
                        _mm_and_si128(e0, sg[k]),
                    );
                    let c = _mm_and_si128(lo[k], e0);
                    lo[k] = _mm_xor_si128(lo[k], e0);
                    hi[k] = _mm_xor_si128(hi[k], _mm_xor_si128(e1, c));
                }
            }
        }
        for k in 0..VN {
            _mm_storeu_si128(plo.add(k * 2) as *mut __m128i, lo[k]);
            _mm_storeu_si128(phi.add(k * 2) as *mut __m128i, hi[k]);
        }
        *pdirty |= (1u64 << wa) - 1;
        return;
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let idx0 = *seq_p as usize;
        let p0 = if BY_ORD { *ext_xo.add(idx0) } else { idx0 as u32 };
        let e0_128 = xa_e.add(((p0 & 0xffff) as usize) * (2 * VN));
        let mut prev_tid = (p0 >> 16) as usize;
        let mut lo = [0u128; VN];
        let mut hi = [0u128; VN];
        let mut sg = [0u128; VN];
        for k in 0..VN {
            lo[k] = *e0_128.add(k);
            hi[k] = *e0_128.add(VN + k);
        }
        for s in 1..n {
            let idx = *seq_p.add(s) as usize;
            let pk = if BY_ORD { *ext_xo.add(idx) } else { idx as u32 };
            let ep = xa_e.add(((pk & 0xffff) as usize) * (2 * VN));
            let tp = xa_t.add(prev_tid * VN);
            prev_tid = (pk >> 16) as usize;
            for k in 0..VN {
                sg[k] ^= *tp.add(k);
                let e0 = *ep.add(k);
                let e1 = *ep.add(VN + k) ^ (e0 & sg[k]);
                let c = lo[k] & e0;
                lo[k] ^= e0;
                hi[k] ^= e1 ^ c;
            }
        }
        let plo128 = plo as *mut u128;
        let phi128 = phi as *mut u128;
        for k in 0..VN {
            *plo128.add(k) = lo[k];
            *phi128.add(k) = hi[k];
        }
        *pdirty |= (1u64 << wa) - 1;
    }
}

/// Popcnt-bucketed chunked-2/4 scatter `buildG` for `cw == 0` (`post_fast`, `r_dim <= 64`).
/// Uses 5 exact popcnt buckets (`1..=2`, `3..=4`, `5..=6`, `7..=8`, `>=9`) with packed byte
/// indices and 4-bit nibble lookup for `zhi`, eliminating inner `tzcnt` loops and Pass-2 gather
/// scans over inactive axes (huge win on `bt27_opt3` and `merlin_bh50`).
/// Requires `col_p` length >= 68 (slots `64..68` are distinct dummy sinks).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn build_g64_chunks4(
    wa: usize,
    r_dim: usize,
    tc_eq_kg: bool,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    tc_p: *const u64,
    kg_p: *const u64,
    tc_nib_p: *const u64,
    bb_p: *const u64,
    ch4_m12: *const u64,
    ch4_m34: *const u64,
    ch4_m56: *const u64,
    ch4_m78: *const u64,
    ch4_m9p: *const u64,
    ch4_fix: *const [u8; 8],
    ch4_off: *const u32,
    ch4_bits: *const [u8; 4],
    col_p: *mut u64,
) -> (u64, u64, u64) {
    if tc_eq_kg {
        build_g64_chunks4_inner::<true>(
            wa, r_dim, plo, phi, pdirty, tc_p, kg_p, tc_nib_p, bb_p, ch4_m12, ch4_m34, ch4_m56,
            ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits, col_p,
        )
    } else {
        build_g64_chunks4_inner::<false>(
            wa, r_dim, plo, phi, pdirty, tc_p, kg_p, tc_nib_p, bb_p, ch4_m12, ch4_m34, ch4_m56,
            ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits, col_p,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn build_g64_chunks4_inner<const TC_EQ_KG: bool>(
    wa: usize,
    r_dim: usize,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    tc_p: *const u64,
    kg_p: *const u64,
    tc_nib_p: *const u64,
    bb_p: *const u64,
    ch4_m12: *const u64,
    ch4_m34: *const u64,
    ch4_m56: *const u64,
    ch4_m78: *const u64,
    ch4_m9p: *const u64,
    ch4_fix: *const [u8; 8],
    ch4_off: *const u32,
    ch4_bits: *const [u8; 4],
    col_p: *mut u64,
) -> (u64, u64, u64) {
    std::ptr::write_bytes(col_p, 0, r_dim);
    std::ptr::write_bytes(col_p.add(64), 0, 4);
    let mut di = 0usize;
    while di * 64 < wa {
        *pdirty.add(di) = 0;
        di += 1;
    }

    #[inline(always)]
    unsafe fn xor2_64(col_p: *mut u64, pk: u32, kv: u64) {
        *col_p.add((pk & 0xff) as usize) ^= kv;
        *col_p.add(((pk >> 8) & 0xff) as usize) ^= kv;
    }
    #[inline(always)]
    unsafe fn xor4_64(col_p: *mut u64, pk: u32, kv: u64) {
        *col_p.add((pk & 0xff) as usize) ^= kv;
        *col_p.add(((pk >> 8) & 0xff) as usize) ^= kv;
        *col_p.add(((pk >> 16) & 0xff) as usize) ^= kv;
        *col_p.add((pk >> 24) as usize) ^= kv;
    }

    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut lin = 0u64;
    let mut zhi0 = 0u64;
    let mut zhi1 = 0u64;
    let fix64 = ch4_fix as *const u64;
    let ch32 = ch4_bits as *const u32;

    for w in 0..wa {
        let mut hw = *phi.add(w);
        let lo_w = *plo.add(w);
        *plo.add(w) = 0;
        *phi.add(w) = 0;
        let base = w * 64;
        if hw != 0 {
            if !tc_nib_p.is_null() {
                let mut tp = tc_nib_p.add(w * 256);
                for _ in 0..8 {
                    let n0 = (hw & 15) as usize;
                    let n1 = ((hw >> 4) & 15) as usize;
                    hw >>= 8;
                    zhi0 ^= *tp.add(n0);
                    zhi1 ^= *tp.add(16 + n1);
                    tp = tp.add(32);
                }
            } else {
                while hw != 0 {
                    zhi0 ^= *tc_p.add(base + hw.trailing_zeros() as usize);
                    hw &= hw - 1;
                }
            }
        }
        if lo_w == 0 {
            continue;
        }
        let mut bw = lo_w & *bb_p.add(w);
        while bw != 0 {
            lin ^= *tc_p.add(base + bw.trailing_zeros() as usize);
            bw &= bw - 1;
        }
        let mut lw12 = lo_w & *ch4_m12.add(w);
        while lw12 != 0 {
            let a = base + lw12.trailing_zeros() as usize;
            lw12 &= lw12 - 1;
            let g = *tc_p.add(a);
            let kv = if TC_EQ_KG { g } else { *kg_p.add(a) };
            d1 ^= d0 & g;
            d0 ^= g;
            let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
            xor2_64(col_p, pk, kv);
        }
        let mut lw34 = lo_w & *ch4_m34.add(w);
        while lw34 != 0 {
            let a = base + lw34.trailing_zeros() as usize;
            lw34 &= lw34 - 1;
            let g = *tc_p.add(a);
            let kv = if TC_EQ_KG { g } else { *kg_p.add(a) };
            d1 ^= d0 & g;
            d0 ^= g;
            let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
            xor4_64(col_p, pk, kv);
        }
        let mut lw56 = lo_w & *ch4_m56.add(w);
        while lw56 != 0 {
            let a = base + lw56.trailing_zeros() as usize;
            lw56 &= lw56 - 1;
            let g = *tc_p.add(a);
            let kv = if TC_EQ_KG { g } else { *kg_p.add(a) };
            d1 ^= d0 & g;
            d0 ^= g;
            let pk64 = std::ptr::read_unaligned(fix64.add(a));
            xor4_64(col_p, pk64 as u32, kv);
            xor2_64(col_p, (pk64 >> 32) as u32, kv);
        }
        let mut lw78 = lo_w & *ch4_m78.add(w);
        while lw78 != 0 {
            let a = base + lw78.trailing_zeros() as usize;
            lw78 &= lw78 - 1;
            let g = *tc_p.add(a);
            let kv = if TC_EQ_KG { g } else { *kg_p.add(a) };
            d1 ^= d0 & g;
            d0 ^= g;
            let pk64 = std::ptr::read_unaligned(fix64.add(a));
            xor4_64(col_p, pk64 as u32, kv);
            xor4_64(col_p, (pk64 >> 32) as u32, kv);
        }
        let mut lw9 = lo_w & *ch4_m9p.add(w);
        while lw9 != 0 {
            let a = base + lw9.trailing_zeros() as usize;
            lw9 &= lw9 - 1;
            let g = *tc_p.add(a);
            let kv = if TC_EQ_KG { g } else { *kg_p.add(a) };
            d1 ^= d0 & g;
            d0 ^= g;
            let mut c0 = *ch4_off.add(a) as usize;
            let c1 = *ch4_off.add(a + 1) as usize;
            xor4_64(col_p, std::ptr::read_unaligned(ch32.add(c0)), kv);
            xor4_64(col_p, std::ptr::read_unaligned(ch32.add(c0 + 1)), kv);
            xor4_64(col_p, std::ptr::read_unaligned(ch32.add(c0 + 2)), kv);
            c0 += 3;
            while c0 < c1 {
                xor4_64(col_p, std::ptr::read_unaligned(ch32.add(c0)), kv);
                c0 += 1;
            }
        }
    }
    (d1, lin, zhi0 ^ zhi1)
}

/// NEON-accelerated popcnt-bucketed chunked-2/4 scatter `buildG` for `cw == 2` circuits with
/// larger `S_j` (e.g. `bt81`). Hoists `GC_EQ_KG` outside the word loop, uses 5 exact popcnt
/// buckets (`1..=2`, `3..=4`, `5..=6`, `7..=8`, `>=9`) to minimize wasted dummy RMWs, and uses
/// distinct dummy slots `128..132` to avoid store-to-load forwarding stalls. Requires `col_p` >= 132.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn build_g128_chunks4(
    wa: usize,
    r_dim: usize,
    gc_eq_kg: bool,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    gc_p: *const u128,
    kg_p: *const u128,
    gc_nib_p: *const u128,
    bb_p: *const u64,
    ch4_m12: *const u64,
    ch4_m34: *const u64,
    ch4_m56: *const u64,
    ch4_m78: *const u64,
    ch4_m9p: *const u64,
    ch4_fix: *const [u8; 8],
    ch4_off: *const u32,
    ch4_bits: *const [u8; 4],
    col_p: *mut u128,
) -> (u128, u128, u128, u128) {
    if gc_eq_kg {
        build_g128_chunks4_inner::<true>(
            wa, r_dim, plo, phi, pdirty, gc_p, kg_p, gc_nib_p, bb_p, ch4_m12, ch4_m34, ch4_m56,
            ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits, col_p,
        )
    } else {
        build_g128_chunks4_inner::<false>(
            wa, r_dim, plo, phi, pdirty, gc_p, kg_p, gc_nib_p, bb_p, ch4_m12, ch4_m34, ch4_m56,
            ch4_m78, ch4_m9p, ch4_fix, ch4_off, ch4_bits, col_p,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn build_g128_chunks4_inner<const GC_EQ_KG: bool>(
    wa: usize,
    r_dim: usize,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    gc_p: *const u128,
    kg_p: *const u128,
    gc_nib_p: *const u128,
    bb_p: *const u64,
    ch4_m12: *const u64,
    ch4_m34: *const u64,
    ch4_m56: *const u64,
    ch4_m78: *const u64,
    ch4_m9p: *const u64,
    ch4_fix: *const [u8; 8],
    ch4_off: *const u32,
    ch4_bits: *const [u8; 4],
    col_p: *mut u128,
) -> (u128, u128, u128, u128) {
    std::ptr::write_bytes(col_p, 0, r_dim);
    std::ptr::write_bytes(col_p.add(128), 0, 4);
    let mut di = 0usize;
    while di * 64 < wa {
        *pdirty.add(di) = 0;
        di += 1;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        #[inline(always)]
        unsafe fn to_u128(v: uint64x2_t) -> u128 {
            let mut out = 0u128;
            vst1q_u64((&mut out as *mut u128) as *mut u64, v);
            out
        }
        #[inline(always)]
        unsafe fn xor2_u16(col64: *mut u64, pk: u32, kv: uint64x2_t) {
            let p0 = col64.add(((pk & 0xff) as usize) * 2);
            let p1 = col64.add((((pk >> 8) & 0xff) as usize) * 2);
            vst1q_u64(p0, veorq_u64(vld1q_u64(p0), kv));
            vst1q_u64(p1, veorq_u64(vld1q_u64(p1), kv));
        }
        #[inline(always)]
        unsafe fn xor4_u32(col64: *mut u64, pk: u32, kv: uint64x2_t) {
            let p0 = col64.add(((pk & 0xff) as usize) * 2);
            let p1 = col64.add((((pk >> 8) & 0xff) as usize) * 2);
            let p2 = col64.add((((pk >> 16) & 0xff) as usize) * 2);
            let p3 = col64.add(((pk >> 24) as usize) * 2);
            vst1q_u64(p0, veorq_u64(vld1q_u64(p0), kv));
            vst1q_u64(p1, veorq_u64(vld1q_u64(p1), kv));
            vst1q_u64(p2, veorq_u64(vld1q_u64(p2), kv));
            vst1q_u64(p3, veorq_u64(vld1q_u64(p3), kv));
        }
        let zero = vdupq_n_u64(0);
        let mut d0 = zero;
        let mut d1 = zero;
        let mut lin = zero;
        let mut u_mask = zero;
        let mut zg0 = zero;
        let mut zg1 = zero;
        let gc64 = gc_p as *const u64;
        let kg64 = kg_p as *const u64;
        let nib64 = gc_nib_p as *const u64;
        let col64 = col_p as *mut u64;
        let fix64 = ch4_fix as *const u64;
        let ch32 = ch4_bits as *const u32;

        for w in 0..wa {
            let mut hw = *phi.add(w);
            let lo_w = *plo.add(w);
            *plo.add(w) = 0;
            *phi.add(w) = 0;
            let base = w * 64;
            if hw != 0 {
                if !gc_nib_p.is_null() {
                    let mut tp = nib64.add(w * 256 * 2);
                    for _ in 0..8 {
                        let n0 = (hw & 15) as usize;
                        let n1 = ((hw >> 4) & 15) as usize;
                        hw >>= 8;
                        zg0 = veorq_u64(zg0, vld1q_u64(tp.add(n0 * 2)));
                        zg1 = veorq_u64(zg1, vld1q_u64(tp.add((16 + n1) * 2)));
                        tp = tp.add(32 * 2);
                    }
                } else {
                    while hw != 0 {
                        let a = base + hw.trailing_zeros() as usize;
                        hw &= hw - 1;
                        zg0 = veorq_u64(zg0, vld1q_u64(gc64.add(a * 2)));
                    }
                }
            }
            if lo_w == 0 {
                continue;
            }
            let mut bw = lo_w & *bb_p.add(w);
            while bw != 0 {
                let a = base + bw.trailing_zeros() as usize;
                bw &= bw - 1;
                lin = veorq_u64(lin, vld1q_u64(gc64.add(a * 2)));
            }
            // Bucket 1..=2: 2 NEON XORs.
            let mut lw12 = lo_w & *ch4_m12.add(w);
            while lw12 != 0 {
                let a = base + lw12.trailing_zeros() as usize;
                lw12 &= lw12 - 1;
                let g = vld1q_u64(gc64.add(a * 2));
                let kv = if GC_EQ_KG { g } else { vld1q_u64(kg64.add(a * 2)) };
                u_mask = vorrq_u64(u_mask, g);
                d1 = veorq_u64(d1, vandq_u64(d0, g));
                d0 = veorq_u64(d0, g);
                let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
                xor2_u16(col64, pk, kv);
            }
            // Bucket 3..=4: 4 NEON XORs.
            let mut lw34 = lo_w & *ch4_m34.add(w);
            while lw34 != 0 {
                let a = base + lw34.trailing_zeros() as usize;
                lw34 &= lw34 - 1;
                let g = vld1q_u64(gc64.add(a * 2));
                let kv = if GC_EQ_KG { g } else { vld1q_u64(kg64.add(a * 2)) };
                u_mask = vorrq_u64(u_mask, g);
                d1 = veorq_u64(d1, vandq_u64(d0, g));
                d0 = veorq_u64(d0, g);
                let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
                xor4_u32(col64, pk, kv);
            }
            // Bucket 5..=6: 6 NEON XORs.
            let mut lw56 = lo_w & *ch4_m56.add(w);
            while lw56 != 0 {
                let a = base + lw56.trailing_zeros() as usize;
                lw56 &= lw56 - 1;
                let g = vld1q_u64(gc64.add(a * 2));
                let kv = if GC_EQ_KG { g } else { vld1q_u64(kg64.add(a * 2)) };
                u_mask = vorrq_u64(u_mask, g);
                d1 = veorq_u64(d1, vandq_u64(d0, g));
                d0 = veorq_u64(d0, g);
                let pk64 = std::ptr::read_unaligned(fix64.add(a));
                xor4_u32(col64, pk64 as u32, kv);
                xor2_u16(col64, (pk64 >> 32) as u32, kv);
            }
            // Bucket 7..=8: 8 NEON XORs.
            let mut lw78 = lo_w & *ch4_m78.add(w);
            while lw78 != 0 {
                let a = base + lw78.trailing_zeros() as usize;
                lw78 &= lw78 - 1;
                let g = vld1q_u64(gc64.add(a * 2));
                let kv = if GC_EQ_KG { g } else { vld1q_u64(kg64.add(a * 2)) };
                u_mask = vorrq_u64(u_mask, g);
                d1 = veorq_u64(d1, vandq_u64(d0, g));
                d0 = veorq_u64(d0, g);
                let pk64 = std::ptr::read_unaligned(fix64.add(a));
                xor4_u32(col64, pk64 as u32, kv);
                xor4_u32(col64, (pk64 >> 32) as u32, kv);
            }
            // Bucket >= 9: unrolled 3 chunks + tail loop.
            let mut lw9 = lo_w & *ch4_m9p.add(w);
            while lw9 != 0 {
                let a = base + lw9.trailing_zeros() as usize;
                lw9 &= lw9 - 1;
                let g = vld1q_u64(gc64.add(a * 2));
                let kv = if GC_EQ_KG { g } else { vld1q_u64(kg64.add(a * 2)) };
                u_mask = vorrq_u64(u_mask, g);
                d1 = veorq_u64(d1, vandq_u64(d0, g));
                d0 = veorq_u64(d0, g);
                let mut c0 = *ch4_off.add(a) as usize;
                let c1 = *ch4_off.add(a + 1) as usize;
                xor4_u32(col64, std::ptr::read_unaligned(ch32.add(c0)), kv);
                xor4_u32(col64, std::ptr::read_unaligned(ch32.add(c0 + 1)), kv);
                xor4_u32(col64, std::ptr::read_unaligned(ch32.add(c0 + 2)), kv);
                c0 += 3;
                while c0 < c1 {
                    xor4_u32(col64, std::ptr::read_unaligned(ch32.add(c0)), kv);
                    c0 += 1;
                }
            }
        }
        return (
            to_u128(d1),
            to_u128(lin),
            to_u128(u_mask),
            to_u128(veorq_u64(zg0, zg1)),
        );
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        #[inline(always)]
        unsafe fn to_u128(v: __m128i) -> u128 {
            let mut out = 0u128;
            _mm_storeu_si128((&mut out as *mut u128) as *mut __m128i, v);
            out
        }
        #[inline(always)]
        unsafe fn xor2_u16(col128: *mut __m128i, pk: u32, kv: __m128i) {
            let p0 = col128.add((pk & 0xff) as usize);
            let p1 = col128.add(((pk >> 8) & 0xff) as usize);
            _mm_storeu_si128(p0, _mm_xor_si128(_mm_loadu_si128(p0), kv));
            _mm_storeu_si128(p1, _mm_xor_si128(_mm_loadu_si128(p1), kv));
        }
        #[inline(always)]
        unsafe fn xor4_u32(col128: *mut __m128i, pk: u32, kv: __m128i) {
            let p0 = col128.add((pk & 0xff) as usize);
            let p1 = col128.add(((pk >> 8) & 0xff) as usize);
            let p2 = col128.add(((pk >> 16) & 0xff) as usize);
            let p3 = col128.add((pk >> 24) as usize);
            _mm_storeu_si128(p0, _mm_xor_si128(_mm_loadu_si128(p0), kv));
            _mm_storeu_si128(p1, _mm_xor_si128(_mm_loadu_si128(p1), kv));
            _mm_storeu_si128(p2, _mm_xor_si128(_mm_loadu_si128(p2), kv));
            _mm_storeu_si128(p3, _mm_xor_si128(_mm_loadu_si128(p3), kv));
        }
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn build_g128_chunks4_avx2<const GC_EQ_KG: bool>(
            wa: usize,
            plo: *mut u64,
            phi: *mut u64,
            gc_p: *const u128,
            kg_p: *const u128,
            gc_nib_p: *const u128,
            bb_p: *const u64,
            ch4_off: *const u32,
            ch4_bits: *const [u8; 4],
            ch4_m12: *const u64,
            ch4_m34: *const u64,
            ch4_m56: *const u64,
            ch4_m78: *const u64,
            ch4_m9p: *const u64,
            ch4_fix: *const [u8; 8],
            col_p: *mut u128,
        ) -> (u128, u128, u128, u128) {
            let zero128 = _mm_setzero_si128();
            let zero256 = _mm256_setzero_si256();
            let mut d0 = zero128;
            let mut d1 = zero128;
            let mut u_mask = zero128;
            let mut lin_y = zero256;
            let mut lin_tail = zero128;
            let mut zg_y0 = zero256;
            let mut zg_y1 = zero256;
            let mut zg_tail = zero128;
            let gc128 = gc_p as *const __m128i;
            let kg128 = kg_p as *const __m128i;
            let nib128 = gc_nib_p as *const __m128i;
            let col128 = col_p as *mut __m128i;
            let fix64 = ch4_fix as *const u64;
            let ch32 = ch4_bits as *const u32;

            for w in 0..wa {
                let mut hw = *phi.add(w);
                let lo_w = *plo.add(w);
                *plo.add(w) = 0;
                *phi.add(w) = 0;
                let base = w * 64;
                if hw != 0 {
                    if !gc_nib_p.is_null() {
                        let mut tp = nib128.add(w * 256);
                        for _ in 0..4 {
                            let n0 = (hw & 15) as usize;
                            let n1 = ((hw >> 4) & 15) as usize;
                            let n2 = ((hw >> 8) & 15) as usize;
                            let n3 = ((hw >> 12) & 15) as usize;
                            hw >>= 16;
                            let p01 = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(tp.add(n0))),
                                _mm_loadu_si128(tp.add(16 + n1)),
                            );
                            let p23 = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(tp.add(32 + n2))),
                                _mm_loadu_si128(tp.add(48 + n3)),
                            );
                            zg_y0 = _mm256_xor_si256(zg_y0, p01);
                            zg_y1 = _mm256_xor_si256(zg_y1, p23);
                            tp = tp.add(64);
                        }
                    } else {
                        while hw & hw.wrapping_sub(1) != 0 {
                            let a0 = base + hw.trailing_zeros() as usize;
                            hw &= hw - 1;
                            let a1 = base + hw.trailing_zeros() as usize;
                            hw &= hw - 1;
                            let pair = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(gc128.add(a0))),
                                _mm_loadu_si128(gc128.add(a1)),
                            );
                            zg_y0 = _mm256_xor_si256(zg_y0, pair);
                        }
                        if hw != 0 {
                            let a = base + hw.trailing_zeros() as usize;
                            zg_tail = _mm_xor_si128(zg_tail, _mm_loadu_si128(gc128.add(a)));
                        }
                    }
                }
                if lo_w == 0 {
                    continue;
                }
                let mut bw = lo_w & *bb_p.add(w);
                while bw & bw.wrapping_sub(1) != 0 {
                    let a0 = base + bw.trailing_zeros() as usize;
                    bw &= bw - 1;
                    let a1 = base + bw.trailing_zeros() as usize;
                    bw &= bw - 1;
                    let pair = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(gc128.add(a0))),
                        _mm_loadu_si128(gc128.add(a1)),
                    );
                    lin_y = _mm256_xor_si256(lin_y, pair);
                }
                if bw != 0 {
                    let a = base + bw.trailing_zeros() as usize;
                    lin_tail = _mm_xor_si128(lin_tail, _mm_loadu_si128(gc128.add(a)));
                }
                let mut lw12 = lo_w & *ch4_m12.add(w);
                while lw12 != 0 {
                    let a = base + lw12.trailing_zeros() as usize;
                    lw12 &= lw12 - 1;
                    let g = _mm_loadu_si128(gc128.add(a));
                    let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                    u_mask = _mm_or_si128(u_mask, g);
                    d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                    d0 = _mm_xor_si128(d0, g);
                    let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
                    xor2_u16(col128, pk, kv);
                }
                let mut lw34 = lo_w & *ch4_m34.add(w);
                while lw34 != 0 {
                    let a = base + lw34.trailing_zeros() as usize;
                    lw34 &= lw34 - 1;
                    let g = _mm_loadu_si128(gc128.add(a));
                    let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                    u_mask = _mm_or_si128(u_mask, g);
                    d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                    d0 = _mm_xor_si128(d0, g);
                    let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
                    xor4_u32(col128, pk, kv);
                }
                let mut lw56 = lo_w & *ch4_m56.add(w);
                while lw56 != 0 {
                    let a = base + lw56.trailing_zeros() as usize;
                    lw56 &= lw56 - 1;
                    let g = _mm_loadu_si128(gc128.add(a));
                    let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                    u_mask = _mm_or_si128(u_mask, g);
                    d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                    d0 = _mm_xor_si128(d0, g);
                    let pk64 = std::ptr::read_unaligned(fix64.add(a));
                    xor4_u32(col128, pk64 as u32, kv);
                    xor2_u16(col128, (pk64 >> 32) as u32, kv);
                }
                let mut lw78 = lo_w & *ch4_m78.add(w);
                while lw78 != 0 {
                    let a = base + lw78.trailing_zeros() as usize;
                    lw78 &= lw78 - 1;
                    let g = _mm_loadu_si128(gc128.add(a));
                    let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                    u_mask = _mm_or_si128(u_mask, g);
                    d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                    d0 = _mm_xor_si128(d0, g);
                    let pk64 = std::ptr::read_unaligned(fix64.add(a));
                    xor4_u32(col128, pk64 as u32, kv);
                    xor4_u32(col128, (pk64 >> 32) as u32, kv);
                }
                let mut lw9 = lo_w & *ch4_m9p.add(w);
                while lw9 != 0 {
                    let a = base + lw9.trailing_zeros() as usize;
                    lw9 &= lw9 - 1;
                    let g = _mm_loadu_si128(gc128.add(a));
                    let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                    u_mask = _mm_or_si128(u_mask, g);
                    d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                    d0 = _mm_xor_si128(d0, g);
                    let mut c0 = *ch4_off.add(a) as usize;
                    let c1 = *ch4_off.add(a + 1) as usize;
                    xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0)), kv);
                    xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0 + 1)), kv);
                    xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0 + 2)), kv);
                    c0 += 3;
                    while c0 < c1 {
                        xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0)), kv);
                        c0 += 1;
                    }
                }
            }
            let lin_v = _mm_xor_si128(
                lin_tail,
                _mm_xor_si128(
                    _mm256_castsi256_si128(lin_y),
                    _mm256_extracti128_si256::<1>(lin_y),
                ),
            );
            let zg_pair = _mm256_xor_si256(zg_y0, zg_y1);
            let zg_v = _mm_xor_si128(
                zg_tail,
                _mm_xor_si128(
                    _mm256_castsi256_si128(zg_pair),
                    _mm256_extracti128_si256::<1>(zg_pair),
                ),
            );
            (to_u128(d1), to_u128(lin_v), to_u128(u_mask), to_u128(zg_v))
        }
        if has_avx2() {
            return build_g128_chunks4_avx2::<GC_EQ_KG>(
                wa, plo, phi, gc_p, kg_p, gc_nib_p, bb_p, ch4_off, ch4_bits, ch4_m12, ch4_m34,
                ch4_m56, ch4_m78, ch4_m9p, ch4_fix, col_p,
            );
        }
        let zero = _mm_setzero_si128();
        let mut d0 = zero;
        let mut d1 = zero;
        let mut lin = zero;
        let mut u_mask = zero;
        let mut zg0 = zero;
        let mut zg1 = zero;
        let gc128 = gc_p as *const __m128i;
        let kg128 = kg_p as *const __m128i;
        let nib128 = gc_nib_p as *const __m128i;
        let col128 = col_p as *mut __m128i;
        let fix64 = ch4_fix as *const u64;
        let ch32 = ch4_bits as *const u32;

        for w in 0..wa {
            let mut hw = *phi.add(w);
            let lo_w = *plo.add(w);
            *plo.add(w) = 0;
            *phi.add(w) = 0;
            let base = w * 64;
            if hw != 0 {
                if !gc_nib_p.is_null() {
                    let mut tp = nib128.add(w * 256);
                    for _ in 0..8 {
                        let n0 = (hw & 15) as usize;
                        let n1 = ((hw >> 4) & 15) as usize;
                        hw >>= 8;
                        zg0 = _mm_xor_si128(zg0, _mm_loadu_si128(tp.add(n0)));
                        zg1 = _mm_xor_si128(zg1, _mm_loadu_si128(tp.add(16 + n1)));
                        tp = tp.add(32);
                    }
                } else {
                    while hw != 0 {
                        let a = base + hw.trailing_zeros() as usize;
                        hw &= hw - 1;
                        zg0 = _mm_xor_si128(zg0, _mm_loadu_si128(gc128.add(a)));
                    }
                }
            }
            if lo_w == 0 {
                continue;
            }
            let mut bw = lo_w & *bb_p.add(w);
            while bw != 0 {
                let a = base + bw.trailing_zeros() as usize;
                bw &= bw - 1;
                lin = _mm_xor_si128(lin, _mm_loadu_si128(gc128.add(a)));
            }
            let mut lw12 = lo_w & *ch4_m12.add(w);
            while lw12 != 0 {
                let a = base + lw12.trailing_zeros() as usize;
                lw12 &= lw12 - 1;
                let g = _mm_loadu_si128(gc128.add(a));
                let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                u_mask = _mm_or_si128(u_mask, g);
                d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                d0 = _mm_xor_si128(d0, g);
                let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
                xor2_u16(col128, pk, kv);
            }
            let mut lw34 = lo_w & *ch4_m34.add(w);
            while lw34 != 0 {
                let a = base + lw34.trailing_zeros() as usize;
                lw34 &= lw34 - 1;
                let g = _mm_loadu_si128(gc128.add(a));
                let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                u_mask = _mm_or_si128(u_mask, g);
                d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                d0 = _mm_xor_si128(d0, g);
                let pk = std::ptr::read_unaligned(fix64.add(a)) as u32;
                xor4_u32(col128, pk, kv);
            }
            let mut lw56 = lo_w & *ch4_m56.add(w);
            while lw56 != 0 {
                let a = base + lw56.trailing_zeros() as usize;
                lw56 &= lw56 - 1;
                let g = _mm_loadu_si128(gc128.add(a));
                let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                u_mask = _mm_or_si128(u_mask, g);
                d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                d0 = _mm_xor_si128(d0, g);
                let pk64 = std::ptr::read_unaligned(fix64.add(a));
                xor4_u32(col128, pk64 as u32, kv);
                xor2_u16(col128, (pk64 >> 32) as u32, kv);
            }
            let mut lw78 = lo_w & *ch4_m78.add(w);
            while lw78 != 0 {
                let a = base + lw78.trailing_zeros() as usize;
                lw78 &= lw78 - 1;
                let g = _mm_loadu_si128(gc128.add(a));
                let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                u_mask = _mm_or_si128(u_mask, g);
                d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                d0 = _mm_xor_si128(d0, g);
                let pk64 = std::ptr::read_unaligned(fix64.add(a));
                xor4_u32(col128, pk64 as u32, kv);
                xor4_u32(col128, (pk64 >> 32) as u32, kv);
            }
            let mut lw9 = lo_w & *ch4_m9p.add(w);
            while lw9 != 0 {
                let a = base + lw9.trailing_zeros() as usize;
                lw9 &= lw9 - 1;
                let g = _mm_loadu_si128(gc128.add(a));
                let kv = if GC_EQ_KG { g } else { _mm_loadu_si128(kg128.add(a)) };
                u_mask = _mm_or_si128(u_mask, g);
                d1 = _mm_xor_si128(d1, _mm_and_si128(d0, g));
                d0 = _mm_xor_si128(d0, g);
                let mut c0 = *ch4_off.add(a) as usize;
                let c1 = *ch4_off.add(a + 1) as usize;
                xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0)), kv);
                xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0 + 1)), kv);
                xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0 + 2)), kv);
                c0 += 3;
                while c0 < c1 {
                    xor4_u32(col128, std::ptr::read_unaligned(ch32.add(c0)), kv);
                    c0 += 1;
                }
            }
        }
        return (
            to_u128(d1),
            to_u128(lin),
            to_u128(u_mask),
            to_u128(_mm_xor_si128(zg0, zg1)),
        );
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let mut d0 = 0u128;
        let mut d1 = 0u128;
        let mut lin = 0u128;
        let mut u_mask = 0u128;
        let mut zg = 0u128;
        for w in 0..wa {
            let mut hw = *phi.add(w);
            let lo_w = *plo.add(w);
            *plo.add(w) = 0;
            *phi.add(w) = 0;
            let base = w * 64;
            if hw != 0 {
                if !gc_nib_p.is_null() {
                    let tp = gc_nib_p.add(w * 256);
                    for nib in 0..16usize {
                        zg ^= *tp.add(nib * 16 + ((hw & 15) as usize));
                        hw >>= 4;
                    }
                } else {
                    while hw != 0 {
                        zg ^= *gc_p.add(base + hw.trailing_zeros() as usize);
                        hw &= hw - 1;
                    }
                }
            }
            if lo_w == 0 {
                continue;
            }
            let mut bw = lo_w & *bb_p.add(w);
            while bw != 0 {
                lin ^= *gc_p.add(base + bw.trailing_zeros() as usize);
                bw &= bw - 1;
            }
            let mut lw12 = lo_w & *ch4_m12.add(w);
            while lw12 != 0 {
                let a = base + lw12.trailing_zeros() as usize;
                lw12 &= lw12 - 1;
                let g = *gc_p.add(a);
                let kv = if GC_EQ_KG { g } else { *kg_p.add(a) };
                u_mask |= g;
                d1 ^= d0 & g;
                d0 ^= g;
                let b = *ch4_fix.add(a);
                *col_p.add(b[0] as usize) ^= kv;
                *col_p.add(b[1] as usize) ^= kv;
            }
            let mut lw34 = lo_w & *ch4_m34.add(w);
            while lw34 != 0 {
                let a = base + lw34.trailing_zeros() as usize;
                lw34 &= lw34 - 1;
                let g = *gc_p.add(a);
                let kv = if GC_EQ_KG { g } else { *kg_p.add(a) };
                u_mask |= g;
                d1 ^= d0 & g;
                d0 ^= g;
                let b = *ch4_fix.add(a);
                *col_p.add(b[0] as usize) ^= kv;
                *col_p.add(b[1] as usize) ^= kv;
                *col_p.add(b[2] as usize) ^= kv;
                *col_p.add(b[3] as usize) ^= kv;
            }
            let mut lw56 = lo_w & *ch4_m56.add(w);
            while lw56 != 0 {
                let a = base + lw56.trailing_zeros() as usize;
                lw56 &= lw56 - 1;
                let g = *gc_p.add(a);
                let kv = if GC_EQ_KG { g } else { *kg_p.add(a) };
                u_mask |= g;
                d1 ^= d0 & g;
                d0 ^= g;
                let b = *ch4_fix.add(a);
                *col_p.add(b[0] as usize) ^= kv;
                *col_p.add(b[1] as usize) ^= kv;
                *col_p.add(b[2] as usize) ^= kv;
                *col_p.add(b[3] as usize) ^= kv;
                *col_p.add(b[4] as usize) ^= kv;
                *col_p.add(b[5] as usize) ^= kv;
            }
            let mut lw78 = lo_w & *ch4_m78.add(w);
            while lw78 != 0 {
                let a = base + lw78.trailing_zeros() as usize;
                lw78 &= lw78 - 1;
                let g = *gc_p.add(a);
                let kv = if GC_EQ_KG { g } else { *kg_p.add(a) };
                u_mask |= g;
                d1 ^= d0 & g;
                d0 ^= g;
                let b = *ch4_fix.add(a);
                *col_p.add(b[0] as usize) ^= kv;
                *col_p.add(b[1] as usize) ^= kv;
                *col_p.add(b[2] as usize) ^= kv;
                *col_p.add(b[3] as usize) ^= kv;
                *col_p.add(b[4] as usize) ^= kv;
                *col_p.add(b[5] as usize) ^= kv;
                *col_p.add(b[6] as usize) ^= kv;
                *col_p.add(b[7] as usize) ^= kv;
            }
            let mut lw9 = lo_w & *ch4_m9p.add(w);
            while lw9 != 0 {
                let a = base + lw9.trailing_zeros() as usize;
                lw9 &= lw9 - 1;
                let g = *gc_p.add(a);
                let kv = if GC_EQ_KG { g } else { *kg_p.add(a) };
                u_mask |= g;
                d1 ^= d0 & g;
                d0 ^= g;
                let mut c0 = *ch4_off.add(a) as usize;
                let c1 = *ch4_off.add(a + 1) as usize;
                while c0 < c1 {
                    let b = *ch4_bits.add(c0);
                    *col_p.add(b[0] as usize) ^= kv;
                    *col_p.add(b[1] as usize) ^= kv;
                    *col_p.add(b[2] as usize) ^= kv;
                    *col_p.add(b[3] as usize) ^= kv;
                    c0 += 1;
                }
            }
        }
        (d1, lin, u_mask, zg)
    }
}

/// Branchless NEON-accelerated Pass 1 (`active_kv` + `d1/lin/u_mask/zg`) and Pass 2
/// (4-accumulator L1 gather over CSR `S_j`, iterating strictly over set bits of `u_mask`
/// in split `u64` halves) for `cw == 2` (`post_multi128`).
/// Returns `(d1, lin, u_mask, zg)` and initializes `col_p[0..r_dim]`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub unsafe fn build_g128_gather(
    wa: usize,
    r_dim: usize,
    gc_eq_kg: bool,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    akv: *mut u128,
    gc_p: *const u128,
    kg_p: *const u128,
    bb_p: *const u64,
    sj_off: *const u32,
    sj_ax: *const u16,
    col_p: *mut u128,
) -> (u128, u128, u128, u128) {
    if gc_eq_kg {
        build_g128_gather_inner::<true>(
            wa, r_dim, plo, phi, pdirty, akv, gc_p, kg_p, bb_p, sj_off, sj_ax, col_p,
        )
    } else {
        build_g128_gather_inner::<false>(
            wa, r_dim, plo, phi, pdirty, akv, gc_p, kg_p, bb_p, sj_off, sj_ax, col_p,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn build_g128_gather_inner<const GC_EQ_KG: bool>(
    wa: usize,
    r_dim: usize,
    plo: *mut u64,
    phi: *mut u64,
    pdirty: *mut u64,
    akv: *mut u128,
    gc_p: *const u128,
    kg_p: *const u128,
    bb_p: *const u64,
    sj_off: *const u32,
    sj_ax: *const u16,
    col_p: *mut u128,
) -> (u128, u128, u128, u128) {
    let mut di = 0usize;
    while di * 64 < wa {
        *pdirty.add(di) = 0;
        di += 1;
    }
    let mut lin = 0u128;

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        #[inline(always)]
        unsafe fn to_u128(v: uint64x2_t) -> u128 {
            let mut out = 0u128;
            vst1q_u64((&mut out as *mut u128) as *mut u64, v);
            out
        }
        #[inline(always)]
        unsafe fn gather_col(
            j: usize,
            sj_off: *const u32,
            sj_ax: *const u16,
            akv64: *const u64,
            col64: *mut u64,
            zero: uint64x2_t,
        ) {
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut acc0 = zero;
            let mut acc1 = zero;
            let mut acc2 = zero;
            let mut acc3 = zero;
            while k + 4 <= end {
                let i0 = *sj_ax.add(k) as usize;
                let i1 = *sj_ax.add(k + 1) as usize;
                let i2 = *sj_ax.add(k + 2) as usize;
                let i3 = *sj_ax.add(k + 3) as usize;
                acc0 = veorq_u64(acc0, vld1q_u64(akv64.add(i0 * 2)));
                acc1 = veorq_u64(acc1, vld1q_u64(akv64.add(i1 * 2)));
                acc2 = veorq_u64(acc2, vld1q_u64(akv64.add(i2 * 2)));
                acc3 = veorq_u64(acc3, vld1q_u64(akv64.add(i3 * 2)));
                k += 4;
            }
            let mut acc = veorq_u64(veorq_u64(acc0, acc1), veorq_u64(acc2, acc3));
            while k < end {
                let i0 = *sj_ax.add(k) as usize;
                acc = veorq_u64(acc, vld1q_u64(akv64.add(i0 * 2)));
                k += 1;
            }
            vst1q_u64(col64.add(j * 2), acc);
        }
        let b01_arr = [1u64, 2u64];
        let b01 = vld1q_u64(b01_arr.as_ptr());
        let zero = vdupq_n_u64(0);
        let mut d0_0 = zero;
        let mut d1_0 = zero;
        let mut d0_1 = zero;
        let mut d1_1 = zero;
        let mut u0 = zero;
        let mut u1 = zero;
        let mut zg0 = zero;
        let mut zg1 = zero;

        let gc64 = gc_p as *const u64;
        let kg64 = kg_p as *const u64;
        let akv64 = akv as *mut u64;

        for w in 0..wa {
            let lo_w = *plo.add(w);
            let hi_w = *phi.add(w);
            *plo.add(w) = 0;
            *phi.add(w) = 0;
            let base = w * 64;
            if lo_w == 0 {
                std::ptr::write_bytes(akv.add(base), 0, 64);
                let mut hw = hi_w;
                while hw != 0 {
                    let a = base + hw.trailing_zeros() as usize;
                    hw &= hw - 1;
                    zg0 = veorq_u64(zg0, vld1q_u64(gc64.add(a * 2)));
                }
                continue;
            }
            let mut bw = lo_w & *bb_p.add(w);
            while bw != 0 {
                lin ^= *gc_p.add(base + bw.trailing_zeros() as usize);
                bw &= bw - 1;
            }
            let mut lw = lo_w;
            let mut hw = hi_w;
            let mut gp = gc64.add(base * 2);
            let mut ap = akv64.add(base * 2);
            if GC_EQ_KG {
                for _ in 0..32 {
                    let t01 = vtstq_u64(vdupq_n_u64(lw), b01);
                    lw >>= 2;
                    let m0 = vdupq_laneq_u64::<0>(t01);
                    let m1 = vdupq_laneq_u64::<1>(t01);
                    let h01 = vtstq_u64(vdupq_n_u64(hw), b01);
                    hw >>= 2;
                    let h0 = vdupq_laneq_u64::<0>(h01);
                    let h1 = vdupq_laneq_u64::<1>(h01);

                    let g0 = vld1q_u64(gp);
                    let g1 = vld1q_u64(gp.add(2));
                    gp = gp.add(4);

                    let a0 = vandq_u64(g0, m0);
                    let a1 = vandq_u64(g1, m1);
                    vst1q_u64(ap, a0);
                    vst1q_u64(ap.add(2), a1);
                    ap = ap.add(4);

                    d1_0 = veorq_u64(d1_0, vandq_u64(d0_0, a0));
                    d0_0 = veorq_u64(d0_0, a0);
                    d1_1 = veorq_u64(d1_1, vandq_u64(d0_1, a1));
                    d0_1 = veorq_u64(d0_1, a1);

                    u0 = vorrq_u64(u0, a0);
                    u1 = vorrq_u64(u1, a1);
                    zg0 = veorq_u64(zg0, vandq_u64(g0, h0));
                    zg1 = veorq_u64(zg1, vandq_u64(g1, h1));
                }
            } else {
                let mut kp = kg64.add(base * 2);
                for _ in 0..32 {
                    let t01 = vtstq_u64(vdupq_n_u64(lw), b01);
                    lw >>= 2;
                    let m0 = vdupq_laneq_u64::<0>(t01);
                    let m1 = vdupq_laneq_u64::<1>(t01);
                    let h01 = vtstq_u64(vdupq_n_u64(hw), b01);
                    hw >>= 2;
                    let h0 = vdupq_laneq_u64::<0>(h01);
                    let h1 = vdupq_laneq_u64::<1>(h01);

                    let g0 = vld1q_u64(gp);
                    let g1 = vld1q_u64(gp.add(2));
                    gp = gp.add(4);

                    let a0 = vandq_u64(g0, m0);
                    let a1 = vandq_u64(g1, m1);
                    vst1q_u64(ap, vandq_u64(vld1q_u64(kp), m0));
                    vst1q_u64(ap.add(2), vandq_u64(vld1q_u64(kp.add(2)), m1));
                    kp = kp.add(4);
                    ap = ap.add(4);

                    d1_0 = veorq_u64(d1_0, vandq_u64(d0_0, a0));
                    d0_0 = veorq_u64(d0_0, a0);
                    d1_1 = veorq_u64(d1_1, vandq_u64(d0_1, a1));
                    d0_1 = veorq_u64(d0_1, a1);

                    u0 = vorrq_u64(u0, a0);
                    u1 = vorrq_u64(u1, a1);
                    zg0 = veorq_u64(zg0, vandq_u64(g0, h0));
                    zg1 = veorq_u64(zg1, vandq_u64(g1, h1));
                }
            }
        }
        let d1_v = veorq_u64(veorq_u64(d1_0, d1_1), vandq_u64(d0_0, d0_1));
        let u_mask = to_u128(vorrq_u64(u0, u1));
        let zg = to_u128(veorq_u64(zg0, zg1));
        let d1 = to_u128(d1_v);

        let col64 = col_p as *mut u64;
        let u_lo = u_mask as u64;
        let n_lo = r_dim.min(64);
        for j in 0..n_lo {
            if ((u_lo >> j) & 1) == 0 {
                vst1q_u64(col64.add(j * 2), zero);
                continue;
            }
            gather_col(j, sj_off, sj_ax, akv64, col64, zero);
        }
        let u_hi = (u_mask >> 64) as u64;
        for j in 64..r_dim {
            if ((u_hi >> (j - 64)) & 1) == 0 {
                vst1q_u64(col64.add(j * 2), zero);
                continue;
            }
            gather_col(j, sj_off, sj_ax, akv64, col64, zero);
        }
        return (d1, lin, u_mask, zg);
    }

    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::*;
        #[inline(always)]
        unsafe fn to_u128(v: __m128i) -> u128 {
            let mut out = 0u128;
            _mm_storeu_si128((&mut out as *mut u128) as *mut __m128i, v);
            out
        }
        #[inline(always)]
        unsafe fn gather_col_sse2(
            j: usize,
            sj_off: *const u32,
            sj_ax: *const u16,
            akv128: *const __m128i,
            col128: *mut __m128i,
            zero: __m128i,
        ) {
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut acc0 = zero;
            let mut acc1 = zero;
            let mut acc2 = zero;
            let mut acc3 = zero;
            while k + 4 <= end {
                let i0 = *sj_ax.add(k) as usize;
                let i1 = *sj_ax.add(k + 1) as usize;
                let i2 = *sj_ax.add(k + 2) as usize;
                let i3 = *sj_ax.add(k + 3) as usize;
                acc0 = _mm_xor_si128(acc0, _mm_loadu_si128(akv128.add(i0)));
                acc1 = _mm_xor_si128(acc1, _mm_loadu_si128(akv128.add(i1)));
                acc2 = _mm_xor_si128(acc2, _mm_loadu_si128(akv128.add(i2)));
                acc3 = _mm_xor_si128(acc3, _mm_loadu_si128(akv128.add(i3)));
                k += 4;
            }
            let mut acc = _mm_xor_si128(_mm_xor_si128(acc0, acc1), _mm_xor_si128(acc2, acc3));
            while k < end {
                let i0 = *sj_ax.add(k) as usize;
                acc = _mm_xor_si128(acc, _mm_loadu_si128(akv128.add(i0)));
                k += 1;
            }
            _mm_storeu_si128(col128.add(j), acc);
        }
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn pass1_avx2<const GC_EQ_KG: bool>(
            wa: usize,
            plo: *mut u64,
            phi: *mut u64,
            akv: *mut u128,
            gc_p: *const u128,
            kg_p: *const u128,
            bb_p: *const u64,
        ) -> (u128, u128, u128, u128) {
            let b01 = _mm256_set_epi64x(2, 2, 1, 1);
            let zero = _mm256_setzero_si256();
            let mut d0 = zero;
            let mut d1 = zero;
            let mut u = zero;
            let mut zg = zero;
            let mut lin = 0u128;
            let mut zg_extra = _mm_setzero_si128();
            let gc128 = gc_p as *const __m128i;
            for w in 0..wa {
                let lo_w = *plo.add(w);
                let hi_w = *phi.add(w);
                *plo.add(w) = 0;
                *phi.add(w) = 0;
                let base = w * 64;
                if lo_w == 0 {
                    std::ptr::write_bytes(akv.add(base), 0, 64);
                    let mut hw = hi_w;
                    while hw != 0 {
                        let a = base + hw.trailing_zeros() as usize;
                        hw &= hw - 1;
                        zg_extra = _mm_xor_si128(zg_extra, _mm_loadu_si128(gc128.add(a)));
                    }
                    continue;
                }
                let mut bw = lo_w & *bb_p.add(w);
                while bw != 0 {
                    lin ^= *gc_p.add(base + bw.trailing_zeros() as usize);
                    bw &= bw - 1;
                }
                let mut lw = lo_w;
                let mut hw = hi_w;
                let mut gp = gc_p.add(base) as *const __m256i;
                let mut ap = akv.add(base) as *mut __m256i;
                if GC_EQ_KG {
                    for _ in 0..32 {
                        let eq_l = _mm256_shuffle_epi32::<0x00>(_mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_set1_epi64x(lw as i64), b01),
                            zero,
                        ));
                        lw >>= 2;
                        let eq_h = _mm256_shuffle_epi32::<0x00>(_mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_set1_epi64x(hw as i64), b01),
                            zero,
                        ));
                        hw >>= 2;
                        let g = _mm256_loadu_si256(gp);
                        gp = gp.add(1);
                        let a = _mm256_andnot_si256(eq_l, g);
                        _mm256_storeu_si256(ap, a);
                        ap = ap.add(1);
                        d1 = _mm256_xor_si256(d1, _mm256_and_si256(d0, a));
                        d0 = _mm256_xor_si256(d0, a);
                        u = _mm256_or_si256(u, a);
                        zg = _mm256_xor_si256(zg, _mm256_andnot_si256(eq_h, g));
                    }
                } else {
                    let mut kp = kg_p.add(base) as *const __m256i;
                    for _ in 0..32 {
                        let eq_l = _mm256_shuffle_epi32::<0x00>(_mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_set1_epi64x(lw as i64), b01),
                            zero,
                        ));
                        lw >>= 2;
                        let eq_h = _mm256_shuffle_epi32::<0x00>(_mm256_cmpeq_epi32(
                            _mm256_and_si256(_mm256_set1_epi64x(hw as i64), b01),
                            zero,
                        ));
                        hw >>= 2;
                        let g = _mm256_loadu_si256(gp);
                        let k = _mm256_loadu_si256(kp);
                        gp = gp.add(1);
                        kp = kp.add(1);
                        let a = _mm256_andnot_si256(eq_l, g);
                        _mm256_storeu_si256(ap, _mm256_andnot_si256(eq_l, k));
                        ap = ap.add(1);
                        d1 = _mm256_xor_si256(d1, _mm256_and_si256(d0, a));
                        d0 = _mm256_xor_si256(d0, a);
                        u = _mm256_or_si256(u, a);
                        zg = _mm256_xor_si256(zg, _mm256_andnot_si256(eq_h, g));
                    }
                }
            }
            let d0_0 = _mm256_castsi256_si128(d0);
            let d0_1 = _mm256_extracti128_si256::<1>(d0);
            let d1_0 = _mm256_castsi256_si128(d1);
            let d1_1 = _mm256_extracti128_si256::<1>(d1);
            let d1_v = _mm_xor_si128(_mm_xor_si128(d1_0, d1_1), _mm_and_si128(d0_0, d0_1));
            let u_v = _mm_or_si128(_mm256_castsi256_si128(u), _mm256_extracti128_si256::<1>(u));
            let zg_v = _mm_xor_si128(
                zg_extra,
                _mm_xor_si128(_mm256_castsi256_si128(zg), _mm256_extracti128_si256::<1>(zg)),
            );
            (to_u128(d1_v), lin, to_u128(u_v), to_u128(zg_v))
        }

        let (d1, lin_out, u_mask, zg) = if has_avx2() {
            pass1_avx2::<GC_EQ_KG>(wa, plo, phi, akv, gc_p, kg_p, bb_p)
        } else {
            let b01 = _mm_set_epi64x(2, 1);
            let zero = _mm_setzero_si128();
            let mut d0_0 = zero;
            let mut d1_0 = zero;
            let mut d0_1 = zero;
            let mut d1_1 = zero;
            let mut u0 = zero;
            let mut u1 = zero;
            let mut zg0 = zero;
            let mut zg1 = zero;
            let gc128 = gc_p as *const __m128i;
            let kg128 = kg_p as *const __m128i;
            let akv128 = akv as *mut __m128i;
            for w in 0..wa {
                let lo_w = *plo.add(w);
                let hi_w = *phi.add(w);
                *plo.add(w) = 0;
                *phi.add(w) = 0;
                let base = w * 64;
                if lo_w == 0 {
                    std::ptr::write_bytes(akv.add(base), 0, 64);
                    let mut hw = hi_w;
                    while hw != 0 {
                        let a = base + hw.trailing_zeros() as usize;
                        hw &= hw - 1;
                        zg0 = _mm_xor_si128(zg0, _mm_loadu_si128(gc128.add(a)));
                    }
                    continue;
                }
                let mut bw = lo_w & *bb_p.add(w);
                while bw != 0 {
                    lin ^= *gc_p.add(base + bw.trailing_zeros() as usize);
                    bw &= bw - 1;
                }
                let mut lw = lo_w;
                let mut hw = hi_w;
                let mut gp = gc128.add(base);
                let mut ap = akv128.add(base);
                if GC_EQ_KG {
                    for _ in 0..32 {
                        let t01 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi64x(lw as i64), b01), zero);
                        lw >>= 2;
                        let eq0 = _mm_shuffle_epi32::<0x00>(t01);
                        let eq1 = _mm_shuffle_epi32::<0xAA>(t01);
                        let h01 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi64x(hw as i64), b01), zero);
                        hw >>= 2;
                        let heq0 = _mm_shuffle_epi32::<0x00>(h01);
                        let heq1 = _mm_shuffle_epi32::<0xAA>(h01);
                        let g0 = _mm_loadu_si128(gp);
                        let g1 = _mm_loadu_si128(gp.add(1));
                        gp = gp.add(2);
                        let a0 = _mm_andnot_si128(eq0, g0);
                        let a1 = _mm_andnot_si128(eq1, g1);
                        _mm_storeu_si128(ap, a0);
                        _mm_storeu_si128(ap.add(1), a1);
                        ap = ap.add(2);
                        d1_0 = _mm_xor_si128(d1_0, _mm_and_si128(d0_0, a0));
                        d0_0 = _mm_xor_si128(d0_0, a0);
                        d1_1 = _mm_xor_si128(d1_1, _mm_and_si128(d0_1, a1));
                        d0_1 = _mm_xor_si128(d0_1, a1);
                        u0 = _mm_or_si128(u0, a0);
                        u1 = _mm_or_si128(u1, a1);
                        zg0 = _mm_xor_si128(zg0, _mm_andnot_si128(heq0, g0));
                        zg1 = _mm_xor_si128(zg1, _mm_andnot_si128(heq1, g1));
                    }
                } else {
                    let mut kp = kg128.add(base);
                    for _ in 0..32 {
                        let t01 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi64x(lw as i64), b01), zero);
                        lw >>= 2;
                        let eq0 = _mm_shuffle_epi32::<0x00>(t01);
                        let eq1 = _mm_shuffle_epi32::<0xAA>(t01);
                        let h01 = _mm_cmpeq_epi32(_mm_and_si128(_mm_set1_epi64x(hw as i64), b01), zero);
                        hw >>= 2;
                        let heq0 = _mm_shuffle_epi32::<0x00>(h01);
                        let heq1 = _mm_shuffle_epi32::<0xAA>(h01);
                        let g0 = _mm_loadu_si128(gp);
                        let g1 = _mm_loadu_si128(gp.add(1));
                        gp = gp.add(2);
                        let a0 = _mm_andnot_si128(eq0, g0);
                        let a1 = _mm_andnot_si128(eq1, g1);
                        _mm_storeu_si128(ap, _mm_andnot_si128(eq0, _mm_loadu_si128(kp)));
                        _mm_storeu_si128(ap.add(1), _mm_andnot_si128(eq1, _mm_loadu_si128(kp.add(1))));
                        kp = kp.add(2);
                        ap = ap.add(2);
                        d1_0 = _mm_xor_si128(d1_0, _mm_and_si128(d0_0, a0));
                        d0_0 = _mm_xor_si128(d0_0, a0);
                        d1_1 = _mm_xor_si128(d1_1, _mm_and_si128(d0_1, a1));
                        d0_1 = _mm_xor_si128(d0_1, a1);
                        u0 = _mm_or_si128(u0, a0);
                        u1 = _mm_or_si128(u1, a1);
                        zg0 = _mm_xor_si128(zg0, _mm_andnot_si128(heq0, g0));
                        zg1 = _mm_xor_si128(zg1, _mm_andnot_si128(heq1, g1));
                    }
                }
            }
            let d1_v = _mm_xor_si128(_mm_xor_si128(d1_0, d1_1), _mm_and_si128(d0_0, d0_1));
            (
                to_u128(d1_v),
                lin,
                to_u128(_mm_or_si128(u0, u1)),
                to_u128(_mm_xor_si128(zg0, zg1)),
            )
        };
        let zero = _mm_setzero_si128();
        let akv128 = akv as *const __m128i;
        let col128 = col_p as *mut __m128i;
        let u_lo = u_mask as u64;
        let n_lo = r_dim.min(64);
        for j in 0..n_lo {
            if ((u_lo >> j) & 1) == 0 {
                _mm_storeu_si128(col128.add(j), zero);
                continue;
            }
            gather_col_sse2(j, sj_off, sj_ax, akv128, col128, zero);
        }
        let u_hi = (u_mask >> 64) as u64;
        for j in 64..r_dim {
            if ((u_hi >> (j - 64)) & 1) == 0 {
                _mm_storeu_si128(col128.add(j), zero);
                continue;
            }
            gather_col_sse2(j, sj_off, sj_ax, akv128, col128, zero);
        }
        return (d1, lin_out, u_mask, zg);
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let mut d0_0 = 0u128;
        let mut d1_0 = 0u128;
        let mut d0_1 = 0u128;
        let mut d1_1 = 0u128;
        let mut d0_2 = 0u128;
        let mut d1_2 = 0u128;
        let mut d0_3 = 0u128;
        let mut d1_3 = 0u128;
        let mut u0 = 0u128;
        let mut u1 = 0u128;
        let mut u2 = 0u128;
        let mut u3 = 0u128;
        let mut zg0 = 0u128;
        let mut zg1 = 0u128;
        let mut zg2 = 0u128;
        let mut zg3 = 0u128;
        for w in 0..wa {
            let lo_w = *plo.add(w);
            let hi_w = *phi.add(w);
            *plo.add(w) = 0;
            *phi.add(w) = 0;
            let base = w * 64;
            if lo_w == 0 {
                std::ptr::write_bytes(akv.add(base), 0, 64);
                let mut hw = hi_w;
                while hw != 0 {
                    zg0 ^= *gc_p.add(base + hw.trailing_zeros() as usize);
                    hw &= hw - 1;
                }
                continue;
            }
            let mut bw = lo_w & *bb_p.add(w);
            while bw != 0 {
                lin ^= *gc_p.add(base + bw.trailing_zeros() as usize);
                bw &= bw - 1;
            }
            let mut lw = lo_w;
            let mut hw = hi_w;
            let mut idx = base;
            for _ in 0..16 {
                let m0 = 0u128.wrapping_sub((lw & 1) as u128);
                let m1 = 0u128.wrapping_sub(((lw >> 1) & 1) as u128);
                let m2 = 0u128.wrapping_sub(((lw >> 2) & 1) as u128);
                let m3 = 0u128.wrapping_sub(((lw >> 3) & 1) as u128);
                lw >>= 4;
                let h0 = 0u128.wrapping_sub((hw & 1) as u128);
                let h1 = 0u128.wrapping_sub(((hw >> 1) & 1) as u128);
                let h2 = 0u128.wrapping_sub(((hw >> 2) & 1) as u128);
                let h3 = 0u128.wrapping_sub(((hw >> 3) & 1) as u128);
                hw >>= 4;
                let g0 = *gc_p.add(idx);
                let g1 = *gc_p.add(idx + 1);
                let g2 = *gc_p.add(idx + 2);
                let g3 = *gc_p.add(idx + 3);
                let a0 = g0 & m0;
                let a1 = g1 & m1;
                let a2 = g2 & m2;
                let a3 = g3 & m3;
                if GC_EQ_KG {
                    *akv.add(idx) = a0;
                    *akv.add(idx + 1) = a1;
                    *akv.add(idx + 2) = a2;
                    *akv.add(idx + 3) = a3;
                } else {
                    *akv.add(idx) = *kg_p.add(idx) & m0;
                    *akv.add(idx + 1) = *kg_p.add(idx + 1) & m1;
                    *akv.add(idx + 2) = *kg_p.add(idx + 2) & m2;
                    *akv.add(idx + 3) = *kg_p.add(idx + 3) & m3;
                }
                d1_0 ^= d0_0 & a0; d0_0 ^= a0;
                d1_1 ^= d0_1 & a1; d0_1 ^= a1;
                d1_2 ^= d0_2 & a2; d0_2 ^= a2;
                d1_3 ^= d0_3 & a3; d0_3 ^= a3;
                u0 |= a0; u1 |= a1; u2 |= a2; u3 |= a3;
                zg0 ^= g0 & h0; zg1 ^= g1 & h1; zg2 ^= g2 & h2; zg3 ^= g3 & h3;
                idx += 4;
            }
        }
        let s0_01 = d0_0 ^ d0_1;
        let s1_01 = d1_0 ^ d1_1 ^ (d0_0 & d0_1);
        let s0_23 = d0_2 ^ d0_3;
        let s1_23 = d1_2 ^ d1_3 ^ (d0_2 & d0_3);
        let d1 = s1_01 ^ s1_23 ^ (s0_01 & s0_23);
        let u_mask = (u0 | u1) | (u2 | u3);
        let zg = (zg0 ^ zg1) ^ (zg2 ^ zg3);
        std::ptr::write_bytes(col_p, 0, r_dim);
        for j in 0..r_dim {
            if ((u_mask >> j) & 1) == 0 {
                continue;
            }
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut acc0 = 0u128;
            let mut acc1 = 0u128;
            let mut acc2 = 0u128;
            let mut acc3 = 0u128;
            while k + 4 <= end {
                acc0 ^= *akv.add(*sj_ax.add(k) as usize);
                acc1 ^= *akv.add(*sj_ax.add(k + 1) as usize);
                acc2 ^= *akv.add(*sj_ax.add(k + 2) as usize);
                acc3 ^= *akv.add(*sj_ax.add(k + 3) as usize);
                k += 4;
            }
            let mut acc = (acc0 ^ acc1) ^ (acc2 ^ acc3);
            while k < end {
                acc ^= *akv.add(*sj_ax.add(k) as usize);
                k += 1;
            }
            *col_p.add(j) = acc;
        }
        (d1, lin, u_mask, zg)
    }
}

/// Native `u128` fully reduced RREF (pivot = highest bit), compacted to `rows[0..k]`.
/// Exploits sparsity: reduces `vj` only against overlapping pivots (`vj & pm`), and tracks
/// `seen_mask` (OR of accepted rows) to skip back-reduction whenever no earlier row has bit `pu`.
/// When back-reduction is needed, runs 4-way unrolled NEON `elim_single128`.
#[inline]
pub fn rref_high128(rows: &mut [u128], n: usize, pidx: &mut [i32; 128]) -> (usize, u128) {
    assert!(rows.len() >= n, "rref_high128: rows too short");
    let mut pm = 0u128;
    let mut seen_mask = 0u128;
    let mut k = 0usize;
    let base = rows.as_mut_ptr();
    unsafe {
        for j in 0..n {
            let mut vj = *base.add(j);
            let y = vj & pm;
            if y != 0 {
                let mut y_lo = y as u64;
                while y_lo != 0 {
                    let bit = y_lo.trailing_zeros() as usize;
                    y_lo &= y_lo - 1;
                    vj ^= *base.add(*pidx.get_unchecked(bit) as usize);
                }
                let mut y_hi = (y >> 64) as u64;
                while y_hi != 0 {
                    let bit = 64 + y_hi.trailing_zeros() as usize;
                    y_hi &= y_hi - 1;
                    vj ^= *base.add(*pidx.get_unchecked(bit) as usize);
                }
            }
            if vj == 0 {
                continue;
            }
            let pu = 127 - vj.leading_zeros() as usize;
            let pb = 1u128 << pu;
            if k > 0 && (seen_mask & pb) != 0 {
                elim_single128(base, k, pu, vj);
            }
            *base.add(k) = vj;
            *pidx.get_unchecked_mut(pu) = k as i32;
            pm |= pb;
            seen_mask |= vj;
            k += 1;
        }
    }
    (k, pm)
}

/// Emit the row indices of `rref_high128`'s echelon in descending pivot order.
#[inline]
pub fn rows_desc128(pm: u128, pidx: &[i32; 128], ord: &mut [i32; 128]) -> usize {
    let mut n = 0usize;
    let mut hi = (pm >> 64) as u64;
    while hi != 0 {
        let b = 63 - hi.leading_zeros() as usize;
        ord[n] = pidx[64 + b];
        n += 1;
        hi ^= 1u64 << b;
    }
    let mut lo = pm as u64;
    while lo != 0 {
        let b = 63 - lo.leading_zeros() as usize;
        ord[n] = pidx[b];
        n += 1;
        lo ^= 1u64 << b;
    }
    n
}

/// Native `u128` specialization of `law_kernelw::<2>` for `cw == 2` (`r_dim <= 128`).
/// Produces bit-for-bit identical `(npv, nker, kt, depj, pcol, om)` to `law_kernelw::<2>`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn law_kernel128(
    r_dim: usize,
    desc: bool,
    col: &[u128],
    d1: u128,
    lin: u128,
    kt: &mut [u128; 128],
    depj: &mut [i32; 128],
    pcol: &mut [i32; 128],
    om: &mut u128,
) -> (usize, usize) {
    assert!(r_dim <= 128 && col.len() >= r_dim, "law_kernel128: bad r_dim/col");
    let mut pvv = [0u128; 128];
    let mut pvc = [0u128; 128];
    let mut pidx = [0i32; 128];
    let mut pmk = 0u128;
    let mut npv = 0usize;
    let mut nker = 0usize;
    kt[..r_dim].fill(0);
    let d1_xor_lin = d1 ^ lin;

    for s in 0..r_dim {
        let j = if desc { r_dim - 1 - s } else { s };
        let mut tv = unsafe { *col.get_unchecked(j) };
        if tv == 0 {
            let kbit = 1u128 << nker;
            unsafe {
                *kt.get_unchecked_mut(j) |= kbit;
                *depj.get_unchecked_mut(nker) = j as i32;
            }
            if ((d1_xor_lin >> j) & 1) != 0 {
                *om ^= 1u128 << j;
            }
            nker += 1;
            continue;
        }
        let mut tc = 1u128 << j;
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
            let q = unsafe { *pidx.get_unchecked(bit) } as usize;
            tv ^= unsafe { *pvv.get_unchecked(q) };
            tc ^= unsafe { *pvc.get_unchecked(q) };
        }
        if tv != 0 {
            let tv_lo = tv as u64;
            let bit = if tv_lo != 0 {
                tv_lo.trailing_zeros() as usize
            } else {
                64 + ((tv >> 64) as u64).trailing_zeros() as usize
            };
            unsafe {
                *pvv.get_unchecked_mut(npv) = tv;
                *pvc.get_unchecked_mut(npv) = tc;
                *pidx.get_unchecked_mut(bit) = npv as i32;
                *pcol.get_unchecked_mut(npv) = j as i32;
            }
            pmk |= 1u128 << bit;
            npv += 1;
            continue;
        }
        let mut x_acc = 2u32 * (tc & d1).count_ones();
        let l_acc = (tc & lin).count_ones();
        let kbit = 1u128 << nker;
        let mut y_lo = tc as u64;
        while y_lo != 0 {
            let i = y_lo.trailing_zeros() as usize;
            y_lo &= y_lo - 1;
            unsafe {
                *kt.get_unchecked_mut(i) |= kbit;
                x_acc += (*col.get_unchecked(i) & tc).count_ones();
            }
        }
        let mut y_hi = (tc >> 64) as u64;
        while y_hi != 0 {
            let i = 64 + y_hi.trailing_zeros() as usize;
            y_hi &= y_hi - 1;
            unsafe {
                *kt.get_unchecked_mut(i) |= kbit;
                x_acc += (*col.get_unchecked(i) & tc).count_ones();
            }
        }
        if (((x_acc >> 1) ^ l_acc) & 1) != 0 {
            *om ^= 1u128 << j;
        }
        unsafe {
            *depj.get_unchecked_mut(nker) = j as i32;
        }
        nker += 1;
    }
    (npv, nker)
}

/// Right-looking vectorized `u128` specialization of `law_kernel128` (`desc == true`):
/// iterates ONLY over columns `j` in `u_mask` (descending), packs nonzero columns into
/// contiguous `vs`/`cs` arrays (no stack zero-init), eliminates each 4-pivot block across all
/// remaining columns via NEON M4RI `elim_m4ri4_128`, and emits `ker_tc[..nker_nz]` directly.
/// Bit-for-bit identical `(npv, nker_nz, pcol, depj_nz, om)` to `law_kernel128`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn law_kernel128_rl(
    u_mask: u128,
    col: &[u128],
    d1: u128,
    lin: u128,
    ker_tc: &mut [u128; 128],
    depj_nz: &mut [i32; 128],
    pcol: &mut [i32; 128],
    om: &mut u128,
) -> (usize, usize, u128) {
    if u_mask != 0 {
        let hi_bit = 127 - u_mask.leading_zeros() as usize;
        assert!(col.len() > hi_bit, "law_kernel128_rl: col too short for u_mask");
    }
    let mut vs_buf = std::mem::MaybeUninit::<[u128; 128]>::uninit();
    let mut cs_buf = std::mem::MaybeUninit::<[u128; 128]>::uninit();
    let mut js_buf = std::mem::MaybeUninit::<[i32; 128]>::uninit();
    let vs_p = vs_buf.as_mut_ptr() as *mut u128;
    let cs_p = cs_buf.as_mut_ptr() as *mut u128;
    let js_p = js_buf.as_mut_ptr() as *mut i32;

    let mut u_nz = u_mask;
    let d1_xor_lin = d1 ^ lin;
    let mut nc = 0usize;

    unsafe {
        let col_p = col.as_ptr();
        let mut hi = (u_mask >> 64) as u64;
        while hi != 0 {
            let b = 63 - hi.leading_zeros() as usize;
            hi ^= 1u64 << b;
            let j = 64 + b;
            let v = *col_p.add(j);
            if v == 0 {
                u_nz ^= 1u128 << j;
                if ((d1_xor_lin >> j) & 1) != 0 {
                    *om ^= 1u128 << j;
                }
            } else {
                *vs_p.add(nc) = v;
                *cs_p.add(nc) = 1u128 << j;
                *js_p.add(nc) = j as i32;
                nc += 1;
            }
        }
        let mut lo = u_mask as u64;
        while lo != 0 {
            let j = 63 - lo.leading_zeros() as usize;
            lo ^= 1u64 << j;
            let v = *col_p.add(j);
            if v == 0 {
                u_nz ^= 1u128 << j;
                if ((d1_xor_lin >> j) & 1) != 0 {
                    *om ^= 1u128 << j;
                }
            } else {
                *vs_p.add(nc) = v;
                *cs_p.add(nc) = 1u128 << j;
                *js_p.add(nc) = j as i32;
                nc += 1;
            }
        }

        let mut suf_buf = std::mem::MaybeUninit::<[u128; 129]>::uninit();
        let suf_p = suf_buf.as_mut_ptr() as *mut u128;
        let mut s_or = 0u128;
        *suf_p.add(nc) = 0;
        let mut i = nc;
        while i > 0 {
            i -= 1;
            s_or |= *vs_p.add(i);
            *suf_p.add(i) = s_or;
        }

        let mut npv = 0usize;
        let mut nker_nz = 0usize;
        let mut piv_or = 0u128;
        let ker_tc_p = ker_tc.as_mut_ptr();
        let depj_p = depj_nz.as_mut_ptr();
        let pcol_p = pcol.as_mut_ptr();

        let mut blk_v = [0u128; 4];
        let mut blk_c = [0u128; 4];
        let mut blk_bm = [0u128; 4];
        let mut blk_b = [0usize; 4];
        let mut k_blk = 0usize;
        let mut idx = 0usize;

        while idx < nc {
            let mut tv = *vs_p.add(idx);
            let mut tc = *cs_p.add(idx);
            let j = *js_p.add(idx) as usize;
            for q in 0..k_blk {
                let m = 0u128.wrapping_sub(u128::from((tv & blk_bm[q]) != 0));
                tv ^= blk_v[q] & m;
                tc ^= blk_c[q] & m;
            }
            if tv != 0 {
                *pcol_p.add(npv) = j as i32;
                npv += 1;
                let tv_lo = tv as u64;
                let bit = if tv_lo != 0 {
                    tv_lo.trailing_zeros() as usize
                } else {
                    64 + ((tv >> 64) as u64).trailing_zeros() as usize
                };
                let bm = 1u128 << bit;
                for q in 0..k_blk {
                    let m = 0u128.wrapping_sub(u128::from((blk_v[q] & bm) != 0));
                    blk_v[q] ^= tv & m;
                    blk_c[q] ^= tc & m;
                }
                blk_v[k_blk] = tv;
                blk_c[k_blk] = tc;
                blk_bm[k_blk] = bm;
                blk_b[k_blk] = bit;
                k_blk += 1;
                idx += 1;
                if k_blk == 4 && idx < nc {
                    let rem = nc - idx;
                    let bmask = blk_bm[0] | blk_bm[1] | blk_bm[2] | blk_bm[3];
                    let hit = (*suf_p.add(idx) | piv_or) & bmask;
                    if hit != 0 {
                        if hit.count_ones() == 1 || rem < 8 {
                            for q in 0..4 {
                                if (hit & blk_bm[q]) != 0 {
                                    elim_pair128(
                                        vs_p.add(idx),
                                        cs_p.add(idx),
                                        rem,
                                        blk_b[q],
                                        blk_v[q],
                                        blk_c[q],
                                    );
                                    piv_or |= blk_v[q];
                                }
                            }
                        } else {
                            elim_m4ri4_128(
                                vs_p.add(idx),
                                cs_p.add(idx),
                                rem,
                                &blk_b,
                                &blk_v,
                                &blk_c,
                            );
                            for q in 0..4 {
                                if (hit & blk_bm[q]) != 0 {
                                    piv_or |= blk_v[q];
                                }
                            }
                        }
                    }
                    k_blk = 0;
                }
            } else {
                *ker_tc_p.add(nker_nz) = tc;
                *depj_p.add(nker_nz) = j as i32;
                // Mod-4 carry-save sum of col[i] over i in tc: since XOR_{i in tc} col[i] == 0,
                // s0 == 0 at loop end and ((x_acc >> 1) ^ l_acc) & 1 == popcnt((s1 ^ d1 ^ lin) & tc) & 1.
                // Eliminates per-element u128::count_ones() (~35-50/vec -> 1/vec).
                let s1_u128: u128;
                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                {
                    use core::arch::aarch64::*;
                    let col64 = col_p as *const u64;
                    let zero = vdupq_n_u64(0);
                    let mut s0_a = zero;
                    let mut s1_a = zero;
                    let mut s0_b = zero;
                    let mut s1_b = zero;
                    let mut y_lo = tc as u64;
                    let mut y_hi = (tc >> 64) as u64;
                    while y_lo != 0 && y_hi != 0 {
                        let i0 = y_lo.trailing_zeros() as usize;
                        y_lo &= y_lo - 1;
                        let i1 = 64 + y_hi.trailing_zeros() as usize;
                        y_hi &= y_hi - 1;
                        let v0 = vld1q_u64(col64.add(i0 * 2));
                        let v1 = vld1q_u64(col64.add(i1 * 2));
                        s1_a = veorq_u64(s1_a, vandq_u64(s0_a, v0));
                        s0_a = veorq_u64(s0_a, v0);
                        s1_b = veorq_u64(s1_b, vandq_u64(s0_b, v1));
                        s0_b = veorq_u64(s0_b, v1);
                    }
                    while y_lo != 0 {
                        let i0 = y_lo.trailing_zeros() as usize;
                        y_lo &= y_lo - 1;
                        let v0 = vld1q_u64(col64.add(i0 * 2));
                        s1_a = veorq_u64(s1_a, vandq_u64(s0_a, v0));
                        s0_a = veorq_u64(s0_a, v0);
                    }
                    while y_hi != 0 {
                        let i1 = 64 + y_hi.trailing_zeros() as usize;
                        y_hi &= y_hi - 1;
                        let v1 = vld1q_u64(col64.add(i1 * 2));
                        s1_b = veorq_u64(s1_b, vandq_u64(s0_b, v1));
                        s0_b = veorq_u64(s0_b, v1);
                    }
                    let s1_v = veorq_u64(veorq_u64(s1_a, s1_b), vandq_u64(s0_a, s0_b));
                    let mut out = 0u128;
                    vst1q_u64((&mut out as *mut u128) as *mut u64, s1_v);
                    s1_u128 = out;
                }
                #[cfg(target_arch = "x86_64")]
                {
                    #[target_feature(enable = "avx2")]
                    unsafe fn carry_save128_avx2(col_p: *const u128, tc: u128) -> u128 {
                        use core::arch::x86_64::*;
                        let col128 = col_p as *const __m128i;
                        let zero256 = _mm256_setzero_si256();
                        let mut s0_y = zero256;
                        let mut s1_y = zero256;
                        let mut y_lo = tc as u64;
                        let mut y_hi = (tc >> 64) as u64;
                        while y_lo != 0 && y_hi != 0 {
                            let i0 = y_lo.trailing_zeros() as usize;
                            y_lo &= y_lo - 1;
                            let i1 = 64 + y_hi.trailing_zeros() as usize;
                            y_hi &= y_hi - 1;
                            let v = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(col128.add(i0))),
                                _mm_loadu_si128(col128.add(i1)),
                            );
                            s1_y = _mm256_xor_si256(s1_y, _mm256_and_si256(s0_y, v));
                            s0_y = _mm256_xor_si256(s0_y, v);
                        }
                        while y_lo & y_lo.wrapping_sub(1) != 0 {
                            let i0 = y_lo.trailing_zeros() as usize;
                            y_lo &= y_lo - 1;
                            let i1 = y_lo.trailing_zeros() as usize;
                            y_lo &= y_lo - 1;
                            let v = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(col128.add(i0))),
                                _mm_loadu_si128(col128.add(i1)),
                            );
                            s1_y = _mm256_xor_si256(s1_y, _mm256_and_si256(s0_y, v));
                            s0_y = _mm256_xor_si256(s0_y, v);
                        }
                        while y_hi & y_hi.wrapping_sub(1) != 0 {
                            let i0 = 64 + y_hi.trailing_zeros() as usize;
                            y_hi &= y_hi - 1;
                            let i1 = 64 + y_hi.trailing_zeros() as usize;
                            y_hi &= y_hi - 1;
                            let v = _mm256_inserti128_si256::<1>(
                                _mm256_castsi128_si256(_mm_loadu_si128(col128.add(i0))),
                                _mm_loadu_si128(col128.add(i1)),
                            );
                            s1_y = _mm256_xor_si256(s1_y, _mm256_and_si256(s0_y, v));
                            s0_y = _mm256_xor_si256(s0_y, v);
                        }
                        let s0_a = _mm256_castsi256_si128(s0_y);
                        let s0_b = _mm256_extracti128_si256::<1>(s0_y);
                        let s1_a = _mm256_castsi256_si128(s1_y);
                        let s1_b = _mm256_extracti128_si256::<1>(s1_y);
                        let mut s0 = _mm_xor_si128(s0_a, s0_b);
                        let mut s1 =
                            _mm_xor_si128(_mm_xor_si128(s1_a, s1_b), _mm_and_si128(s0_a, s0_b));
                        if y_lo != 0 {
                            let v = _mm_loadu_si128(col128.add(y_lo.trailing_zeros() as usize));
                            s1 = _mm_xor_si128(s1, _mm_and_si128(s0, v));
                            s0 = _mm_xor_si128(s0, v);
                        }
                        if y_hi != 0 {
                            let v =
                                _mm_loadu_si128(col128.add(64 + y_hi.trailing_zeros() as usize));
                            s1 = _mm_xor_si128(s1, _mm_and_si128(s0, v));
                        }
                        let mut out = 0u128;
                        _mm_storeu_si128((&mut out as *mut u128) as *mut __m128i, s1);
                        out
                    }
                    if has_avx2() {
                        s1_u128 = carry_save128_avx2(col_p, tc);
                    } else {
                        use core::arch::x86_64::*;
                        let col128 = col_p as *const __m128i;
                        let zero = _mm_setzero_si128();
                        let mut s0_a = zero;
                        let mut s1_a = zero;
                        let mut s0_b = zero;
                        let mut s1_b = zero;
                        let mut y_lo = tc as u64;
                        let mut y_hi = (tc >> 64) as u64;
                        while y_lo != 0 && y_hi != 0 {
                            let i0 = y_lo.trailing_zeros() as usize;
                            y_lo &= y_lo - 1;
                            let i1 = 64 + y_hi.trailing_zeros() as usize;
                            y_hi &= y_hi - 1;
                            let v0 = _mm_loadu_si128(col128.add(i0));
                            let v1 = _mm_loadu_si128(col128.add(i1));
                            s1_a = _mm_xor_si128(s1_a, _mm_and_si128(s0_a, v0));
                            s0_a = _mm_xor_si128(s0_a, v0);
                            s1_b = _mm_xor_si128(s1_b, _mm_and_si128(s0_b, v1));
                            s0_b = _mm_xor_si128(s0_b, v1);
                        }
                        while y_lo != 0 {
                            let i0 = y_lo.trailing_zeros() as usize;
                            y_lo &= y_lo - 1;
                            let v0 = _mm_loadu_si128(col128.add(i0));
                            s1_a = _mm_xor_si128(s1_a, _mm_and_si128(s0_a, v0));
                            s0_a = _mm_xor_si128(s0_a, v0);
                        }
                        while y_hi != 0 {
                            let i1 = 64 + y_hi.trailing_zeros() as usize;
                            y_hi &= y_hi - 1;
                            let v1 = _mm_loadu_si128(col128.add(i1));
                            s1_b = _mm_xor_si128(s1_b, _mm_and_si128(s0_b, v1));
                            s0_b = _mm_xor_si128(s0_b, v1);
                        }
                        let s1_v =
                            _mm_xor_si128(_mm_xor_si128(s1_a, s1_b), _mm_and_si128(s0_a, s0_b));
                        let mut out = 0u128;
                        _mm_storeu_si128((&mut out as *mut u128) as *mut __m128i, s1_v);
                        s1_u128 = out;
                    }
                }
                #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
                {
                    let mut s0_a = 0u128;
                    let mut s1_a = 0u128;
                    let mut s0_b = 0u128;
                    let mut s1_b = 0u128;
                    let mut y_lo = tc as u64;
                    let mut y_hi = (tc >> 64) as u64;
                    while y_lo != 0 {
                        let i = y_lo.trailing_zeros() as usize;
                        y_lo &= y_lo - 1;
                        let v = *col_p.add(i);
                        s1_a ^= s0_a & v;
                        s0_a ^= v;
                    }
                    while y_hi != 0 {
                        let i = 64 + y_hi.trailing_zeros() as usize;
                        y_hi &= y_hi - 1;
                        let v = *col_p.add(i);
                        s1_b ^= s0_b & v;
                        s0_b ^= v;
                    }
                    debug_assert_eq!(s0_a ^ s0_b, 0);
                    s1_u128 = s1_a ^ s1_b ^ (s0_a & s0_b);
                }
                if (((s1_u128 ^ d1_xor_lin) & tc).count_ones() & 1) != 0 {
                    *om ^= 1u128 << j;
                }
                nker_nz += 1;
                idx += 1;
            }
        }
        (npv, nker_nz, u_nz)
    }
}

/// Completing gauge coordinates `S` (ascending) so `kappa -> (t | kappa|_S)` is injective on `V`.
pub fn gauge_completion<F>(
    n: usize,
    tb: &[u64],
    bw: usize,
    kw: usize,
    creator: &[usize],
    max_s: usize,
    mut kap: F,
) -> Vec<usize>
where
    F: FnMut(usize, &mut [u64]),
{
    let mut s_out = Vec::new();
    if max_s == 0 || kw == 0 {
        return s_out;
    }
    let mut made = vec![false; n];
    for &g in creator {
        made[g] = true;
    }
    let mut e3 = vec![0u64; max_s * kw];
    let mut vt = vec![0u64; bw];
    let mut x = vec![0u64; kw];
    let mut m3 = vec![0u64; kw];
    let mut p3 = vec![0usize; 64 * kw];
    let mut n3 = 0usize;

    for g in 0..n {
        if n3 >= max_s {
            break;
        }
        if made[g] {
            continue;
        }
        vt.copy_from_slice(&tb[g * bw..(g + 1) * bw]);
        x.fill(0);
        kap(g, &mut x);
        for u in (0..bw).rev() {
            while vt[u] != 0 {
                let bit = 63 - vt[u].leading_zeros() as usize;
                let c = creator[u * 64 + bit];
                let tc = &tb[c * bw..(c + 1) * bw];
                for q in 0..=u {
                    vt[q] ^= tc[q];
                }
                kap(c, &mut x);
            }
        }
        let mut q = 0usize;
        while q < kw {
            let h = x[q] & m3[q];
            if h == 0 {
                q += 1;
                continue;
            }
            let r = p3[q * 64 + h.trailing_zeros() as usize];
            let row = &e3[r * kw..(r + 1) * kw];
            for z in 0..kw {
                x[z] ^= row[z];
            }
        }
        let mut u = 0usize;
        while u < kw && x[u] == 0 {
            u += 1;
        }
        if u == kw {
            continue;
        }
        let p = u * 64 + x[u].trailing_zeros() as usize;
        p3[p] = n3;
        m3[u] |= x[u] & x[u].wrapping_neg();
        e3[n3 * kw..(n3 + 1) * kw].copy_from_slice(&x);
        n3 += 1;
        s_out.push(p);
    }
    s_out.sort_unstable();
    s_out
}

/// Word gather `kappa'' = (t | kappa|_S)`.
#[derive(Debug, Clone)]
pub struct GaugeSelect {
    mask: Vec<u64>,
    off: Vec<usize>,
}

impl GaugeSelect {
    pub fn new(s: &[usize], kw: usize, r_dim: usize) -> Self {
        let mut mask = vec![0u64; kw];
        let mut off = vec![0usize; kw];
        for &g in s {
            mask[g >> 6] |= 1u64 << (g & 63);
        }
        let mut o = r_dim;
        for u in 0..kw {
            off[u] = o;
            o += mask[u].count_ones() as usize;
        }
        Self { mask, off }
    }

    #[inline]
    pub fn apply(&self, t: &[u64], kappa: &[u64], out: &mut [u64]) {
        out.fill(0);
        let tw = t.len().min(out.len());
        out[..tw].copy_from_slice(&t[..tw]);
        let kw = kappa.len().min(self.mask.len());
        for u in 0..kw {
            let m = self.mask[u];
            if m == 0 {
                continue;
            }
            let g = pext_bits(kappa[u], m);
            let b = self.off[u];
            let w = b >> 6;
            let sh = b & 63;
            out[w] |= g << sh;
            if sh != 0 && (g >> (64 - sh)) != 0 {
                out[w + 1] |= g >> (64 - sh);
            }
        }
    }
}

const LINE_ALIGN: usize = if cfg!(any(target_os = "macos", target_arch = "aarch64")) {
    128
} else {
    64
};

/// Cache-line-aligned owned buffer padded to whole cache lines (128B on Apple Silicon/ARM64, 64B elsewhere).
pub struct LineBuf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    cap: usize,
    alloc_bytes: usize,
}

// SAFETY: LineBuf owns its heap allocation exclusively, identical to Vec<T>.
unsafe impl<T: Copy + Send> Send for LineBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for LineBuf<T> {}

/// Marker trait for `Copy + Default` primitive types for which an all-zero bit pattern is valid.
///
/// # Safety
/// Implementing types must be valid when initialized with all-zero bytes.
pub unsafe trait Zeroable: Copy + Default {}

macro_rules! impl_zeroable {
    ($($t:ty),* $(,)?) => {
        $(unsafe impl Zeroable for $t {})*
    };
}

impl_zeroable!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64, bool);

impl<T: Copy + Default> LineBuf<T> {
    pub fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
            alloc_bytes: 0,
        }
    }

    pub fn resize(&mut self, new_len: usize, val: T) {
        if new_len > self.cap {
            self.grow(new_len);
        }
        if new_len > self.len {
            // SAFETY: new_len <= self.cap, ptr is valid.
            unsafe {
                for i in self.len..new_len {
                    self.ptr.as_ptr().add(i).write(val);
                }
            }
        }
        self.len = new_len;
    }

    fn grow(&mut self, min_cap: usize) {
        let elem = std::mem::size_of::<T>();
        assert!(elem > 0, "LineBuf does not support zero-sized types");
        let new_cap = min_cap.max(self.cap.saturating_mul(2)).max(LINE_ALIGN / elem);
        let raw_bytes = new_cap.checked_mul(elem).expect("LineBuf size overflow");
        let alloc_bytes = (raw_bytes
            .checked_add(LINE_ALIGN - 1)
            .expect("LineBuf size overflow")
            / LINE_ALIGN)
            * LINE_ALIGN;
        let align = std::mem::align_of::<T>().max(LINE_ALIGN);
        let layout = Layout::from_size_align(alloc_bytes, align).expect("invalid LineBuf layout");
        // SAFETY: alloc_bytes >= LINE_ALIGN > 0.
        let new_raw = unsafe { alloc::alloc(layout) as *mut T };
        let Some(new_ptr) = NonNull::new(new_raw) else {
            alloc::handle_alloc_error(layout);
        };
        if self.len > 0 {
            // SAFETY: non-overlapping copy of old elements.
            unsafe {
                ptr::copy_nonoverlapping(self.ptr.as_ptr(), new_ptr.as_ptr(), self.len);
            }
        }
        self.dealloc_raw();
        self.ptr = new_ptr;
        self.cap = alloc_bytes / elem;
        self.alloc_bytes = alloc_bytes;
    }

    fn dealloc_raw(&mut self) {
        if self.alloc_bytes != 0 {
            let align = std::mem::align_of::<T>().max(LINE_ALIGN);
            let layout = Layout::from_size_align(self.alloc_bytes, align).unwrap();
            // SAFETY: allocated with same layout.
            unsafe {
                alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
            self.ptr = NonNull::dangling();
            self.cap = 0;
            self.alloc_bytes = 0;
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: ptr is valid for len elements (dangling valid for len == 0).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: ptr is valid for len elements.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    #[inline(always)]
    pub fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }
}

impl<T: Zeroable> LineBuf<T> {
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self::new();
        }
        let elem = std::mem::size_of::<T>();
        assert!(elem > 0, "LineBuf does not support zero-sized types");
        let raw_bytes = len.checked_mul(elem).expect("LineBuf size overflow");
        let alloc_bytes = (raw_bytes
            .checked_add(LINE_ALIGN - 1)
            .expect("LineBuf size overflow")
            / LINE_ALIGN)
            * LINE_ALIGN;
        let align = std::mem::align_of::<T>().max(LINE_ALIGN);
        let layout = Layout::from_size_align(alloc_bytes, align).expect("invalid LineBuf layout");
        // SAFETY: alloc_bytes >= LINE_ALIGN > 0 and T: Zeroable guarantees all-zero bytes are valid.
        let raw = unsafe { alloc::alloc_zeroed(layout) as *mut T };
        let Some(ptr) = NonNull::new(raw) else {
            alloc::handle_alloc_error(layout);
        };
        Self {
            ptr,
            len,
            cap: alloc_bytes / elem,
            alloc_bytes,
        }
    }
}

impl<T: Copy> Drop for LineBuf<T> {
    fn drop(&mut self) {
        if self.alloc_bytes != 0 {
            let align = std::mem::align_of::<T>().max(LINE_ALIGN);
            let layout = Layout::from_size_align(self.alloc_bytes, align).unwrap();
            // SAFETY: allocated with same layout.
            unsafe {
                alloc::dealloc(self.ptr.as_ptr() as *mut u8, layout);
            }
        }
    }
}

impl<T: Copy + Default> Default for LineBuf<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Copy + Default> std::ops::Deref for LineBuf<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy + Default> std::ops::DerefMut for LineBuf<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

/// Advise transparent huge pages on Linux for large allocations (no-op elsewhere).
#[inline]
pub fn advise_hugepage_raw(ptr: *const u8, bytes: usize) {
    #[cfg(target_os = "linux")]
    {
        const HUGE_BYTES: usize = 1 << 22;
        const MADV_HUGEPAGE: i32 = 14;
        if bytes >= HUGE_BYTES {
            extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
            }
            unsafe {
                madvise(ptr as *mut std::ffi::c_void, bytes, MADV_HUGEPAGE);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (ptr, bytes);
    }
}

/// Allocate a `Vec<T>` of length `len` without zero-initializing it (for POD types overwritten immediately).
///
/// # Safety
/// Caller must initialize all elements before reading them.
#[inline]
pub unsafe fn alloc_uninit_vec<T: Copy>(len: usize) -> Vec<T> {
    let mut v = Vec::with_capacity(len);
    advise_hugepage_raw(v.as_ptr() as *const u8, len * std::mem::size_of::<T>());
    v.set_len(len);
    v
}

/// Compact upper-triangle pair entries for 128-shot bit-sliced `buildG`.
/// `ij0 = i * r_dim + j` and `ij1 = j * r_dim + i` (fits in `u16` since `r_dim <= 128`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BsPair1 {
    pub ij0: u16,
    pub ij1: u16,
    pub a0: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BsPair2 {
    pub ij0: u16,
    pub ij1: u16,
    pub a0: u16,
    pub a1: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BsPair3 {
    pub ij0: u16,
    pub ij1: u16,
    pub a0: u16,
    pub a1: u16,
    pub a2: u16,
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn neon_bit_transpose_8x8(v: [core::arch::aarch64::uint8x16_t; 8]) -> [core::arch::aarch64::uint8x16_t; 8] {
    use core::arch::aarch64::*;
    let m55 = vdupq_n_u8(0x55);
    let m33 = vdupq_n_u8(0x33);

    // Stage 1: swap bit 0 of vector index with bit 0 of bit index (stride 1).
    let a0 = vbslq_u8(m55, v[0], vshlq_n_u8::<1>(v[1]));
    let a1 = vbslq_u8(m55, vshrq_n_u8::<1>(v[0]), v[1]);
    let a2 = vbslq_u8(m55, v[2], vshlq_n_u8::<1>(v[3]));
    let a3 = vbslq_u8(m55, vshrq_n_u8::<1>(v[2]), v[3]);
    let a4 = vbslq_u8(m55, v[4], vshlq_n_u8::<1>(v[5]));
    let a5 = vbslq_u8(m55, vshrq_n_u8::<1>(v[4]), v[5]);
    let a6 = vbslq_u8(m55, v[6], vshlq_n_u8::<1>(v[7]));
    let a7 = vbslq_u8(m55, vshrq_n_u8::<1>(v[6]), v[7]);

    // Stage 2: swap bit 1 of vector index with bit 1 of bit index (stride 2).
    let b0 = vbslq_u8(m33, a0, vshlq_n_u8::<2>(a2));
    let b2 = vbslq_u8(m33, vshrq_n_u8::<2>(a0), a2);
    let b1 = vbslq_u8(m33, a1, vshlq_n_u8::<2>(a3));
    let b3 = vbslq_u8(m33, vshrq_n_u8::<2>(a1), a3);
    let b4 = vbslq_u8(m33, a4, vshlq_n_u8::<2>(a6));
    let b6 = vbslq_u8(m33, vshrq_n_u8::<2>(a4), a6);
    let b5 = vbslq_u8(m33, a5, vshlq_n_u8::<2>(a7));
    let b7 = vbslq_u8(m33, vshrq_n_u8::<2>(a5), a7);

    // Stage 3: swap bit 2 of vector index with bit 2 of bit index (stride 4) via SLI/SRI.
    [
        vsliq_n_u8::<4>(b0, b4),
        vsliq_n_u8::<4>(b1, b5),
        vsliq_n_u8::<4>(b2, b6),
        vsliq_n_u8::<4>(b3, b7),
        vsriq_n_u8::<4>(b4, b0),
        vsriq_n_u8::<4>(b5, b1),
        vsriq_n_u8::<4>(b6, b2),
        vsriq_n_u8::<4>(b7, b3),
    ]
}

/// Transposes 8x8 byte matrices independently in the low 64-bit half and high 64-bit half
/// of 8 `uint8x16_t` vectors: `(vec_idx, byte_in_half)` <-> `(byte_in_half, vec_idx)`.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[inline(always)]
unsafe fn neon_byte_transpose_8x8(v: [core::arch::aarch64::uint8x16_t; 8]) -> [core::arch::aarch64::uint8x16_t; 8] {
    use core::arch::aarch64::*;
    let a0 = vreinterpretq_u16_u8(vtrn1q_u8(v[0], v[1]));
    let a1 = vreinterpretq_u16_u8(vtrn2q_u8(v[0], v[1]));
    let a2 = vreinterpretq_u16_u8(vtrn1q_u8(v[2], v[3]));
    let a3 = vreinterpretq_u16_u8(vtrn2q_u8(v[2], v[3]));
    let a4 = vreinterpretq_u16_u8(vtrn1q_u8(v[4], v[5]));
    let a5 = vreinterpretq_u16_u8(vtrn2q_u8(v[4], v[5]));
    let a6 = vreinterpretq_u16_u8(vtrn1q_u8(v[6], v[7]));
    let a7 = vreinterpretq_u16_u8(vtrn2q_u8(v[6], v[7]));

    let b0 = vreinterpretq_u32_u16(vtrn1q_u16(a0, a2));
    let b2 = vreinterpretq_u32_u16(vtrn2q_u16(a0, a2));
    let b1 = vreinterpretq_u32_u16(vtrn1q_u16(a1, a3));
    let b3 = vreinterpretq_u32_u16(vtrn2q_u16(a1, a3));
    let b4 = vreinterpretq_u32_u16(vtrn1q_u16(a4, a6));
    let b6 = vreinterpretq_u32_u16(vtrn2q_u16(a4, a6));
    let b5 = vreinterpretq_u32_u16(vtrn1q_u16(a5, a7));
    let b7 = vreinterpretq_u32_u16(vtrn2q_u16(a5, a7));

    [
        vreinterpretq_u8_u32(vtrn1q_u32(b0, b4)),
        vreinterpretq_u8_u32(vtrn1q_u32(b1, b5)),
        vreinterpretq_u8_u32(vtrn1q_u32(b2, b6)),
        vreinterpretq_u8_u32(vtrn1q_u32(b3, b7)),
        vreinterpretq_u8_u32(vtrn2q_u32(b0, b4)),
        vreinterpretq_u8_u32(vtrn2q_u32(b1, b5)),
        vreinterpretq_u8_u32(vtrn2q_u32(b2, b6)),
        vreinterpretq_u8_u32(vtrn2q_u32(b3, b7)),
    ]
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sse2_bit_transpose_8x8(
    v: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    let m55 = _mm_set1_epi8(0x55);
    let m33 = _mm_set1_epi8(0x33);
    let m0f = _mm_set1_epi8(0x0F);

    let a0 = _mm_or_si128(_mm_and_si128(m55, v[0]), _mm_andnot_si128(m55, _mm_slli_epi16::<1>(v[1])));
    let a1 = _mm_or_si128(_mm_and_si128(m55, _mm_srli_epi16::<1>(v[0])), _mm_andnot_si128(m55, v[1]));
    let a2 = _mm_or_si128(_mm_and_si128(m55, v[2]), _mm_andnot_si128(m55, _mm_slli_epi16::<1>(v[3])));
    let a3 = _mm_or_si128(_mm_and_si128(m55, _mm_srli_epi16::<1>(v[2])), _mm_andnot_si128(m55, v[3]));
    let a4 = _mm_or_si128(_mm_and_si128(m55, v[4]), _mm_andnot_si128(m55, _mm_slli_epi16::<1>(v[5])));
    let a5 = _mm_or_si128(_mm_and_si128(m55, _mm_srli_epi16::<1>(v[4])), _mm_andnot_si128(m55, v[5]));
    let a6 = _mm_or_si128(_mm_and_si128(m55, v[6]), _mm_andnot_si128(m55, _mm_slli_epi16::<1>(v[7])));
    let a7 = _mm_or_si128(_mm_and_si128(m55, _mm_srli_epi16::<1>(v[6])), _mm_andnot_si128(m55, v[7]));

    let b0 = _mm_or_si128(_mm_and_si128(m33, a0), _mm_andnot_si128(m33, _mm_slli_epi16::<2>(a2)));
    let b2 = _mm_or_si128(_mm_and_si128(m33, _mm_srli_epi16::<2>(a0)), _mm_andnot_si128(m33, a2));
    let b1 = _mm_or_si128(_mm_and_si128(m33, a1), _mm_andnot_si128(m33, _mm_slli_epi16::<2>(a3)));
    let b3 = _mm_or_si128(_mm_and_si128(m33, _mm_srli_epi16::<2>(a1)), _mm_andnot_si128(m33, a3));
    let b4 = _mm_or_si128(_mm_and_si128(m33, a4), _mm_andnot_si128(m33, _mm_slli_epi16::<2>(a6)));
    let b6 = _mm_or_si128(_mm_and_si128(m33, _mm_srli_epi16::<2>(a4)), _mm_andnot_si128(m33, a6));
    let b5 = _mm_or_si128(_mm_and_si128(m33, a5), _mm_andnot_si128(m33, _mm_slli_epi16::<2>(a7)));
    let b7 = _mm_or_si128(_mm_and_si128(m33, _mm_srli_epi16::<2>(a5)), _mm_andnot_si128(m33, a7));

    [
        _mm_or_si128(_mm_and_si128(m0f, b0), _mm_andnot_si128(m0f, _mm_slli_epi16::<4>(b4))),
        _mm_or_si128(_mm_and_si128(m0f, b1), _mm_andnot_si128(m0f, _mm_slli_epi16::<4>(b5))),
        _mm_or_si128(_mm_and_si128(m0f, b2), _mm_andnot_si128(m0f, _mm_slli_epi16::<4>(b6))),
        _mm_or_si128(_mm_and_si128(m0f, b3), _mm_andnot_si128(m0f, _mm_slli_epi16::<4>(b7))),
        _mm_or_si128(_mm_and_si128(m0f, _mm_srli_epi16::<4>(b0)), _mm_andnot_si128(m0f, b4)),
        _mm_or_si128(_mm_and_si128(m0f, _mm_srli_epi16::<4>(b1)), _mm_andnot_si128(m0f, b5)),
        _mm_or_si128(_mm_and_si128(m0f, _mm_srli_epi16::<4>(b2)), _mm_andnot_si128(m0f, b6)),
        _mm_or_si128(_mm_and_si128(m0f, _mm_srli_epi16::<4>(b3)), _mm_andnot_si128(m0f, b7)),
    ]
}

/// Transposes 8x8 byte matrices independently in the low 64-bit half and high 64-bit half
/// of 8 `__m128i` vectors: `(vec_idx, byte_in_half)` <-> `(byte_in_half, vec_idx)`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sse2_byte_transpose_8x8(
    v: [core::arch::x86_64::__m128i; 8],
) -> [core::arch::x86_64::__m128i; 8] {
    use core::arch::x86_64::*;
    let al0 = _mm_unpacklo_epi8(v[0], v[1]);
    let ah0 = _mm_unpackhi_epi8(v[0], v[1]);
    let al1 = _mm_unpacklo_epi8(v[2], v[3]);
    let ah1 = _mm_unpackhi_epi8(v[2], v[3]);
    let al2 = _mm_unpacklo_epi8(v[4], v[5]);
    let ah2 = _mm_unpackhi_epi8(v[4], v[5]);
    let al3 = _mm_unpacklo_epi8(v[6], v[7]);
    let ah3 = _mm_unpackhi_epi8(v[6], v[7]);

    let bl0 = _mm_unpacklo_epi16(al0, al1);
    let bl1 = _mm_unpackhi_epi16(al0, al1);
    let bl2 = _mm_unpacklo_epi16(al2, al3);
    let bl3 = _mm_unpackhi_epi16(al2, al3);
    let bh0 = _mm_unpacklo_epi16(ah0, ah1);
    let bh1 = _mm_unpackhi_epi16(ah0, ah1);
    let bh2 = _mm_unpacklo_epi16(ah2, ah3);
    let bh3 = _mm_unpackhi_epi16(ah2, ah3);

    let cl0 = _mm_unpacklo_epi32(bl0, bl2);
    let cl1 = _mm_unpackhi_epi32(bl0, bl2);
    let cl2 = _mm_unpacklo_epi32(bl1, bl3);
    let cl3 = _mm_unpackhi_epi32(bl1, bl3);
    let ch0 = _mm_unpacklo_epi32(bh0, bh2);
    let ch1 = _mm_unpackhi_epi32(bh0, bh2);
    let ch2 = _mm_unpacklo_epi32(bh1, bh3);
    let ch3 = _mm_unpackhi_epi32(bh1, bh3);

    [
        _mm_unpacklo_epi64(cl0, ch0),
        _mm_unpackhi_epi64(cl0, ch0),
        _mm_unpacklo_epi64(cl1, ch1),
        _mm_unpackhi_epi64(cl1, ch1),
        _mm_unpacklo_epi64(cl2, ch2),
        _mm_unpackhi_epi64(cl2, ch2),
        _mm_unpacklo_epi64(cl3, ch3),
        _mm_unpackhi_epi64(cl3, ch3),
    ]
}

/// AVX2 256-bit in-lane 8x8 bit transpose across all 32 bytes (2 independent 128-bit lanes).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_bit_transpose_8x8(
    v: [core::arch::x86_64::__m256i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::*;
    let m55 = _mm256_set1_epi8(0x55);
    let m33 = _mm256_set1_epi8(0x33);
    let m0f = _mm256_set1_epi8(0x0F);

    let a0 = _mm256_or_si256(_mm256_and_si256(m55, v[0]), _mm256_andnot_si256(m55, _mm256_slli_epi16::<1>(v[1])));
    let a1 = _mm256_or_si256(_mm256_and_si256(m55, _mm256_srli_epi16::<1>(v[0])), _mm256_andnot_si256(m55, v[1]));
    let a2 = _mm256_or_si256(_mm256_and_si256(m55, v[2]), _mm256_andnot_si256(m55, _mm256_slli_epi16::<1>(v[3])));
    let a3 = _mm256_or_si256(_mm256_and_si256(m55, _mm256_srli_epi16::<1>(v[2])), _mm256_andnot_si256(m55, v[3]));
    let a4 = _mm256_or_si256(_mm256_and_si256(m55, v[4]), _mm256_andnot_si256(m55, _mm256_slli_epi16::<1>(v[5])));
    let a5 = _mm256_or_si256(_mm256_and_si256(m55, _mm256_srli_epi16::<1>(v[4])), _mm256_andnot_si256(m55, v[5]));
    let a6 = _mm256_or_si256(_mm256_and_si256(m55, v[6]), _mm256_andnot_si256(m55, _mm256_slli_epi16::<1>(v[7])));
    let a7 = _mm256_or_si256(_mm256_and_si256(m55, _mm256_srli_epi16::<1>(v[6])), _mm256_andnot_si256(m55, v[7]));

    let b0 = _mm256_or_si256(_mm256_and_si256(m33, a0), _mm256_andnot_si256(m33, _mm256_slli_epi16::<2>(a2)));
    let b2 = _mm256_or_si256(_mm256_and_si256(m33, _mm256_srli_epi16::<2>(a0)), _mm256_andnot_si256(m33, a2));
    let b1 = _mm256_or_si256(_mm256_and_si256(m33, a1), _mm256_andnot_si256(m33, _mm256_slli_epi16::<2>(a3)));
    let b3 = _mm256_or_si256(_mm256_and_si256(m33, _mm256_srli_epi16::<2>(a1)), _mm256_andnot_si256(m33, a3));
    let b4 = _mm256_or_si256(_mm256_and_si256(m33, a4), _mm256_andnot_si256(m33, _mm256_slli_epi16::<2>(a6)));
    let b6 = _mm256_or_si256(_mm256_and_si256(m33, _mm256_srli_epi16::<2>(a4)), _mm256_andnot_si256(m33, a6));
    let b5 = _mm256_or_si256(_mm256_and_si256(m33, a5), _mm256_andnot_si256(m33, _mm256_slli_epi16::<2>(a7)));
    let b7 = _mm256_or_si256(_mm256_and_si256(m33, _mm256_srli_epi16::<2>(a5)), _mm256_andnot_si256(m33, a7));

    [
        _mm256_or_si256(_mm256_and_si256(m0f, b0), _mm256_andnot_si256(m0f, _mm256_slli_epi16::<4>(b4))),
        _mm256_or_si256(_mm256_and_si256(m0f, b1), _mm256_andnot_si256(m0f, _mm256_slli_epi16::<4>(b5))),
        _mm256_or_si256(_mm256_and_si256(m0f, b2), _mm256_andnot_si256(m0f, _mm256_slli_epi16::<4>(b6))),
        _mm256_or_si256(_mm256_and_si256(m0f, b3), _mm256_andnot_si256(m0f, _mm256_slli_epi16::<4>(b7))),
        _mm256_or_si256(_mm256_and_si256(m0f, _mm256_srli_epi16::<4>(b0)), _mm256_andnot_si256(m0f, b4)),
        _mm256_or_si256(_mm256_and_si256(m0f, _mm256_srli_epi16::<4>(b1)), _mm256_andnot_si256(m0f, b5)),
        _mm256_or_si256(_mm256_and_si256(m0f, _mm256_srli_epi16::<4>(b2)), _mm256_andnot_si256(m0f, b6)),
        _mm256_or_si256(_mm256_and_si256(m0f, _mm256_srli_epi16::<4>(b3)), _mm256_andnot_si256(m0f, b7)),
    ]
}

/// AVX2 256-bit in-lane 8x8 byte transpose independently in each of the four 64-bit quarters
/// (2 independent 128-bit lanes, matching `sse2_byte_transpose_8x8` per lane).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn avx2_byte_transpose_8x8(
    v: [core::arch::x86_64::__m256i; 8],
) -> [core::arch::x86_64::__m256i; 8] {
    use core::arch::x86_64::*;
    let al0 = _mm256_unpacklo_epi8(v[0], v[1]);
    let ah0 = _mm256_unpackhi_epi8(v[0], v[1]);
    let al1 = _mm256_unpacklo_epi8(v[2], v[3]);
    let ah1 = _mm256_unpackhi_epi8(v[2], v[3]);
    let al2 = _mm256_unpacklo_epi8(v[4], v[5]);
    let ah2 = _mm256_unpackhi_epi8(v[4], v[5]);
    let al3 = _mm256_unpacklo_epi8(v[6], v[7]);
    let ah3 = _mm256_unpackhi_epi8(v[6], v[7]);

    let bl0 = _mm256_unpacklo_epi16(al0, al1);
    let bl1 = _mm256_unpackhi_epi16(al0, al1);
    let bl2 = _mm256_unpacklo_epi16(al2, al3);
    let bl3 = _mm256_unpackhi_epi16(al2, al3);
    let bh0 = _mm256_unpacklo_epi16(ah0, ah1);
    let bh1 = _mm256_unpackhi_epi16(ah0, ah1);
    let bh2 = _mm256_unpacklo_epi16(ah2, ah3);
    let bh3 = _mm256_unpackhi_epi16(ah2, ah3);

    let cl0 = _mm256_unpacklo_epi32(bl0, bl2);
    let cl1 = _mm256_unpackhi_epi32(bl0, bl2);
    let cl2 = _mm256_unpacklo_epi32(bl1, bl3);
    let cl3 = _mm256_unpackhi_epi32(bl1, bl3);
    let ch0 = _mm256_unpacklo_epi32(bh0, bh2);
    let ch1 = _mm256_unpackhi_epi32(bh0, bh2);
    let ch2 = _mm256_unpacklo_epi32(bh1, bh3);
    let ch3 = _mm256_unpackhi_epi32(bh1, bh3);

    [
        _mm256_unpacklo_epi64(cl0, ch0),
        _mm256_unpackhi_epi64(cl0, ch0),
        _mm256_unpacklo_epi64(cl1, ch1),
        _mm256_unpackhi_epi64(cl1, ch1),
        _mm256_unpacklo_epi64(cl2, ch2),
        _mm256_unpackhi_epi64(cl2, ch2),
        _mm256_unpacklo_epi64(cl3, ch3),
        _mm256_unpackhi_epi64(cl3, ch3),
    ]
}

#[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
#[inline(always)]
fn transpose_8x8_u64(mut x: u64) -> u64 {
    let t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x = x ^ t ^ (t << 7);
    let t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x = x ^ t ^ (t << 14);
    let t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

/// Transpose 128 shots of a 64-bit word (`src[s * src_stride_u64]` for `s in 0..128`)
/// into 64 bit-sliced 128-shot masks (`dst[b]` for `b in 0..64`), where
/// `((dst[b] >> s) & 1) == ((src[s * src_stride_u64] >> b) & 1)`.
///
/// # Safety
/// `src` must be valid for `127 * src_stride_u64 + 1` `u64` reads and `dst` for 64 `u128` writes.
#[inline(always)]
pub unsafe fn transpose_128x64_to_64x128(
    src: *const u64,
    src_stride_u64: usize,
    dst: *mut u128,
) {
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let mut tmp_u = std::mem::MaybeUninit::<[[uint8x16_t; 8]; 8]>::uninit();
        let tmp = tmp_u.as_mut_ptr() as *mut [uint8x16_t; 8];
        for q in 0..8usize {
            let mut v_u = std::mem::MaybeUninit::<[uint8x16_t; 8]>::uninit();
            let vp = v_u.as_mut_ptr() as *mut uint8x16_t;
            for c in 0..8usize {
                let s0 = 8 * q + c;
                let s1 = 64 + s0;
                let lo = vld1_u64(src.add(s0 * src_stride_u64));
                let hi = vld1_u64(src.add(s1 * src_stride_u64));
                *vp.add(c) = vreinterpretq_u8_u64(vcombine_u64(lo, hi));
            }
            let d = neon_byte_transpose_8x8(v_u.assume_init());
            for k in 0..8usize {
                (*tmp.add(k))[q] = d[k];
            }
        }
        let dst64 = dst as *mut u64;
        for k in 0..8usize {
            let y = neon_byte_transpose_8x8(*tmp.add(k));
            let out = neon_bit_transpose_8x8(y);
            for b0 in 0..8usize {
                vst1q_u64(dst64.add((8 * k + b0) * 2), vreinterpretq_u64_u8(out[b0]));
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn transpose_128x64_to_64x128_avx2(
            src: *const u64,
            src_stride_u64: usize,
            dst: *mut u128,
        ) {
            use core::arch::x86_64::*;
            let mut tmp_u = std::mem::MaybeUninit::<[[__m128i; 8]; 8]>::uninit();
            let tmp = tmp_u.as_mut_ptr() as *mut [__m128i; 8];
            for qp in 0..4usize {
                let q0 = qp * 2;
                let q1 = q0 + 1;
                let mut v_u = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                let vp = v_u.as_mut_ptr() as *mut __m256i;
                for c in 0..8usize {
                    let s00 = 8 * q0 + c;
                    let s01 = 64 + s00;
                    let s10 = 8 * q1 + c;
                    let s11 = 64 + s10;
                    *vp.add(c) = _mm256_set_epi64x(
                        *src.add(s11 * src_stride_u64) as i64,
                        *src.add(s10 * src_stride_u64) as i64,
                        *src.add(s01 * src_stride_u64) as i64,
                        *src.add(s00 * src_stride_u64) as i64,
                    );
                }
                let d = avx2_byte_transpose_8x8(v_u.assume_init());
                for k in 0..8usize {
                    (*tmp.add(k))[q0] = _mm256_castsi256_si128(d[k]);
                    (*tmp.add(k))[q1] = _mm256_extracti128_si256::<1>(d[k]);
                }
            }
            let dst128 = dst as *mut __m128i;
            for kp in 0..4usize {
                let k0 = kp * 2;
                let k1 = k0 + 1;
                let mut u_u = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                let up = u_u.as_mut_ptr() as *mut __m256i;
                for q in 0..8usize {
                    *up.add(q) = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256((*tmp.add(k0))[q]),
                        (*tmp.add(k1))[q],
                    );
                }
                let y = avx2_byte_transpose_8x8(u_u.assume_init());
                let out = avx2_bit_transpose_8x8(y);
                for b0 in 0..8usize {
                    _mm_storeu_si128(dst128.add(8 * k0 + b0), _mm256_castsi256_si128(out[b0]));
                    _mm_storeu_si128(
                        dst128.add(8 * k1 + b0),
                        _mm256_extracti128_si256::<1>(out[b0]),
                    );
                }
            }
        }
        if has_avx2() {
            transpose_128x64_to_64x128_avx2(src, src_stride_u64, dst);
            return;
        }
        use core::arch::x86_64::*;
        let mut tmp_u = std::mem::MaybeUninit::<[[__m128i; 8]; 8]>::uninit();
        let tmp = tmp_u.as_mut_ptr() as *mut [__m128i; 8];
        for q in 0..8usize {
            let mut v_u = std::mem::MaybeUninit::<[__m128i; 8]>::uninit();
            let vp = v_u.as_mut_ptr() as *mut __m128i;
            for c in 0..8usize {
                let s0 = 8 * q + c;
                let s1 = 64 + s0;
                let lo = *src.add(s0 * src_stride_u64) as i64;
                let hi = *src.add(s1 * src_stride_u64) as i64;
                *vp.add(c) = _mm_set_epi64x(hi, lo);
            }
            let d = sse2_byte_transpose_8x8(v_u.assume_init());
            for k in 0..8usize {
                (*tmp.add(k))[q] = d[k];
            }
        }
        let dst128 = dst as *mut __m128i;
        for k in 0..8usize {
            let y = sse2_byte_transpose_8x8(*tmp.add(k));
            let out = sse2_bit_transpose_8x8(y);
            for b0 in 0..8usize {
                _mm_storeu_si128(dst128.add(8 * k + b0), out[b0]);
            }
        }
        return;
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let mut lo_out = [0u64; 64];
        let mut hi_out = [0u64; 64];
        for half in 0..2usize {
            let out_half = if half == 0 { &mut lo_out } else { &mut hi_out };
            for q in 0..8usize {
                let mut s = [0u64; 8];
                for c in 0..8usize {
                    s[c] = *src.add((64 * half + 8 * q + c) * src_stride_u64);
                }
                let sh = 8 * q;
                for k in 0..8usize {
                    let ks = 8 * k;
                    let packed = ((s[0] >> ks) & 0xFF)
                        | (((s[1] >> ks) & 0xFF) << 8)
                        | (((s[2] >> ks) & 0xFF) << 16)
                        | (((s[3] >> ks) & 0xFF) << 24)
                        | (((s[4] >> ks) & 0xFF) << 32)
                        | (((s[5] >> ks) & 0xFF) << 40)
                        | (((s[6] >> ks) & 0xFF) << 48)
                        | (((s[7] >> ks) & 0xFF) << 56);
                    let tr = transpose_8x8_u64(packed);
                    for b0 in 0..8usize {
                        out_half[8 * k + b0] |= ((tr >> (8 * b0)) & 0xFF) << sh;
                    }
                }
            }
        }
        for b in 0..64usize {
            *dst.add(b) = (lo_out[b] as u128) | ((hi_out[b] as u128) << 64);
        }
    }
}

/// Transpose `m` (`0 <= m <= 64`) bit-sliced 128-shot masks `src[0..m]` into 128 `u64` words
/// `dst[s * dst_stride_u64]` (`s in 0..128`), where bits `r < m` hold `(src[r] >> s) & 1`
/// and bits `r >= m` are zero. `blk_mask` bit `k` (`0..8`) may be 0 only if `src[8*k..8*k+8]`
/// are all guaranteed zero.
///
/// # Safety
/// `src` must be valid for `m` `u128` reads and `dst` for `127 * dst_stride_u64 + 1` `u64` writes.
#[inline(always)]
pub unsafe fn transpose_mx128_to_128x64(
    src: *const u128,
    m: usize,
    blk_mask: u8,
    dst: *mut u64,
    dst_stride_u64: usize,
) {
    debug_assert!(m <= 64);
    let nk = (m + 7) >> 3;
    let valid_mask: u8 = if nk >= 8 { 0xFF } else { (1u8 << nk) - 1 };
    let bm = blk_mask & valid_mask;
    if bm == 0 {
        for s in 0..128usize {
            *dst.add(s * dst_stride_u64) = 0;
        }
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let zero = vdupq_n_u8(0);
        let mut tmp = [[zero; 8]; 8];
        let src8 = src as *const u8;
        let full_k = m >> 3;
        for k in 0..nk {
            if ((bm >> k) & 1) == 0 {
                continue;
            }
            let base = k * 8;
            let v = if k < full_k {
                [
                    vld1q_u8(src8.add(base * 16)),
                    vld1q_u8(src8.add((base + 1) * 16)),
                    vld1q_u8(src8.add((base + 2) * 16)),
                    vld1q_u8(src8.add((base + 3) * 16)),
                    vld1q_u8(src8.add((base + 4) * 16)),
                    vld1q_u8(src8.add((base + 5) * 16)),
                    vld1q_u8(src8.add((base + 6) * 16)),
                    vld1q_u8(src8.add((base + 7) * 16)),
                ]
            } else {
                let mut v = [zero; 8];
                for i in 0..(m - base) {
                    v[i] = vld1q_u8(src8.add((base + i) * 16));
                }
                v
            };
            let y = neon_bit_transpose_8x8(v);
            let d = neon_byte_transpose_8x8(y);
            for q in 0..8usize {
                tmp[q][k] = d[q];
            }
        }
        if dst_stride_u64 == 1 {
            for q in 0..8usize {
                let o = neon_byte_transpose_8x8(tmp[q]);
                let o0 = vreinterpretq_u64_u8(o[0]);
                let o1 = vreinterpretq_u64_u8(o[1]);
                let o2 = vreinterpretq_u64_u8(o[2]);
                let o3 = vreinterpretq_u64_u8(o[3]);
                let o4 = vreinterpretq_u64_u8(o[4]);
                let o5 = vreinterpretq_u64_u8(o[5]);
                let o6 = vreinterpretq_u64_u8(o[6]);
                let o7 = vreinterpretq_u64_u8(o[7]);
                let b0 = 8 * q;
                let b1 = 64 + b0;
                vst1q_u64(dst.add(b0), vtrn1q_u64(o0, o1));
                vst1q_u64(dst.add(b0 + 2), vtrn1q_u64(o2, o3));
                vst1q_u64(dst.add(b0 + 4), vtrn1q_u64(o4, o5));
                vst1q_u64(dst.add(b0 + 6), vtrn1q_u64(o6, o7));
                vst1q_u64(dst.add(b1), vtrn2q_u64(o0, o1));
                vst1q_u64(dst.add(b1 + 2), vtrn2q_u64(o2, o3));
                vst1q_u64(dst.add(b1 + 4), vtrn2q_u64(o4, o5));
                vst1q_u64(dst.add(b1 + 6), vtrn2q_u64(o6, o7));
            }
        } else {
            for q in 0..8usize {
                let o = neon_byte_transpose_8x8(tmp[q]);
                for c in 0..8usize {
                    let oc = vreinterpretq_u64_u8(o[c]);
                    vst1q_lane_u64::<0>(dst.add((8 * q + c) * dst_stride_u64), oc);
                    vst1q_lane_u64::<1>(dst.add((64 + 8 * q + c) * dst_stride_u64), oc);
                }
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn transpose_mx128_to_128x64_avx2(
            src: *const u128,
            m: usize,
            nk: usize,
            bm: u8,
            dst: *mut u64,
            dst_stride_u64: usize,
        ) {
            use core::arch::x86_64::*;
            let zero128 = _mm_setzero_si128();
            let mut tmp = [[zero128; 8]; 8];
            let src128 = src as *const __m128i;
            let full_k = m >> 3;
            let mut ks = [0usize; 8];
            let mut n_act = 0usize;
            for k in 0..nk {
                if ((bm >> k) & 1) != 0 {
                    ks[n_act] = k;
                    n_act += 1;
                }
            }
            let mut idx = 0usize;
            while idx + 2 <= n_act {
                let k0 = ks[idx];
                let k1 = ks[idx + 1];
                let b0 = k0 * 8;
                let b1 = k1 * 8;
                let lim0 = if k0 < full_k { 8 } else { m - b0 };
                let lim1 = if k1 < full_k { 8 } else { m - b1 };
                let mut v = [_mm256_setzero_si256(); 8];
                for i in 0..8usize {
                    let lo = if i < lim0 {
                        _mm_loadu_si128(src128.add(b0 + i))
                    } else {
                        zero128
                    };
                    let hi = if i < lim1 {
                        _mm_loadu_si128(src128.add(b1 + i))
                    } else {
                        zero128
                    };
                    v[i] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                }
                let y = avx2_bit_transpose_8x8(v);
                let d = avx2_byte_transpose_8x8(y);
                for q in 0..8usize {
                    tmp[q][k0] = _mm256_castsi256_si128(d[q]);
                    tmp[q][k1] = _mm256_extracti128_si256::<1>(d[q]);
                }
                idx += 2;
            }
            if idx < n_act {
                let k = ks[idx];
                let base = k * 8;
                let lim = if k < full_k { 8 } else { m - base };
                let mut v = [zero128; 8];
                for i in 0..lim {
                    v[i] = _mm_loadu_si128(src128.add(base + i));
                }
                let y = sse2_bit_transpose_8x8(v);
                let d = sse2_byte_transpose_8x8(y);
                for q in 0..8usize {
                    tmp[q][k] = d[q];
                }
            }
            if dst_stride_u64 == 1 {
                for qp in 0..4usize {
                    let q0 = qp * 2;
                    let q1 = q0 + 1;
                    let mut u_u = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                    let up = u_u.as_mut_ptr() as *mut __m256i;
                    for k in 0..8usize {
                        *up.add(k) = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(tmp[q0][k]),
                            tmp[q1][k],
                        );
                    }
                    let o = avx2_byte_transpose_8x8(u_u.assume_init());
                    let b0 = 8 * q0;
                    let b1 = 64 + b0;
                    for p in 0..4usize {
                        let lo = _mm256_unpacklo_epi64(o[2 * p], o[2 * p + 1]);
                        let hi = _mm256_unpackhi_epi64(o[2 * p], o[2 * p + 1]);
                        _mm_storeu_si128(dst.add(b0 + 2 * p) as *mut __m128i, _mm256_castsi256_si128(lo));
                        _mm_storeu_si128(dst.add(b0 + 8 + 2 * p) as *mut __m128i, _mm256_extracti128_si256::<1>(lo));
                        _mm_storeu_si128(dst.add(b1 + 2 * p) as *mut __m128i, _mm256_castsi256_si128(hi));
                        _mm_storeu_si128(dst.add(b1 + 8 + 2 * p) as *mut __m128i, _mm256_extracti128_si256::<1>(hi));
                    }
                }
            } else {
                for qp in 0..4usize {
                    let q0 = qp * 2;
                    let q1 = q0 + 1;
                    let mut u_u = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                    let up = u_u.as_mut_ptr() as *mut __m256i;
                    for k in 0..8usize {
                        *up.add(k) = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(tmp[q0][k]),
                            tmp[q1][k],
                        );
                    }
                    let o = avx2_byte_transpose_8x8(u_u.assume_init());
                    for c in 0..8usize {
                        let o0 = _mm256_castsi256_si128(o[c]);
                        let o1 = _mm256_extracti128_si256::<1>(o[c]);
                        *dst.add((8 * q0 + c) * dst_stride_u64) = _mm_cvtsi128_si64(o0) as u64;
                        *dst.add((64 + 8 * q0 + c) * dst_stride_u64) =
                            _mm_cvtsi128_si64(_mm_unpackhi_epi64(o0, o0)) as u64;
                        *dst.add((8 * q1 + c) * dst_stride_u64) = _mm_cvtsi128_si64(o1) as u64;
                        *dst.add((64 + 8 * q1 + c) * dst_stride_u64) =
                            _mm_cvtsi128_si64(_mm_unpackhi_epi64(o1, o1)) as u64;
                    }
                }
            }
        }
        if has_avx2() {
            transpose_mx128_to_128x64_avx2(src, m, nk, bm, dst, dst_stride_u64);
            return;
        }
        use core::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let mut tmp = [[zero; 8]; 8];
        let src128 = src as *const __m128i;
        let full_k = m >> 3;
        for k in 0..nk {
            if ((bm >> k) & 1) == 0 {
                continue;
            }
            let base = k * 8;
            let v = if k < full_k {
                [
                    _mm_loadu_si128(src128.add(base)),
                    _mm_loadu_si128(src128.add(base + 1)),
                    _mm_loadu_si128(src128.add(base + 2)),
                    _mm_loadu_si128(src128.add(base + 3)),
                    _mm_loadu_si128(src128.add(base + 4)),
                    _mm_loadu_si128(src128.add(base + 5)),
                    _mm_loadu_si128(src128.add(base + 6)),
                    _mm_loadu_si128(src128.add(base + 7)),
                ]
            } else {
                let mut v = [zero; 8];
                for i in 0..(m - base) {
                    v[i] = _mm_loadu_si128(src128.add(base + i));
                }
                v
            };
            let y = sse2_bit_transpose_8x8(v);
            let d = sse2_byte_transpose_8x8(y);
            for q in 0..8usize {
                tmp[q][k] = d[q];
            }
        }
        if dst_stride_u64 == 1 {
            for q in 0..8usize {
                let o = sse2_byte_transpose_8x8(tmp[q]);
                let b0 = 8 * q;
                let b1 = 64 + b0;
                _mm_storeu_si128(dst.add(b0) as *mut __m128i, _mm_unpacklo_epi64(o[0], o[1]));
                _mm_storeu_si128(dst.add(b0 + 2) as *mut __m128i, _mm_unpacklo_epi64(o[2], o[3]));
                _mm_storeu_si128(dst.add(b0 + 4) as *mut __m128i, _mm_unpacklo_epi64(o[4], o[5]));
                _mm_storeu_si128(dst.add(b0 + 6) as *mut __m128i, _mm_unpacklo_epi64(o[6], o[7]));
                _mm_storeu_si128(dst.add(b1) as *mut __m128i, _mm_unpackhi_epi64(o[0], o[1]));
                _mm_storeu_si128(dst.add(b1 + 2) as *mut __m128i, _mm_unpackhi_epi64(o[2], o[3]));
                _mm_storeu_si128(dst.add(b1 + 4) as *mut __m128i, _mm_unpackhi_epi64(o[4], o[5]));
                _mm_storeu_si128(dst.add(b1 + 6) as *mut __m128i, _mm_unpackhi_epi64(o[6], o[7]));
            }
        } else {
            for q in 0..8usize {
                let o = sse2_byte_transpose_8x8(tmp[q]);
                for c in 0..8usize {
                    let oc = o[c];
                    *dst.add((8 * q + c) * dst_stride_u64) = _mm_cvtsi128_si64(oc) as u64;
                    *dst.add((64 + 8 * q + c) * dst_stride_u64) =
                        _mm_cvtsi128_si64(_mm_unpackhi_epi64(oc, oc)) as u64;
                }
            }
        }
        return;
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let mut out = [0u64; 128];
        for k in 0..nk {
            if ((bm >> k) & 1) == 0 {
                continue;
            }
            let base = k * 8;
            let mut r_lo = [0u64; 8];
            let mut r_hi = [0u64; 8];
            let lim = (m - base).min(8);
            for i in 0..lim {
                let v = *src.add(base + i);
                r_lo[i] = v as u64;
                r_hi[i] = (v >> 64) as u64;
            }
            let sh = 8 * k;
            for half in 0..2usize {
                let r = if half == 0 { &r_lo } else { &r_hi };
                for q in 0..8usize {
                    let qs = 8 * q;
                    let packed = ((r[0] >> qs) & 0xFF)
                        | (((r[1] >> qs) & 0xFF) << 8)
                        | (((r[2] >> qs) & 0xFF) << 16)
                        | (((r[3] >> qs) & 0xFF) << 24)
                        | (((r[4] >> qs) & 0xFF) << 32)
                        | (((r[5] >> qs) & 0xFF) << 40)
                        | (((r[6] >> qs) & 0xFF) << 48)
                        | (((r[7] >> qs) & 0xFF) << 56);
                    let tr = transpose_8x8_u64(packed);
                    let sb = 64 * half + 8 * q;
                    for c in 0..8usize {
                        out[sb + c] |= ((tr >> (8 * c)) & 0xFF) << sh;
                    }
                }
            }
        }
        for s in 0..128usize {
            *dst.add(s * dst_stride_u64) = out[s];
        }
    }
}

/// Transpose `m` (`0 <= m <= 128`) bit-sliced 128-shot masks `src[0..m]` into 128 `u128` words
/// `dst[s * dst_stride_u128]` (`s in 0..128`), where bits `r < m` hold `(src[r] >> s) & 1`
/// and bits `r >= m` are zero. `blk_mask` bit `k` (`0..16`) may be 0 only if `src[8*k..8*k+8]`
/// are all guaranteed zero.
///
/// # Safety
/// `src` must be valid for `m` `u128` reads and `dst` for `127 * dst_stride_u128 + 1` `u128` writes.
#[inline(always)]
pub unsafe fn transpose_mx128_to_128x128(
    src: *const u128,
    m: usize,
    blk_mask: u16,
    dst: *mut u128,
    dst_stride_u128: usize,
) {
    debug_assert!(m <= 128);
    let nk = (m + 7) >> 3;
    let valid_mask: u16 = if nk >= 16 { 0xFFFF } else { (1u16 << nk) - 1 };
    let bm = blk_mask & valid_mask;
    if bm == 0 {
        for s in 0..128usize {
            *dst.add(s * dst_stride_u128) = 0;
        }
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let zero = vdupq_n_u8(0);
        let zero64 = vdupq_n_u64(0);
        let has_lo = (bm & 0x00FF) != 0;
        let has_hi = (bm & 0xFF00) != 0;
        let mut tmp_lo = [[zero; 8]; 8];
        let mut tmp_hi = [[zero; 8]; 8];
        let src8 = src as *const u8;
        let full_k = m >> 3;

        if has_lo {
            let k_lim = nk.min(8);
            for k in 0..k_lim {
                if ((bm >> k) & 1) == 0 {
                    continue;
                }
                let base = k * 8;
                let v = if k < full_k {
                    [
                        vld1q_u8(src8.add(base * 16)),
                        vld1q_u8(src8.add((base + 1) * 16)),
                        vld1q_u8(src8.add((base + 2) * 16)),
                        vld1q_u8(src8.add((base + 3) * 16)),
                        vld1q_u8(src8.add((base + 4) * 16)),
                        vld1q_u8(src8.add((base + 5) * 16)),
                        vld1q_u8(src8.add((base + 6) * 16)),
                        vld1q_u8(src8.add((base + 7) * 16)),
                    ]
                } else {
                    let mut v = [zero; 8];
                    for i in 0..(m - base) {
                        v[i] = vld1q_u8(src8.add((base + i) * 16));
                    }
                    v
                };
                let y = neon_bit_transpose_8x8(v);
                let d = neon_byte_transpose_8x8(y);
                for q in 0..8usize {
                    tmp_lo[q][k] = d[q];
                }
            }
        }
        if has_hi {
            for k in 8..nk {
                if ((bm >> k) & 1) == 0 {
                    continue;
                }
                let base = k * 8;
                let v = if k < full_k {
                    [
                        vld1q_u8(src8.add(base * 16)),
                        vld1q_u8(src8.add((base + 1) * 16)),
                        vld1q_u8(src8.add((base + 2) * 16)),
                        vld1q_u8(src8.add((base + 3) * 16)),
                        vld1q_u8(src8.add((base + 4) * 16)),
                        vld1q_u8(src8.add((base + 5) * 16)),
                        vld1q_u8(src8.add((base + 6) * 16)),
                        vld1q_u8(src8.add((base + 7) * 16)),
                    ]
                } else {
                    let mut v = [zero; 8];
                    for i in 0..(m - base) {
                        v[i] = vld1q_u8(src8.add((base + i) * 16));
                    }
                    v
                };
                let y = neon_bit_transpose_8x8(v);
                let d = neon_byte_transpose_8x8(y);
                let kh = k - 8;
                for q in 0..8usize {
                    tmp_hi[q][kh] = d[q];
                }
            }
        }

        let dst64 = dst as *mut u64;
        let stride64 = dst_stride_u128 * 2;
        if has_lo && has_hi {
            for q in 0..8usize {
                let lo = neon_byte_transpose_8x8(tmp_lo[q]);
                let hi = neon_byte_transpose_8x8(tmp_hi[q]);
                for c in 0..8usize {
                    let lc = vreinterpretq_u64_u8(lo[c]);
                    let hc = vreinterpretq_u64_u8(hi[c]);
                    vst1q_u64(dst64.add((8 * q + c) * stride64), vtrn1q_u64(lc, hc));
                    vst1q_u64(dst64.add((64 + 8 * q + c) * stride64), vtrn2q_u64(lc, hc));
                }
            }
        } else if has_lo {
            for q in 0..8usize {
                let lo = neon_byte_transpose_8x8(tmp_lo[q]);
                for c in 0..8usize {
                    let lc = vreinterpretq_u64_u8(lo[c]);
                    vst1q_u64(dst64.add((8 * q + c) * stride64), vtrn1q_u64(lc, zero64));
                    vst1q_u64(dst64.add((64 + 8 * q + c) * stride64), vtrn2q_u64(lc, zero64));
                }
            }
        } else {
            for q in 0..8usize {
                let hi = neon_byte_transpose_8x8(tmp_hi[q]);
                for c in 0..8usize {
                    let hc = vreinterpretq_u64_u8(hi[c]);
                    vst1q_u64(dst64.add((8 * q + c) * stride64), vtrn1q_u64(zero64, hc));
                    vst1q_u64(dst64.add((64 + 8 * q + c) * stride64), vtrn2q_u64(zero64, hc));
                }
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        unsafe fn transpose_mx128_to_128x128_avx2(
            src: *const u128,
            m: usize,
            nk: usize,
            bm: u16,
            dst: *mut u128,
            dst_stride_u128: usize,
        ) {
            use core::arch::x86_64::*;
            let zero128 = _mm_setzero_si128();
            let has_lo = (bm & 0x00FF) != 0;
            let has_hi = (bm & 0xFF00) != 0;
            let mut tmp_lo = [[zero128; 8]; 8];
            let mut tmp_hi = [[zero128; 8]; 8];
            let src128 = src as *const __m128i;
            let full_k = m >> 3;

            let mut ks = [0usize; 16];
            let mut n_act = 0usize;
            for k in 0..nk {
                if ((bm >> k) & 1) != 0 {
                    ks[n_act] = k;
                    n_act += 1;
                }
            }
            let mut idx = 0usize;
            while idx + 2 <= n_act {
                let k0 = ks[idx];
                let k1 = ks[idx + 1];
                let b0 = k0 * 8;
                let b1 = k1 * 8;
                let lim0 = if k0 < full_k { 8 } else { m - b0 };
                let lim1 = if k1 < full_k { 8 } else { m - b1 };
                let mut v = [_mm256_setzero_si256(); 8];
                for i in 0..8usize {
                    let lo = if i < lim0 {
                        _mm_loadu_si128(src128.add(b0 + i))
                    } else {
                        zero128
                    };
                    let hi = if i < lim1 {
                        _mm_loadu_si128(src128.add(b1 + i))
                    } else {
                        zero128
                    };
                    v[i] = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                }
                let y = avx2_bit_transpose_8x8(v);
                let d = avx2_byte_transpose_8x8(y);
                for q in 0..8usize {
                    let d0 = _mm256_castsi256_si128(d[q]);
                    let d1 = _mm256_extracti128_si256::<1>(d[q]);
                    if k0 < 8 {
                        tmp_lo[q][k0] = d0;
                    } else {
                        tmp_hi[q][k0 - 8] = d0;
                    }
                    if k1 < 8 {
                        tmp_lo[q][k1] = d1;
                    } else {
                        tmp_hi[q][k1 - 8] = d1;
                    }
                }
                idx += 2;
            }
            if idx < n_act {
                let k = ks[idx];
                let base = k * 8;
                let lim = if k < full_k { 8 } else { m - base };
                let mut v = [zero128; 8];
                for i in 0..lim {
                    v[i] = _mm_loadu_si128(src128.add(base + i));
                }
                let y = sse2_bit_transpose_8x8(v);
                let d = sse2_byte_transpose_8x8(y);
                if k < 8 {
                    for q in 0..8usize {
                        tmp_lo[q][k] = d[q];
                    }
                } else {
                    let kh = k - 8;
                    for q in 0..8usize {
                        tmp_hi[q][kh] = d[q];
                    }
                }
            }

            let dst128 = dst as *mut __m128i;
            if has_lo && has_hi {
                for q in 0..8usize {
                    let mut u_u = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                    let up = u_u.as_mut_ptr() as *mut __m256i;
                    for k in 0..8usize {
                        *up.add(k) = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(tmp_lo[q][k]),
                            tmp_hi[q][k],
                        );
                    }
                    let lh = avx2_byte_transpose_8x8(u_u.assume_init());
                    for c in 0..8usize {
                        let lc = _mm256_castsi256_si128(lh[c]);
                        let hc = _mm256_extracti128_si256::<1>(lh[c]);
                        _mm_storeu_si128(
                            dst128.add((8 * q + c) * dst_stride_u128),
                            _mm_unpacklo_epi64(lc, hc),
                        );
                        _mm_storeu_si128(
                            dst128.add((64 + 8 * q + c) * dst_stride_u128),
                            _mm_unpackhi_epi64(lc, hc),
                        );
                    }
                }
            } else if has_lo {
                for qp in 0..4usize {
                    let q0 = qp * 2;
                    let q1 = q0 + 1;
                    let mut u_u = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                    let up = u_u.as_mut_ptr() as *mut __m256i;
                    for k in 0..8usize {
                        *up.add(k) = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(tmp_lo[q0][k]),
                            tmp_lo[q1][k],
                        );
                    }
                    let lo = avx2_byte_transpose_8x8(u_u.assume_init());
                    for c in 0..8usize {
                        let l0 = _mm256_castsi256_si128(lo[c]);
                        let l1 = _mm256_extracti128_si256::<1>(lo[c]);
                        _mm_storeu_si128(
                            dst128.add((8 * q0 + c) * dst_stride_u128),
                            _mm_unpacklo_epi64(l0, zero128),
                        );
                        _mm_storeu_si128(
                            dst128.add((64 + 8 * q0 + c) * dst_stride_u128),
                            _mm_unpackhi_epi64(l0, zero128),
                        );
                        _mm_storeu_si128(
                            dst128.add((8 * q1 + c) * dst_stride_u128),
                            _mm_unpacklo_epi64(l1, zero128),
                        );
                        _mm_storeu_si128(
                            dst128.add((64 + 8 * q1 + c) * dst_stride_u128),
                            _mm_unpackhi_epi64(l1, zero128),
                        );
                    }
                }
            } else {
                for qp in 0..4usize {
                    let q0 = qp * 2;
                    let q1 = q0 + 1;
                    let mut u_u = std::mem::MaybeUninit::<[__m256i; 8]>::uninit();
                    let up = u_u.as_mut_ptr() as *mut __m256i;
                    for k in 0..8usize {
                        *up.add(k) = _mm256_inserti128_si256::<1>(
                            _mm256_castsi128_si256(tmp_hi[q0][k]),
                            tmp_hi[q1][k],
                        );
                    }
                    let hi = avx2_byte_transpose_8x8(u_u.assume_init());
                    for c in 0..8usize {
                        let h0 = _mm256_castsi256_si128(hi[c]);
                        let h1 = _mm256_extracti128_si256::<1>(hi[c]);
                        _mm_storeu_si128(
                            dst128.add((8 * q0 + c) * dst_stride_u128),
                            _mm_unpacklo_epi64(zero128, h0),
                        );
                        _mm_storeu_si128(
                            dst128.add((64 + 8 * q0 + c) * dst_stride_u128),
                            _mm_unpackhi_epi64(zero128, h0),
                        );
                        _mm_storeu_si128(
                            dst128.add((8 * q1 + c) * dst_stride_u128),
                            _mm_unpacklo_epi64(zero128, h1),
                        );
                        _mm_storeu_si128(
                            dst128.add((64 + 8 * q1 + c) * dst_stride_u128),
                            _mm_unpackhi_epi64(zero128, h1),
                        );
                    }
                }
            }
        }
        if has_avx2() {
            transpose_mx128_to_128x128_avx2(src, m, nk, bm, dst, dst_stride_u128);
            return;
        }
        use core::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let has_lo = (bm & 0x00FF) != 0;
        let has_hi = (bm & 0xFF00) != 0;
        let mut tmp_lo = [[zero; 8]; 8];
        let mut tmp_hi = [[zero; 8]; 8];
        let src128 = src as *const __m128i;
        let full_k = m >> 3;

        if has_lo {
            let k_lim = nk.min(8);
            for k in 0..k_lim {
                if ((bm >> k) & 1) == 0 {
                    continue;
                }
                let base = k * 8;
                let v = if k < full_k {
                    [
                        _mm_loadu_si128(src128.add(base)),
                        _mm_loadu_si128(src128.add(base + 1)),
                        _mm_loadu_si128(src128.add(base + 2)),
                        _mm_loadu_si128(src128.add(base + 3)),
                        _mm_loadu_si128(src128.add(base + 4)),
                        _mm_loadu_si128(src128.add(base + 5)),
                        _mm_loadu_si128(src128.add(base + 6)),
                        _mm_loadu_si128(src128.add(base + 7)),
                    ]
                } else {
                    let mut v = [zero; 8];
                    for i in 0..(m - base) {
                        v[i] = _mm_loadu_si128(src128.add(base + i));
                    }
                    v
                };
                let y = sse2_bit_transpose_8x8(v);
                let d = sse2_byte_transpose_8x8(y);
                for q in 0..8usize {
                    tmp_lo[q][k] = d[q];
                }
            }
        }
        if has_hi {
            for k in 8..nk {
                if ((bm >> k) & 1) == 0 {
                    continue;
                }
                let base = k * 8;
                let v = if k < full_k {
                    [
                        _mm_loadu_si128(src128.add(base)),
                        _mm_loadu_si128(src128.add(base + 1)),
                        _mm_loadu_si128(src128.add(base + 2)),
                        _mm_loadu_si128(src128.add(base + 3)),
                        _mm_loadu_si128(src128.add(base + 4)),
                        _mm_loadu_si128(src128.add(base + 5)),
                        _mm_loadu_si128(src128.add(base + 6)),
                        _mm_loadu_si128(src128.add(base + 7)),
                    ]
                } else {
                    let mut v = [zero; 8];
                    for i in 0..(m - base) {
                        v[i] = _mm_loadu_si128(src128.add(base + i));
                    }
                    v
                };
                let y = sse2_bit_transpose_8x8(v);
                let d = sse2_byte_transpose_8x8(y);
                let kh = k - 8;
                for q in 0..8usize {
                    tmp_hi[q][kh] = d[q];
                }
            }
        }

        let dst128 = dst as *mut __m128i;
        if has_lo && has_hi {
            for q in 0..8usize {
                let lo = sse2_byte_transpose_8x8(tmp_lo[q]);
                let hi = sse2_byte_transpose_8x8(tmp_hi[q]);
                for c in 0..8usize {
                    _mm_storeu_si128(dst128.add((8 * q + c) * dst_stride_u128), _mm_unpacklo_epi64(lo[c], hi[c]));
                    _mm_storeu_si128(dst128.add((64 + 8 * q + c) * dst_stride_u128), _mm_unpackhi_epi64(lo[c], hi[c]));
                }
            }
        } else if has_lo {
            for q in 0..8usize {
                let lo = sse2_byte_transpose_8x8(tmp_lo[q]);
                for c in 0..8usize {
                    _mm_storeu_si128(dst128.add((8 * q + c) * dst_stride_u128), _mm_unpacklo_epi64(lo[c], zero));
                    _mm_storeu_si128(dst128.add((64 + 8 * q + c) * dst_stride_u128), _mm_unpackhi_epi64(lo[c], zero));
                }
            }
        } else {
            for q in 0..8usize {
                let hi = sse2_byte_transpose_8x8(tmp_hi[q]);
                for c in 0..8usize {
                    _mm_storeu_si128(dst128.add((8 * q + c) * dst_stride_u128), _mm_unpacklo_epi64(zero, hi[c]));
                    _mm_storeu_si128(dst128.add((64 + 8 * q + c) * dst_stride_u128), _mm_unpackhi_epi64(zero, hi[c]));
                }
            }
        }
        return;
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        let mut out_lo = [0u64; 128];
        let mut out_hi = [0u64; 128];
        for k in 0..nk {
            if ((bm >> k) & 1) == 0 {
                continue;
            }
            let base = k * 8;
            let mut r_lo = [0u64; 8];
            let mut r_hi = [0u64; 8];
            let lim = (m - base).min(8);
            for i in 0..lim {
                let v = *src.add(base + i);
                r_lo[i] = v as u64;
                r_hi[i] = (v >> 64) as u64;
            }
            let out_w = if k < 8 { &mut out_lo } else { &mut out_hi };
            let sh = 8 * (k & 7);
            for half in 0..2usize {
                let r = if half == 0 { &r_lo } else { &r_hi };
                for q in 0..8usize {
                    let qs = 8 * q;
                    let packed = ((r[0] >> qs) & 0xFF)
                        | (((r[1] >> qs) & 0xFF) << 8)
                        | (((r[2] >> qs) & 0xFF) << 16)
                        | (((r[3] >> qs) & 0xFF) << 24)
                        | (((r[4] >> qs) & 0xFF) << 32)
                        | (((r[5] >> qs) & 0xFF) << 40)
                        | (((r[6] >> qs) & 0xFF) << 48)
                        | (((r[7] >> qs) & 0xFF) << 56);
                    let tr = transpose_8x8_u64(packed);
                    let sb = 64 * half + 8 * q;
                    for c in 0..8usize {
                        out_w[sb + c] |= ((tr >> (8 * c)) & 0xFF) << sh;
                    }
                }
            }
        }
        for s in 0..128usize {
            *dst.add(s * dst_stride_u128) = (out_lo[s] as u128) | ((out_hi[s] as u128) << 64);
        }
    }
}

/// Shared bit-sliced core: transposes 128 shots of `(plo, phi)` into `(p_bs, h_bs)`,
/// accumulates `(zg_bs, d1_bs, lin_bs, u_bs)` + diagonal of `g_bs` over `sj_axes`/`bb_axes`,
/// and accumulates all symmetric off-diagonal pairs `(i, j)` into `g_bs`.
///
/// # Safety
/// Caller must ensure `g_bs` has length `r_dim * r_dim` with all structurally-zero entries
/// initialized to 0, `p_bs`/`h_bs` have length `wa * 64`, and all CSR indices are in bounds.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn build_g_bitsliced128_core(
    wa: usize,
    wa_stride: usize,
    r_dim: usize,
    plo_batch: *const u64,
    phi_batch: *const u64,
    sj_off: *const u32,
    sj_ax: *const u16,
    bb_off: *const u32,
    bb_ax: *const u16,
    p1: &[BsPair1],
    p2: &[BsPair2],
    p3: &[BsPair3],
    p4_ij: &[[u16; 2]],
    p4_off: &[u32],
    p4_ax: &[u16],
    p_bs: *mut u128,
    h_bs: *mut u128,
    g_bs: *mut u128,
    zg_bs: *mut u128,
    d1_bs: *mut u128,
    lin_bs: *mut u128,
    u_bs: *mut u128,
) {
    for w in 0..wa {
        transpose_128x64_to_64x128(plo_batch.add(w), wa_stride, p_bs.add(w * 64));
        transpose_128x64_to_64x128(phi_batch.add(w), wa_stride, h_bs.add(w * 64));
    }

    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use core::arch::aarch64::*;
        let zero = vdupq_n_u64(0);
        let p64 = p_bs as *const u64;
        let h64 = h_bs as *const u64;
        let g64 = g_bs as *mut u64;
        let zg64 = zg_bs as *mut u64;
        let d164 = d1_bs as *mut u64;
        let lin64 = lin_bs as *mut u64;
        let u64p = u_bs as *mut u64;

        // Pass A: per-row single-axis accumulations (zg, d0=diag(G), d1, u_mask, lin).
        for j in 0..r_dim {
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut d0_0 = zero;
            let mut d1_0 = zero;
            let mut d0_1 = zero;
            let mut d1_1 = zero;
            let mut d0_2 = zero;
            let mut d1_2 = zero;
            let mut d0_3 = zero;
            let mut d1_3 = zero;
            let mut u0 = zero;
            let mut u1 = zero;
            let mut z0 = zero;
            let mut z1 = zero;
            while k + 4 <= end {
                let a0 = *sj_ax.add(k) as usize;
                let a1 = *sj_ax.add(k + 1) as usize;
                let a2 = *sj_ax.add(k + 2) as usize;
                let a3 = *sj_ax.add(k + 3) as usize;
                let x0 = vld1q_u64(p64.add(a0 * 2));
                let x1 = vld1q_u64(p64.add(a1 * 2));
                let x2 = vld1q_u64(p64.add(a2 * 2));
                let x3 = vld1q_u64(p64.add(a3 * 2));
                d1_0 = veorq_u64(d1_0, vandq_u64(d0_0, x0));
                d0_0 = veorq_u64(d0_0, x0);
                d1_1 = veorq_u64(d1_1, vandq_u64(d0_1, x1));
                d0_1 = veorq_u64(d0_1, x1);
                d1_2 = veorq_u64(d1_2, vandq_u64(d0_2, x2));
                d0_2 = veorq_u64(d0_2, x2);
                d1_3 = veorq_u64(d1_3, vandq_u64(d0_3, x3));
                d0_3 = veorq_u64(d0_3, x3);
                u0 = vorrq_u64(u0, vorrq_u64(x0, x1));
                u1 = vorrq_u64(u1, vorrq_u64(x2, x3));
                let y0 = vld1q_u64(h64.add(a0 * 2));
                let y1 = vld1q_u64(h64.add(a1 * 2));
                let y2 = vld1q_u64(h64.add(a2 * 2));
                let y3 = vld1q_u64(h64.add(a3 * 2));
                z0 = veorq_u64(z0, veorq_u64(y0, y1));
                z1 = veorq_u64(z1, veorq_u64(y2, y3));
                k += 4;
            }
            let s01 = veorq_u64(d0_0, d0_1);
            let c01 = veorq_u64(veorq_u64(d1_0, d1_1), vandq_u64(d0_0, d0_1));
            let s23 = veorq_u64(d0_2, d0_3);
            let c23 = veorq_u64(veorq_u64(d1_2, d1_3), vandq_u64(d0_2, d0_3));
            let mut d0 = veorq_u64(s01, s23);
            let mut d1 = veorq_u64(veorq_u64(c01, c23), vandq_u64(s01, s23));
            let mut u = vorrq_u64(u0, u1);
            let mut z = veorq_u64(z0, z1);
            while k < end {
                let a = *sj_ax.add(k) as usize;
                let x = vld1q_u64(p64.add(a * 2));
                d1 = veorq_u64(d1, vandq_u64(d0, x));
                d0 = veorq_u64(d0, x);
                u = vorrq_u64(u, x);
                z = veorq_u64(z, vld1q_u64(h64.add(a * 2)));
                k += 1;
            }
            vst1q_u64(g64.add((j * r_dim + j) * 2), d0);
            vst1q_u64(d164.add(j * 2), d1);
            vst1q_u64(u64p.add(j * 2), u);
            vst1q_u64(zg64.add(j * 2), z);

            let mut bk = *bb_off.add(j) as usize;
            let bend = *bb_off.add(j + 1) as usize;
            let mut l0 = zero;
            let mut l1 = zero;
            while bk + 2 <= bend {
                let a0 = *bb_ax.add(bk) as usize;
                let a1 = *bb_ax.add(bk + 1) as usize;
                l0 = veorq_u64(l0, vld1q_u64(p64.add(a0 * 2)));
                l1 = veorq_u64(l1, vld1q_u64(p64.add(a1 * 2)));
                bk += 2;
            }
            let mut lin = veorq_u64(l0, l1);
            if bk < bend {
                let a = *bb_ax.add(bk) as usize;
                lin = veorq_u64(lin, vld1q_u64(p64.add(a * 2)));
            }
            vst1q_u64(lin64.add(j * 2), lin);
        }

        // Pass B: symmetric upper-triangle pairs grouped by intersection length (1, 2, 3, 4+).
        for pr in p1 {
            let v = vld1q_u64(p64.add((pr.a0 as usize) * 2));
            vst1q_u64(g64.add((pr.ij0 as usize) * 2), v);
            vst1q_u64(g64.add((pr.ij1 as usize) * 2), v);
        }
        for pr in p2 {
            let v = veorq_u64(
                vld1q_u64(p64.add((pr.a0 as usize) * 2)),
                vld1q_u64(p64.add((pr.a1 as usize) * 2)),
            );
            vst1q_u64(g64.add((pr.ij0 as usize) * 2), v);
            vst1q_u64(g64.add((pr.ij1 as usize) * 2), v);
        }
        for pr in p3 {
            let v = veorq_u64(
                veorq_u64(
                    vld1q_u64(p64.add((pr.a0 as usize) * 2)),
                    vld1q_u64(p64.add((pr.a1 as usize) * 2)),
                ),
                vld1q_u64(p64.add((pr.a2 as usize) * 2)),
            );
            vst1q_u64(g64.add((pr.ij0 as usize) * 2), v);
            vst1q_u64(g64.add((pr.ij1 as usize) * 2), v);
        }
        let p4_ax_p = p4_ax.as_ptr();
        let p4_off_p = p4_off.as_ptr();
        for (idx, &[ij0, ij1]) in p4_ij.iter().enumerate() {
            let mut k = *p4_off_p.add(idx) as usize;
            let end = *p4_off_p.add(idx + 1) as usize;
            let mut v0 = vld1q_u64(p64.add((*p4_ax_p.add(k) as usize) * 2));
            let mut v1 = vld1q_u64(p64.add((*p4_ax_p.add(k + 1) as usize) * 2));
            let mut v2 = vld1q_u64(p64.add((*p4_ax_p.add(k + 2) as usize) * 2));
            let mut v3 = vld1q_u64(p64.add((*p4_ax_p.add(k + 3) as usize) * 2));
            k += 4;
            while k + 4 <= end {
                v0 = veorq_u64(v0, vld1q_u64(p64.add((*p4_ax_p.add(k) as usize) * 2)));
                v1 = veorq_u64(v1, vld1q_u64(p64.add((*p4_ax_p.add(k + 1) as usize) * 2)));
                v2 = veorq_u64(v2, vld1q_u64(p64.add((*p4_ax_p.add(k + 2) as usize) * 2)));
                v3 = veorq_u64(v3, vld1q_u64(p64.add((*p4_ax_p.add(k + 3) as usize) * 2)));
                k += 4;
            }
            let mut v = veorq_u64(veorq_u64(v0, v1), veorq_u64(v2, v3));
            while k < end {
                v = veorq_u64(v, vld1q_u64(p64.add((*p4_ax_p.add(k) as usize) * 2)));
                k += 1;
            }
            vst1q_u64(g64.add((ij0 as usize) * 2), v);
            vst1q_u64(g64.add((ij1 as usize) * 2), v);
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn build_g_bitsliced128_core_avx2(
            r_dim: usize,
            p_bs: *const u128,
            h_bs: *const u128,
            sj_off: *const u32,
            sj_ax: *const u16,
            bb_off: *const u32,
            bb_ax: *const u16,
            p1: &[BsPair1],
            p2: &[BsPair2],
            p3: &[BsPair3],
            p4_ij: &[[u16; 2]],
            p4_off: &[u32],
            p4_ax: &[u16],
            g_bs: *mut u128,
            zg_bs: *mut u128,
            d1_bs: *mut u128,
            lin_bs: *mut u128,
            u_bs: *mut u128,
        ) {
            use core::arch::x86_64::*;
            let zero256 = _mm256_setzero_si256();
            let p128 = p_bs as *const __m128i;
            let h128 = h_bs as *const __m128i;
            let g128 = g_bs as *mut __m128i;
            let zg128 = zg_bs as *mut __m128i;
            let d1128 = d1_bs as *mut __m128i;
            let lin128 = lin_bs as *mut __m128i;
            let u128p = u_bs as *mut __m128i;

            for j in 0..r_dim {
                let mut k = *sj_off.add(j) as usize;
                let end = *sj_off.add(j + 1) as usize;
                let mut d0_a = zero256;
                let mut d1_a = zero256;
                let mut d0_b = zero256;
                let mut d1_b = zero256;
                let mut u_y = zero256;
                let mut z_y = zero256;
                while k + 4 <= end {
                    let a0 = *sj_ax.add(k) as usize;
                    let a1 = *sj_ax.add(k + 1) as usize;
                    let a2 = *sj_ax.add(k + 2) as usize;
                    let a3 = *sj_ax.add(k + 3) as usize;
                    let x01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(p128.add(a0))),
                        _mm_loadu_si128(p128.add(a1)),
                    );
                    let x23 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(p128.add(a2))),
                        _mm_loadu_si128(p128.add(a3)),
                    );
                    d1_a = _mm256_xor_si256(d1_a, _mm256_and_si256(d0_a, x01));
                    d0_a = _mm256_xor_si256(d0_a, x01);
                    d1_b = _mm256_xor_si256(d1_b, _mm256_and_si256(d0_b, x23));
                    d0_b = _mm256_xor_si256(d0_b, x23);
                    u_y = _mm256_or_si256(u_y, _mm256_or_si256(x01, x23));
                    let y01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(h128.add(a0))),
                        _mm_loadu_si128(h128.add(a1)),
                    );
                    let y23 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(h128.add(a2))),
                        _mm_loadu_si128(h128.add(a3)),
                    );
                    z_y = _mm256_xor_si256(z_y, _mm256_xor_si256(y01, y23));
                    k += 4;
                }
                let d0_ab = _mm256_xor_si256(d0_a, d0_b);
                let d1_ab = _mm256_xor_si256(
                    _mm256_xor_si256(d1_a, d1_b),
                    _mm256_and_si256(d0_a, d0_b),
                );
                let s0_lo = _mm256_castsi256_si128(d0_ab);
                let s0_hi = _mm256_extracti128_si256::<1>(d0_ab);
                let s1_lo = _mm256_castsi256_si128(d1_ab);
                let s1_hi = _mm256_extracti128_si256::<1>(d1_ab);
                let mut d0 = _mm_xor_si128(s0_lo, s0_hi);
                let mut d1 =
                    _mm_xor_si128(_mm_xor_si128(s1_lo, s1_hi), _mm_and_si128(s0_lo, s0_hi));
                let mut u =
                    _mm_or_si128(_mm256_castsi256_si128(u_y), _mm256_extracti128_si256::<1>(u_y));
                let mut z =
                    _mm_xor_si128(_mm256_castsi256_si128(z_y), _mm256_extracti128_si256::<1>(z_y));
                while k < end {
                    let a = *sj_ax.add(k) as usize;
                    let x = _mm_loadu_si128(p128.add(a));
                    d1 = _mm_xor_si128(d1, _mm_and_si128(d0, x));
                    d0 = _mm_xor_si128(d0, x);
                    u = _mm_or_si128(u, x);
                    z = _mm_xor_si128(z, _mm_loadu_si128(h128.add(a)));
                    k += 1;
                }
                _mm_storeu_si128(g128.add(j * r_dim + j), d0);
                _mm_storeu_si128(d1128.add(j), d1);
                _mm_storeu_si128(u128p.add(j), u);
                _mm_storeu_si128(zg128.add(j), z);

                let mut bk = *bb_off.add(j) as usize;
                let bend = *bb_off.add(j + 1) as usize;
                let mut l_y = zero256;
                while bk + 2 <= bend {
                    let a0 = *bb_ax.add(bk) as usize;
                    let a1 = *bb_ax.add(bk + 1) as usize;
                    let pair = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(p128.add(a0))),
                        _mm_loadu_si128(p128.add(a1)),
                    );
                    l_y = _mm256_xor_si256(l_y, pair);
                    bk += 2;
                }
                let mut lin = _mm_xor_si128(
                    _mm256_castsi256_si128(l_y),
                    _mm256_extracti128_si256::<1>(l_y),
                );
                if bk < bend {
                    let a = *bb_ax.add(bk) as usize;
                    lin = _mm_xor_si128(lin, _mm_loadu_si128(p128.add(a)));
                }
                _mm_storeu_si128(lin128.add(j), lin);
            }

            for pr in p1 {
                let v = _mm_loadu_si128(p128.add(pr.a0 as usize));
                _mm_storeu_si128(g128.add(pr.ij0 as usize), v);
                _mm_storeu_si128(g128.add(pr.ij1 as usize), v);
            }
            for pr in p2 {
                let v = _mm_xor_si128(
                    _mm_loadu_si128(p128.add(pr.a0 as usize)),
                    _mm_loadu_si128(p128.add(pr.a1 as usize)),
                );
                _mm_storeu_si128(g128.add(pr.ij0 as usize), v);
                _mm_storeu_si128(g128.add(pr.ij1 as usize), v);
            }
            for pr in p3 {
                let v = _mm_xor_si128(
                    _mm_xor_si128(
                        _mm_loadu_si128(p128.add(pr.a0 as usize)),
                        _mm_loadu_si128(p128.add(pr.a1 as usize)),
                    ),
                    _mm_loadu_si128(p128.add(pr.a2 as usize)),
                );
                _mm_storeu_si128(g128.add(pr.ij0 as usize), v);
                _mm_storeu_si128(g128.add(pr.ij1 as usize), v);
            }
            let p4_ax_p = p4_ax.as_ptr();
            let p4_off_p = p4_off.as_ptr();
            for (idx, &[ij0, ij1]) in p4_ij.iter().enumerate() {
                let mut k = *p4_off_p.add(idx) as usize;
                let end = *p4_off_p.add(idx + 1) as usize;
                let mut v01 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(p128.add(*p4_ax_p.add(k) as usize))),
                    _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 1) as usize)),
                );
                let mut v23 = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(p128.add(*p4_ax_p.add(k + 2) as usize))),
                    _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 3) as usize)),
                );
                k += 4;
                while k + 4 <= end {
                    let n01 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(
                            p128.add(*p4_ax_p.add(k) as usize),
                        )),
                        _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 1) as usize)),
                    );
                    let n23 = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(
                            p128.add(*p4_ax_p.add(k + 2) as usize),
                        )),
                        _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 3) as usize)),
                    );
                    v01 = _mm256_xor_si256(v01, n01);
                    v23 = _mm256_xor_si256(v23, n23);
                    k += 4;
                }
                let vy = _mm256_xor_si256(v01, v23);
                let mut v = _mm_xor_si128(
                    _mm256_castsi256_si128(vy),
                    _mm256_extracti128_si256::<1>(vy),
                );
                while k < end {
                    v = _mm_xor_si128(v, _mm_loadu_si128(p128.add(*p4_ax_p.add(k) as usize)));
                    k += 1;
                }
                _mm_storeu_si128(g128.add(ij0 as usize), v);
                _mm_storeu_si128(g128.add(ij1 as usize), v);
            }
        }
        if has_avx2() {
            build_g_bitsliced128_core_avx2(
                r_dim, p_bs, h_bs, sj_off, sj_ax, bb_off, bb_ax, p1, p2, p3, p4_ij, p4_off, p4_ax,
                g_bs, zg_bs, d1_bs, lin_bs, u_bs,
            );
            return;
        }
        use core::arch::x86_64::*;
        let zero = _mm_setzero_si128();
        let p128 = p_bs as *const __m128i;
        let h128 = h_bs as *const __m128i;
        let g128 = g_bs as *mut __m128i;
        let zg128 = zg_bs as *mut __m128i;
        let d1128 = d1_bs as *mut __m128i;
        let lin128 = lin_bs as *mut __m128i;
        let u128p = u_bs as *mut __m128i;

        for j in 0..r_dim {
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut d0_0 = zero;
            let mut d1_0 = zero;
            let mut d0_1 = zero;
            let mut d1_1 = zero;
            let mut d0_2 = zero;
            let mut d1_2 = zero;
            let mut d0_3 = zero;
            let mut d1_3 = zero;
            let mut u0 = zero;
            let mut u1 = zero;
            let mut z0 = zero;
            let mut z1 = zero;
            while k + 4 <= end {
                let a0 = *sj_ax.add(k) as usize;
                let a1 = *sj_ax.add(k + 1) as usize;
                let a2 = *sj_ax.add(k + 2) as usize;
                let a3 = *sj_ax.add(k + 3) as usize;
                let x0 = _mm_loadu_si128(p128.add(a0));
                let x1 = _mm_loadu_si128(p128.add(a1));
                let x2 = _mm_loadu_si128(p128.add(a2));
                let x3 = _mm_loadu_si128(p128.add(a3));
                d1_0 = _mm_xor_si128(d1_0, _mm_and_si128(d0_0, x0));
                d0_0 = _mm_xor_si128(d0_0, x0);
                d1_1 = _mm_xor_si128(d1_1, _mm_and_si128(d0_1, x1));
                d0_1 = _mm_xor_si128(d0_1, x1);
                d1_2 = _mm_xor_si128(d1_2, _mm_and_si128(d0_2, x2));
                d0_2 = _mm_xor_si128(d0_2, x2);
                d1_3 = _mm_xor_si128(d1_3, _mm_and_si128(d0_3, x3));
                d0_3 = _mm_xor_si128(d0_3, x3);
                u0 = _mm_or_si128(u0, _mm_or_si128(x0, x1));
                u1 = _mm_or_si128(u1, _mm_or_si128(x2, x3));
                let y0 = _mm_loadu_si128(h128.add(a0));
                let y1 = _mm_loadu_si128(h128.add(a1));
                let y2 = _mm_loadu_si128(h128.add(a2));
                let y3 = _mm_loadu_si128(h128.add(a3));
                z0 = _mm_xor_si128(z0, _mm_xor_si128(y0, y1));
                z1 = _mm_xor_si128(z1, _mm_xor_si128(y2, y3));
                k += 4;
            }
            let s01 = _mm_xor_si128(d0_0, d0_1);
            let c01 = _mm_xor_si128(_mm_xor_si128(d1_0, d1_1), _mm_and_si128(d0_0, d0_1));
            let s23 = _mm_xor_si128(d0_2, d0_3);
            let c23 = _mm_xor_si128(_mm_xor_si128(d1_2, d1_3), _mm_and_si128(d0_2, d0_3));
            let mut d0 = _mm_xor_si128(s01, s23);
            let mut d1 = _mm_xor_si128(_mm_xor_si128(c01, c23), _mm_and_si128(s01, s23));
            let mut u = _mm_or_si128(u0, u1);
            let mut z = _mm_xor_si128(z0, z1);
            while k < end {
                let a = *sj_ax.add(k) as usize;
                let x = _mm_loadu_si128(p128.add(a));
                d1 = _mm_xor_si128(d1, _mm_and_si128(d0, x));
                d0 = _mm_xor_si128(d0, x);
                u = _mm_or_si128(u, x);
                z = _mm_xor_si128(z, _mm_loadu_si128(h128.add(a)));
                k += 1;
            }
            _mm_storeu_si128(g128.add(j * r_dim + j), d0);
            _mm_storeu_si128(d1128.add(j), d1);
            _mm_storeu_si128(u128p.add(j), u);
            _mm_storeu_si128(zg128.add(j), z);

            let mut bk = *bb_off.add(j) as usize;
            let bend = *bb_off.add(j + 1) as usize;
            let mut l0 = zero;
            let mut l1 = zero;
            while bk + 2 <= bend {
                let a0 = *bb_ax.add(bk) as usize;
                let a1 = *bb_ax.add(bk + 1) as usize;
                l0 = _mm_xor_si128(l0, _mm_loadu_si128(p128.add(a0)));
                l1 = _mm_xor_si128(l1, _mm_loadu_si128(p128.add(a1)));
                bk += 2;
            }
            let mut lin = _mm_xor_si128(l0, l1);
            if bk < bend {
                let a = *bb_ax.add(bk) as usize;
                lin = _mm_xor_si128(lin, _mm_loadu_si128(p128.add(a)));
            }
            _mm_storeu_si128(lin128.add(j), lin);
        }

        for pr in p1 {
            let v = _mm_loadu_si128(p128.add(pr.a0 as usize));
            _mm_storeu_si128(g128.add(pr.ij0 as usize), v);
            _mm_storeu_si128(g128.add(pr.ij1 as usize), v);
        }
        for pr in p2 {
            let v = _mm_xor_si128(
                _mm_loadu_si128(p128.add(pr.a0 as usize)),
                _mm_loadu_si128(p128.add(pr.a1 as usize)),
            );
            _mm_storeu_si128(g128.add(pr.ij0 as usize), v);
            _mm_storeu_si128(g128.add(pr.ij1 as usize), v);
        }
        for pr in p3 {
            let v = _mm_xor_si128(
                _mm_xor_si128(
                    _mm_loadu_si128(p128.add(pr.a0 as usize)),
                    _mm_loadu_si128(p128.add(pr.a1 as usize)),
                ),
                _mm_loadu_si128(p128.add(pr.a2 as usize)),
            );
            _mm_storeu_si128(g128.add(pr.ij0 as usize), v);
            _mm_storeu_si128(g128.add(pr.ij1 as usize), v);
        }
        let p4_ax_p = p4_ax.as_ptr();
        let p4_off_p = p4_off.as_ptr();
        for (idx, &[ij0, ij1]) in p4_ij.iter().enumerate() {
            let mut k = *p4_off_p.add(idx) as usize;
            let end = *p4_off_p.add(idx + 1) as usize;
            let mut v0 = _mm_loadu_si128(p128.add(*p4_ax_p.add(k) as usize));
            let mut v1 = _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 1) as usize));
            let mut v2 = _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 2) as usize));
            let mut v3 = _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 3) as usize));
            k += 4;
            while k + 4 <= end {
                v0 = _mm_xor_si128(v0, _mm_loadu_si128(p128.add(*p4_ax_p.add(k) as usize)));
                v1 = _mm_xor_si128(v1, _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 1) as usize)));
                v2 = _mm_xor_si128(v2, _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 2) as usize)));
                v3 = _mm_xor_si128(v3, _mm_loadu_si128(p128.add(*p4_ax_p.add(k + 3) as usize)));
                k += 4;
            }
            let mut v = _mm_xor_si128(_mm_xor_si128(v0, v1), _mm_xor_si128(v2, v3));
            while k < end {
                v = _mm_xor_si128(v, _mm_loadu_si128(p128.add(*p4_ax_p.add(k) as usize)));
                k += 1;
            }
            _mm_storeu_si128(g128.add(ij0 as usize), v);
            _mm_storeu_si128(g128.add(ij1 as usize), v);
        }
        return;
    }

    #[cfg(not(any(all(target_arch = "aarch64", target_endian = "little"), target_arch = "x86_64")))]
    {
        for j in 0..r_dim {
            let mut k = *sj_off.add(j) as usize;
            let end = *sj_off.add(j + 1) as usize;
            let mut d0 = 0u128;
            let mut d1 = 0u128;
            let mut u = 0u128;
            let mut z = 0u128;
            while k < end {
                let a = *sj_ax.add(k) as usize;
                let x = *p_bs.add(a);
                d1 ^= d0 & x;
                d0 ^= x;
                u |= x;
                z ^= *h_bs.add(a);
                k += 1;
            }
            *g_bs.add(j * r_dim + j) = d0;
            *d1_bs.add(j) = d1;
            *u_bs.add(j) = u;
            *zg_bs.add(j) = z;

            let mut bk = *bb_off.add(j) as usize;
            let bend = *bb_off.add(j + 1) as usize;
            let mut lin = 0u128;
            while bk < bend {
                lin ^= *p_bs.add(*bb_ax.add(bk) as usize);
                bk += 1;
            }
            *lin_bs.add(j) = lin;
        }
        for pr in p1 {
            let v = *p_bs.add(pr.a0 as usize);
            *g_bs.add(pr.ij0 as usize) = v;
            *g_bs.add(pr.ij1 as usize) = v;
        }
        for pr in p2 {
            let v = *p_bs.add(pr.a0 as usize) ^ *p_bs.add(pr.a1 as usize);
            *g_bs.add(pr.ij0 as usize) = v;
            *g_bs.add(pr.ij1 as usize) = v;
        }
        for pr in p3 {
            let v = *p_bs.add(pr.a0 as usize)
                ^ *p_bs.add(pr.a1 as usize)
                ^ *p_bs.add(pr.a2 as usize);
            *g_bs.add(pr.ij0 as usize) = v;
            *g_bs.add(pr.ij1 as usize) = v;
        }
        let p4_ax_p = p4_ax.as_ptr();
        let p4_off_p = p4_off.as_ptr();
        for (idx, &[ij0, ij1]) in p4_ij.iter().enumerate() {
            let mut k = *p4_off_p.add(idx) as usize;
            let end = *p4_off_p.add(idx + 1) as usize;
            let mut v = 0u128;
            while k < end {
                v ^= *p_bs.add(*p4_ax_p.add(k) as usize);
                k += 1;
            }
            *g_bs.add(ij0 as usize) = v;
            *g_bs.add(ij1 as usize) = v;
        }
    }
}

/// 128-shot bit-sliced `buildG` for symmetric `cw == 0` (`r_dim <= 64`, `tc_eq_kg == true`).
/// Writes per-shot `col[0..r_dim]` into `col_batch[s * col_stride .. +r_dim]` and per-shot
/// `(d1, lin, u_mask, zhi)` into `[u64; 128]` output arrays.
///
/// # Safety
/// All buffer lengths and CSR indices must match `wa`, `wa_stride`, `r_dim`, and `col_stride >= r_dim`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn build_g64_bitsliced128(
    wa: usize,
    wa_stride: usize,
    r_dim: usize,
    plo_batch: *const u64,
    phi_batch: *const u64,
    sj_off: *const u32,
    sj_ax: *const u16,
    bb_off: *const u32,
    bb_ax: *const u16,
    p1: &[BsPair1],
    p2: &[BsPair2],
    p3: &[BsPair3],
    p4_ij: &[[u16; 2]],
    p4_off: &[u32],
    p4_ax: &[u16],
    row_blk_mask: *const u16,
    p_bs: *mut u128,
    h_bs: *mut u128,
    g_bs: *mut u128,
    col_batch: *mut u64,
    col_stride: usize,
    d1_out: *mut u64,
    lin_out: *mut u64,
    u_out: *mut u64,
    zhi_out: *mut u64,
) {
    debug_assert!(r_dim <= 64);
    let mut zg_bs = std::mem::MaybeUninit::<[u128; 64]>::uninit();
    let mut d1_bs = std::mem::MaybeUninit::<[u128; 64]>::uninit();
    let mut lin_bs = std::mem::MaybeUninit::<[u128; 64]>::uninit();
    let mut u_bs = std::mem::MaybeUninit::<[u128; 64]>::uninit();
    let zg_p = zg_bs.as_mut_ptr() as *mut u128;
    let d1_p = d1_bs.as_mut_ptr() as *mut u128;
    let lin_p = lin_bs.as_mut_ptr() as *mut u128;
    let u_p = u_bs.as_mut_ptr() as *mut u128;

    build_g_bitsliced128_core(
        wa,
        wa_stride,
        r_dim,
        plo_batch,
        phi_batch,
        sj_off,
        sj_ax,
        bb_off,
        bb_ax,
        p1,
        p2,
        p3,
        p4_ij,
        p4_off,
        p4_ax,
        p_bs,
        h_bs,
        g_bs,
        zg_p,
        d1_p,
        lin_p,
        u_p,
    );

    transpose_mx128_to_128x64(zg_p, r_dim, 0xFF, zhi_out, 1);
    transpose_mx128_to_128x64(d1_p, r_dim, 0xFF, d1_out, 1);
    transpose_mx128_to_128x64(lin_p, r_dim, 0xFF, lin_out, 1);
    transpose_mx128_to_128x64(u_p, r_dim, 0xFF, u_out, 1);
    // 8-row L1-resident cache-line tiling: transpose 8 rows into an 8 KiB stack tile,
    // then stream 64 contiguous bytes per shot into col_batch (~8x fewer L1D/TLB misses).
    let mut tile = std::mem::MaybeUninit::<[u64; 8 * 128]>::uninit();
    let tile_p = tile.as_mut_ptr() as *mut u64;
    let mut i0 = 0usize;
    while i0 < r_dim {
        let cnt = (r_dim - i0).min(8);
        for bi in 0..cnt {
            transpose_mx128_to_128x64(
                g_bs.add((i0 + bi) * r_dim),
                r_dim,
                *row_blk_mask.add(i0 + bi) as u8,
                tile_p.add(bi),
                8,
            );
        }
        for s in 0..128usize {
            ptr::copy_nonoverlapping(tile_p.add(s * 8), col_batch.add(s * col_stride + i0), cnt);
        }
        i0 += cnt;
    }
}

/// 128-shot bit-sliced `buildG` for symmetric `cw == 2` (`r_dim <= 128`, `gc_eq_kg == true`).
/// Writes per-shot `col[0..r_dim]` into `col_batch[s * col_stride .. +r_dim]` and per-shot
/// `(d1, lin, u_mask, zg)` into `[u128; 128]` output arrays.
///
/// # Safety
/// All buffer lengths and CSR indices must match `wa`, `wa_stride`, `r_dim`, and `col_stride >= r_dim`.
#[allow(clippy::too_many_arguments)]
#[inline]
pub unsafe fn build_g128_bitsliced128(
    wa: usize,
    wa_stride: usize,
    r_dim: usize,
    plo_batch: *const u64,
    phi_batch: *const u64,
    sj_off: *const u32,
    sj_ax: *const u16,
    bb_off: *const u32,
    bb_ax: *const u16,
    p1: &[BsPair1],
    p2: &[BsPair2],
    p3: &[BsPair3],
    p4_ij: &[[u16; 2]],
    p4_off: &[u32],
    p4_ax: &[u16],
    row_blk_mask: *const u16,
    p_bs: *mut u128,
    h_bs: *mut u128,
    g_bs: *mut u128,
    col_batch: *mut u128,
    col_stride: usize,
    d1_out: *mut u128,
    lin_out: *mut u128,
    u_out: *mut u128,
    zg_out: *mut u128,
) {
    debug_assert!(r_dim <= 128);
    let mut zg_bs = std::mem::MaybeUninit::<[u128; 128]>::uninit();
    let mut d1_bs = std::mem::MaybeUninit::<[u128; 128]>::uninit();
    let mut lin_bs = std::mem::MaybeUninit::<[u128; 128]>::uninit();
    let mut u_bs = std::mem::MaybeUninit::<[u128; 128]>::uninit();
    let zg_p = zg_bs.as_mut_ptr() as *mut u128;
    let d1_p = d1_bs.as_mut_ptr() as *mut u128;
    let lin_p = lin_bs.as_mut_ptr() as *mut u128;
    let u_p = u_bs.as_mut_ptr() as *mut u128;

    build_g_bitsliced128_core(
        wa,
        wa_stride,
        r_dim,
        plo_batch,
        phi_batch,
        sj_off,
        sj_ax,
        bb_off,
        bb_ax,
        p1,
        p2,
        p3,
        p4_ij,
        p4_off,
        p4_ax,
        p_bs,
        h_bs,
        g_bs,
        zg_p,
        d1_p,
        lin_p,
        u_p,
    );

    transpose_mx128_to_128x128(zg_p, r_dim, 0xFFFF, zg_out, 1);
    transpose_mx128_to_128x128(d1_p, r_dim, 0xFFFF, d1_out, 1);
    transpose_mx128_to_128x128(lin_p, r_dim, 0xFFFF, lin_out, 1);
    transpose_mx128_to_128x128(u_p, r_dim, 0xFFFF, u_out, 1);
    // 8-row L1-resident cache-line tiling: 16 KiB stack tile -> 128B contiguous writes per shot.
    let mut tile = std::mem::MaybeUninit::<[u128; 8 * 128]>::uninit();
    let tile_p = tile.as_mut_ptr() as *mut u128;
    let mut i0 = 0usize;
    while i0 < r_dim {
        let cnt = (r_dim - i0).min(8);
        for bi in 0..cnt {
            transpose_mx128_to_128x128(
                g_bs.add((i0 + bi) * r_dim),
                r_dim,
                *row_blk_mask.add(i0 + bi),
                tile_p.add(bi),
                8,
            );
        }
        for s in 0..128usize {
            ptr::copy_nonoverlapping(tile_p.add(s * 8), col_batch.add(s * col_stride + i0), cnt);
        }
        i0 += cnt;
    }
}

#[cfg(test)]
mod bitsliced_tests {
    use super::*;

    #[test]
    fn test_pext_plan_exact_parity() {
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let edge_masks = [
            0u64,
            u64::MAX,
            1u64,
            1u64 << 63,
            0x5555_5555_5555_5555,
            0xAAAA_AAAA_AAAA_AAAA,
            0x0F0F_0F0F_0F0F_0F0F,
            0xFF00_FF00_00FF_00FF,
        ];
        for &m in &edge_masks {
            let plan = PextPlan::new(m);
            for _ in 0..200 {
                s = mix(s.wrapping_add(0x9E37_79B9_7F4A_7C15));
                assert_eq!(plan.apply(s), pext_bits(s, m));
            }
        }
        for _ in 0..500 {
            s = mix(s.wrapping_add(0x9E37_79B9_7F4A_7C15));
            let m = s;
            let plan = PextPlan::new(m);
            for _ in 0..20 {
                s = mix(s.wrapping_add(0xBF58_476D_1CE4_E5B9));
                assert_eq!(plan.apply(s), pext_bits(s, m));
            }
        }
    }

    fn next_u64(s: &mut u64) -> u64 {
        *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[test]
    fn test_transpose_128x64_to_64x128_exact() {
        let mut st = 0x1234_5678_9abc_def0u64;
        for &stride in &[1usize, 3, 8, 16] {
            let mut src = vec![0u64; 128 * stride];
            for s in 0..128 {
                for w in 0..stride {
                    src[s * stride + w] = next_u64(&mut st);
                }
            }
            for off in [0usize, stride - 1] {
                let mut dst = [0u128; 64];
                unsafe {
                    transpose_128x64_to_64x128(src.as_ptr().add(off), stride, dst.as_mut_ptr());
                }
                for b in 0..64 {
                    for s in 0..128 {
                        let got = ((dst[b] >> s) & 1) as u64;
                        let want = (src[s * stride + off] >> b) & 1;
                        assert_eq!(got, want, "stride={stride} off={off} b={b} s={s}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_transpose_mx128_to_128x64_exact() {
        let mut st = 0xfedc_ba98_7654_3210u64;
        for &m in &[0usize, 1, 7, 8, 9, 33, 53, 63, 64] {
            for &stride in &[1usize, 5, 33, 65] {
                let mut src = vec![0u128; m];
                for r in 0..m {
                    src[r] = (next_u64(&mut st) as u128) | ((next_u64(&mut st) as u128) << 64);
                }
                // Test both full mask and sparse block masks (with corresponding blocks zeroed).
                for &bm in &[0xFFu8, 0x00, 0x01, 0xA5, 0x80] {
                    let mut src_masked = src.clone();
                    for r in 0..m {
                        if ((bm >> (r >> 3)) & 1) == 0 {
                            src_masked[r] = 0;
                        }
                    }
                    let mut dst = vec![0xDEAD_BEEF_DEAD_BEEFu64; 128 * stride];
                    unsafe {
                        transpose_mx128_to_128x64(
                            src_masked.as_ptr(),
                            m,
                            bm,
                            dst.as_mut_ptr(),
                            stride,
                        );
                    }
                    for s in 0..128 {
                        let got_w = dst[s * stride];
                        for r in 0..64 {
                            let got = (got_w >> r) & 1;
                            let want = if r < m {
                                ((src_masked[r] >> s) & 1) as u64
                            } else {
                                0
                            };
                            assert_eq!(got, want, "m={m} stride={stride} bm={bm:#x} s={s} r={r}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_transpose_mx128_to_128x128_exact() {
        let mut st = 0x0123_4567_89ab_cdefu64;
        for &m in &[0usize, 1, 7, 8, 9, 63, 64, 65, 87, 103, 127, 128] {
            for &stride in &[1usize, 7, 87, 103, 129] {
                let mut src = vec![0u128; m];
                for r in 0..m {
                    src[r] = (next_u64(&mut st) as u128) | ((next_u64(&mut st) as u128) << 64);
                }
                for &bm in &[0xFFFFu16, 0x0000, 0x00FF, 0xFF00, 0xA55A, 0x0001, 0x8000] {
                    let mut src_masked = src.clone();
                    for r in 0..m {
                        if ((bm >> (r >> 3)) & 1) == 0 {
                            src_masked[r] = 0;
                        }
                    }
                    let mut dst = vec![u128::MAX; 128 * stride];
                    unsafe {
                        transpose_mx128_to_128x128(
                            src_masked.as_ptr(),
                            m,
                            bm,
                            dst.as_mut_ptr(),
                            stride,
                        );
                    }
                    for s in 0..128 {
                        let got_w = dst[s * stride];
                        for r in 0..128 {
                            let got = (got_w >> r) & 1;
                            let want = if r < m { (src_masked[r] >> s) & 1 } else { 0 };
                            assert_eq!(got, want, "m={m} stride={stride} bm={bm:#x} s={s} r={r}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_build_g_bitsliced128_exact_parity() {
        let mut st = 0x55aa_1234_9876_fedcu64;
        for &(r_dim, a_cnt, wa_stride) in &[
            (1usize, 16usize, 2usize),
            (33, 190, 4),
            (64, 150, 3),
            (65, 180, 4),
            (87, 260, 6),
            (128, 220, 4),
        ] {
            let wa = (a_cnt + 63) / 64;
            let mask_r: u128 = if r_dim == 128 {
                u128::MAX
            } else {
                (1u128 << r_dim) - 1
            };
            // Generate random symmetric axis vectors g[0..a_cnt] (some sparse, some dense, one zero)
            // and random bb[0..a_cnt].
            let mut g_ax = vec![0u128; wa * 64];
            let mut bb = vec![0u8; wa * 64];
            for a in 0..a_cnt {
                if a == 0 {
                    g_ax[a] = 0; // empty axis edge case
                } else {
                    let lo = next_u64(&mut st) & next_u64(&mut st);
                    let hi = next_u64(&mut st) & next_u64(&mut st);
                    g_ax[a] = ((lo as u128) | ((hi as u128) << 64)) & mask_r;
                    bb[a] = (next_u64(&mut st) & 1) as u8;
                }
            }
            // Build CSR S_j, S^{bb}_j, pair buckets (1, 2, 3, 4+), and row_blk_mask.
            let mut sj_off = vec![0u32; r_dim + 1];
            let mut bb_off = vec![0u32; r_dim + 1];
            let mut sj_ax = Vec::<u16>::new();
            let mut bb_ax = Vec::<u16>::new();
            for j in 0..r_dim {
                for a in 0..a_cnt {
                    if ((g_ax[a] >> j) & 1) != 0 {
                        sj_ax.push(a as u16);
                        if bb[a] != 0 {
                            bb_ax.push(a as u16);
                        }
                    }
                }
                sj_off[j + 1] = sj_ax.len() as u32;
                bb_off[j + 1] = bb_ax.len() as u32;
            }
            let mut row_blk_mask = vec![0u16; r_dim];
            for i in 0..r_dim {
                if sj_off[i] < sj_off[i + 1] {
                    row_blk_mask[i] |= 1u16 << (i >> 3);
                }
            }
            let mut p1 = Vec::<BsPair1>::new();
            let mut p2 = Vec::<BsPair2>::new();
            let mut p3 = Vec::<BsPair3>::new();
            let mut p4_ij = Vec::<[u16; 2]>::new();
            let mut p4_off = vec![0u32];
            let mut p4_ax = Vec::<u16>::new();
            for i in 0..r_dim {
                for j in (i + 1)..r_dim {
                    let mut shared = Vec::<u16>::new();
                    for a in 0..a_cnt {
                        if (((g_ax[a] >> i) & 1) != 0) && (((g_ax[a] >> j) & 1) != 0) {
                            shared.push(a as u16);
                        }
                    }
                    if shared.is_empty() {
                        continue;
                    }
                    row_blk_mask[i] |= 1u16 << (j >> 3);
                    row_blk_mask[j] |= 1u16 << (i >> 3);
                    let ij0 = (i * r_dim + j) as u16;
                    let ij1 = (j * r_dim + i) as u16;
                    match shared.len() {
                        1 => p1.push(BsPair1 { ij0, ij1, a0: shared[0] }),
                        2 => p2.push(BsPair2 { ij0, ij1, a0: shared[0], a1: shared[1] }),
                        3 => p3.push(BsPair3 {
                            ij0,
                            ij1,
                            a0: shared[0],
                            a1: shared[1],
                            a2: shared[2],
                        }),
                        _ => {
                            p4_ij.push([ij0, ij1]);
                            p4_ax.extend_from_slice(&shared);
                            p4_off.push(p4_ax.len() as u32);
                        }
                    }
                }
            }

            // Generate 128 shots of (plo, phi) including m_est == 0 shots (s = 0, 63, 127).
            let mut plo = vec![0u64; 128 * wa_stride];
            let mut phi = vec![0u64; 128 * wa_stride];
            for s in 0..128 {
                for w in 0..wa {
                    let rem_bits = a_cnt.saturating_sub(w * 64).min(64);
                    let wmask = if rem_bits == 64 { u64::MAX } else { (1u64 << rem_bits) - 1 };
                    phi[s * wa_stride + w] = next_u64(&mut st) & wmask;
                    plo[s * wa_stride + w] = if s == 0 || s == 63 || s == 127 {
                        0
                    } else {
                        next_u64(&mut st) & wmask
                    };
                }
            }

            let mut p_bs = vec![0u128; wa * 64];
            let mut h_bs = vec![0u128; wa * 64];
            let mut g_bs = vec![0u128; r_dim * r_dim];
            let col_stride = r_dim | 1;

            if r_dim <= 64 {
                let mut col_batch = vec![0u64; 128 * col_stride];
                let mut d1_out = [0u64; 128];
                let mut lin_out = [0u64; 128];
                let mut u_out = [0u64; 128];
                let mut zhi_out = [0u64; 128];
                unsafe {
                    build_g64_bitsliced128(
                        wa, wa_stride, r_dim, plo.as_ptr(), phi.as_ptr(),
                        sj_off.as_ptr(), sj_ax.as_ptr(), bb_off.as_ptr(), bb_ax.as_ptr(),
                        &p1, &p2, &p3, &p4_ij, &p4_off, &p4_ax, row_blk_mask.as_ptr(),
                        p_bs.as_mut_ptr(), h_bs.as_mut_ptr(), g_bs.as_mut_ptr(),
                        col_batch.as_mut_ptr(), col_stride,
                        d1_out.as_mut_ptr(), lin_out.as_mut_ptr(),
                        u_out.as_mut_ptr(), zhi_out.as_mut_ptr(),
                    );
                }
                for s in 0..128 {
                    let mut col_ref = vec![0u64; r_dim];
                    let mut d0 = 0u64;
                    let mut d1 = 0u64;
                    let mut lin = 0u64;
                    let mut u = 0u64;
                    let mut zhi = 0u64;
                    for a in 0..a_cnt {
                        let ga = g_ax[a] as u64;
                        if ((phi[s * wa_stride + (a >> 6)] >> (a & 63)) & 1) != 0 {
                            zhi ^= ga;
                        }
                        if ((plo[s * wa_stride + (a >> 6)] >> (a & 63)) & 1) != 0 {
                            d1 ^= d0 & ga;
                            d0 ^= ga;
                            u |= ga;
                            if bb[a] != 0 {
                                lin ^= ga;
                            }
                            let mut t = ga;
                            while t != 0 {
                                col_ref[t.trailing_zeros() as usize] ^= ga;
                                t &= t - 1;
                            }
                        }
                    }
                    assert_eq!(d1_out[s], d1, "r_dim={r_dim} s={s} d1");
                    assert_eq!(lin_out[s], lin, "r_dim={r_dim} s={s} lin");
                    assert_eq!(u_out[s], u, "r_dim={r_dim} s={s} u");
                    assert_eq!(zhi_out[s], zhi, "r_dim={r_dim} s={s} zhi");
                    assert_eq!(
                        &col_batch[s * col_stride..s * col_stride + r_dim],
                        &col_ref[..],
                        "r_dim={r_dim} s={s} col64"
                    );
                }
            } else {
                let mut col_batch = vec![0u128; 128 * col_stride];
                let mut d1_out = [0u128; 128];
                let mut lin_out = [0u128; 128];
                let mut u_out = [0u128; 128];
                let mut zg_out = [0u128; 128];
                unsafe {
                    build_g128_bitsliced128(
                        wa, wa_stride, r_dim, plo.as_ptr(), phi.as_ptr(),
                        sj_off.as_ptr(), sj_ax.as_ptr(), bb_off.as_ptr(), bb_ax.as_ptr(),
                        &p1, &p2, &p3, &p4_ij, &p4_off, &p4_ax, row_blk_mask.as_ptr(),
                        p_bs.as_mut_ptr(), h_bs.as_mut_ptr(), g_bs.as_mut_ptr(),
                        col_batch.as_mut_ptr(), col_stride,
                        d1_out.as_mut_ptr(), lin_out.as_mut_ptr(),
                        u_out.as_mut_ptr(), zg_out.as_mut_ptr(),
                    );
                }
                for s in 0..128 {
                    let mut col_ref = vec![0u128; r_dim];
                    let mut d0 = 0u128;
                    let mut d1 = 0u128;
                    let mut lin = 0u128;
                    let mut u = 0u128;
                    let mut zg = 0u128;
                    for a in 0..a_cnt {
                        let ga = g_ax[a];
                        if ((phi[s * wa_stride + (a >> 6)] >> (a & 63)) & 1) != 0 {
                            zg ^= ga;
                        }
                        if ((plo[s * wa_stride + (a >> 6)] >> (a & 63)) & 1) != 0 {
                            d1 ^= d0 & ga;
                            d0 ^= ga;
                            u |= ga;
                            if bb[a] != 0 {
                                lin ^= ga;
                            }
                            for j in 0..r_dim {
                                if ((ga >> j) & 1) != 0 {
                                    col_ref[j] ^= ga;
                                }
                            }
                        }
                    }
                    assert_eq!(d1_out[s], d1, "r_dim={r_dim} s={s} d1");
                    assert_eq!(lin_out[s], lin, "r_dim={r_dim} s={s} lin");
                    assert_eq!(u_out[s], u, "r_dim={r_dim} s={s} u");
                    assert_eq!(zg_out[s], zg, "r_dim={r_dim} s={s} zg");
                    assert_eq!(
                        &col_batch[s * col_stride..s * col_stride + r_dim],
                        &col_ref[..],
                        "r_dim={r_dim} s={s} col128"
                    );
                }
            }
        }
    }
}
