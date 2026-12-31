//! Versioned, validated compact binary execution cache (`.xdem3b`) of a `FactoredXdem`.
//!
//! Layout:
//!
//! ```text
//! magic "XDEM3BIN" | version u32 | flags u32 | src_hash u64 | opts u64 | compiler u64
//! header counts (11 varints) + CSR nnz hints (6 varints) + probability table
//! varint + delta-encoded axes, sparse F/B definitions, rots, and CSR lines
//! checksum u64                          (4-lane keyed mix of every preceding byte)
//! ```
//!
//! The canonical text is normative; the cache exists for sub-second warm start-up and small
//! disk footprint (~4x smaller than uncompressed arrays). Loading verifies magic, version,
//! checksum, every varint / length / index bound, and then re-runs the structural and causality
//! checks of §5.1, so a corrupt or hand-edited cache is rejected rather than trusted.

use std::collections::HashMap;

use super::{Csr, FactoredXdem, NONE};
use crate::error::{Result, XtimError};

pub const MAGIC: &[u8; 8] = b"XDEM3BIN";
pub const VERSION: u32 = 2;
/// Identifies the emitting compiler revision (part of the cache key).
pub const COMPILER_ID: u64 = 0x7864_656D_335F_6331;

/// Flag bits recording which validations the writer ran.
pub const FLAG_VALIDATED: u32 = 1;
pub const FLAG_FLAT: u32 = 2;
pub const FLAG_R2B: u32 = 4;

/// Cache key / provenance stored in the header.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheMeta {
    pub flags: u32,
    /// Hash of the source circuit text (0 when unknown).
    pub src_hash: u64,
    /// Compiler options (bit 0: handles).
    pub opts: u64,
    pub compiler: u64,
}

fn bad(msg: impl Into<String>) -> XtimError {
    XtimError::XdemFile(format!("xdem3 cache: {}", msg.into()))
}

#[inline(always)]
fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 64-bit content hash (four interleaved multiply-rotate lanes over 8-byte words).
pub fn hash_bytes(data: &[u8]) -> u64 {
    const K: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xC2B2_AE3D_27D4_EB4F,
        0x1656_67B1_9E37_79F9,
        0x27D4_EB2F_1656_67C5,
    ];
    let mut h = [
        0x243F_6A88_85A3_08D3u64,
        0x1319_8A2E_0370_7344,
        0xA409_3822_299F_31D0,
        0x082E_FA98_EC4E_6C89,
    ];
    let mut it = data.chunks_exact(32);
    for c in &mut it {
        for l in 0..4 {
            let w = u64::from_le_bytes(c[l * 8..l * 8 + 8].try_into().unwrap());
            h[l] = (h[l] ^ w).wrapping_mul(K[l]).rotate_left(29);
        }
    }
    let mut tail = [0u8; 32];
    let rem = it.remainder();
    tail[..rem.len()].copy_from_slice(rem);
    for l in 0..4 {
        let w = u64::from_le_bytes(tail[l * 8..l * 8 + 8].try_into().unwrap());
        h[l] = (h[l] ^ w).wrapping_mul(K[l]).rotate_left(29);
    }
    mix(h[0] ^ mix(h[1] ^ mix(h[2] ^ mix(h[3] ^ data.len() as u64))))
}

struct W {
    out: Vec<u8>,
}

impl W {
    #[inline(always)]
    fn u8(&mut self, v: u8) {
        self.out.push(v);
    }
    #[inline(always)]
    fn u32_le(&mut self, v: u32) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    #[inline(always)]
    fn u64_le(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }
    #[inline(always)]
    fn var(&mut self, mut v: u32) {
        while v >= 0x80 {
            self.out.push((v as u8 & 0x7F) | 0x80);
            v >>= 7;
        }
        self.out.push(v as u8);
    }
    /// Write a strictly ascending row as `len`, then delta-encoded elements (`row[0]`,
    /// `row[1] - row[0] - 1`, ...).
    #[inline]
    fn row(&mut self, row: &[u32]) {
        self.var(row.len() as u32);
        let mut prev = 0u32;
        for (idx, &x) in row.iter().enumerate() {
            if idx == 0 {
                self.var(x);
            } else {
                self.var(x - prev - 1);
            }
            prev = x;
        }
    }
    fn defs(&mut self, defs: &[[u32; 2]]) {
        let n_def = defs.iter().filter(|d| d[0] != NONE).count() as u32;
        self.var(n_def);
        let mut prev_k = 0u32;
        let mut first = true;
        for (k, d) in defs.iter().enumerate() {
            if d[0] == NONE {
                continue;
            }
            let ku = k as u32;
            if first {
                self.var(ku);
                first = false;
            } else {
                self.var(ku - prev_k - 1);
            }
            prev_k = ku;
            // Valid definitions satisfy d[0] < d[1] < k, so both deltas are >= 1.
            self.var(ku - d[1]);
            self.var(d[1] - d[0]);
        }
    }
}

/// Serialise a model into the compact binary cache format.
pub fn encode(f: &FactoredXdem, meta: CacheMeta) -> Vec<u8> {
    let est = (f.heap_bytes() / 4).max(512);
    let mut w = W { out: Vec::with_capacity(est) };
    w.out.extend_from_slice(MAGIC);
    w.u32_le(VERSION);
    w.u32_le(meta.flags);
    w.u64_le(meta.src_hash);
    w.u64_le(meta.opts);
    w.u64_le(if meta.compiler == 0 { COMPILER_ID } else { meta.compiler });

    for v in [
        f.d,
        f.o,
        f.r,
        f.m,
        f.tc,
        f.rtc,
        f.nf,
        f.nb,
        f.num_axes(),
        f.num_rots(),
        f.num_lines(),
    ] {
        w.var(v as u32);
    }
    for nnz in [
        f.ax_img.nnz(),
        f.ax_g.nnz(),
        f.ax_h.nnz(),
        f.l_flip.nnz(),
        f.l_f.nnz(),
        f.l_b.nnz(),
    ] {
        w.var(nnz as u32);
    }

    // Deduplicated probability pool for non-input lines (index 0 reserved for `input`).
    let mut prob_map: HashMap<u64, u32> = HashMap::new();
    let mut prob_pool: Vec<f64> = Vec::new();
    let mut line_pid: Vec<u32> = Vec::with_capacity(f.num_lines());
    for i in 0..f.num_lines() {
        if f.line_ext[i] != NONE {
            line_pid.push(0);
        } else {
            let bits = f.line_p[i].to_bits();
            let pid = *prob_map.entry(bits).or_insert_with(|| {
                prob_pool.push(f.line_p[i]);
                prob_pool.len() as u32
            });
            line_pid.push(pid);
        }
    }
    w.var(prob_pool.len() as u32);
    for &p in &prob_pool {
        w.u64_le(p.to_bits());
    }

    // Axes.
    for a in 0..f.num_axes() {
        let par = f.ax_par[a];
        if par[0] != NONE {
            let np = if par[2] == NONE { 2u8 } else { 3u8 };
            w.u8(np);
            w.var(par[0]);
            w.var(par[1] - par[0] - 1);
            if np == 3 {
                w.var(par[2] - par[1] - 1);
            }
        } else {
            let mut tag = (f.ax_sign[a] & 1) << 2;
            if f.ax_xf[a] != NONE {
                tag |= 1 << 3;
            }
            if f.ax_xb[a] != NONE {
                tag |= 1 << 4;
            }
            w.u8(tag);
            if f.ax_xf[a] != NONE {
                w.var(f.ax_xf[a]);
            }
            if f.ax_xb[a] != NONE {
                w.var(f.ax_xb[a]);
            }
            w.row(f.ax_img.row(a));
            w.row(f.ax_g.row(a));
            w.row(f.ax_h.row(a));
        }
    }

    // F and B XOR definitions.
    w.defs(&f.f_def);
    w.defs(&f.b_def);

    // Rotations: pack `(2 * axis + neg, ctrl)`.
    for r in 0..f.num_rots() {
        w.var((f.rot_axis[r] << 1) | (f.rot_neg[r] as u32 & 1));
        w.var(f.rot_ctrl[r]);
    }

    // Lines.
    for i in 0..f.num_lines() {
        let pid = line_pid[i];
        w.var(pid);
        if pid == 0 {
            w.var(f.line_ext[i]);
        }
        w.row(f.l_flip.row(i));
        w.row(f.l_f.row(i));
        w.row(f.l_b.row(i));
    }

    let h = hash_bytes(&w.out);
    w.u64_le(h);
    w.out
}

struct R<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> R<'a> {
    #[inline(always)]
    fn u8(&mut self) -> Result<u8> {
        if self.pos >= self.b.len() {
            return Err(bad("truncated file"));
        }
        let v = self.b[self.pos];
        self.pos += 1;
        Ok(v)
    }
    #[inline(always)]
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.b.len() - self.pos {
            return Err(bad("truncated file"));
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32_le(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64_le(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    #[inline(always)]
    fn var(&mut self) -> Result<u32> {
        let b0 = self.u8()?;
        if b0 < 0x80 {
            return Ok(b0 as u32);
        }
        let mut v = (b0 & 0x7F) as u32;
        let mut shift = 7u32;
        loop {
            let b = self.u8()?;
            if shift == 28 && b >= 16 {
                return Err(bad("varint overflow"));
            }
            v |= ((b & 0x7F) as u32) << shift;
            if b < 0x80 {
                return Ok(v);
            }
            shift += 7;
            if shift > 28 {
                return Err(bad("varint overflow"));
            }
        }
    }
    #[inline]
    fn row_into(&mut self, csr: &mut Csr) -> Result<()> {
        let n = self.var()? as usize;
        if n > self.b.len() - self.pos {
            return Err(bad("row length exceeds remaining bytes"));
        }
        let mut prev = 0u32;
        for idx in 0..n {
            let d = self.var()?;
            let x = if idx == 0 {
                d
            } else {
                prev.checked_add(1)
                    .and_then(|p| p.checked_add(d))
                    .ok_or_else(|| bad("row index overflow"))?
            };
            csr.idx.push(x);
            prev = x;
        }
        csr.close_row();
        Ok(())
    }
    fn defs(&mut self, n_nodes: usize) -> Result<Vec<[u32; 2]>> {
        let n_def = self.var()? as usize;
        if n_def > n_nodes || n_def > self.b.len() - self.pos {
            return Err(bad("invalid definition count"));
        }
        let mut out = vec![[NONE, NONE]; n_nodes];
        let mut prev_k = 0u32;
        for idx in 0..n_def {
            let dk = self.var()?;
            let k = if idx == 0 {
                dk
            } else {
                prev_k
                    .checked_add(1)
                    .and_then(|p| p.checked_add(dk))
                    .ok_or_else(|| bad("definition node overflow"))?
            };
            if k as usize >= n_nodes {
                return Err(bad("definition node out of range"));
            }
            prev_k = k;
            let db = self.var()?;
            let da = self.var()?;
            let b = k.checked_sub(db).ok_or_else(|| bad("definition operand underflow"))?;
            let a = b.checked_sub(da).ok_or_else(|| bad("definition operand underflow"))?;
            if db == 0 || da == 0 {
                return Err(bad("definition operands not strictly ascending"));
            }
            out[k as usize] = [a, b];
        }
        Ok(out)
    }
}

/// True iff `bytes` starts with the cache magic.
pub fn is_cache(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && &bytes[..8] == MAGIC
}

/// Decode and validate a compact binary cache.
pub fn decode(bytes: &[u8]) -> Result<(FactoredXdem, CacheMeta)> {
    if bytes.len() < 48 {
        return Err(bad("file too short"));
    }
    if !is_cache(bytes) {
        return Err(bad("bad magic (not an xdem 3 binary cache)"));
    }
    let body = &bytes[..bytes.len() - 8];
    let want = u64::from_le_bytes(bytes[bytes.len() - 8..].try_into().unwrap());
    let mut r = R { b: body, pos: 8 };
    let version = r.u32_le()?;
    if version != VERSION {
        return Err(bad(format!(
            "unsupported version {version} (this build reads version {VERSION})"
        )));
    }
    if hash_bytes(body) != want {
        return Err(bad("checksum mismatch (corrupt or truncated cache)"));
    }
    let flags = r.u32_le()?;
    let meta = CacheMeta {
        flags,
        src_hash: r.u64_le()?,
        opts: r.u64_le()?,
        compiler: r.u64_le()?,
    };

    let d = r.var()? as usize;
    let o = r.var()? as usize;
    let rg = r.var()? as usize;
    let hm = r.var()? as usize;
    let tc = r.var()? as usize;
    let rtc = r.var()? as usize;
    let nf = r.var()? as usize;
    let nb = r.var()? as usize;
    let n_axes = r.var()? as usize;
    let n_rots = r.var()? as usize;
    let n_lines = r.var()? as usize;

    let nnz_ax_img = r.var()? as usize;
    let nnz_ax_g = r.var()? as usize;
    let nnz_ax_h = r.var()? as usize;
    let nnz_l_flip = r.var()? as usize;
    let nnz_l_f = r.var()? as usize;
    let nnz_l_b = r.var()? as usize;

    let rem = body.len() - r.pos;
    if d.checked_add(o).map_or(true, |n| n >= NONE as usize) {
        return Err(bad("too many detectors + observables"));
    }
    if rg >= i32::MAX as usize || hm >= i32::MAX as usize || rg > rem.saturating_add(16) || hm > rem.saturating_add(16) {
        return Err(bad("header gauge/hidden count exceeds file size"));
    }
    if nf > rem.saturating_add(16) || nb > rem.saturating_add(16) {
        return Err(bad("header fwd/bwd count exceeds file size"));
    }
    if n_axes > rem || n_rots > rem || n_lines > rem {
        return Err(bad("header counts exceed file size"));
    }
    if nnz_ax_img > rem
        || nnz_ax_g > rem
        || nnz_ax_h > rem
        || nnz_l_flip > rem
        || nnz_l_f > rem
        || nnz_l_b > rem
    {
        return Err(bad("CSR nnz exceeds file size"));
    }

    let n_probs = r.var()? as usize;
    if n_probs.saturating_mul(8) > body.len() - r.pos {
        return Err(bad("probability table exceeds file size"));
    }
    let mut prob_pool = Vec::with_capacity(n_probs);
    for _ in 0..n_probs {
        prob_pool.push(f64::from_bits(r.u64_le()?));
    }

    let mut ax_par = Vec::with_capacity(n_axes);
    let mut ax_sign = Vec::with_capacity(n_axes);
    let mut ax_xf = Vec::with_capacity(n_axes);
    let mut ax_xb = Vec::with_capacity(n_axes);
    let mut ax_img = Csr::with_capacity(n_axes, nnz_ax_img);
    let mut ax_g = Csr::with_capacity(n_axes, nnz_ax_g);
    let mut ax_h = Csr::with_capacity(n_axes, nnz_ax_h);

    for _ in 0..n_axes {
        let tag = r.u8()?;
        let kind = tag & 3;
        if kind == 2 || kind == 3 {
            if tag & !3 != 0 {
                return Err(bad("invalid derived axis tag"));
            }
            let p0 = r.var()?;
            let d1 = r.var()?;
            let p1 = p0
                .checked_add(1)
                .and_then(|x| x.checked_add(d1))
                .ok_or_else(|| bad("derived parent overflow"))?;
            let p2 = if kind == 3 {
                let d2 = r.var()?;
                p1.checked_add(1)
                    .and_then(|x| x.checked_add(d2))
                    .ok_or_else(|| bad("derived parent overflow"))?
            } else {
                NONE
            };
            ax_par.push([p0, p1, p2]);
            ax_sign.push(0);
            ax_xf.push(NONE);
            ax_xb.push(NONE);
            ax_img.close_row();
            ax_g.close_row();
            ax_h.close_row();
        } else if kind == 0 {
            if tag & !0x1C != 0 {
                return Err(bad("invalid primitive axis tag"));
            }
            ax_par.push([NONE; 3]);
            ax_sign.push((tag >> 2) & 1);
            ax_xf.push(if tag & (1 << 3) != 0 { r.var()? } else { NONE });
            ax_xb.push(if tag & (1 << 4) != 0 { r.var()? } else { NONE });
            r.row_into(&mut ax_img)?;
            r.row_into(&mut ax_g)?;
            r.row_into(&mut ax_h)?;
        } else {
            return Err(bad("invalid axis tag"));
        }
    }

    let f_def = r.defs(nf)?;
    let b_def = r.defs(nb)?;

    let mut rot_axis = Vec::with_capacity(n_rots);
    let mut rot_ctrl = Vec::with_capacity(n_rots);
    let mut rot_neg = Vec::with_capacity(n_rots);
    for _ in 0..n_rots {
        let packed = r.var()?;
        rot_axis.push(packed >> 1);
        rot_neg.push((packed & 1) as u8);
        rot_ctrl.push(r.var()?);
    }

    let mut line_p = Vec::with_capacity(n_lines);
    let mut line_ext = Vec::with_capacity(n_lines);
    let mut l_flip = Csr::with_capacity(n_lines, nnz_l_flip);
    let mut l_f = Csr::with_capacity(n_lines, nnz_l_f);
    let mut l_b = Csr::with_capacity(n_lines, nnz_l_b);
    for _ in 0..n_lines {
        let pid = r.var()? as usize;
        if pid == 0 {
            let ext = r.var()?;
            if ext == NONE || (ext as usize) > rem.saturating_add(16) {
                return Err(bad("input ext_id out of range"));
            }
            line_p.push(0.0);
            line_ext.push(ext);
        } else {
            let &p = prob_pool
                .get(pid - 1)
                .ok_or_else(|| bad("line probability id out of range"))?;
            line_p.push(p);
            line_ext.push(NONE);
        }
        r.row_into(&mut l_flip)?;
        r.row_into(&mut l_f)?;
        r.row_into(&mut l_b)?;
    }

    if r.pos != body.len() {
        return Err(bad("trailing bytes after the last section"));
    }

    let f = FactoredXdem {
        d,
        o,
        r: rg,
        m: hm,
        tc,
        rtc,
        nf,
        nb,
        ax_par,
        ax_sign,
        ax_xf,
        ax_xb,
        ax_img,
        ax_g,
        ax_h,
        f_def,
        b_def,
        rot_axis,
        rot_ctrl,
        rot_neg,
        line_p,
        line_ext,
        l_flip,
        l_f,
        l_b,
    };
    super::validate::validate_load(&f)?;
    Ok((f, meta))
}

/// Write a cache file.
pub fn write_file(path: &str, f: &FactoredXdem, meta: CacheMeta) -> Result<()> {
    std::fs::write(path, encode(f, meta))
        .map_err(|e| XtimError::InvalidArg(format!("failed to write {path}: {e}")))
}

/// Load a model from either canonical text or a binary cache (detected by magic).
pub fn load_any(bytes: &[u8]) -> Result<(FactoredXdem, Option<CacheMeta>)> {
    if is_cache(bytes) {
        let (f, m) = decode(bytes)?;
        Ok((f, Some(m)))
    } else {
        Ok((super::text::parse(bytes)?, None))
    }
}
