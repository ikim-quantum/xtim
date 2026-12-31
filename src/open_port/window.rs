//! Decoder-facing single-fault tables and stitched-window DEMs across `xdem 2` seams.
//!
//! Two building blocks for downstream decoders (MWPM / PyMatching / UF / BP+OSD / sliding-window):
//!
//! 1. [`OpenPortModel::single_fault_table`]: expands every error line (including rotating lines,
//!    matrix-free via Walsh-Hadamard over the `t <= k` commuting generators) into exact
//!    `(prob, detectors, syndrome, logical)` branches.
//! 2. [`WindowDem::build`]: stitches a sequence of gadgets `[g_0, ..., g_{L-1}]` across
//!    `pauli_frame` seams into a single space-time decoding graph, applying the exact invertible
//!    seam basis change `D_tilde_{B,0} = D_{B,0} ^ m_{A,last}` to both the DEM hyperedges and
//!    streamed raw detectors ([`WindowDem::transform_detectors`],
//!    [`WindowDem::transform_detectors_with_prior`]).

use std::collections::HashMap;
use std::hash::BuildHasherDefault;

use crate::error::{Result, XtimError};
use crate::rng::MixHasher;

use super::algebra::{words, BitMask, Cx, LPauli, LogicalCircuit};
use super::format::ObsRole;
use super::instrument::{InstrumentCore, OpenPortModel};
use crate::xdem::XdemFile;

/// True iff core line `i` carries any rotation entries (`rot` or `late`) on a model with axes.
#[inline]
fn line_rotates(core: &XdemFile, has_axes: bool, i: usize) -> bool {
    has_axes && (core.rot_off[i] != core.rot_off[i + 1] || core.late_off[i] != core.late_off[i + 1])
}

/// Stamp-tracked sparse bitset accumulator: `O(nnz)` flip, read, and clear regardless of total width.
struct SparseAcc {
    buf: Vec<u64>,
    stamp: Vec<u32>,
    touched: Vec<usize>,
    gen: u32,
}

impl SparseAcc {
    fn new(n_words: usize) -> Self {
        Self {
            buf: vec![0u64; n_words],
            stamp: vec![0u32; n_words],
            touched: Vec::with_capacity(8),
            gen: 1,
        }
    }

    #[inline]
    fn flip(&mut self, bit: usize) {
        let wi = bit >> 6;
        if self.stamp[wi] != self.gen {
            self.stamp[wi] = self.gen;
            self.touched.push(wi);
        }
        self.buf[wi] ^= 1u64 << (bit & 63);
    }

    #[inline]
    fn clear(&mut self) {
        for &wi in &self.touched {
            self.buf[wi] = 0;
        }
        self.touched.clear();
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.fill(0);
            self.gen = 1;
        }
    }

    #[inline]
    fn sort_touched(&mut self) {
        let n = self.touched.len();
        if n == 2 {
            if self.touched[0] > self.touched[1] {
                self.touched.swap(0, 1);
            }
        } else if n > 2 {
            self.touched.sort_unstable();
        }
    }

    /// Set bit indices in strictly ascending order (as [`BitMask::iter_ones`]): callers fold
    /// order-sensitive logical Pauli products over them.
    #[cfg(test)]
    #[inline]
    fn collect_ones(&mut self, out: &mut Vec<usize>) {
        out.clear();
        self.sort_touched();
        for &wi in &self.touched {
            let mut x = self.buf[wi];
            let base = wi << 6;
            while x != 0 {
                out.push(base + x.trailing_zeros() as usize);
                x &= x - 1;
            }
        }
    }

    /// Set bit indices as strictly ascending `u32`s and clear the accumulator in one pass.
    #[inline]
    fn collect_ones_u32_and_clear(&mut self, out: &mut Vec<u32>) {
        out.clear();
        if self.touched.is_empty() {
            return;
        }
        self.sort_touched();
        for &wi in &self.touched {
            let mut x = self.buf[wi];
            self.buf[wi] = 0;
            let base = (wi as u32) << 6;
            while x != 0 {
                out.push(base + x.trailing_zeros());
                x &= x - 1;
            }
        }
        self.touched.clear();
        self.gen = self.gen.wrapping_add(1);
        if self.gen == 0 {
            self.stamp.fill(0);
            self.gen = 1;
        }
    }

    #[inline]
    fn to_bitmask_and_clear(&mut self) -> BitMask {
        if self.touched.is_empty() {
            return BitMask::ZERO;
        }
        let mut max_w = 0usize;
        for &wi in &self.touched {
            if self.buf[wi] != 0 && wi + 1 > max_w {
                max_w = wi + 1;
            }
        }
        let m = BitMask::from_words(&self.buf[..max_w]);
        self.clear();
        m
    }
}

/// Sort `v[start..]` and cancel duplicate entries mod 2 in place (strictly ascending tail).
#[inline]
fn xor_reduce_u32_from(v: &mut Vec<u32>, start: usize) {
    let tail_len = v.len() - start;
    if tail_len <= 1 {
        return;
    }
    if tail_len == 2 {
        let a = v[start];
        let b = v[start + 1];
        if a == b {
            v.truncate(start);
        } else if a > b {
            v[start] = b;
            v[start + 1] = a;
        }
        return;
    }
    v[start..].sort_unstable();
    let mut write = start;
    let mut i = start;
    let end = v.len();
    while i < end {
        if i + 1 < end && v[i] == v[i + 1] {
            i += 2;
        } else {
            v[write] = v[i];
            write += 1;
            i += 1;
        }
    }
    v.truncate(write);
}

/// Sort `v` and cancel duplicate entries mod 2 in place (strictly ascending output).
#[inline]
fn xor_reduce_u32(v: &mut Vec<u32>) {
    xor_reduce_u32_from(v, 0);
}

/// Top 4 set bit indices (1-indexed, descending; `0` = absent) from a strictly ascending `u32` slice.
#[inline]
fn slice_top4(dets: &[u32]) -> ([u32; 4], bool) {
    let n = dets.len();
    let mut top = [0u32; 4];
    let take = n.min(4);
    for j in 0..take {
        top[j] = dets[n - 1 - j] + 1;
    }
    (top, n > 4)
}

/// Extract the top 4 set bit indices (1-indexed, descending; `0` = absent) plus `extra` (`true`
/// iff a 5th set bit exists or the mask exceeds `u32::MAX - 2` bits).
///
/// Lexicographic order on `(top4, extra)` is an exact prefix of numeric [`BitMask::Ord`] (and
/// complete for every mask of weight <= 4), eliminating random heap pointer chasing during sorting,
/// merging, and DEM formatting of sparse high-detector hyperedges.
#[inline]
fn det_top4(m: &BitMask) -> ([u32; 4], bool) {
    let w = m.as_words();
    if w.is_empty() {
        return ([0; 4], false);
    }
    if w.len() > ((u32::MAX as usize - 1) >> 6) {
        return ([u32::MAX; 4], true);
    }
    let mut top = [0u32; 4];
    let mut cnt = 0usize;
    for wi in (0..w.len()).rev() {
        let mut x = w[wi];
        if x == 0 {
            continue;
        }
        let base = (wi as u32) << 6;
        while x != 0 {
            let b = 63 - x.leading_zeros();
            x ^= 1u64 << b;
            if cnt < 4 {
                top[cnt] = base + b + 1;
                cnt += 1;
            } else {
                return (top, true);
            }
        }
    }
    (top, false)
}

#[inline]
fn push_usize(s: &mut String, mut n: usize) {
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    // `buf[i..]` holds only ASCII digits, so the UTF-8 check cannot fail.
    s.push_str(std::str::from_utf8(&buf[i..]).unwrap());
}

// ============================================================================
// Single-fault decoder table (matrix-free Walsh-Hadamard Kraus expansion)
// ============================================================================

/// One single-fault branch of an `xdem 2` gadget (Pauli line or Kraus branch of a rotating line).
#[derive(Debug, Clone, PartialEq)]
pub struct FaultBranch {
    /// Core line index (`n_in..num_lines`).
    pub line: usize,
    /// Marginal weight (`p_line` for a Pauli line; `p_line * Tr(K_nu^dag K_nu) / 2^k` for a branch).
    pub prob: f64,
    pub detectors: BitMask,
    pub syndrome: BitMask,
    /// Exact post-`V` logical Pauli (`Some(P)` when `K_nu` is a scalar multiple of a Pauli; `None`
    /// for a genuinely non-Pauli coherent logical branch).
    pub logical: Option<LPauli>,
    /// True iff this branch came from a rotating line (`|Od| > 0`).
    pub is_rotating: bool,
}

/// Walsh-Hadamard decomposition of `sum_lam g_lam Pi_lam = sum_S c_S H^S` in `O(t * 2^t)`.
/// Returns `(total_weight, nonzero (|c_S|^2, H^S))` without constructing any `2^k x 2^k` matrix.
pub(crate) fn decompose_branch_paulis(gens: &[LPauli], g: &[Option<Cx>], post: LPauli) -> (f64, Vec<(f64, LPauli)>) {
    let t = gens.len();
    let n = 1usize << t;
    debug_assert_eq!(g.len(), n);
    let mut c: Vec<Cx> = g.iter().map(|x| x.unwrap_or(Cx::ZERO)).collect();
    // In-place Walsh-Hadamard transform: c_S = 2^{-t} sum_lam (-1)^{S . lam} g_lam.
    for bit in 0..t {
        let step = 1usize << bit;
        let mut base = 0;
        while base < n {
            for off in 0..step {
                let a = c[base + off];
                let b = c[base + off + step];
                c[base + off] = a + b;
                c[base + off + step] = a - b;
            }
            base += step * 2;
        }
    }
    let scale = 1.0 / (n as f64);
    let mut total = 0.0;
    let mut terms = Vec::new();
    for (s, &val) in c.iter().enumerate() {
        let w = (val * scale).norm_sqr();
        if w > 1e-24 {
            total += w;
            let mut p = post;
            let mut m = s;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                p = p.mul(&gens[b]);
            }
            terms.push((w, p));
        }
    }
    (total, terms)
}

impl OpenPortModel {
    /// Expand every positive-probability error line into its exact decoder branches.
    ///
    /// When `twirl_non_pauli` is `false`, genuinely non-Pauli Kraus branches are emitted once with
    /// `logical = None`; when `true`, they are split into their exact Pauli-twirl components
    /// `(p * |c_S|^2, P_post * H^S)` for graph/hypergraph decoders.
    pub fn single_fault_table(&self, twirl_non_pauli: bool) -> Result<Vec<FaultBranch>> {
        let core = &self.file.core;
        let nl = core.num_lines();
        let mut out = Vec::with_capacity(nl.saturating_sub(self.file.n_in));
        let mut d_acc = SparseAcc::new(self.d_words);
        let mut s_acc = SparseAcc::new(self.s_words);
        let d_lim = self.d;
        let has_axes = self.num_axes() > 0;
        let mut comp_opt = None;
        for i in self.file.n_in..nl {
            let p = core.p[i];
            if !(p > 0.0) {
                continue;
            }
            if !line_rotates(core, has_axes, i) {
                let mut lx = 0u64;
                let mut lz = 0u64;
                for &col in &core.flip_cols[core.flip_off[i] as usize..core.flip_off[i + 1] as usize] {
                    let cu = col as usize;
                    if cu < d_lim {
                        d_acc.flip(cu);
                    } else {
                        match self.obs_roles[cu - d_lim] {
                            ObsRole::Lx(j) => lx ^= 1u64 << j,
                            ObsRole::Lz(j) => lz ^= 1u64 << j,
                            ObsRole::Syn(si) => s_acc.flip(si),
                        }
                    }
                }
                out.push(FaultBranch {
                    line: i,
                    prob: p,
                    detectors: d_acc.to_bitmask_and_clear(),
                    syndrome: s_acc.to_bitmask_and_clear(),
                    logical: Some(LPauli::from_bell_flips(lx, lz)),
                    is_rotating: false,
                });
                continue;
            }
            let comp = comp_opt.get_or_insert_with(|| self.identity_composite());
            comp.reset();
            self.push_line(comp, i);
            let (base_d, base_s, base_lx, base_lz, odd) = self.fold_even_axes_take(comp);
            if odd == 0 {
                out.push(FaultBranch {
                    line: i,
                    prob: p,
                    detectors: base_d,
                    syndrome: base_s,
                    logical: Some(LPauli::from_bell_flips(base_lx, base_lz)),
                    is_rotating: false,
                });
                continue;
            }
            let ic = InstrumentCore::build(self, &comp.eta)?;
            if ic.rho > 20 {
                return Err(XtimError::Capacity(format!(
                    "single_fault_table: line {i} has {} environment pivots",
                    ic.rho
                )));
            }
            let rw = words(ic.rho);
            for nu_i in 0u64..(1u64 << ic.rho) {
                let mut nu = vec![0u64; rw];
                nu[0] = nu_i;
                let g = ic.g_all(&nu);
                if g.iter().all(|x| x.is_none()) {
                    continue;
                }
                let (key, post) = ic.outcome_with_base(base_d.clone(), base_s.clone(), base_lx, base_lz, &nu);
                let (total_w, terms) = decompose_branch_paulis(&ic.gens, &g, post);
                if terms.len() == 1 {
                    out.push(FaultBranch {
                        line: i,
                        prob: p * total_w,
                        detectors: key.detectors,
                        syndrome: key.syndrome,
                        logical: Some(terms[0].1),
                        is_rotating: true,
                    });
                } else if twirl_non_pauli {
                    for (w, lp) in terms {
                        out.push(FaultBranch {
                            line: i,
                            prob: p * w,
                            detectors: key.detectors.clone(),
                            syndrome: key.syndrome.clone(),
                            logical: Some(lp),
                            is_rotating: true,
                        });
                    }
                } else {
                    out.push(FaultBranch {
                        line: i,
                        prob: p * total_w,
                        detectors: key.detectors,
                        syndrome: key.syndrome,
                        logical: None,
                        is_rotating: true,
                    });
                }
            }
        }
        Ok(out)
    }
}

// ============================================================================
// Stitched-window DEM across pauli_frame seams
// ============================================================================

/// How output syndrome bits of step `s` connect across a seam to step `s + 1` in a decoding window.
#[derive(Debug, Clone, Default)]
pub struct SeamSpec {
    /// For each output syndrome bit `i` of step `s`: `Some(j)` routes it to input line `j` of
    /// step `s + 1`; `None` terminates it at the seam (e.g. a destroyed ancilla block).
    pub frame_map: Vec<Option<usize>>,
    /// Per output syndrome bit `i`, the detector parity mask within step `s`'s own raw detectors
    /// whose parity equals the last-round raw measurement `m_{s,last}[i]`. Empty mask = no seam
    /// basis XOR for bit `i` (e.g. zero-round Clifford pass-through).
    pub last_round_detectors: Vec<BitMask>,
}

impl SeamSpec {
    /// Identity routing with no detector basis change (e.g. zero-round Clifford pass-through).
    pub fn passthrough(n_s: usize) -> Self {
        Self {
            frame_map: (0..n_s).map(Some).collect(),
            last_round_detectors: vec![BitMask::ZERO; n_s],
        }
    }

    /// Standard multi-round QEC seam: identity routing of `n_s` stabilizers where round `r`
    /// detector for stabilizer `i` is `r * n_s + i` (`m_last[i] = XOR_{r=0..rounds} D_{r*n_s + i}`).
    pub fn uniform_rounds(n_s: usize, rounds: usize) -> Self {
        let mut last = Vec::with_capacity(n_s);
        for i in 0..n_s {
            let mut m = BitMask::ZERO;
            for r in 0..rounds {
                m.set(r * n_s + i);
            }
            last.push(m);
        }
        Self {
            frame_map: (0..n_s).map(Some).collect(),
            last_round_detectors: last,
        }
    }

    pub fn custom(frame_map: Vec<Option<usize>>, last_round_detectors: Vec<BitMask>) -> Self {
        Self {
            frame_map,
            last_round_detectors,
        }
    }

    /// Last-round raw measurement parity `m_last[0..n_s]` for a uniform `rounds`-round QEC block
    /// whose raw detectors occupy `det_offset .. det_offset + rounds * n_s` (`r * n_s + i`).
    ///
    /// Exact companion to [`Self::uniform_rounds`] for computing the `prior_frame` handed off
    /// into the next overlapping sliding window (`O(nnz)`, zero heap allocation for `n_s <= 128`).
    pub fn uniform_round_parity(
        raw_dets: &BitMask,
        det_offset: usize,
        n_s: usize,
        rounds: usize,
    ) -> BitMask {
        if n_s == 0 || rounds == 0 || raw_dets.is_zero() {
            return BitMask::ZERO;
        }
        let hi = det_offset.saturating_add(rounds.saturating_mul(n_s));
        if n_s <= 64 {
            let mut acc = 0u64;
            for b in raw_dets.iter_ones() {
                if b >= det_offset && b < hi {
                    acc ^= 1u64 << ((b - det_offset) % n_s);
                }
            }
            return BitMask::from_u64(acc);
        }
        if n_s <= 128 {
            let mut acc = [0u64; 2];
            for b in raw_dets.iter_ones() {
                if b >= det_offset && b < hi {
                    let i = (b - det_offset) % n_s;
                    acc[i >> 6] ^= 1u64 << (i & 63);
                }
            }
            return BitMask::from_inline(acc);
        }
        let mut out = BitMask::ZERO;
        for b in raw_dets.iter_ones() {
            if b >= det_offset && b < hi {
                out.flip((b - det_offset) % n_s);
            }
        }
        out
    }
}

/// One gadget step inside a decoding window.
pub struct WindowStep<'a> {
    pub model: &'a OpenPortModel,
    /// Shared logical register qubit indices on which this gadget acts (length `model.k`).
    pub qubits: Vec<usize>,
    /// Seam connecting this step's output frame to the next step (`None` on the last step or when
    /// no frame is carried forward).
    pub seam: Option<SeamSpec>,
}

/// One hyperedge in a stitched decoding window.
#[derive(Debug, Clone, PartialEq)]
pub struct WindowEdge {
    pub prob: f64,
    /// Detector mask in the window's stitched (seam-erased) detector basis.
    pub detectors: BitMask,
    /// Residual output syndrome bits leaving the end of the window (trailing boundary).
    pub syn_out: BitMask,
    /// Logical Pauli conjugated to the window's output logical frame (`None` if blocked by a
    /// non-commuting non-Clifford gate later in the window).
    pub logical_out: Option<LPauli>,
    /// Step index and core line id in the source gadget.
    pub source_step: usize,
    pub source_line: usize,
}

/// Borrowed sparse view of one stitched window hyperedge emitted by [`WindowDem::build_with_edges`].
///
/// Detector and output-syndrome indices are strictly ascending with zero per-edge heap allocation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowEdgeRef<'a> {
    pub prob: f64,
    /// Strictly ascending detector indices in the window's stitched (seam-erased) detector basis.
    pub detectors: &'a [u32],
    /// Strictly ascending residual output syndrome indices leaving the end of the window.
    pub syn_out: &'a [u32],
    /// Logical Pauli conjugated to the window's output logical frame (`None` if blocked by a
    /// non-commuting non-Clifford gate later in the window).
    pub logical_out: Option<LPauli>,
    /// Step index and core line id in the source gadget.
    pub source_step: usize,
    pub source_line: usize,
}

/// Lightweight seam-transform handle for a stitched decoding window (without materialized edges).
///
/// Returned by [`WindowDem::build_with_edges`] (or extracted via [`WindowDem::into_transform`])
/// for high-distance online decoders that stream hyperedges directly into their own graph
/// structures and only retain the `O(D)` sparse CSR seam-transform tables for per-shot decoding.
#[derive(Debug, Clone)]
pub struct WindowTransform {
    pub num_steps: usize,
    pub num_qubits: usize,
    pub total_detectors: usize,
    pub det_offsets: Vec<usize>,
    pub out_syndromes: usize,
    /// Per input bit `j` of step 0: whether a non-Clifford gate rotates that input line (if `false`,
    /// `first_in_bits[first_in_off[j]..first_in_off[j + 1]]` lists its detector image in the first
    /// downstream measuring step for [`Self::transform_detectors_with_prior`]).
    first_in_rot: Vec<bool>,
    first_in_off: Vec<u32>,
    first_in_bits: Vec<u32>,
    /// Number of raw detectors per step (`det_offsets[s]..det_offsets[s] + step_det_counts[s]`).
    step_det_counts: Vec<usize>,
    /// Pre-inverted seam basis-change table in sparse CSR form: for each global raw detector `g`,
    /// `det_seam_bits[det_seam_off[g]..det_seam_off[g + 1]]` lists the destination detector bits
    /// toggled by `g`.
    det_seam_off: Vec<u32>,
    det_seam_bits: Vec<u32>,
}

/// Stitched space-time decoding model over a sequence of `xdem 2` gadgets.
#[derive(Debug, Clone)]
pub struct WindowDem {
    pub num_steps: usize,
    pub num_qubits: usize,
    pub total_detectors: usize,
    pub det_offsets: Vec<usize>,
    pub out_syndromes: usize,
    pub edges: Vec<WindowEdge>,
    transform: WindowTransform,
}

fn lift_pauli(p: LPauli, qubits: &[usize]) -> LPauli {
    let (xm, zm) = p.masks(qubits);
    LPauli {
        x: xm,
        z: zm,
        phase: p.phase,
    }
}

fn lift_circuit(c: &LogicalCircuit, qubits: &[usize]) -> LogicalCircuit {
    let gates = c
        .gates
        .iter()
        .map(|&(g, q)| {
            let mut lq = [0usize; 3];
            for t in 0..g.arity() {
                lq[t] = qubits[q[t]];
            }
            (g, lq)
        })
        .collect();
    LogicalCircuit { gates }
}

#[inline]
fn xor_prob(a: f64, b: f64) -> f64 {
    a * (1.0 - b) + b * (1.0 - a)
}

/// Apply step `s`'s outgoing seam propagation and pre-inverted seam basis change in place on
/// strictly ascending local `det_bits` and `step_syn_bits`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn stitch_step_edge(
    det_bits: &mut Vec<u32>,
    step_syn_bits: &[u32],
    syn_bits: &mut Vec<u32>,
    log_out: &mut Option<LPauli>,
    step_has_seam: bool,
    seam: Option<&SeamSpec>,
    det_seam_off: &[u32],
    det_seam_bits: &[u32],
    prop_det_next: &[Vec<u32>],
    prop_syn_next: &[Vec<u32>],
    prop_log_next: &[Option<LPauli>],
) {
    let raw_len = det_bits.len();
    if step_has_seam {
        for idx in 0..raw_len {
            let gu = det_bits[idx] as usize;
            let lo = det_seam_off[gu] as usize;
            let hi = det_seam_off[gu + 1] as usize;
            if lo != hi {
                det_bits.extend_from_slice(&det_seam_bits[lo..hi]);
            }
        }
    }
    syn_bits.clear();
    if !step_syn_bits.is_empty() {
        if let Some(seam) = seam {
            for &sb in step_syn_bits {
                if let Some(nj) = seam.frame_map[sb as usize] {
                    det_bits.extend_from_slice(&prop_det_next[nj]);
                    syn_bits.extend_from_slice(&prop_syn_next[nj]);
                    *log_out = match (*log_out, prop_log_next[nj]) {
                        (Some(a), Some(b)) => Some(a.mul(&b)),
                        _ => None,
                    };
                }
            }
            if syn_bits.len() > 1 {
                xor_reduce_u32(syn_bits);
            }
        }
    }
    if det_bits.len() != raw_len {
        // Every bit appended in `det_bits[raw_len..]` (from `det_seam_bits` or
        // `prop_det_stitched[s + 1]`) is `>= det_offsets[s + 1]`, strictly above every local
        // detector in `det_bits[..raw_len]`.
        xor_reduce_u32_from(det_bits, raw_len);
    }
}

impl WindowDem {
    /// Stitch `steps` into a space-time window DEM, materializing all hyperedges in `self.edges`.
    ///
    /// For high-distance decoder graph construction where dense `BitMask` edges are not needed,
    /// prefer [`Self::build_with_edges`] (or [`Self::build_dem_text`] for Stim `.dem` export).
    pub fn build(steps: &[WindowStep<'_>]) -> Result<Self> {
        let est_edges: usize = steps
            .iter()
            .map(|st| st.model.file.core.num_lines().saturating_sub(st.model.file.n_in))
            .sum();
        let mut edges = Vec::with_capacity(est_edges);
        let transform = Self::build_with_edges(steps, |e| {
            edges.push(WindowEdge {
                prob: e.prob,
                detectors: BitMask::from_sorted_u32(e.detectors),
                syn_out: BitMask::from_sorted_u32(e.syn_out),
                logical_out: e.logical_out,
                source_step: e.source_step,
                source_line: e.source_line,
            });
            Ok(())
        })?;
        Ok(Self {
            num_steps: transform.num_steps,
            num_qubits: transform.num_qubits,
            total_detectors: transform.total_detectors,
            det_offsets: transform.det_offsets.clone(),
            out_syndromes: transform.out_syndromes,
            edges,
            transform,
        })
    }

    /// Borrow the lightweight seam-transform handle of this window.
    #[inline]
    pub fn transform(&self) -> &WindowTransform {
        &self.transform
    }

    /// Discard the materialized `edges` vector and keep only the lightweight [`WindowTransform`].
    #[inline]
    pub fn into_transform(self) -> WindowTransform {
        self.transform
    }

    /// Stitch `steps` across seams and stream every resulting hyperedge as a zero-allocation sparse
    /// [`WindowEdgeRef`] to `on_edge`, returning a lightweight [`WindowTransform`] ready for
    /// [`WindowTransform::transform_detectors_into`].
    ///
    /// Every routed `input` frame line inside the window must act as a Pauli (`|Od| == 0`); if a
    /// routed input frame is rotated by a non-Clifford gate (e.g. an X-frame crossing transversal
    /// `T^15`), this returns an error indicating that the decoder window must commit before that step.
    ///
    /// Note: if an error occurs during edge streaming (either from `on_edge` or from a rotating line
    /// exceeding the pivot cap), `on_edge` may already have been called for earlier edges.
    pub fn build_with_edges<F>(steps: &[WindowStep<'_>], mut on_edge: F) -> Result<WindowTransform>
    where
        F: FnMut(WindowEdgeRef<'_>) -> Result<()>,
    {
        if steps.is_empty() {
            return Err(XtimError::InvalidArg("window: empty step list".into()));
        }
        let l = steps.len();
        let mut det_offsets = Vec::with_capacity(l);
        let mut step_det_counts = Vec::with_capacity(l);
        let mut total_detectors = 0usize;
        let mut num_qubits = 0usize;
        for (s, st) in steps.iter().enumerate() {
            if st.qubits.len() != st.model.k {
                return Err(XtimError::InvalidArg(format!(
                    "window step {s}: gadget has {} ports, {} qubits given",
                    st.model.k,
                    st.qubits.len()
                )));
            }
            let mut used = 0u64;
            for &q in &st.qubits {
                if q >= 64 {
                    return Err(XtimError::Capacity("window: logical qubit index >= 64".into()));
                }
                if used >> q & 1 == 1 {
                    return Err(XtimError::InvalidArg(format!("window step {s}: repeated qubit {q}")));
                }
                used |= 1u64 << q;
                num_qubits = num_qubits.max(q + 1);
            }
            det_offsets.push(total_detectors);
            step_det_counts.push(st.model.d);
            total_detectors += st.model.d;
            if let Some(seam) = &st.seam {
                if s + 1 == l {
                    if !seam.frame_map.is_empty() && seam.frame_map.len() != st.model.n_s {
                        return Err(XtimError::InvalidArg(format!(
                            "window step {s}: seam frame_map length {} != n_s {}",
                            seam.frame_map.len(),
                            st.model.n_s
                        )));
                    }
                } else {
                    if seam.frame_map.len() != st.model.n_s {
                        return Err(XtimError::InvalidArg(format!(
                            "window step {s}: seam frame_map length {} != n_s {}",
                            seam.frame_map.len(),
                            st.model.n_s
                        )));
                    }
                    if !seam.last_round_detectors.is_empty()
                        && seam.last_round_detectors.len() != st.model.n_s
                    {
                        return Err(XtimError::InvalidArg(format!(
                            "window step {s}: last_round_detectors length {} != n_s {}",
                            seam.last_round_detectors.len(),
                            st.model.n_s
                        )));
                    }
                    if let Some(i) = seam
                        .last_round_detectors
                        .iter()
                        .position(|m| m.highest_bit().is_some_and(|h| h >= st.model.d))
                    {
                        return Err(XtimError::InvalidArg(format!(
                            "window step {s}: last_round_detectors[{i}] reads beyond the step's {} detectors",
                            st.model.d
                        )));
                    }
                    let next_in = steps[s + 1].model.file.n_in;
                    for (i, &dst) in seam.frame_map.iter().enumerate() {
                        if let Some(j) = dst {
                            if j >= next_in {
                                return Err(XtimError::InvalidArg(format!(
                                    "window seam {s}->{}: syndrome {i} maps to input {j} >= n_in {next_in}",
                                    s + 1
                                )));
                            }
                        }
                    }
                }
            }
        }
        // Seam tables and propagated images store detector / syndrome indices across all steps as `u32`.
        let out_syndromes = steps[l - 1].model.n_s;
        let max_n_s = steps.iter().map(|st| st.model.n_s).max().unwrap_or(0);
        if total_detectors.max(max_n_s) >= u32::MAX as usize {
            return Err(XtimError::Capacity(
                "window: detector or syndrome count exceeds the u32 index range".into(),
            ));
        }

        // Lifted ideal circuits for logical Pauli push-forward across the window.
        let lifted_ideals: Vec<LogicalCircuit> = steps
            .iter()
            .map(|st| lift_circuit(&st.model.file.port.ideal, &st.qubits))
            .collect();
        // Precompute exact single-qubit Clifford push-forward tables for every step whose suffix
        // `(s+1)..l` is purely Clifford (`O(popcount(p))` per edge instead of re-walking gates).
        let apply_cliff_table = |px: &[LPauli], pz: &[LPauli], p: LPauli| -> LPauli {
            let mut cur = LPauli {
                x: 0,
                z: 0,
                phase: p.phase,
            };
            let mut xm = p.x;
            while xm != 0 {
                let q = xm.trailing_zeros() as usize;
                xm &= xm - 1;
                cur = cur.mul(&px[q]);
            }
            let mut zm = p.z;
            while zm != 0 {
                let q = zm.trailing_zeros() as usize;
                zm &= zm - 1;
                cur = cur.mul(&pz[q]);
            }
            cur
        };
        let mut suffix_cliff_tables: Vec<Option<(Vec<LPauli>, Vec<LPauli>)>> = vec![None; l];
        let mut suffix_is_cliff = true;
        for s in (0..l).rev() {
            if suffix_is_cliff {
                if s + 1 == l {
                    let px = (0..num_qubits)
                        .map(|q| LPauli { x: 1u64 << q, z: 0, phase: 0 })
                        .collect();
                    let pz = (0..num_qubits)
                        .map(|q| LPauli { x: 0, z: 1u64 << q, phase: 0 })
                        .collect();
                    suffix_cliff_tables[s] = Some((px, pz));
                } else {
                    let (ref next_px, ref next_pz) = suffix_cliff_tables[s + 1]
                        .as_ref()
                        .expect("suffix table present");
                    let next_ideal = &lifted_ideals[s + 1];
                    let mut px = Vec::with_capacity(num_qubits);
                    let mut pz = Vec::with_capacity(num_qubits);
                    for q in 0..num_qubits {
                        let cx = next_ideal
                            .conjugate_pauli(LPauli { x: 1u64 << q, z: 0, phase: 0 })
                            .expect("Clifford step must conjugate X");
                        let cz = next_ideal
                            .conjugate_pauli(LPauli { x: 0, z: 1u64 << q, phase: 0 })
                            .expect("Clifford step must conjugate Z");
                        px.push(apply_cliff_table(next_px, next_pz, cx));
                        pz.push(apply_cliff_table(next_px, next_pz, cz));
                    }
                    suffix_cliff_tables[s] = Some((px, pz));
                }
            }
            if !lifted_ideals[s]
                .gates
                .iter()
                .all(|&(g, q)| LPauli::IDENTITY.conj_clifford(g, &q).is_some())
            {
                suffix_is_cliff = false;
            }
        }
        let push_logical_to_end = |after_step: usize, p: LPauli| -> Option<LPauli> {
            if after_step + 1 == l {
                return Some(p);
            }
            if let Some((ref px, ref pz)) = suffix_cliff_tables[after_step] {
                let fast = apply_cliff_table(px, pz, p);
                #[cfg(debug_assertions)]
                {
                    let mut check = p;
                    for ideal in &lifted_ideals[(after_step + 1)..l] {
                        check = ideal.conjugate_pauli(check).expect("Clifford suffix check");
                    }
                    debug_assert_eq!(fast, check, "Clifford push table mismatch");
                }
                return Some(fast);
            }
            let mut cur = p;
            for ideal in &lifted_ideals[(after_step + 1)..l] {
                cur = ideal.conjugate_pauli(cur)?;
            }
            Some(cur)
        };

        // Per-step direct input-line sparse Pauli images (None if that input line is rotating).
        let mut raw_in: Vec<Vec<Option<(Vec<u32>, Vec<u32>, LPauli)>>> = Vec::with_capacity(l);
        for st in steps {
            let n_in = st.model.file.n_in;
            let core = &st.model.file.core;
            let d_lim = st.model.d;
            let roles = &st.model.obs_roles;
            let has_axes = st.model.num_axes() > 0;
            let mut row = Vec::with_capacity(n_in);
            let mut in_d_acc = SparseAcc::new(st.model.d_words);
            let mut in_s_acc = SparseAcc::new(st.model.s_words);
            let mut comp_opt = None;
            for j in 0..n_in {
                if !line_rotates(core, has_axes, j) {
                    let mut lx = 0u64;
                    let mut lz = 0u64;
                    for &col in &core.flip_cols[core.flip_off[j] as usize..core.flip_off[j + 1] as usize] {
                        let cu = col as usize;
                        if cu < d_lim {
                            in_d_acc.flip(cu);
                        } else {
                            match roles[cu - d_lim] {
                                ObsRole::Lx(q) => lx ^= 1u64 << q,
                                ObsRole::Lz(q) => lz ^= 1u64 << q,
                                ObsRole::Syn(si) => in_s_acc.flip(si),
                            }
                        }
                    }
                    let mut bd = Vec::new();
                    let mut bs = Vec::new();
                    in_d_acc.collect_ones_u32_and_clear(&mut bd);
                    in_s_acc.collect_ones_u32_and_clear(&mut bs);
                    let lp = lift_pauli(LPauli::from_bell_flips(lx, lz), &st.qubits);
                    row.push(Some((bd, bs, lp)));
                } else {
                    let comp = comp_opt.get_or_insert_with(|| st.model.identity_composite());
                    comp.reset();
                    st.model.push_line(comp, j);
                    let (bd, bs, blx, blz, odd) = st.model.fold_even_axes_take(comp);
                    if odd == 0 {
                        let lp = lift_pauli(LPauli::from_bell_flips(blx, blz), &st.qubits);
                        let bd_u32: Vec<u32> = bd.iter_ones().map(|b| b as u32).collect();
                        let bs_u32: Vec<u32> = bs.iter_ones().map(|b| b as u32).collect();
                        row.push(Some((bd_u32, bs_u32, lp)));
                    } else {
                        row.push(None);
                    }
                }
            }
            raw_in.push(row);
        }

        // Mark which input lines are actually reached from upstream seams (step 0 inputs are all
        // optional boundary inputs).
        let mut needed_in: Vec<Vec<bool>> = steps
            .iter()
            .map(|st| vec![false; st.model.file.n_in])
            .collect();
        for s in 0..(l - 1) {
            if let Some(seam) = &steps[s].seam {
                for &dst in &seam.frame_map {
                    if let Some(j) = dst {
                        needed_in[s + 1][j] = true;
                    }
                }
            }
        }
        // Propagate reachability forward through pass-through inputs.
        for s in 0..(l - 1) {
            let Some(seam) = &steps[s].seam else { continue };
            for j in 0..steps[s].model.file.n_in {
                if !needed_in[s][j] {
                    continue;
                }
                let Some((_, ref bs, _)) = raw_in[s][j] else {
                    return Err(XtimError::compile(format!(
                        "window step {s}: input frame line {j} is rotated by a non-Clifford gate; \
                         commit the decoder window before step {s}"
                    )));
                };
                for &sb in bs {
                    if let Some(next_j) = seam.frame_map[sb as usize] {
                        needed_in[s + 1][next_j] = true;
                    }
                }
            }
        }
        for s in 1..l {
            for j in 0..steps[s].model.file.n_in {
                if needed_in[s][j] && raw_in[s][j].is_none() {
                    return Err(XtimError::compile(format!(
                        "window step {s}: routed input frame line {j} is rotated by a non-Clifford \
                         gate; commit the decoder window before step {s}"
                    )));
                }
            }
        }

        // Sparse accumulators used for backward seam propagation.
        let mut det_acc = SparseAcc::new(words(total_detectors));
        let mut syn_acc = SparseAcc::new(words(out_syndromes));

        // Sparse backward propagation from step L-1 down to 0:
        // - prop_det_bits[s][j]: cumulative raw detector flips across steps s..L
        // - next_meas_det[s][j]: detector flips in the FIRST measuring step >= s (for seam XOR)
        // - prop_syn_bits[s][j]: residual syndrome bits leaving step L-1
        // - prop_log[s][j]: cumulative logical Pauli pushed to the end of the window
        let mut prop_det_bits: Vec<Vec<Vec<u32>>> = steps
            .iter()
            .map(|st| vec![Vec::new(); st.model.file.n_in])
            .collect();
        let mut next_meas_det: Vec<Vec<Vec<u32>>> = steps
            .iter()
            .map(|st| vec![Vec::new(); st.model.file.n_in])
            .collect();
        let mut prop_syn_bits: Vec<Vec<Vec<u32>>> = steps
            .iter()
            .map(|st| vec![Vec::new(); st.model.file.n_in])
            .collect();
        let mut prop_log: Vec<Vec<Option<LPauli>>> = steps
            .iter()
            .map(|st| vec![Some(LPauli::IDENTITY); st.model.file.n_in])
            .collect();

        for s in (0..l).rev() {
            let off = det_offsets[s];
            let off_u32 = off as u32;
            for j in 0..steps[s].model.file.n_in {
                let Some((ref d_loc, ref s_loc, lp_loc)) = raw_in[s][j] else {
                    prop_log[s][j] = None;
                    continue;
                };
                let mut log_end = push_logical_to_end(s, lp_loc);
                if s + 1 == l {
                    let shifted: Vec<u32> = d_loc.iter().map(|&b| off_u32 + b).collect();
                    next_meas_det[s][j] = shifted.clone();
                    prop_det_bits[s][j] = shifted;
                    prop_syn_bits[s][j] = s_loc.clone();
                    prop_log[s][j] = log_end;
                    continue;
                }
                let mut d_tot = Vec::new();
                let mut first_d = Vec::new();
                let mut syn_end = Vec::new();
                for &b in d_loc {
                    det_acc.flip(off + b as usize);
                }
                if let Some(seam) = &steps[s].seam {
                    for &sb in s_loc {
                        if let Some(nj) = seam.frame_map[sb as usize] {
                            for &b in &prop_det_bits[s + 1][nj] {
                                det_acc.flip(b as usize);
                            }
                            for &b in &prop_syn_bits[s + 1][nj] {
                                syn_acc.flip(b as usize);
                            }
                            log_end = match (log_end, prop_log[s + 1][nj]) {
                                (Some(a), Some(b)) => Some(a.mul(&b)),
                                _ => None,
                            };
                        }
                    }
                    det_acc.collect_ones_u32_and_clear(&mut d_tot);
                    syn_acc.collect_ones_u32_and_clear(&mut syn_end);
                    if d_loc.is_empty() {
                        for &sb in s_loc {
                            if let Some(nj) = seam.frame_map[sb as usize] {
                                for &b in &next_meas_det[s + 1][nj] {
                                    det_acc.flip(b as usize);
                                }
                            }
                        }
                        det_acc.collect_ones_u32_and_clear(&mut first_d);
                    } else {
                        first_d = d_loc.iter().map(|&b| off_u32 + b).collect();
                    }
                } else {
                    det_acc.collect_ones_u32_and_clear(&mut d_tot);
                    first_d = d_tot.clone();
                }
                prop_det_bits[s][j] = d_tot;
                next_meas_det[s][j] = first_d;
                prop_syn_bits[s][j] = syn_end;
                prop_log[s][j] = log_end;
            }
        }

        // Pre-invert seam basis-change rules by distributivity over GF(2) and freeze into sparse CSR:
        //   out = raw ^ XOR_{g in raw} det_seam_xor[g],
        // built sparsely in O(total_detectors + nnz) without dense O(D^2) bitmask allocations.
        let mut det_seam_lists: Vec<Vec<u32>> = vec![Vec::new(); total_detectors];
        for s in 0..(l - 1) {
            let Some(seam) = &steps[s].seam else { continue };
            let off = det_offsets[s];
            for (i, mask) in seam.last_round_detectors.iter().enumerate() {
                if mask.is_zero() {
                    continue;
                }
                if let Some(j) = seam.frame_map[i] {
                    let dst = &next_meas_det[s + 1][j];
                    if !dst.is_empty() {
                        for b in mask.iter_ones() {
                            det_seam_lists[off + b].extend_from_slice(dst);
                        }
                    }
                }
            }
        }
        let mut det_seam_off: Vec<u32> = Vec::with_capacity(total_detectors + 1);
        let mut det_seam_bits: Vec<u32> = Vec::new();
        det_seam_off.push(0);
        for list in &mut det_seam_lists {
            if !list.is_empty() {
                xor_reduce_u32(list);
                det_seam_bits.extend_from_slice(list);
            }
            det_seam_off.push(u32::try_from(det_seam_bits.len()).map_err(|_| {
                XtimError::Capacity("window: seam basis-change table exceeds u32::MAX entries".into())
            })?);
        }
        drop(det_seam_lists);

        // Freeze step-0 input detector images into sparse CSR for O(nnz) prior-frame transform.
        let n0 = steps[0].model.file.n_in;
        let mut first_in_rot = Vec::with_capacity(n0);
        let mut first_in_off = Vec::with_capacity(n0 + 1);
        let mut first_in_bits = Vec::new();
        first_in_off.push(0u32);
        for (j, r) in raw_in[0].iter().enumerate() {
            if r.is_some() {
                first_in_rot.push(false);
                first_in_bits.extend_from_slice(&next_meas_det[0][j]);
            } else {
                first_in_rot.push(true);
            }
            first_in_off.push(u32::try_from(first_in_bits.len()).map_err(|_| {
                XtimError::Capacity("window: prior-frame table exceeds u32::MAX entries".into())
            })?);
        }

        drop(det_acc);
        drop(syn_acc);
        drop(raw_in);
        drop(next_meas_det);

        // Pre-apply the linear seam basis-change map `T` to every `prop_det_bits[s][j]` for `s >= 1`:
        // since `T(d_loc ^ XOR prop_det) = T(d_loc) ^ XOR T(prop_det)` and every bit of both
        // `det_seam_bits[g]` (for `g` in step `s`) and `T(prop_det[s + 1][nj])` is `>= det_offsets[s + 1]`,
        // every step-`s` edge stays strictly disjoint between its local prefix and its stitched tail.
        let mut prop_det_stitched: Vec<Vec<Vec<u32>>> = Vec::with_capacity(l);
        prop_det_stitched.push(Vec::new()); // unused for step 0
        for s in 1..l {
            let mut row = Vec::with_capacity(prop_det_bits[s].len());
            for raw_list in &prop_det_bits[s] {
                if raw_list.is_empty() {
                    row.push(Vec::new());
                    continue;
                }
                let mut v = raw_list.clone();
                let rlen = v.len();
                for idx in 0..rlen {
                    let gu = v[idx] as usize;
                    let lo = det_seam_off[gu] as usize;
                    let hi = det_seam_off[gu + 1] as usize;
                    if lo != hi {
                        v.extend_from_slice(&det_seam_bits[lo..hi]);
                    }
                }
                if v.len() != rlen {
                    xor_reduce_u32(&mut v);
                }
                row.push(v);
            }
            prop_det_stitched.push(row);
        }
        drop(prop_det_bits);

        // Stream all error hyperedges from every step, propagate across seams, apply basis change,
        // and invoke `on_edge` with zero per-edge heap allocations.
        let mut det_bits: Vec<u32> = Vec::with_capacity(16);
        let mut syn_bits: Vec<u32> = Vec::with_capacity(8);
        let mut step_syn_bits: Vec<u32> = Vec::with_capacity(8);

        for (s, st) in steps.iter().enumerate() {
            let off = det_offsets[s];
            let off_u32 = off as u32;
            let core = &st.model.file.core;
            let nl = core.num_lines();
            let d_lim = st.model.d;
            let roles = &st.model.obs_roles;
            let has_axes = st.model.num_axes() > 0;
            let is_last = s + 1 == l;
            let step_has_seam = !is_last
                && st
                    .seam
                    .as_ref()
                    .is_some_and(|sm| !sm.last_round_detectors.is_empty());
            let mut comp_opt = None;

            for i in st.model.file.n_in..nl {
                let p = core.p[i];
                if !(p > 0.0) {
                    continue;
                }
                if !line_rotates(core, has_axes, i) {
                    det_bits.clear();
                    step_syn_bits.clear();
                    let mut lx = 0u64;
                    let mut lz = 0u64;
                    let mut det_asc = true;
                    let mut syn_asc = true;
                    let mut prev_d = 0u32;
                    let mut prev_s = 0u32;
                    for &col in &core.flip_cols[core.flip_off[i] as usize..core.flip_off[i + 1] as usize] {
                        let cu = col as usize;
                        if cu < d_lim {
                            let g = off_u32 + cu as u32;
                            if !det_bits.is_empty() && g <= prev_d {
                                det_asc = false;
                            }
                            prev_d = g;
                            det_bits.push(g);
                        } else {
                            match roles[cu - d_lim] {
                                ObsRole::Lx(j) => lx ^= 1u64 << j,
                                ObsRole::Lz(j) => lz ^= 1u64 << j,
                                ObsRole::Syn(sb) => {
                                    let sbu = sb as u32;
                                    if !step_syn_bits.is_empty() && sbu <= prev_s {
                                        syn_asc = false;
                                    }
                                    prev_s = sbu;
                                    step_syn_bits.push(sbu);
                                }
                            }
                        }
                    }
                    if !det_asc {
                        xor_reduce_u32(&mut det_bits);
                    }
                    if !syn_asc {
                        xor_reduce_u32(&mut step_syn_bits);
                    }
                    let mut log_out = if (lx | lz) == 0 {
                        Some(LPauli::IDENTITY)
                    } else {
                        push_logical_to_end(s, lift_pauli(LPauli::from_bell_flips(lx, lz), &st.qubits))
                    };
                    if is_last {
                        debug_assert!(det_bits.windows(2).all(|w| w[0] < w[1]));
                        debug_assert!(step_syn_bits.windows(2).all(|w| w[0] < w[1]));
                        on_edge(WindowEdgeRef {
                            prob: p,
                            detectors: &det_bits,
                            syn_out: &step_syn_bits,
                            logical_out: log_out,
                            source_step: s,
                            source_line: i,
                        })?;
                        continue;
                    }

                    stitch_step_edge(
                        &mut det_bits,
                        &step_syn_bits,
                        &mut syn_bits,
                        &mut log_out,
                        step_has_seam,
                        st.seam.as_ref(),
                        &det_seam_off,
                        &det_seam_bits,
                        &prop_det_stitched[s + 1],
                        &prop_syn_bits[s + 1],
                        &prop_log[s + 1],
                    );
                    debug_assert!(det_bits.windows(2).all(|w| w[0] < w[1]));
                    debug_assert!(syn_bits.windows(2).all(|w| w[0] < w[1]));
                    on_edge(WindowEdgeRef {
                        prob: p,
                        detectors: &det_bits,
                        syn_out: &syn_bits,
                        logical_out: log_out,
                        source_step: s,
                        source_line: i,
                    })?;
                    continue;
                }

                // Rotating line (`rot` or `late` non-empty): fold even axes and Pauli-twirl any
                // surviving odd-rotation branches directly into the same seam stitcher.
                let comp = comp_opt.get_or_insert_with(|| st.model.identity_composite());
                comp.reset();
                st.model.push_line(comp, i);
                let (base_d, base_s, base_lx, base_lz, odd) = st.model.fold_even_axes_take(comp);
                let mut emit_branch = |prob: f64, d_mask: &BitMask, s_mask: &BitMask, lp: LPauli| -> Result<()> {
                    det_bits.clear();
                    for b in d_mask.iter_ones() {
                        det_bits.push(off_u32 + b as u32);
                    }
                    let mut log_out = if lp.is_identity_xz() && lp.phase == 0 {
                        Some(LPauli::IDENTITY)
                    } else {
                        push_logical_to_end(s, lift_pauli(lp, &st.qubits))
                    };
                    if is_last {
                        syn_bits.clear();
                        syn_bits.extend(s_mask.iter_ones().map(|b| b as u32));
                    } else {
                        step_syn_bits.clear();
                        step_syn_bits.extend(s_mask.iter_ones().map(|b| b as u32));
                        stitch_step_edge(
                            &mut det_bits,
                            &step_syn_bits,
                            &mut syn_bits,
                            &mut log_out,
                            step_has_seam,
                            st.seam.as_ref(),
                            &det_seam_off,
                            &det_seam_bits,
                            &prop_det_stitched[s + 1],
                            &prop_syn_bits[s + 1],
                            &prop_log[s + 1],
                        );
                    }
                    debug_assert!(det_bits.windows(2).all(|w| w[0] < w[1]));
                    debug_assert!(syn_bits.windows(2).all(|w| w[0] < w[1]));
                    on_edge(WindowEdgeRef {
                        prob,
                        detectors: &det_bits,
                        syn_out: &syn_bits,
                        logical_out: log_out,
                        source_step: s,
                        source_line: i,
                    })
                };
                if odd == 0 {
                    emit_branch(p, &base_d, &base_s, LPauli::from_bell_flips(base_lx, base_lz))?;
                } else {
                    let ic = InstrumentCore::build(st.model, &comp.eta)?;
                    if ic.rho > 20 {
                        return Err(XtimError::Capacity(format!(
                            "window: step {s} line {i} has {} environment pivots",
                            ic.rho
                        )));
                    }
                    let rw = words(ic.rho);
                    let mut nu = vec![0u64; rw];
                    for nu_i in 0u64..(1u64 << ic.rho) {
                        nu[0] = nu_i;
                        let g = ic.g_all(&nu);
                        if g.iter().all(|x| x.is_none()) {
                            continue;
                        }
                        let (key, post) =
                            ic.outcome_with_base(base_d.clone(), base_s.clone(), base_lx, base_lz, &nu);
                        let (_total_w, terms) = decompose_branch_paulis(&ic.gens, &g, post);
                        for (w, lp) in terms {
                            emit_branch(p * w, &key.detectors, &key.syndrome, lp)?;
                        }
                    }
                }
            }
        }

        Ok(WindowTransform {
            num_steps: l,
            num_qubits,
            total_detectors,
            det_offsets,
            out_syndromes,
            first_in_rot,
            first_in_off,
            first_in_bits,
            step_det_counts,
            det_seam_off,
            det_seam_bits,
        })
    }

    /// Build merged Stim `.dem` text directly from `steps` without materializing dense `BitMask`
    /// edges — byte-identical on `Ok` results to `WindowDem::build(steps)?.to_dem_text(ignore_unpushable)`
    /// at a small fraction of the time and memory for high distances. (On `Err`, an unpushable-edge
    /// error may short-circuit during streaming before a later step error.)
    pub fn build_dem_text(steps: &[WindowStep<'_>], ignore_unpushable: bool) -> Result<String> {
        let est_edges: usize = steps
            .iter()
            .map(|st| st.model.file.core.num_lines().saturating_sub(st.model.file.n_in))
            .sum();
        struct Rec {
            top4: [u32; 4],
            extra: bool,
            bell: (u64, u64),
            seq: usize,
            pool_off: u32,
            pool_len: u32,
            prob: f64,
        }
        let mut recs: Vec<Rec> = Vec::with_capacity(est_edges);
        let mut det_pool: Vec<u32> = Vec::new();
        let mut seq = 0usize;
        let wdem = Self::build_with_edges(steps, |e| {
            let cur_seq = seq;
            seq += 1;
            if !(e.prob > 0.0) {
                return Ok(());
            }
            let bell = match e.logical_out {
                Some(lp) => lp.bell_flips(),
                None if ignore_unpushable => (0, 0),
                None => {
                    return Err(XtimError::compile(
                        "window DEM export: an error cannot be pushed past a non-Clifford gate in the window",
                    ));
                }
            };
            if e.detectors.is_empty() && bell == (0, 0) {
                return Ok(());
            }
            let (top4, extra) = slice_top4(e.detectors);
            let (pool_off, pool_len) = if extra {
                let off = u32::try_from(det_pool.len()).map_err(|_| {
                    XtimError::Capacity("window DEM export: detector pool exceeds u32::MAX".into())
                })?;
                det_pool.extend_from_slice(e.detectors);
                (off, e.detectors.len() as u32)
            } else {
                (0, 0)
            };
            recs.push(Rec {
                top4,
                extra,
                bell,
                seq: cur_seq,
                pool_off,
                pool_len,
                prob: e.prob,
            });
            Ok(())
        })?;

        let slice_of = |r: &Rec| -> &[u32] {
            let a = r.pool_off as usize;
            &det_pool[a..a + r.pool_len as usize]
        };
        recs.sort_unstable_by(|a, b| {
            a.top4
                .cmp(&b.top4)
                .then_with(|| a.extra.cmp(&b.extra))
                .then_with(|| {
                    if a.extra {
                        slice_of(a).iter().rev().cmp(slice_of(b).iter().rev())
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| a.bell.cmp(&b.bell))
                .then_with(|| a.seq.cmp(&b.seq))
        });

        let mut s = String::with_capacity(recs.len() * 32);
        let mut p_cache: HashMap<u64, String, BuildHasherDefault<MixHasher>> =
            HashMap::with_hasher(BuildHasherDefault::default());
        let mut k = 0usize;
        while k < recs.len() {
            let r0 = &recs[k];
            let mut p = r0.prob;
            k += 1;
            while k < recs.len()
                && recs[k].top4 == r0.top4
                && recs[k].extra == r0.extra
                && recs[k].bell == r0.bell
                && (!r0.extra || slice_of(&recs[k]) == slice_of(r0))
            {
                p = xor_prob(p, recs[k].prob);
                k += 1;
            }
            if !(p > 0.0) {
                continue;
            }
            s.push_str("error(");
            let p_str = p_cache.entry(p.to_bits()).or_insert_with(|| format!("{p}"));
            s.push_str(p_str);
            s.push(')');
            if !r0.extra {
                for &v in r0.top4.iter().rev() {
                    if v != 0 {
                        s.push_str(" D");
                        push_usize(&mut s, (v - 1) as usize);
                    }
                }
            } else {
                for &d in slice_of(r0) {
                    s.push_str(" D");
                    push_usize(&mut s, d as usize);
                }
            }
            let (lx, lz) = r0.bell;
            let mut lm = lx | lz;
            while lm != 0 {
                let j = lm.trailing_zeros() as usize;
                lm &= lm - 1;
                if j >= wdem.num_qubits {
                    break;
                }
                if (lx >> j) & 1 != 0 {
                    s.push_str(" L");
                    push_usize(&mut s, 2 * j);
                }
                if (lz >> j) & 1 != 0 {
                    s.push_str(" L");
                    push_usize(&mut s, 2 * j + 1);
                }
            }
            s.push('\n');
        }
        Ok(s)
    }

    /// Transform a slice of per-step raw detector masks into the window's stitched detector basis.
    pub fn transform_detectors(&self, raw_per_step: &[&BitMask]) -> Result<BitMask> {
        self.transform.transform_detectors(raw_per_step)
    }

    /// Transform per-step raw detectors with a prior boundary frame (e.g. `m_prev_last ^ s_committed`
    /// handed off from the previous overlapping window).
    pub fn transform_detectors_with_prior(
        &self,
        raw_per_step: &[&BitMask],
        prior_frame: &BitMask,
    ) -> Result<BitMask> {
        self.transform.transform_detectors_with_prior(raw_per_step, prior_frame)
    }

    /// Allocation-free form of [`Self::transform_detectors_with_prior`]: writes the triggered detector
    /// indices (strictly ascending) to `out_dets`, using `acc` as reusable scratch. Any prior contents
    /// of `acc` and `out_dets` are discarded; `out_dets` is left empty on error.
    pub fn transform_detectors_into(
        &self,
        raw_per_step: &[&BitMask],
        prior_frame: &BitMask,
        acc: &mut Vec<u64>,
        out_dets: &mut Vec<usize>,
    ) -> Result<()> {
        self.transform
            .transform_detectors_into(raw_per_step, prior_frame, acc, out_dets)
    }
}

impl WindowTransform {
    /// Transform a slice of per-step raw detector masks into the window's stitched detector basis.
    pub fn transform_detectors(&self, raw_per_step: &[&BitMask]) -> Result<BitMask> {
        let need_w = self.acc_words(raw_per_step)?;
        if self.total_detectors <= 128 {
            let mut out = BitMask::ZERO;
            for (s, raw) in raw_per_step.iter().enumerate() {
                let off = self.det_offsets[s];
                let lim = self.step_det_counts[s];
                for b in raw.iter_ones() {
                    out.flip(off + b);
                    if b < lim {
                        let g = off + b;
                        let lo = self.det_seam_off[g] as usize;
                        let hi = self.det_seam_off[g + 1] as usize;
                        for &dst in &self.det_seam_bits[lo..hi] {
                            out.flip(dst as usize);
                        }
                    }
                }
            }
            return Ok(out);
        }
        let mut acc = vec![0u64; need_w];
        self.transform_into_acc(raw_per_step, &BitMask::ZERO, &mut acc)?;
        Ok(BitMask::from_words(&acc))
    }

    /// Transform per-step raw detectors with a prior boundary frame (e.g. `m_prev_last ^ s_committed`
    /// handed off from the previous overlapping window).
    pub fn transform_detectors_with_prior(
        &self,
        raw_per_step: &[&BitMask],
        prior_frame: &BitMask,
    ) -> Result<BitMask> {
        if prior_frame.is_zero() {
            return self.transform_detectors(raw_per_step);
        }
        let mut acc = vec![0u64; self.acc_words(raw_per_step)?];
        self.transform_into_acc(raw_per_step, prior_frame, &mut acc)?;
        Ok(BitMask::from_words(&acc))
    }

    /// Allocation-free form of [`Self::transform_detectors_with_prior`]: writes the triggered detector
    /// indices (strictly ascending) to `out_dets`, using `acc` as reusable scratch. Any prior contents
    /// of `acc` and `out_dets` are discarded; `out_dets` is left empty on error.
    pub fn transform_detectors_into(
        &self,
        raw_per_step: &[&BitMask],
        prior_frame: &BitMask,
        acc: &mut Vec<u64>,
        out_dets: &mut Vec<usize>,
    ) -> Result<()> {
        out_dets.clear();
        let need_w = self.acc_words(raw_per_step)?;
        acc.clear();
        acc.resize(need_w, 0);
        self.transform_into_acc(raw_per_step, prior_frame, acc)?;
        for (wi, &w) in acc.iter().enumerate() {
            let mut x = w;
            while x != 0 {
                out_dets.push((wi << 6) + x.trailing_zeros() as usize);
                x &= x - 1;
            }
        }
        Ok(())
    }

    /// Validate the step count and return the accumulator width (in words) covering every window
    /// detector and every (possibly out-of-range) raw bit.
    fn acc_words(&self, raw_per_step: &[&BitMask]) -> Result<usize> {
        if raw_per_step.len() != self.num_steps {
            return Err(XtimError::InvalidArg(format!(
                "window expects {} steps, got {}",
                self.num_steps,
                raw_per_step.len()
            )));
        }
        let mut max_bit = self.total_detectors;
        for (s, raw) in raw_per_step.iter().enumerate() {
            if let Some(hi) = raw.highest_bit() {
                max_bit = max_bit.max(self.det_offsets[s] + hi + 1);
            }
        }
        Ok(words(max_bit))
    }

    /// XOR the stitched image of `raw_per_step` and `prior_frame` into `acc` (`acc.len()` must be at
    /// least [`Self::acc_words`]; every `first_in_bits` entry lies below `total_detectors`).
    fn transform_into_acc(
        &self,
        raw_per_step: &[&BitMask],
        prior_frame: &BitMask,
        acc: &mut [u64],
    ) -> Result<()> {
        for (s, raw) in raw_per_step.iter().enumerate() {
            let off = self.det_offsets[s];
            let lim = self.step_det_counts[s];
            for b in raw.iter_ones() {
                let g = off + b;
                acc[g >> 6] ^= 1u64 << (g & 63);
                if b < lim {
                    let lo = self.det_seam_off[g] as usize;
                    let hi = self.det_seam_off[g + 1] as usize;
                    for &dst in &self.det_seam_bits[lo..hi] {
                        let du = dst as usize;
                        acc[du >> 6] ^= 1u64 << (du & 63);
                    }
                }
            }
        }
        for j in prior_frame.iter_ones() {
            match self.first_in_rot.get(j) {
                Some(&false) => {
                    let lo = self.first_in_off[j] as usize;
                    let hi = self.first_in_off[j + 1] as usize;
                    for &b in &self.first_in_bits[lo..hi] {
                        let bu = b as usize;
                        acc[bu >> 6] ^= 1u64 << (bu & 63);
                    }
                }
                Some(&true) => {
                    return Err(XtimError::compile(format!(
                        "window: prior frame bit {j} activates step-0 input frame line {j}, which is \
                         rotated by a non-Clifford gate; commit the decoder window before step 0"
                    )))
                }
                None => {
                    return Err(XtimError::InvalidArg(format!(
                        "prior frame bit {j} out of range (step 0 has {} inputs)",
                        self.first_in_rot.len()
                    )))
                }
            }
        }
        Ok(())
    }
}

impl WindowDem {

    /// Merge edges sharing `(detectors, syn_out, logical_out_xz)` via exact XOR composition.
    pub fn merged_edges(&self) -> Vec<(f64, BitMask, BitMask, Option<(u64, u64)>)> {
        let mut idx: Vec<([u32; 4], bool, Option<(u64, u64)>, usize)> = Vec::with_capacity(self.edges.len());
        for (i, e) in self.edges.iter().enumerate() {
            let lk = e.logical_out.map(|lp| lp.bell_flips());
            if e.detectors.is_zero() && e.syn_out.is_zero() && lk == Some((0, 0)) {
                continue;
            }
            let (top4, extra) = det_top4(&e.detectors);
            idx.push((top4, extra, lk, i));
        }
        let edges = &self.edges;
        idx.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| {
                    if a.1 {
                        edges[a.3].detectors.cmp(&edges[b.3].detectors)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| edges[a.3].syn_out.cmp(&edges[b.3].syn_out))
                .then_with(|| a.2.cmp(&b.2))
                // Edge index last: equal keys fold in edge order (`xor_prob` is not FP-associative).
                .then_with(|| a.3.cmp(&b.3))
        });
        let mut out = Vec::with_capacity(idx.len());
        let mut k = 0usize;
        while k < idx.len() {
            let (top4, extra, lk, i0) = idx[k];
            let e0 = &edges[i0];
            let mut acc = e0.prob;
            k += 1;
            while k < idx.len()
                && idx[k].0 == top4
                && idx[k].1 == extra
                && idx[k].2 == lk
                && (!extra || edges[idx[k].3].detectors == e0.detectors)
                && edges[idx[k].3].syn_out == e0.syn_out
            {
                acc = xor_prob(acc, edges[idx[k].3].prob);
                k += 1;
            }
            if acc > 0.0 {
                out.push((acc, e0.detectors.clone(), e0.syn_out.clone(), lk));
            }
        }
        out
    }

    /// Export merged hyperedges as standard Stim `.dem` text (`L{2j}` = logical X_j check / Z_j flip,
    /// `L{2j+1}` = logical Z_j check / X_j flip), ready for PyMatching / Stim / BP+OSD.
    ///
    /// Edges whose `logical_out` is `None` (blocked by a non-commuting non-Clifford gate) are
    /// rejected with an explicit error unless `ignore_unpushable` is `true`.
    pub fn to_dem_text(&self, ignore_unpushable: bool) -> Result<String> {
        let mut idx: Vec<([u32; 4], bool, (u64, u64), usize)> = Vec::with_capacity(self.edges.len());
        for (i, e) in self.edges.iter().enumerate() {
            if !(e.prob > 0.0) {
                continue;
            }
            let bell = match e.logical_out {
                Some(lp) => lp.bell_flips(),
                None if ignore_unpushable => (0, 0),
                None => {
                    return Err(XtimError::compile(
                        "window DEM export: an error cannot be pushed past a non-Clifford gate in the window",
                    ));
                }
            };
            if e.detectors.is_zero() && bell == (0, 0) {
                continue;
            }
            let (top4, extra) = det_top4(&e.detectors);
            idx.push((top4, extra, bell, i));
        }
        let edges = &self.edges;
        idx.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| {
                    if a.1 {
                        edges[a.3].detectors.cmp(&edges[b.3].detectors)
                    } else {
                        std::cmp::Ordering::Equal
                    }
                })
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        let mut s = String::with_capacity(idx.len() * 32);
        let mut p_cache: HashMap<u64, String, BuildHasherDefault<MixHasher>> =
            HashMap::with_hasher(BuildHasherDefault::default());
        let mut k = 0usize;
        while k < idx.len() {
            let (top4, extra, (lx, lz), i0) = idx[k];
            let d = &edges[i0].detectors;
            let mut p = edges[i0].prob;
            k += 1;
            while k < idx.len()
                && idx[k].0 == top4
                && idx[k].1 == extra
                && idx[k].2 == (lx, lz)
                && (!extra || edges[idx[k].3].detectors == *d)
            {
                p = xor_prob(p, edges[idx[k].3].prob);
                k += 1;
            }
            if !(p > 0.0) {
                continue;
            }
            s.push_str("error(");
            let p_str = p_cache.entry(p.to_bits()).or_insert_with(|| format!("{p}"));
            s.push_str(p_str);
            s.push(')');
            if !extra {
                for &v in top4.iter().rev() {
                    if v != 0 {
                        s.push_str(" D");
                        push_usize(&mut s, (v - 1) as usize);
                    }
                }
            } else {
                for (wi, &w) in d.as_words().iter().enumerate() {
                    if w == 0 {
                        continue;
                    }
                    let base = wi << 6;
                    let mut x = w;
                    while x != 0 {
                        let b = x.trailing_zeros() as usize;
                        x &= x - 1;
                        s.push_str(" D");
                        push_usize(&mut s, base + b);
                    }
                }
            }
            let mut lm = lx | lz;
            while lm != 0 {
                let j = lm.trailing_zeros() as usize;
                lm &= lm - 1;
                if j >= self.num_qubits {
                    break;
                }
                if (lx >> j) & 1 != 0 {
                    s.push_str(" L");
                    push_usize(&mut s, 2 * j);
                }
                if (lz >> j) & 1 != 0 {
                    s.push_str(" L");
                    push_usize(&mut s, 2 * j + 1);
                }
            }
            s.push('\n');
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cmp::Ordering;
    use std::collections::BTreeMap;
    use std::fmt::Write as _;

    fn rng(st: &mut u64) -> u64 {
        *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        crate::rng::mix(*st)
    }

    fn bm(bits: &[usize]) -> BitMask {
        let mut m = BitMask::ZERO;
        bits.iter().for_each(|&b| m.flip(b));
        m
    }

    #[test]
    fn sparse_acc_order_cancellation_trim_and_wraparound() {
        let mut a = SparseAcc::new(4);
        let mut out = Vec::new();
        // Words touched 3, 2, 0, 1; bit 3 cancels (word 0 stays touched but zero).
        for b in [200, 130, 3, 64, 3] {
            a.flip(b);
        }
        a.collect_ones(&mut out);
        assert_eq!(out, [64, 130, 200], "ascending regardless of touch order");
        a.flip(200); // the top word cancels to zero and is trimmed
        assert_eq!(a.to_bitmask_and_clear(), bm(&[64, 130]));
        assert!(a.touched.is_empty() && a.buf.iter().all(|&w| w == 0));
        a.flip(5);
        a.flip(5);
        assert_eq!(a.to_bitmask_and_clear(), BitMask::ZERO);

        let mut z = SparseAcc::new(0);
        z.collect_ones(&mut out);
        assert!(out.is_empty());
        assert_eq!(z.to_bitmask_and_clear(), BitMask::ZERO);

        // A stale stamp equal to the post-wraparound generation must not hide a fresh word.
        let mut w = SparseAcc::new(2);
        w.flip(70);
        w.clear();
        assert_eq!(w.stamp[1], 1);
        w.gen = u32::MAX;
        w.clear();
        assert_eq!(w.gen, 1);
        w.flip(70);
        assert_eq!(w.to_bitmask_and_clear(), bm(&[70]));
    }

    /// Lexicographic `(top4, extra)` order (full compare only when both have weight > 4) is exactly
    /// `BitMask::Ord`, and equal `top4` with `extra == false` means equal masks, for weights 0..=10
    /// and every word boundary.
    #[test]
    fn det_top4_order_is_bitmask_ord() {
        let pool = [0usize, 1, 62, 63, 64, 65, 126, 127, 128, 129, 191, 192, 255, 256, 1000];
        let mut masks = vec![BitMask::ZERO];
        let mut st = 0x7031u64;
        for w in 0..=10 {
            for _ in 0..24 {
                let mut m = BitMask::ZERO;
                while m.iter_ones().count() < w {
                    m.set(pool[(rng(&mut st) % pool.len() as u64) as usize]);
                }
                masks.push(m);
            }
        }
        // Shared top 4 with weight 4 vs 5+ tails across word boundaries.
        let top = [192usize, 255, 256, 1000];
        for tail in [&[][..], &[0], &[63], &[64], &[191], &[0, 1], &[127, 128], &[62, 63, 64, 65]] {
            masks.push(bm(&[&top[..], tail].concat()));
        }
        for a in &masks {
            let (ta, ea) = det_top4(a);
            if !ea {
                let decoded: Vec<usize> = ta.iter().rev().filter(|&&v| v != 0).map(|&v| v as usize - 1).collect();
                assert_eq!(decoded, a.iter_ones().collect::<Vec<_>>(), "{a:?}");
            }
            assert_eq!(ea, a.iter_ones().count() > 4, "{a:?}");
            for b in &masks {
                let (tb, eb) = det_top4(b);
                let got = ta.cmp(&tb).then(ea.cmp(&eb)).then_with(|| if ea { a.cmp(b) } else { Ordering::Equal });
                assert_eq!(got, a.cmp(b), "{a:?} vs {b:?}");
                if ta == tb && !ea && !eb {
                    assert_eq!(a, b);
                }
            }
        }
    }

    #[test]
    fn push_usize_matches_display() {
        for n in [0usize, 1, 9, 10, 99, 100, 101, 65_535, 1_000_000_007, usize::MAX / 10, usize::MAX] {
            let mut s = String::from("D");
            push_usize(&mut s, n);
            assert_eq!(s, format!("D{n}"));
        }
    }

    fn synthetic_window(edges: Vec<WindowEdge>) -> WindowDem {
        let transform = WindowTransform {
            num_steps: 1,
            num_qubits: 3,
            total_detectors: 1100,
            det_offsets: vec![0],
            out_syndromes: 200,
            first_in_rot: Vec::new(),
            first_in_off: vec![0],
            first_in_bits: Vec::new(),
            step_det_counts: vec![1100],
            det_seam_off: vec![0; 1101],
            det_seam_bits: Vec::new(),
        };
        WindowDem {
            num_steps: 1,
            num_qubits: 3,
            total_detectors: 1100,
            det_offsets: vec![0],
            out_syndromes: 200,
            edges,
            transform,
        }
    }

    /// `merged_edges` / `to_dem_text` (top-4 sort-merge) equal the reference map-based merge bit for
    /// bit: same order, same edge-order `xor_prob` folds, weight-4 vs weight-5+ ties on a shared top 4,
    /// zero / negative / NaN / unit probabilities, nonzero `syn_out`, unpushable and out-of-range logicals.
    #[test]
    fn merged_edges_and_dem_text_match_reference_merge() {
        let top = [128usize, 191, 256, 1000];
        let dets: Vec<BitMask> = vec![
            BitMask::ZERO,
            bm(&[0]),
            bm(&[63, 64]),
            bm(&[127, 128]),
            bm(&top),
            bm(&[&top[..], &[0]].concat()),
            bm(&[&top[..], &[5]].concat()),
            bm(&[&top[..], &[0, 64]].concat()),
            bm(&[64, 128, 191, 256, 1000]),
            bm(&[1, 2, 3, 4, 5, 6]),
            bm(&[1, 2, 3, 4]),
        ];
        let syns = [BitMask::ZERO, bm(&[0]), bm(&[70]), bm(&[129])];
        let logs = [
            None,
            Some(LPauli::IDENTITY),
            Some(LPauli { x: 1, z: 0, phase: 0 }),
            Some(LPauli { x: 0, z: 2, phase: 2 }),
            Some(LPauli { x: 1, z: 1, phase: 1 }),
            Some(LPauli { x: 1 << 5, z: 0, phase: 0 }), // beyond num_qubits = 3
        ];
        let probs = [0.1, 0.25, 1e-3, 0.5, 1.0, 0.0, -0.2, f64::NAN, 1.0 / 3.0, 0.7, 0.123_456_789];
        let mut st = 0xd3_u64;
        let mut pick = |n: usize| (rng(&mut st) % n as u64) as usize;
        let edges: Vec<WindowEdge> = (0..3000)
            .map(|i| WindowEdge {
                prob: probs[pick(probs.len())],
                detectors: dets[pick(dets.len())].clone(),
                syn_out: syns[pick(syns.len())].clone(),
                logical_out: logs[pick(logs.len())],
                source_step: 0,
                source_line: i,
            })
            .collect();
        let w = synthetic_window(edges);

        let mut acc: BTreeMap<(BitMask, BitMask, Option<(u64, u64)>), f64> = BTreeMap::new();
        for e in &w.edges {
            let lk = e.logical_out.map(|lp| lp.bell_flips());
            if e.detectors.is_zero() && e.syn_out.is_zero() && lk == Some((0, 0)) {
                continue;
            }
            acc.entry((e.detectors.clone(), e.syn_out.clone(), lk))
                .and_modify(|p| *p = xor_prob(*p, e.prob))
                .or_insert(e.prob);
        }
        let want: Vec<_> = acc.into_iter().filter(|(_, p)| *p > 0.0).map(|((d, s, l), p)| (p, d, s, l)).collect();
        assert_eq!(w.merged_edges(), want);

        let mut by: BTreeMap<(BitMask, (u64, u64)), f64> = BTreeMap::new();
        for e in w.edges.iter().filter(|e| e.prob > 0.0) {
            let bell = e.logical_out.map_or((0, 0), |lp| lp.bell_flips());
            if !(e.detectors.is_zero() && bell == (0, 0)) {
                by.entry((e.detectors.clone(), bell))
                    .and_modify(|p| *p = xor_prob(*p, e.prob))
                    .or_insert(e.prob);
            }
        }
        let mut text = String::new();
        for ((d, (lx, lz)), p) in by.into_iter().filter(|(_, p)| *p > 0.0) {
            let _ = write!(text, "error({p})");
            d.iter_ones().for_each(|b| text.push_str(&format!(" D{b}")));
            for j in 0..w.num_qubits {
                if (lx >> j) & 1 != 0 {
                    let _ = write!(text, " L{}", 2 * j);
                }
                if (lz >> j) & 1 != 0 {
                    let _ = write!(text, " L{}", 2 * j + 1);
                }
            }
            text.push('\n');
        }
        assert_eq!(w.to_dem_text(true).unwrap(), text);
        assert!(w.to_dem_text(false).is_err(), "an unpushable positive edge must be refused");
    }

    #[test]
    fn from_sorted_u32_and_xor_reduce_edge_cases() {
        assert_eq!(BitMask::from_sorted_u32(&[]), BitMask::ZERO);
        for bits in [
            vec![0u32],
            vec![63, 64, 127],
            vec![0, 127, 128],
            vec![128, 500, 1024],
        ] {
            let m = BitMask::from_sorted_u32(&bits);
            assert_eq!(m.is_inline(), *bits.last().unwrap() < 128);
            assert_eq!(m.iter_ones().map(|b| b as u32).collect::<Vec<_>>(), bits);
        }
        for (start, mut v, want) in [
            (0, vec![], vec![]),
            (0, vec![5], vec![5]),
            (0, vec![5, 5], vec![]),
            (0, vec![9, 3], vec![3, 9]),
            (2, vec![1, 2, 10, 10], vec![1, 2]),
            (2, vec![1, 2, 20, 10, 20, 10, 15], vec![1, 2, 15]),
        ] {
            xor_reduce_u32_from(&mut v, start);
            assert_eq!(v, want);
        }
    }

    #[test]
    fn uniform_round_parity_across_widths_and_offsets() {
        for (n_s, rounds, off) in [(24usize, 5, 0), (48, 7, 336), (120, 11, 1320), (168, 3, 504)] {
            let mut raw = BitMask::ZERO;
            // Set some noise outside the block window (must be ignored) and inside the window.
            raw.set(0);
            raw.set(off + rounds * n_s + 3);
            let mut want = BitMask::ZERO;
            for r in 0..rounds {
                for i in [0usize, 1, n_s / 2, n_s - 1] {
                    if (r + i) % 2 == 0 {
                        raw.set(off + r * n_s + i);
                        want.flip(i);
                    }
                }
            }
            let got = SeamSpec::uniform_round_parity(&raw, off, n_s, rounds);
            assert_eq!(got, want, "n_s={n_s} rounds={rounds} off={off}");
            if n_s <= 128 {
                assert!(got.is_inline());
            }
        }
        assert_eq!(SeamSpec::uniform_round_parity(&BitMask::ZERO, 0, 24, 3), BitMask::ZERO);
        assert_eq!(SeamSpec::uniform_round_parity(&bm(&[1, 2]), 0, 0, 3), BitMask::ZERO);
    }
}
