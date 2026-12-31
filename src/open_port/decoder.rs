//! Minimal, code-agnostic sliding-window Sparse Blossom MWPM bridge for `xdem 2` windows.
//!
//! Connects [`WindowDem::build_with_edges`](super::WindowDem::build_with_edges) directly to
//! [`SparseMwpmGraph`](crate::mwpm::SparseMwpmGraph) with:
//! - Single-pass `O(E)` per-vertex bucket folding (zero dense `BitMask` allocations, zero `O(E log E)` sort).
//! - Deterministic tie-breaking on equal-weight parallel edges (preferring zero logical flip and no
//!   companions first).
//! - Commit-region vs lookahead-buffer separation (`carried` defect handoff) and inline cross-seam
//!   companion feed-forward (e.g. transversal `CX` / teleportation CSS correlation).
//! - Zero-allocation per-shot defect extraction and decoding via [`WindowMwpmScratch`].

use crate::error::{Result, XtimError};
use crate::mwpm::{SparseMwpmGraph, SparseMwpmScratch, BOUNDARY};

use super::algebra::BitMask;
use super::window::{WindowDem, WindowEdgeRef, WindowStep, WindowTransform};

/// Default fixed-point log-odds scale (`1e5` per nat; typical surface-code weights ~`5e5..1.5e6`).
pub const DEFAULT_WEIGHT_SCALE: f64 = 100_000.0;
const MIN_WEIGHT_SCALE: f64 = 1.0;
const MAX_WEIGHT_SCALE: f64 = 2_500_000.0;
const MAX_FIXED_WEIGHT: f64 = 1e8;

const BUCKET_NONE: u32 = u32::MAX;
const MAX_COMPANIONS: usize = 8;
const MAX_DECOMPOSE_HITS: usize = 8;
/// Above this vertex count, debug builds sample the `O(V + E)` LP certificate every 64th decode
/// (always certifying shot 0) so high-distance (`d >= 15`) debug tests stay responsive.
#[cfg(debug_assertions)]
const DEBUG_CERT_FULL_MAX_NODES: usize = 4096;

#[inline]
fn xor_prob(a: f64, b: f64) -> f64 {
    a * (1.0 - b) + b * (1.0 - a)
}

/// Toggle `val` inside a small unsorted `Vec<u32>` (mod-2 XOR).
#[inline]
fn toggle_u32(v: &mut Vec<u32>, val: u32) {
    if let Some(pos) = v.iter().position(|&x| x == val) {
        v.swap_remove(pos);
    } else {
        v.push(val);
    }
}

/// Sort `v` and cancel duplicate entries mod 2 in place (strictly ascending output, zero alloc).
pub fn xor_reduce_usize(v: &mut Vec<usize>) {
    if v.len() <= 1 {
        return;
    }
    v.sort_unstable();
    let mut write = 0usize;
    let mut i = 0usize;
    while i < v.len() {
        if i + 1 < v.len() && v[i] == v[i + 1] {
            i += 2;
        } else {
            v[write] = v[i];
            write += 1;
            i += 1;
        }
    }
    v.truncate(write);
}

/// Specification of one graphlike MWPM subgraph projected from a stitched [`WindowDem`].
#[derive(Debug, Clone)]
pub struct SubgraphSpec<'a> {
    /// Global window detector indices belonging to this subgraph (`local_vert -> global_det`).
    pub detectors: Vec<usize>,
    /// Mask of length `total_detectors`: `true` for detectors in the committed prefix (`false` for
    /// detectors in the lookahead buffer).
    pub commit_mask: &'a [bool],
    /// Global detector offset of the lookahead buffer's first detector; carried buffer defect flips
    /// are emitted as `global_det - buf_offset`.
    pub buf_offset: usize,
    /// If `true`, commit every matched edge in the window (terminal closing window or completely
    /// measured-out ancilla block).
    pub commit_all: bool,
    /// Optional mask of length `total_detectors` naming cross-seam companion detectors (e.g.
    /// target-block detectors correlated by transversal `CX`) to feed forward when a cross-seam
    /// edge is matched. Must be disjoint from `detectors`.
    pub companion_mask: Option<&'a [bool]>,
    /// Optional mask of length `total_detectors`: skip any window hyperedge touching a masked
    /// detector (e.g. seam edges already decoded and feed-forwarded by an earlier subgraph).
    pub exclude_mask: Option<&'a [bool]>,
    /// Logical qubit bitmask for `bell_lx` (`Z`-Pauli) flips attributed on committed/cross-seam edges.
    pub commit_bell_lx_mask: u64,
    /// Logical qubit bitmask for `bell_lz` (`X`-Pauli) flips attributed on committed/cross-seam edges.
    pub commit_bell_lz_mask: u64,
    /// Logical qubit bitmask for `bell_lx` (`Z`-Pauli) flips attributed on pure in-buffer edges
    /// (only used when `commit_all == true`).
    pub buf_bell_lx_mask: u64,
    /// Logical qubit bitmask for `bell_lz` (`X`-Pauli) flips attributed on pure in-buffer edges
    /// (only used when `commit_all == true`).
    pub buf_bell_lz_mask: u64,
    /// Fixed-point weight scale per nat (`ln((1 - p) / p) * weight_scale`), in `[1.0, 2.5e6]`.
    pub weight_scale: f64,
    /// If `true`, decompose hyperedges hitting `> 2` detectors in this subgraph into disjoint
    /// existing graphlike (1- or 2-detector) edges (needed for coupled `X+Z` twist / `Y`-boundary
    /// subgraphs). Default `false` (rejects `> 2`-detector hyperedges).
    pub decompose_hyperedges: bool,
}

impl<'a> SubgraphSpec<'a> {
    /// Create a subgraph spec with default weight scale (`1e5`), `commit_all = false`,
    /// `decompose_hyperedges = false`, no companions/exclusions, and zeroed logical masks.
    pub fn new(detectors: Vec<usize>, commit_mask: &'a [bool], buf_offset: usize) -> Self {
        Self {
            detectors,
            commit_mask,
            buf_offset,
            commit_all: false,
            companion_mask: None,
            exclude_mask: None,
            commit_bell_lx_mask: 0,
            commit_bell_lz_mask: 0,
            buf_bell_lx_mask: 0,
            buf_bell_lz_mask: 0,
            weight_scale: DEFAULT_WEIGHT_SCALE,
            decompose_hyperedges: false,
        }
    }

    #[inline]
    pub fn commit_all(mut self, yes: bool) -> Self {
        self.commit_all = yes;
        self
    }

    #[inline]
    pub fn companions(mut self, mask: &'a [bool]) -> Self {
        self.companion_mask = Some(mask);
        self
    }

    #[inline]
    pub fn exclude(mut self, mask: &'a [bool]) -> Self {
        self.exclude_mask = Some(mask);
        self
    }

    /// Set `(bell_lx, bell_lz)` masks for committed/cross-seam edges.
    #[inline]
    pub fn commit_bell(mut self, lx_mask: u64, lz_mask: u64) -> Self {
        self.commit_bell_lx_mask = lx_mask;
        self.commit_bell_lz_mask = lz_mask;
        self
    }

    /// Set `(bell_lx, bell_lz)` masks for pure in-buffer edges.
    #[inline]
    pub fn buf_bell(mut self, lx_mask: u64, lz_mask: u64) -> Self {
        self.buf_bell_lx_mask = lx_mask;
        self.buf_bell_lz_mask = lz_mask;
        self
    }

    /// Set the same `(bell_lx, bell_lz)` masks for both committed and pure in-buffer edges.
    #[inline]
    pub fn bell(mut self, lx_mask: u64, lz_mask: u64) -> Self {
        self.commit_bell_lx_mask = lx_mask;
        self.commit_bell_lz_mask = lz_mask;
        self.buf_bell_lx_mask = lx_mask;
        self.buf_bell_lz_mask = lz_mask;
        self
    }

    /// Set fixed-point log-odds weight scale per nat (must lie in `[1.0, 2.5e6]`).
    #[inline]
    pub fn weight_scale(mut self, scale: f64) -> Self {
        self.weight_scale = scale;
        self
    }

    /// Enable or disable decomposition of `> 2`-detector hyperedges into existing graphlike edges.
    #[inline]
    pub fn decompose(mut self, yes: bool) -> Self {
        self.decompose_hyperedges = yes;
        self
    }
}

/// Reusable zero-allocation scratch shared across shots and across [`WindowMwpmSet`] instances.
#[derive(Debug, Default)]
pub struct WindowMwpmScratch {
    xform_acc: Vec<u64>,
    xform_dets: Vec<usize>,
    sub_defs: Vec<Vec<u32>>,
    mwpm: SparseMwpmScratch,
    edge_ids: Vec<u32>,
    #[cfg(debug_assertions)]
    debug_cert_counters: Vec<u32>,
}

impl WindowMwpmScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Borrow the local defect vertices currently extracted for subgraph `idx` (empty if absent).
    #[inline]
    pub fn defects(&self, idx: usize) -> &[u32] {
        self.sub_defs.get(idx).map_or(&[][..], Vec::as_slice)
    }
}

#[derive(Clone, Debug)]
struct MatchEdge {
    u: u32,
    v: u32,
    weight: u32,
    bell_lx: u64,
    bell_lz: u64,
    comp_len: u8,
    companion: [u32; MAX_COMPANIONS],
}

#[derive(Clone, Copy)]
struct BucketNode {
    v: u32,
    next: u32,
    comp_len: u8,
    bell_lx: u64,
    bell_lz: u64,
    comp: [u32; MAX_COMPANIONS],
    prob: f64,
}

/// Un-windowed logical & companion metadata kept per graphlike bucket node ONLY when
/// `decompose_hyperedges == true` so hyperedges straddling commit/buffer seams match exact
/// component logical & companion XORs.
#[derive(Clone, Copy, PartialEq, Eq)]
struct RawEdgeMeta {
    bell: Option<(u64, u64)>,
    comp_len: u8,
    comp: [u32; MAX_COMPANIONS],
}

struct PendingHyperEdge {
    verts: Vec<u32>,
    touches_commit: bool,
    is_cross_seam: bool,
    raw: RawEdgeMeta,
    prob: f64,
}

/// Core per-vertex bucketed accumulator shared by [`WindowMwpmBuilder`] and [`WindowMwpmSet::build`].
struct BucketBuilder<'a> {
    total_detectors: usize,
    n_verts: usize,
    global_det: Vec<usize>,
    is_commit: Vec<bool>,
    buf_offset: usize,
    commit_all: bool,
    decompose_hyperedges: bool,
    companion_mask: Option<&'a [bool]>,
    exclude_mask: Option<&'a [bool]>,
    commit_bell_lx_mask: u64,
    commit_bell_lz_mask: u64,
    buf_bell_lx_mask: u64,
    buf_bell_lz_mask: u64,
    weight_scale: f64,
    head: Vec<u32>,
    tail: Vec<u32>,
    pool: Vec<BucketNode>,
    raw_meta: Vec<RawEdgeMeta>,
    pending_hyper: Vec<PendingHyperEdge>,
}

impl<'a> BucketBuilder<'a> {
    fn validate_spec(total_detectors: usize, spec: &SubgraphSpec<'a>) -> Result<()> {
        if spec.commit_mask.len() != total_detectors {
            return Err(XtimError::InvalidArg(format!(
                "window MWPM: commit_mask length {} != total_detectors {total_detectors}",
                spec.commit_mask.len()
            )));
        }
        if let Some(cm) = spec.companion_mask {
            if cm.len() != total_detectors {
                return Err(XtimError::InvalidArg(format!(
                    "window MWPM: companion_mask length {} != total_detectors {total_detectors}",
                    cm.len()
                )));
            }
        }
        if let Some(ex) = spec.exclude_mask {
            if ex.len() != total_detectors {
                return Err(XtimError::InvalidArg(format!(
                    "window MWPM: exclude_mask length {} != total_detectors {total_detectors}",
                    ex.len()
                )));
            }
        }
        if !spec.weight_scale.is_finite()
            || !(MIN_WEIGHT_SCALE..=MAX_WEIGHT_SCALE).contains(&spec.weight_scale)
        {
            return Err(XtimError::InvalidArg(format!(
                "window MWPM: weight_scale {} out of valid range [{MIN_WEIGHT_SCALE}, {MAX_WEIGHT_SCALE}]",
                spec.weight_scale
            )));
        }
        if spec.detectors.len() >= (BOUNDARY - 1) as usize {
            return Err(XtimError::Capacity(
                "window MWPM: subgraph vertex count exceeds u32 index range".into(),
            ));
        }
        Ok(())
    }

    fn new_validated(total_detectors: usize, spec: SubgraphSpec<'a>, is_commit: Vec<bool>) -> Self {
        let n_verts = spec.detectors.len();
        Self {
            total_detectors,
            n_verts,
            global_det: spec.detectors,
            is_commit,
            buf_offset: spec.buf_offset,
            commit_all: spec.commit_all,
            decompose_hyperedges: spec.decompose_hyperedges,
            companion_mask: spec.companion_mask,
            exclude_mask: spec.exclude_mask,
            commit_bell_lx_mask: spec.commit_bell_lx_mask,
            commit_bell_lz_mask: spec.commit_bell_lz_mask,
            buf_bell_lx_mask: spec.buf_bell_lx_mask,
            buf_bell_lz_mask: spec.buf_bell_lz_mask,
            weight_scale: spec.weight_scale,
            head: vec![BUCKET_NONE; n_verts],
            tail: vec![BUCKET_NONE; n_verts],
            pool: Vec::with_capacity(n_verts.saturating_mul(8)),
            raw_meta: Vec::new(),
            pending_hyper: Vec::new(),
        }
    }

    #[inline]
    fn is_excluded(&self, detectors: &[u32]) -> bool {
        if let Some(ex) = self.exclude_mask {
            for &g in detectors {
                if ex[g as usize] {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    fn extract_companions(
        cmask: &[bool],
        detectors: &[u32],
    ) -> Result<([u32; MAX_COMPANIONS], u8)> {
        let mut comp = [0u32; MAX_COMPANIONS];
        let mut comp_len = 0u8;
        for &g in detectors {
            if cmask[g as usize] {
                if (comp_len as usize) >= MAX_COMPANIONS {
                    return Err(XtimError::Capacity(format!(
                        "window MWPM: edge exceeds {MAX_COMPANIONS} companion detectors"
                    )));
                }
                comp[comp_len as usize] = g;
                comp_len += 1;
            }
        }
        // Keep canonical ascending order even for unsorted custom `WindowMwpmBuilder` inputs.
        comp[..comp_len as usize].sort_unstable();
        Ok((comp, comp_len))
    }

    #[inline]
    fn build_raw_meta(&self, e: WindowEdgeRef<'_>, track_comp: bool) -> Result<RawEdgeMeta> {
        let all_lx = self.commit_bell_lx_mask | self.buf_bell_lx_mask;
        let all_lz = self.commit_bell_lz_mask | self.buf_bell_lz_mask;
        let bell = if (all_lx | all_lz) == 0 {
            Some((0, 0))
        } else {
            e.logical_out.map(|lp| {
                let (rx, rz) = lp.bell_flips();
                (rx & all_lx, rz & all_lz)
            })
        };
        let (comp, comp_len) = if track_comp && !self.commit_all {
            if let Some(cmask) = self.companion_mask {
                Self::extract_companions(cmask, e.detectors)?
            } else {
                ([0u32; MAX_COMPANIONS], 0)
            }
        } else {
            ([0u32; MAX_COMPANIONS], 0)
        };
        Ok(RawEdgeMeta {
            bell,
            comp_len,
            comp,
        })
    }

    /// Buffer one `> 2`-detector hyperedge for decomposition in [`Self::finish`].
    fn push_hyper(&mut self, e: WindowEdgeRef<'_>, mut local_verts: Vec<u32>) -> Result<()> {
        debug_assert!(self.decompose_hyperedges);
        if self.is_excluded(e.detectors) {
            return Ok(());
        }
        local_verts.sort_unstable();
        // Cancel any duplicate local vertices mod 2 (only possible via unsorted custom callers).
        let mut w = 0usize;
        let mut i = 0usize;
        while i < local_verts.len() {
            if i + 1 < local_verts.len() && local_verts[i] == local_verts[i + 1] {
                i += 2;
            } else {
                local_verts[w] = local_verts[i];
                w += 1;
                i += 1;
            }
        }
        local_verts.truncate(w);
        if local_verts.len() <= 2 {
            if local_verts.is_empty() {
                return Ok(());
            }
            let mut hits = [0u32; 2];
            for (idx, &v) in local_verts.iter().enumerate() {
                hits[idx] = v;
            }
            return self.push_hits(e, hits, local_verts.len());
        }
        if local_verts.len() > MAX_DECOMPOSE_HITS {
            return Err(XtimError::Capacity(format!(
                "window MWPM: hyperedge hits {} detectors (> {MAX_DECOMPOSE_HITS} decompose limit): {:?}",
                local_verts.len(),
                e.detectors
            )));
        }
        let touches_commit = local_verts.iter().any(|&v| self.is_commit[v as usize]);
        let touches_buf = local_verts.iter().any(|&v| !self.is_commit[v as usize]);
        let is_cross_seam = touches_commit && touches_buf;
        let (lx_mask, lz_mask, will_commit) = if touches_commit {
            (self.commit_bell_lx_mask, self.commit_bell_lz_mask, true)
        } else {
            (self.buf_bell_lx_mask, self.buf_bell_lz_mask, self.commit_all)
        };
        if will_commit && (lx_mask | lz_mask) != 0 && e.logical_out.is_none() {
            return Err(XtimError::compile(
                "window MWPM: committed hyperedge logical Pauli cannot be pushed to the window end",
            ));
        }
        let raw = self.build_raw_meta(e, is_cross_seam)?;
        self.pending_hyper.push(PendingHyperEdge {
            verts: local_verts,
            touches_commit,
            is_cross_seam,
            raw,
            prob: e.prob,
        });
        Ok(())
    }

    /// Insert one projected edge with `n_hits` (`1` or `2`) local endpoints into `u`'s bucket.
    #[inline]
    fn push_hits(&mut self, e: WindowEdgeRef<'_>, local_hits: [u32; 2], n_hits: usize) -> Result<()> {
        if let Some(ex) = self.exclude_mask {
            for &g in e.detectors {
                if ex[g as usize] {
                    return Ok(());
                }
            }
        }
        let (u, v) = if n_hits == 1 {
            (local_hits[0], BOUNDARY)
        } else {
            let (a, b) = (local_hits[0], local_hits[1]);
            if a < b { (a, b) } else { (b, a) }
        };

        let u_com = self.is_commit[u as usize];
        let v_com = v != BOUNDARY && self.is_commit[v as usize];
        let is_cross_seam = v != BOUNDARY && (u_com ^ v_com);
        let touches_commit = u_com || v_com;

        let (lx_mask, lz_mask, will_commit) = if touches_commit {
            (self.commit_bell_lx_mask, self.commit_bell_lz_mask, true)
        } else {
            (self.buf_bell_lx_mask, self.buf_bell_lz_mask, self.commit_all)
        };
        let (bell_lx, bell_lz) = if will_commit && (lx_mask | lz_mask) != 0 {
            let (raw_lx, raw_lz) = e
                .logical_out
                .ok_or_else(|| {
                    XtimError::compile(
                        "window MWPM: committed hyperedge logical Pauli cannot be pushed to the window end",
                    )
                })?
                .bell_flips();
            (raw_lx & lx_mask, raw_lz & lz_mask)
        } else {
            (0, 0)
        };

        // Only record cross-seam companions when `!commit_all` (they are never emitted under `commit_all`).
        let (comp, comp_len) = if !self.commit_all && is_cross_seam {
            if let Some(cmask) = self.companion_mask {
                Self::extract_companions(cmask, e.detectors)?
            } else {
                ([0u32; MAX_COMPANIONS], 0)
            }
        } else {
            ([0u32; MAX_COMPANIONS], 0)
        };

        let raw_opt = if self.decompose_hyperedges {
            // Only track raw companions on cross-seam edges (non-cross-seam edges never emit companions).
            Some(self.build_raw_meta(e, is_cross_seam)?)
        } else {
            None
        };

        let uu = u as usize;
        let mut cur = self.head[uu];
        while cur != BUCKET_NONE {
            let ci = cur as usize;
            let node = &mut self.pool[ci];
            if node.v == v
                && node.bell_lx == bell_lx
                && node.bell_lz == bell_lz
                && node.comp_len == comp_len
                && node.comp == comp
                && raw_opt.is_none_or(|rm| self.raw_meta[ci] == rm)
            {
                node.prob = xor_prob(node.prob, e.prob);
                return Ok(());
            }
            cur = node.next;
        }
        if self.pool.len() >= BUCKET_NONE as usize {
            return Err(XtimError::Capacity(
                "window MWPM: bucket pool exceeds u32 index range".into(),
            ));
        }
        let nid = self.pool.len() as u32;
        self.pool.push(BucketNode {
            v,
            next: BUCKET_NONE,
            comp_len,
            bell_lx,
            bell_lz,
            comp,
            prob: e.prob,
        });
        if let Some(rm) = raw_opt {
            self.raw_meta.push(rm);
        }
        let tl = self.tail[uu];
        if tl == BUCKET_NONE {
            self.head[uu] = nid;
        } else {
            self.pool[tl as usize].next = nid;
        }
        self.tail[uu] = nid;
        Ok(())
    }

    /// Decompose all buffered `> 2`-detector hyperedges into disjoint existing graphlike edges,
    /// matching exact un-windowed logical & companion XORs on committing hyperedges and preferring
    /// fewest components then highest probability product.
    fn apply_hyperedge_decompositions(&mut self) -> Result<()> {
        if self.pending_hyper.is_empty() {
            return Ok(());
        }
        let n_pool = self.pool.len();
        let p_init: Vec<f64> = self.pool.iter().map(|n| n.prob).collect();
        // Per-vertex lookup of incident graphlike bucket nodes: `(other_v, nid)` where
        // `other_v == BOUNDARY` for 1-detector edges and `other_v > u` for 2-detector edges.
        let mut adj: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.n_verts];
        for u in 0..self.n_verts {
            let mut cur = self.head[u];
            while cur != BUCKET_NONE {
                let node = &self.pool[cur as usize];
                if node.prob > 0.0 {
                    adj[u].push((node.v, cur));
                }
                cur = node.next;
            }
        }

        let has_bell_mask = (self.commit_bell_lx_mask | self.commit_bell_lz_mask | self.buf_bell_lx_mask | self.buf_bell_lz_mask) != 0;
        let has_comp_mask = !self.commit_all && self.companion_mask.is_some();

        #[allow(clippy::too_many_arguments)]
        fn search(
            verts: &[u32],
            used_mask: u16,
            target: &RawEdgeMeta,
            check_bell: bool,
            check_comp: bool,
            adj: &[Vec<(u32, u32)>],
            raw_meta: &[RawEdgeMeta],
            p_init: &[f64],
            cur_bell: (u64, u64),
            cur_log_p: f64,
            chosen: &mut Vec<u32>,
            best: &mut Option<(usize, f64, Vec<u32>)>,
            comp_scratch: &mut Vec<u32>,
        ) {
            let m = verts.len();
            let all_mask = (1u16 << m) - 1;
            if used_mask == all_mask {
                if check_bell {
                    if let Some(tb) = target.bell {
                        if cur_bell != tb {
                            return;
                        }
                    }
                }
                if check_comp {
                    comp_scratch.clear();
                    for &nid in chosen.iter() {
                        let rm = &raw_meta[nid as usize];
                        comp_scratch.extend_from_slice(&rm.comp[..rm.comp_len as usize]);
                    }
                    comp_scratch.sort_unstable();
                    let mut w = 0usize;
                    let mut i = 0usize;
                    while i < comp_scratch.len() {
                        if i + 1 < comp_scratch.len() && comp_scratch[i] == comp_scratch[i + 1] {
                            i += 2;
                        } else {
                            comp_scratch[w] = comp_scratch[i];
                            w += 1;
                            i += 1;
                        }
                    }
                    comp_scratch.truncate(w);
                    if comp_scratch.as_slice() != &target.comp[..target.comp_len as usize] {
                        return;
                    }
                }
                let count = chosen.len();
                let better = match best {
                    None => true,
                    Some((bc, blp, bvec)) => {
                        count < *bc
                            || (count == *bc
                                && (cur_log_p > *blp + 1e-12
                                    || ((cur_log_p - *blp).abs() <= 1e-12 && chosen.as_slice() < bvec.as_slice())))
                    }
                };
                if better {
                    *best = Some((count, cur_log_p, chosen.clone()));
                }
                return;
            }
            if let Some((bc, _, _)) = best {
                // Lower bound on remaining edges: ceil(remaining_verts / 2).
                let rem = (all_mask ^ used_mask).count_ones() as usize;
                if chosen.len() + rem.div_ceil(2) > *bc {
                    return;
                }
            }
            // Pick the lowest-index uncovered vertex `verts[i0]`. Since `verts` is strictly
            // ascending and `adj[u]` only stores `other == BOUNDARY` or `other > u`, every valid
            // pair `{u, v}` is found cleanly in `adj[u]` without duplicate orderings.
            let i0 = (all_mask ^ used_mask).trailing_zeros() as usize;
            let u = verts[i0];
            let bit0 = 1u16 << i0;
            for &(other, nid) in &adj[u as usize] {
                let next_mask = if other == BOUNDARY {
                    used_mask | bit0
                } else {
                    let Some(j) = verts[(i0 + 1)..].iter().position(|&x| x == other) else {
                        continue;
                    };
                    let idx_j = i0 + 1 + j;
                    let bit_j = 1u16 << idx_j;
                    if (used_mask & bit_j) != 0 {
                        continue;
                    }
                    used_mask | bit0 | bit_j
                };
                let rm = &raw_meta[nid as usize];
                let next_bell = if check_bell && target.bell.is_some() {
                    let Some((bx, bz)) = rm.bell else {
                        continue;
                    };
                    (cur_bell.0 ^ bx, cur_bell.1 ^ bz)
                } else {
                    cur_bell
                };
                chosen.push(nid);
                search(
                    verts,
                    next_mask,
                    target,
                    check_bell,
                    check_comp,
                    adj,
                    raw_meta,
                    p_init,
                    next_bell,
                    cur_log_p + p_init[nid as usize].ln(),
                    chosen,
                    best,
                    comp_scratch,
                );
                chosen.pop();
            }
        }

        let mut chosen = Vec::with_capacity(MAX_DECOMPOSE_HITS);
        let mut comp_scratch = Vec::with_capacity(16);
        let pending = std::mem::take(&mut self.pending_hyper);
        for h in pending {
            let will_commit = self.commit_all || h.touches_commit;
            let check_bell = will_commit && has_bell_mask;
            let check_comp = h.is_cross_seam && has_comp_mask;
            chosen.clear();
            let mut best: Option<(usize, f64, Vec<u32>)> = None;
            search(
                &h.verts,
                0,
                &h.raw,
                check_bell,
                check_comp,
                &adj,
                &self.raw_meta[..n_pool],
                &p_init,
                (0, 0),
                0.0,
                &mut chosen,
                &mut best,
                &mut comp_scratch,
            );
            let Some((_, _, nids)) = best else {
                let global_verts: Vec<usize> = h.verts.iter().map(|&lv| self.global_det[lv as usize]).collect();
                return Err(XtimError::InvalidArg(format!(
                    "window MWPM: hyperedge over detectors {global_verts:?} cannot be decomposed into existing graphlike edges"
                )));
            };
            for nid in nids {
                self.pool[nid as usize].prob = xor_prob(self.pool[nid as usize].prob, h.prob);
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<WindowMwpmGraph> {
        if self.decompose_hyperedges {
            self.apply_hyperedge_decompositions()?;
        }
        let mut edges: Vec<MatchEdge> = Vec::with_capacity(self.pool.len());
        let mut sb_edges: Vec<(u32, u32, u32)> = Vec::with_capacity(self.pool.len());
        let mut v_items: Vec<u32> = Vec::with_capacity(16);

        for u in 0..self.n_verts {
            v_items.clear();
            let mut cur = self.head[u];
            while cur != BUCKET_NONE {
                v_items.push(cur);
                cur = self.pool[cur as usize].next;
            }
            if v_items.is_empty() {
                continue;
            }
            // Deterministic tie-breaking: on an exact weight tie for `(u, v)`, prefer the smallest
            // `(bell_lx, bell_lz, companion)` (no logical flip / no companions first), then order.
            v_items.sort_unstable_by(|&a, &b| {
                let na = &self.pool[a as usize];
                let nb = &self.pool[b as usize];
                (na.v, na.bell_lx, na.bell_lz, &na.comp[..na.comp_len as usize], a).cmp(&(
                    nb.v,
                    nb.bell_lx,
                    nb.bell_lz,
                    &nb.comp[..nb.comp_len as usize],
                    b,
                ))
            });
            let mut idx = 0usize;
            while idx < v_items.len() {
                let cur_v = self.pool[v_items[idx] as usize].v;
                let mut best_e: Option<(f64, u32, MatchEdge)> = None;
                while idx < v_items.len() && self.pool[v_items[idx] as usize].v == cur_v {
                    let first = self.pool[v_items[idx] as usize];
                    let mut comb_prob = first.prob;
                    idx += 1;
                    // Fold any adjacent nodes sharing `(v, bell_lx, bell_lz, comp)` (which only
                    // stay split during `push_hits` when `decompose_hyperedges` preserves `raw_meta`).
                    while idx < v_items.len() {
                        let nxt = &self.pool[v_items[idx] as usize];
                        if nxt.v == cur_v
                            && nxt.bell_lx == first.bell_lx
                            && nxt.bell_lz == first.bell_lz
                            && nxt.comp_len == first.comp_len
                            && nxt.comp == first.comp
                        {
                            comb_prob = xor_prob(comb_prob, nxt.prob);
                            idx += 1;
                        } else {
                            break;
                        }
                    }
                    if comb_prob > 0.0 {
                        let p_clamped = comb_prob.clamp(1e-15, 0.5 - 1e-12);
                        let w_f64 = ((1.0 - p_clamped) / p_clamped).ln().max(1e-9);
                        if best_e.as_ref().is_none_or(|(best_w, _, _)| w_f64 < *best_w) {
                            let weight =
                                (w_f64 * self.weight_scale).round().clamp(1.0, MAX_FIXED_WEIGHT) as u32;
                            best_e = Some((
                                w_f64,
                                weight,
                                MatchEdge {
                                    u: u as u32,
                                    v: cur_v,
                                    weight,
                                    bell_lx: first.bell_lx,
                                    bell_lz: first.bell_lz,
                                    comp_len: first.comp_len,
                                    companion: first.comp,
                                },
                            ));
                        }
                    }
                }
                if let Some((_, weight, e)) = best_e {
                    sb_edges.push((e.u, e.v, weight));
                    edges.push(e);
                }
            }
        }

        let sparse = SparseMwpmGraph::from_edges(self.n_verts, &sb_edges)?;
        Ok(WindowMwpmGraph {
            n_verts: self.n_verts,
            global_det: self.global_det,
            is_commit: self.is_commit,
            buf_offset: self.buf_offset,
            commit_all: self.commit_all,
            edges,
            sparse,
        })
    }
}

/// Standalone streaming zero-`BitMask`, `O(E)` per-vertex bucketed builder for one
/// [`WindowMwpmGraph`] (for callers who need custom or overlapping subgraphs outside
/// [`WindowMwpmSet`]).
pub struct WindowMwpmBuilder<'a> {
    global_to_local: Vec<Option<u32>>,
    inner: BucketBuilder<'a>,
}

impl<'a> WindowMwpmBuilder<'a> {
    /// Validate `spec` against `total_detectors` and initialize an empty streaming builder.
    pub fn new(total_detectors: usize, spec: SubgraphSpec<'a>) -> Result<Self> {
        BucketBuilder::validate_spec(total_detectors, &spec)?;
        let n_verts = spec.detectors.len();
        let mut global_to_local = vec![None; total_detectors];
        let mut is_commit = vec![false; n_verts];
        for (lv, &gd) in spec.detectors.iter().enumerate() {
            if gd >= total_detectors {
                return Err(XtimError::InvalidArg(format!(
                    "window MWPM: detector {gd} out of range (total_detectors = {total_detectors})"
                )));
            }
            if global_to_local[gd].is_some() {
                return Err(XtimError::InvalidArg(format!(
                    "window MWPM: duplicate detector {gd} in subgraph"
                )));
            }
            if let Some(cm) = spec.companion_mask {
                if cm[gd] {
                    return Err(XtimError::InvalidArg(format!(
                        "window MWPM: detector {gd} cannot be both a subgraph vertex and its own companion"
                    )));
                }
            }
            let com = spec.commit_mask[gd];
            if !spec.commit_all && !com && gd < spec.buf_offset {
                return Err(XtimError::InvalidArg(format!(
                    "window MWPM: non-commit detector {gd} < buf_offset {}",
                    spec.buf_offset
                )));
            }
            global_to_local[gd] = Some(lv as u32);
            is_commit[lv] = com;
        }
        Ok(Self {
            global_to_local,
            inner: BucketBuilder::new_validated(total_detectors, spec, is_commit),
        })
    }

    /// Project one streamed stitched hyperedge into this subgraph, folding parallel keys in `O(deg)`.
    #[inline]
    pub fn push_edge(&mut self, e: WindowEdgeRef<'_>) -> Result<()> {
        if !(e.prob > 0.0) || e.detectors.is_empty() {
            return Ok(());
        }
        // Validate bounds on all raw detector indices first; if unsorted/duplicated (custom caller),
        // cancel pairs mod 2 before exclusion/projection.
        let mut strictly_asc = true;
        let mut prev = 0u32;
        for (idx, &g) in e.detectors.iter().enumerate() {
            let gu = g as usize;
            if gu >= self.inner.total_detectors {
                return Err(XtimError::InvalidArg(format!(
                    "window MWPM: edge detector {gu} out of range (total_detectors = {})",
                    self.inner.total_detectors
                )));
            }
            if idx > 0 && g <= prev {
                strictly_asc = false;
            }
            prev = g;
        }
        let reduced_buf: Vec<u32>;
        let e_clean = if strictly_asc {
            e
        } else {
            let mut v = e.detectors.to_vec();
            v.sort_unstable();
            let mut w = 0usize;
            let mut i = 0usize;
            while i < v.len() {
                if i + 1 < v.len() && v[i] == v[i + 1] {
                    i += 2;
                } else {
                    v[w] = v[i];
                    w += 1;
                    i += 1;
                }
            }
            v.truncate(w);
            if v.is_empty() {
                return Ok(());
            }
            reduced_buf = v;
            WindowEdgeRef {
                detectors: &reduced_buf,
                ..e
            }
        };
        if self.inner.is_excluded(e_clean.detectors) {
            return Ok(());
        }
        let mut local_hits = [0u32; 2];
        let mut n_hits = 0usize;
        let mut overflow: Option<Vec<u32>> = None;
        for &g in e_clean.detectors {
            if let Some(lv) = self.global_to_local[g as usize] {
                if let Some(ref mut ov) = overflow {
                    ov.push(lv);
                } else if n_hits == 2 {
                    if !self.inner.decompose_hyperedges {
                        return Err(XtimError::InvalidArg(format!(
                            "window MWPM: non-graphlike hyperedge hits >2 detectors in subgraph: {:?}",
                            e_clean.detectors
                        )));
                    }
                    overflow = Some(vec![local_hits[0], local_hits[1], lv]);
                } else {
                    local_hits[n_hits] = lv;
                    n_hits += 1;
                }
            }
        }
        if let Some(ov) = overflow {
            return self.inner.push_hyper(e_clean, ov);
        }
        if n_hits == 0 {
            return Ok(());
        }
        self.inner.push_hits(e_clean, local_hits, n_hits)
    }

    /// Finalize parallel edge folding and build the underlying [`SparseMwpmGraph`].
    pub fn finish(self) -> Result<WindowMwpmGraph> {
        self.inner.finish()
    }
}

/// Sparse-Blossom-backed MWPM graph for one graphlike subgraph of a sliding decoding window.
#[derive(Clone, Debug)]
pub struct WindowMwpmGraph {
    n_verts: usize,
    global_det: Vec<usize>,
    is_commit: Vec<bool>,
    buf_offset: usize,
    commit_all: bool,
    edges: Vec<MatchEdge>,
    sparse: SparseMwpmGraph,
}

impl WindowMwpmGraph {
    #[inline]
    pub fn n_verts(&self) -> usize {
        self.n_verts
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    pub fn global_det(&self) -> &[usize] {
        &self.global_det
    }

    #[inline]
    pub fn sparse(&self) -> &SparseMwpmGraph {
        &self.sparse
    }

    /// Endpoints `(u, v)` (`v == BOUNDARY` for boundary edges) and fixed-point weight of edge `eid`.
    #[inline]
    pub fn edge_info(&self, eid: u32) -> (u32, u32, u32) {
        let e = &self.edges[eid as usize];
        (e.u, e.v, e.weight)
    }

    /// Zero-allocation exact Sparse Blossom decode from local defect vertices `defs`.
    ///
    /// Appends raw (unreduced) carried buffer defect flips (`global_det - buf_offset`) to
    /// `carried_out` and cross-seam companion global detector ids to `comp_out`, returning
    /// committed `(bell_lx, bell_lz)` flips. Debug builds LP-certify every decode for graphs with
    /// `<= 4096` vertices and sample every 64th decode (including the first) on larger graphs.
    pub fn decode_into(
        &self,
        defs: &[u32],
        scratch: &mut WindowMwpmScratch,
        carried_out: &mut Vec<usize>,
        comp_out: &mut Vec<usize>,
    ) -> Result<(u64, u64)> {
        #[cfg(debug_assertions)]
        if scratch.debug_cert_counters.is_empty() {
            scratch.debug_cert_counters.push(0);
        }
        self.decode_with_buffers(
            defs,
            &mut scratch.mwpm,
            &mut scratch.edge_ids,
            #[cfg(debug_assertions)]
            &mut scratch.debug_cert_counters[0],
            carried_out,
            comp_out,
        )
    }

    fn decode_with_buffers(
        &self,
        defs: &[u32],
        mwpm: &mut SparseMwpmScratch,
        edge_ids: &mut Vec<u32>,
        #[cfg(debug_assertions)] debug_cert_counter: &mut u32,
        carried_out: &mut Vec<usize>,
        comp_out: &mut Vec<usize>,
    ) -> Result<(u64, u64)> {
        if defs.is_empty() {
            return Ok((0, 0));
        }
        let _w = self.sparse.decode_edges(defs, mwpm, edge_ids)?;
        #[cfg(debug_assertions)]
        {
            let run_cert = self.sparse.num_nodes() <= DEBUG_CERT_FULL_MAX_NODES
                || (*debug_cert_counter & 63) == 0;
            *debug_cert_counter = debug_cert_counter.wrapping_add(1);
            if run_cert {
                self.sparse.verify_last_dual_certificate(defs, mwpm, _w);
            }
        }
        let mut bell_lx = 0u64;
        let mut bell_lz = 0u64;
        for &eid in edge_ids.iter() {
            let e = &self.edges[eid as usize];
            let u_com = self.is_commit[e.u as usize];
            let v_com = e.v != BOUNDARY && self.is_commit[e.v as usize];
            if self.commit_all || u_com || v_com {
                bell_lx ^= e.bell_lx;
                bell_lz ^= e.bell_lz;
                if !self.commit_all && (u_com ^ v_com) && e.v != BOUNDARY {
                    let buf_v = if u_com { e.v as usize } else { e.u as usize };
                    carried_out.push(self.global_det[buf_v] - self.buf_offset);
                    for ci in 0..e.comp_len as usize {
                        comp_out.push(e.companion[ci] as usize);
                    }
                }
            }
        }
        Ok((bell_lx, bell_lz))
    }
}

/// Complete sliding-window MWPM bundle: stitched [`WindowTransform`], up to 65,535 detector-disjoint
/// [`WindowMwpmGraph`] subgraphs built in one streaming pass, and a fused `O(1)` detector dispatch
/// table for zero-allocation online decoding.
#[derive(Clone, Debug)]
pub struct WindowMwpmSet {
    transform: WindowTransform,
    graphs: Vec<WindowMwpmGraph>,
    /// Indexed by global window detector: `(subgraph_index + 1, local_vert)`, or `(0, 0)` if unused.
    det_dispatch: Vec<(u16, u32)>,
}

impl WindowMwpmSet {
    /// Build a [`WindowTransform`] and all detector-disjoint subgraphs in a single zero-`BitMask`
    /// streaming pass over `steps`, using a single shared `O(D)` dispatch table (validating
    /// disjointness and companion safety upfront before edge streaming).
    pub fn build(steps: &[WindowStep<'_>], specs: Vec<SubgraphSpec<'_>>) -> Result<Self> {
        let k = specs.len();
        if k > u16::MAX as usize {
            return Err(XtimError::Capacity(
                "window MWPM set: at most 65535 subgraphs per window".into(),
            ));
        }
        let total_detectors = steps.iter().try_fold(0usize, |acc, st| {
            acc.checked_add(st.model.d).ok_or_else(|| {
                XtimError::Capacity("window MWPM set: total_detectors overflow".into())
            })
        })?;

        // Build `det_dispatch` upfront in O(D): checks bounds, disjointness, buf_offset, and
        // companion non-self-ownership once before touching any hyperedges.
        let mut det_dispatch = vec![(0u16, 0u32); total_detectors];
        let mut builders = Vec::with_capacity(k);
        for (gi, spec) in specs.into_iter().enumerate() {
            BucketBuilder::validate_spec(total_detectors, &spec)?;
            let tag = (gi + 1) as u16;
            let mut is_commit = vec![false; spec.detectors.len()];
            for (lv, &gd) in spec.detectors.iter().enumerate() {
                if gd >= total_detectors {
                    return Err(XtimError::InvalidArg(format!(
                        "window MWPM set: detector {gd} out of range (total_detectors = {total_detectors})"
                    )));
                }
                if det_dispatch[gd].0 != 0 {
                    return Err(XtimError::InvalidArg(format!(
                        "window MWPM set: detector {gd} claimed by both subgraph {} and {gi}",
                        det_dispatch[gd].0 - 1
                    )));
                }
                if let Some(cm) = spec.companion_mask {
                    if cm[gd] {
                        return Err(XtimError::InvalidArg(format!(
                            "window MWPM set: detector {gd} cannot be both in subgraph {gi} and its own companion"
                        )));
                    }
                }
                let com = spec.commit_mask[gd];
                if !spec.commit_all && !com && gd < spec.buf_offset {
                    return Err(XtimError::InvalidArg(format!(
                        "window MWPM set: non-commit detector {gd} < buf_offset {}",
                        spec.buf_offset
                    )));
                }
                det_dispatch[gd] = (tag, lv as u32);
                is_commit[lv] = com;
            }
            builders.push(BucketBuilder::new_validated(total_detectors, spec, is_commit));
        }

        // Single streaming pass: scan each hyperedge's detectors ONCE via `det_dispatch` and route
        // directly to only the subgraphs touched by that edge.
        let mut hit_counts = vec![0u16; k];
        let mut hit_verts = vec![[0u32; 2]; k];
        let mut overflow_hits: Vec<Vec<u32>> = vec![Vec::new(); k];
        let mut touched_subs: Vec<usize> = Vec::with_capacity(4);
        let transform = WindowDem::build_with_edges(steps, |e| {
            if !(e.prob > 0.0) || e.detectors.is_empty() {
                return Ok(());
            }
            touched_subs.clear();
            for &g in e.detectors {
                let (tag, lv) = det_dispatch[g as usize];
                if tag != 0 {
                    let gi = (tag - 1) as usize;
                    let cnt = hit_counts[gi] as usize;
                    if cnt == 0 {
                        touched_subs.push(gi);
                        hit_verts[gi][0] = lv;
                        hit_counts[gi] = 1;
                    } else if cnt == 1 {
                        hit_verts[gi][1] = lv;
                        hit_counts[gi] = 2;
                    } else {
                        if !builders[gi].decompose_hyperedges {
                            if builders[gi].is_excluded(e.detectors) {
                                continue;
                            }
                            for &ti in &touched_subs {
                                hit_counts[ti] = 0;
                                overflow_hits[ti].clear();
                            }
                            return Err(XtimError::InvalidArg(format!(
                                "window MWPM set: non-graphlike hyperedge hits >2 detectors in subgraph {gi}: {:?}",
                                e.detectors
                            )));
                        }
                        if cnt == 2 {
                            overflow_hits[gi].clear();
                            overflow_hits[gi].push(hit_verts[gi][0]);
                            overflow_hits[gi].push(hit_verts[gi][1]);
                        }
                        overflow_hits[gi].push(lv);
                        hit_counts[gi] = hit_counts[gi].saturating_add(1);
                    }
                }
            }
            for &gi in &touched_subs {
                let n_hits = hit_counts[gi] as usize;
                hit_counts[gi] = 0;
                if n_hits <= 2 {
                    builders[gi].push_hits(e, hit_verts[gi], n_hits)?;
                } else {
                    let verts = std::mem::take(&mut overflow_hits[gi]);
                    builders[gi].push_hyper(e, verts)?;
                }
            }
            Ok(())
        })?;
        debug_assert_eq!(transform.total_detectors, total_detectors);

        let mut graphs = Vec::with_capacity(k);
        for b in builders {
            graphs.push(b.finish()?);
        }
        Ok(Self {
            transform,
            graphs,
            det_dispatch,
        })
    }

    #[inline]
    pub fn transform(&self) -> &WindowTransform {
        &self.transform
    }

    #[inline]
    pub fn num_graphs(&self) -> usize {
        self.graphs.len()
    }

    #[inline]
    pub fn graph(&self, idx: usize) -> Option<&WindowMwpmGraph> {
        self.graphs.get(idx)
    }

    #[inline]
    pub fn graphs(&self) -> &[WindowMwpmGraph] {
        &self.graphs
    }

    /// Transform `raw_per_step` + `prior_frame`, dispatch triggered detectors into every subgraph's
    /// local defect list in `scratch`, and XOR-toggle `carried_local` (shifted by `carried_base`).
    ///
    /// Clears all defect lists in `scratch` first (including slots from any previous larger window
    /// and on error).
    pub fn extract_defects_into(
        &self,
        raw_per_step: &[&BitMask],
        prior_frame: &BitMask,
        carried_local: &[usize],
        carried_base: usize,
        scratch: &mut WindowMwpmScratch,
    ) -> Result<()> {
        let k = self.graphs.len();
        if scratch.sub_defs.len() < k {
            scratch.sub_defs.resize_with(k, Vec::new);
        }
        for v in &mut scratch.sub_defs {
            v.clear();
        }
        self.transform.transform_detectors_into(
            raw_per_step,
            prior_frame,
            &mut scratch.xform_acc,
            &mut scratch.xform_dets,
        )?;
        let dlen = self.det_dispatch.len();
        for &gd in &scratch.xform_dets {
            if gd < dlen {
                let (tag, lv) = self.det_dispatch[gd];
                if tag != 0 {
                    scratch.sub_defs[(tag - 1) as usize].push(lv);
                }
            }
        }
        for &ld in carried_local {
            if let Some(gd) = carried_base.checked_add(ld) {
                if gd < dlen {
                    let (tag, lv) = self.det_dispatch[gd];
                    if tag != 0 {
                        toggle_u32(&mut scratch.sub_defs[(tag - 1) as usize], lv);
                    }
                }
            }
        }
        Ok(())
    }

    /// XOR-toggle a single global window detector `gd` into its owning subgraph's defect list in
    /// `scratch` (no-op if `gd` is out of range or unclaimed by any subgraph).
    #[inline]
    pub fn toggle_global_detector(&self, gd: usize, scratch: &mut WindowMwpmScratch) {
        if let Some(&(tag, lv)) = self.det_dispatch.get(gd) {
            if tag != 0 {
                let gi = (tag - 1) as usize;
                if scratch.sub_defs.len() <= gi {
                    scratch.sub_defs.resize_with(self.graphs.len(), Vec::new);
                }
                toggle_u32(&mut scratch.sub_defs[gi], lv);
            }
        }
    }

    /// Reduce raw cross-seam companion global detector flips `comp_global` mod 2 in place and
    /// XOR-toggle each surviving companion into its owning subgraph's local defects in `scratch`.
    pub fn feed_forward_companions(
        &self,
        comp_global: &mut Vec<usize>,
        scratch: &mut WindowMwpmScratch,
    ) {
        if comp_global.is_empty() {
            return;
        }
        xor_reduce_usize(comp_global);
        for &cg in comp_global.iter() {
            self.toggle_global_detector(cg, scratch);
        }
    }

    /// Decode subgraph `idx` using its pre-extracted local defects in `scratch`, appending raw
    /// carried buffer flips to `carried_out` and companion global detector ids to `comp_out`.
    pub fn decode_subgraph(
        &self,
        idx: usize,
        scratch: &mut WindowMwpmScratch,
        carried_out: &mut Vec<usize>,
        comp_out: &mut Vec<usize>,
    ) -> Result<(u64, u64)> {
        let g = self.graphs.get(idx).ok_or_else(|| {
            XtimError::InvalidArg(format!(
                "window MWPM set: subgraph index {idx} out of range (len = {})",
                self.graphs.len()
            ))
        })?;
        let defs = scratch.sub_defs.get(idx).map_or(&[][..], Vec::as_slice);
        #[cfg(debug_assertions)]
        if scratch.debug_cert_counters.len() <= idx {
            scratch.debug_cert_counters.resize(idx + 1, 0);
        }
        g.decode_with_buffers(
            defs,
            &mut scratch.mwpm,
            &mut scratch.edge_ids,
            #[cfg(debug_assertions)]
            &mut scratch.debug_cert_counters[idx],
            carried_out,
            comp_out,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::open_port::algebra::LPauli;

    fn edge<'a>(prob: f64, dets: &'a [u32], lx: u64, lz: u64) -> WindowEdgeRef<'a> {
        WindowEdgeRef {
            prob,
            detectors: dets,
            syn_out: &[],
            logical_out: Some(LPauli::from_bell_flips(lx, lz)),
            source_step: 0,
            source_line: 0,
        }
    }

    #[test]
    fn builder_validation_bounds_and_error_paths() {
        let com = [true, true, false, false];
        // Mismatched mask lengths / invalid scale / out-of-range / duplicate / buf_offset underflow / self-companion.
        assert!(WindowMwpmBuilder::new(3, SubgraphSpec::new(vec![0], &com, 2)).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0], &com, 2).companions(&[false; 3])).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0], &com, 2).exclude(&[false; 3])).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0], &com, 2).weight_scale(0.0)).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0], &com, 2).weight_scale(0.5)).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0], &com, 2).weight_scale(1e7)).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0], &com, 2).weight_scale(f64::NAN)).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![4], &com, 2)).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0, 0], &com, 2)).is_err());
        assert!(WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0, 2], &com, 3)).is_err());
        assert!(
            WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0, 2], &com, 2).companions(&[true, false, false, false]))
                .is_err(),
            "self-companion must be rejected"
        );

        // Non-graphlike (>2 hits), out-of-range edge detector, committed unpushable logical, and >4 companions return Err.
        let mut b = WindowMwpmBuilder::new(4, SubgraphSpec::new(vec![0, 1, 2], &com, 2).bell(1, 0)).unwrap();
        assert!(b.push_edge(edge(0.01, &[0, 4], 0, 0)).is_err(), "out-of-range detector must return Err, not panic");
        assert!(b.push_edge(edge(0.01, &[0, 1, 2], 0, 0)).is_err());
        // Unpushable logical on a committed edge with nonzero mask must fail:
        assert!(b
            .push_edge(WindowEdgeRef {
                prob: 0.01,
                detectors: &[0, 1],
                syn_out: &[],
                logical_out: None,
                source_step: 0,
                source_line: 0,
            })
            .is_err());
        // Unpushable logical purely inside lookahead buffer (`!commit_all`) is cleanly accepted!
        assert!(b
            .push_edge(WindowEdgeRef {
                prob: 0.01,
                detectors: &[2],
                syn_out: &[],
                logical_out: None,
                source_step: 0,
                source_line: 0,
            })
            .is_ok());

        let com11 = [true, false, false, false, false, false, false, false, false, false, false];
        let comp11 = [false, false, true, true, true, true, true, true, true, true, true];
        let mut b2 = WindowMwpmBuilder::new(
            11,
            SubgraphSpec::new(vec![0, 1], &com11, 1).companions(&comp11),
        )
        .unwrap();
        // 8 companions fit; 9 companions fail with Capacity.
        assert!(b2.push_edge(edge(0.01, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 0, 0)).is_ok());
        assert!(b2.push_edge(edge(0.01, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0, 0)).is_err());

        // Fresh scratch `defects(idx)` must never panic.
        let sc = WindowMwpmScratch::new();
        assert!(sc.defects(0).is_empty());
        assert!(sc.defects(5).is_empty());
    }

    #[test]
    fn canonical_tie_breaking_and_cross_seam_carry_companion() {
        // 0 (commit), 1 (buffer, buf_offset = 1), 2 (companion in another subgraph).
        let com = [true, false, false];
        let comp_mask = [false, false, true];
        let mut b = WindowMwpmBuilder::new(
            3,
            SubgraphSpec::new(vec![0, 1], &com, 1)
                .companions(&comp_mask)
                .commit_bell(1, 3)
                .buf_bell(1, 1),
        )
        .unwrap();
        // Feed equal-weight parallel edges in reverse order: logical first, plain zero-logical second.
        b.push_edge(edge(0.02, &[0], 1, 0)).unwrap();
        b.push_edge(edge(0.02, &[0], 0, 0)).unwrap();
        // Cross-seam edge (0, 1) with higher prob (0.05 -> lower weight) carrying companion 2 and lz=3.
        b.push_edge(edge(0.05, &[0, 1, 2], 0, 3)).unwrap();
        // Pure buffer boundary edge (1, BOUNDARY): must NOT commit when `!commit_all`.
        b.push_edge(edge(0.01, &[1], 1, 1)).unwrap();

        let g = b.finish().unwrap();
        let mut sc = WindowMwpmScratch::new();
        let (mut carried, mut comps) = (Vec::new(), Vec::new());

        let (lx, lz) = g.decode_into(&[0], &mut sc, &mut carried, &mut comps).unwrap();
        assert_eq!((lx, lz), (0, 0));
        assert!(carried.is_empty() && comps.is_empty());

        let (lx, lz) = g.decode_into(&[0, 1], &mut sc, &mut carried, &mut comps).unwrap();
        assert_eq!((lx, lz), (0, 3));
        assert_eq!(carried, vec![0]);
        assert_eq!(comps, vec![2]);

        carried.clear();
        comps.clear();
        let (lx, lz) = g.decode_into(&[1], &mut sc, &mut carried, &mut comps).unwrap();
        assert_eq!((lx, lz), (0, 0));
        assert!(carried.is_empty() && comps.is_empty());

        // Under `commit_all`, unused companions must fold together with plain edges instead of splitting.
        let mut bc = WindowMwpmBuilder::new(
            3,
            SubgraphSpec::new(vec![0, 1], &com, 1)
                .commit_all(true)
                .companions(&comp_mask)
                .bell(1, 0),
        )
        .unwrap();
        bc.push_edge(edge(0.01, &[0, 1], 1, 0)).unwrap();
        bc.push_edge(edge(0.01, &[0, 1, 2], 1, 0)).unwrap();
        let gc = bc.finish().unwrap();
        assert_eq!(gc.num_edges(), 1);
        let p_comb = xor_prob(0.01, 0.01);
        let want_w = (((1.0 - p_comb) / p_comb).ln() * DEFAULT_WEIGHT_SCALE).round() as u32;
        assert_eq!(gc.edge_info(0).2, want_w);
    }

    #[test]
    fn xor_reduce_and_toggle_helpers() {
        let mut v = vec![5, 2, 5, 9, 2, 2, 1];
        xor_reduce_usize(&mut v);
        assert_eq!(v, vec![1, 2, 9]);
        let mut d = vec![3u32, 7];
        toggle_u32(&mut d, 7);
        assert_eq!(d, vec![3]);
        toggle_u32(&mut d, 5);
        assert_eq!(d, vec![3, 5]);
    }

    #[test]
    fn window_mwpm_set_validation_and_scratch_reuse() {
        use crate::open_port::{
            compile_open_port, CodeBlock, Contract, LogicalCircuit, OpenPortModel, OpenPortSpec,
        };

        // Tiny 3-qubit bit-flip code (2 Z stabilizers, 2 detectors per round).
        let spec = OpenPortSpec {
            k: 1,
            body: "\
DEPOLARIZE1(0.01) 0 1 2
R 3 4
CX 0 3 1 3 1 4 2 4
M(0.01) 3 4
DETECTOR rec[-2]
DETECTOR rec[-1]
R 3 4
CX 0 3 1 3 1 4 2 4
M(0.01) 3 4
DETECTOR rec[-2] rec[-4]
DETECTOR rec[-1] rec[-3]
"
            .to_string(),
            ideal: LogicalCircuit::parse("I", 1).unwrap(),
            input_qubits: vec![1],
            input_encoder: "CX 1 0\nCX 1 2\n".to_string(),
            input_code: Some(CodeBlock {
                logical_x: vec!["X0*X1*X2".into()],
                logical_z: vec!["Z1".into()],
                stabilizers: vec!["Z0*Z1".into(), "Z1*Z2".into()],
                destabilizers: vec!["X0".into(), "X2".into()],
            }),
            input_frame: true,
            output_code: CodeBlock {
                logical_x: vec!["X0*X1*X2".into()],
                logical_z: vec!["Z1".into()],
                stabilizers: vec!["Z0*Z1".into(), "Z1*Z2".into()],
                destabilizers: vec![],
            },
            contract: Contract::PauliFrame,
        };
        let model = OpenPortModel::new(compile_open_port(&spec).unwrap()).unwrap();
        let steps = [WindowStep {
            model: &model,
            qubits: vec![0],
            seam: None,
        }];
        let all_com = [true; 4];

        // 1) Overlapping detector claim across subgraphs is rejected upfront.
        let overlap = WindowMwpmSet::build(
            &steps,
            vec![
                SubgraphSpec::new(vec![0, 1], &all_com, 0).commit_all(true),
                SubgraphSpec::new(vec![1, 2], &all_com, 0).commit_all(true),
            ],
        );
        assert!(overlap.is_err(), "overlapping subgraph detector must fail upfront");

        // 2) Self-companion is rejected upfront.
        let self_comp = WindowMwpmSet::build(
            &steps,
            vec![SubgraphSpec::new(vec![0, 1], &all_com, 0)
                .companions(&[true, false, false, false])],
        );
        assert!(self_comp.is_err(), "self-companion must fail upfront");

        // 3) Reusing scratch from a 3-subgraph window into a 2-subgraph window clears stale slot 2.
        let win3 = WindowMwpmSet::build(
            &steps,
            vec![
                SubgraphSpec::new(vec![0], &all_com, 0).commit_all(true),
                SubgraphSpec::new(vec![1], &all_com, 0).commit_all(true),
                SubgraphSpec::new(vec![2, 3], &all_com, 0).commit_all(true),
            ],
        )
        .unwrap();
        let win2 = WindowMwpmSet::build(
            &steps,
            vec![
                SubgraphSpec::new(vec![0, 1], &all_com, 0).commit_all(true),
                SubgraphSpec::new(vec![2, 3], &all_com, 0).commit_all(true),
            ],
        )
        .unwrap();
        assert_eq!(win3.num_graphs(), 3);
        assert_eq!(win2.num_graphs(), 2);
        assert!(win2.graph(2).is_none());

        let mut raw = BitMask::ZERO;
        raw.set(2);
        let mut sc = WindowMwpmScratch::new();
        win3.extract_defects_into(&[&raw], &BitMask::ZERO, &[], 0, &mut sc)
            .unwrap();
        assert_eq!(sc.defects(2), &[0]);

        win2.extract_defects_into(&[&BitMask::ZERO], &BitMask::ZERO, &[], 0, &mut sc)
            .unwrap();
        assert!(
            sc.defects(2).is_empty(),
            "stale scratch slot from larger previous window must be cleared"
        );
    }

    #[test]
    fn decompose_hyperedges_3det_4det_and_seam_straddling() {
        // Unified X+Z twist-like subgraph: commit = {0, 1}, buffer = {2, 3} (buf_offset = 2).
        // Graphlike X edges: (0, 1) with lz=1 (p=0.02); (0, B) with lz=0 (p=0.01).
        // Graphlike Z edges: (2, 3) with lx=1 (p=0.02) [pure buffer!], (2, 3) with lx=0 (p=0.01);
        //                    (2, B) with lx=1 (p=0.015).
        // Seam-straddling 4-det Y hyperedge {0, 1, 2, 3} with (lx=1, lz=1, p=0.005):
        //   must decompose into (0, 1)[lz=1] + (2, 3)[lx=1] (NOT (2, 3)[lx=0]!),
        //   AND then pure-buffer (2, 3)[lx=1] + (2, 3)[lx=0] must fold cleanly back into one edge!
        // Boundary 3-det Y hyperedge {0, 1, 2} with (lx=1, lz=1, p=0.004):
        //   must decompose into (0, 1)[lz=1] + (2, B)[lx=1].
        let com = [true, true, false, false];
        let mut b = WindowMwpmBuilder::new(
            4,
            SubgraphSpec::new(vec![0, 1, 2, 3], &com, 2)
                .bell(1, 1)
                .decompose(true),
        )
        .unwrap();
        b.push_edge(edge(0.02, &[0, 1], 0, 1)).unwrap();
        b.push_edge(edge(0.01, &[0], 0, 0)).unwrap();
        b.push_edge(edge(0.02, &[2, 3], 1, 0)).unwrap();
        b.push_edge(edge(0.01, &[2, 3], 0, 0)).unwrap();
        b.push_edge(edge(0.015, &[2], 1, 0)).unwrap();
        b.push_edge(edge(0.005, &[0, 1, 2, 3], 1, 1)).unwrap();
        b.push_edge(edge(0.004, &[0, 1, 2], 1, 1)).unwrap();

        let g = b.finish().unwrap();
        assert_eq!(g.num_edges(), 4);

        // Verify exact folded probability on (0, 1): 0.02 ^ 0.005 ^ 0.004.
        let p01 = xor_prob(xor_prob(0.02, 0.005), 0.004);
        let w01 = (((1.0 - p01) / p01).ln() * DEFAULT_WEIGHT_SCALE).round() as u32;
        // Verify exact folded probability on pure-buffer (2, 3): (0.02 ^ 0.005) ^ 0.01.
        let p23 = xor_prob(xor_prob(0.02, 0.005), 0.01);
        let w23 = (((1.0 - p23) / p23).ln() * DEFAULT_WEIGHT_SCALE).round() as u32;
        // Verify exact folded probability on (2, B): 0.015 ^ 0.004.
        let p2b = xor_prob(0.015, 0.004);
        let w2b = (((1.0 - p2b) / p2b).ln() * DEFAULT_WEIGHT_SCALE).round() as u32;

        let mut found_01 = false;
        let mut found_23 = false;
        let mut found_2b = false;
        for eid in 0..g.num_edges() as u32 {
            let (u, v, w) = g.edge_info(eid);
            if (u, v) == (0, 1) {
                assert_eq!(w, w01);
                found_01 = true;
            } else if (u, v) == (2, 3) {
                assert_eq!(w, w23);
                found_23 = true;
            } else if (u, v) == (2, BOUNDARY) {
                assert_eq!(w, w2b);
                found_2b = true;
            }
        }
        assert!(found_01 && found_23 && found_2b);

        // Decoding {0, 1, 2, 3} commits only (0, 1) -> (lx=0, lz=1), no carry.
        let mut sc = WindowMwpmScratch::new();
        let (mut carried, mut comps) = (Vec::new(), Vec::new());
        let (lx, lz) = g.decode_into(&[0, 1, 2, 3], &mut sc, &mut carried, &mut comps).unwrap();
        assert_eq!((lx, lz), (0, 1));
        assert!(carried.is_empty() && comps.is_empty());

        // Undecomposable logical mismatch must return Err in `finish()`.
        let mut bad = WindowMwpmBuilder::new(
            4,
            SubgraphSpec::new(vec![0, 1, 2, 3], &com, 2)
                .bell(1, 1)
                .decompose(true),
        )
        .unwrap();
        bad.push_edge(edge(0.02, &[0, 1], 0, 0)).unwrap();
        bad.push_edge(edge(0.02, &[2, 3], 0, 0)).unwrap();
        bad.push_edge(edge(0.005, &[0, 1, 2, 3], 1, 1)).unwrap();
        assert!(bad.finish().is_err(), "logical-mismatched hyperedge decomposition must fail");

        // 8-hit Y⊗Y-style hyperedge (exact `MAX_DECOMPOSE_HITS == 8`) must decompose into 4 edges
        // without shift overflow, and 9-hit must fail with `Capacity`.
        let com9 = [true; 9];
        let mut b8 = WindowMwpmBuilder::new(
            9,
            SubgraphSpec::new((0..9).collect(), &com9, 0)
                .commit_all(true)
                .bell(1, 1)
                .decompose(true),
        )
        .unwrap();
        b8.push_edge(edge(0.02, &[0, 1], 1, 0)).unwrap();
        b8.push_edge(edge(0.02, &[2, 3], 0, 1)).unwrap();
        b8.push_edge(edge(0.02, &[4, 5], 0, 0)).unwrap();
        b8.push_edge(edge(0.02, &[6, 7], 0, 0)).unwrap();
        b8.push_edge(edge(0.003, &[0, 1, 2, 3, 4, 5, 6, 7], 1, 1)).unwrap();
        assert!(b8.push_edge(edge(0.001, &[0, 1, 2, 3, 4, 5, 6, 7, 8], 0, 0)).is_err());
        let g8 = b8.finish().unwrap();
        let p_want = xor_prob(0.02, 0.003);
        let w_want = (((1.0 - p_want) / p_want).ln() * DEFAULT_WEIGHT_SCALE).round() as u32;
        assert_eq!(g8.num_edges(), 4);
        for eid in 0..4u32 {
            assert_eq!(g8.edge_info(eid).2, w_want, "8-hit hyperedge must fold into all 4 component edges");
        }

        // Excluded >2-hit hyperedge must be skipped cleanly under BOTH `decompose(false)` and `decompose(true)`.
        let com5 = [true, true, true, true, true];
        let ex5 = [false, false, false, false, true];
        for decomp in [false, true] {
            let mut be = WindowMwpmBuilder::new(
                5,
                SubgraphSpec::new(vec![0, 1, 2], &com5, 0)
                    .commit_all(true)
                    .exclude(&ex5)
                    .decompose(decomp),
            )
            .unwrap();
            be.push_edge(edge(0.01, &[0, 1, 2, 4], 0, 0)).unwrap();
            assert_eq!(be.finish().unwrap().num_edges(), 0);
        }

        // Duplicate detectors in custom `push_edge` cancel mod 2: `[0, 0, 1, 2]` -> `(1, 2)`.
        let mut bd = WindowMwpmBuilder::new(
            4,
            SubgraphSpec::new(vec![0, 1, 2], &com, 2).commit_all(true),
        )
        .unwrap();
        bd.push_edge(edge(0.02, &[0, 0, 1, 2], 0, 0)).unwrap();
        let gd = bd.finish().unwrap();
        assert_eq!(gd.num_edges(), 1);
        assert_eq!((gd.edge_info(0).0, gd.edge_info(0).1), (1, 2));

        // Pure-buffer hyperedge under `!commit_all` skips unused logical check.
        let com_buf = [true, false, false, false, false];
        let mut bb = WindowMwpmBuilder::new(
            5,
            SubgraphSpec::new(vec![0, 1, 2, 3, 4], &com_buf, 1)
                .bell(1, 1)
                .decompose(true),
        )
        .unwrap();
        bb.push_edge(edge(0.02, &[1, 2], 0, 0)).unwrap();
        bb.push_edge(edge(0.02, &[3, 4], 0, 0)).unwrap();
        bb.push_edge(edge(0.005, &[1, 2, 3, 4], 1, 1)).unwrap();
        assert_eq!(bb.finish().unwrap().num_edges(), 2);
    }
}
