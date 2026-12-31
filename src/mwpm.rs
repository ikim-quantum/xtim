//! Pure-Rust, zero-dependency exact **Sparse Blossom** minimum-weight perfect matching (MWPM)
//! decoder (Higgott & Gidney 2023) with reusable zero-allocation scratch and exact shortest-path
//! edge reconstruction.
//!
//! Designed for arbitrary sparse weighted graphs with virtual boundary (such as rotated surface
//! code / CSS DEM windows at arbitrary distance `d = 3, 5, 7, 9, 11, 15, 21+`):
//! - **Memory:** `O(V + E)` CSR storage (no `O(V^2)` APSP table).
//! - **Setup:** `O(E log E)` flat sort-dedup (`< 0.6 ms` even at `d = 21`).
//! - **Per-shot:** resets only touched nodes (`O(touched)`), maintains at most one active packed
//!   `u64` event per growing node in a cache-friendly 4-ary min-heap, grows dual regions locally
//!   with exact non-negative integer radii (zero-radius `-` leaves contract cleanly into
//!   3-blossoms), and reconstructs exact matched graph edges via local `vis_tick` Dijkstra.

use std::sync::atomic::{AtomicU32, Ordering};

use crate::error::{Result, XtimError};

/// Sentinel vertex id representing the virtual boundary node.
pub const BOUNDARY: u32 = u32::MAX;

/// Internal "absent / null" sentinel (strictly distinct from [`BOUNDARY`]).
const NONE: u32 = u32::MAX - 1;

/// Maximum single-edge integer weight (`w <= MAX_EDGE_WEIGHT`, doubled internally to even `w2`).
pub const MAX_EDGE_WEIGHT: u32 = 1_000_000_000;

/// Maximum graph node / region count supported by 31-bit tagged event ids (`~2.14B`).
const MAX_TAGGED_ID: usize = (1 << 31) - 3;

/// Overflow-free min-heap event (`time: i64` up to `i64::MAX`, `tag_id: u32` with kind in bit 31).
const EV_NODE_BIT: u32 = 0;
const EV_SHRINK_BIT: u32 = 1u32 << 31;
const ID_MASK: u32 = (1u32 << 31) - 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueuedEvent {
    time: i64,
    tag_id: u32,
}

impl Ord for QueuedEvent {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.time
            .cmp(&other.time)
            .then_with(|| self.tag_id.cmp(&other.tag_id))
    }
}

impl PartialOrd for QueuedEvent {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

#[inline(always)]
fn make_event(time: i64, kind_bit: u32, id: u32) -> QueuedEvent {
    debug_assert!(time >= 0);
    debug_assert!(id <= ID_MASK);
    QueuedEvent {
        time,
        tag_id: kind_bit | id,
    }
}

/// Compact 4-ary min-heap on a flat `Vec<T>` (zero alloc after warmup, cache-friendly).
#[derive(Clone, Debug)]
struct MinHeap4<T> {
    data: Vec<T>,
}

impl<T> Default for MinHeap4<T> {
    fn default() -> Self {
        Self { data: Vec::new() }
    }
}

impl<T: Ord + Copy> MinHeap4<T> {
    #[inline(always)]
    fn clear(&mut self) {
        self.data.clear();
    }

    #[inline(always)]
    fn push(&mut self, val: T) {
        let mut i = self.data.len();
        self.data.push(val);
        while i > 0 {
            let p = (i - 1) >> 2;
            if val < self.data[p] {
                self.data[i] = self.data[p];
                i = p;
            } else {
                break;
            }
        }
        self.data[i] = val;
    }

    #[inline(always)]
    fn pop(&mut self) -> Option<T> {
        if self.data.is_empty() {
            return None;
        }
        let top = self.data[0];
        let last = self.data.pop().unwrap();
        let len = self.data.len();
        if len > 0 {
            let mut i = 0usize;
            loop {
                let c0 = (i << 2) + 1;
                if c0 >= len {
                    break;
                }
                let end = (c0 + 4).min(len);
                let mut best = c0;
                for c in (c0 + 1)..end {
                    if self.data[c] < self.data[best] {
                        best = c;
                    }
                }
                if self.data[best] < last {
                    self.data[i] = self.data[best];
                    i = best;
                } else {
                    break;
                }
            }
            self.data[i] = last;
        }
        Some(top)
    }
}

/// Outcome of [`SparseMwpmGraph::decode_pairs_bounded`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundedMatch {
    /// Exact minimum-weight matching found with total weight strictly `< cap` (`out_pairs` populated).
    Exact(u64),
    /// Certified Edmonds–Johnson dual lower bound `lb >= cap`: no valid matching has total weight
    /// `< cap`. `out_pairs` is cleared. (Early exit may trigger before discovering that an
    /// unexplored region of the graph is unmatchable, since unmatchable components have effective
    /// weight `+∞ >= cap`.)
    AtLeast(u64),
}

/// Path-reconstruction strategy for [`SparseMwpmGraph::decode_edges_with_overrides_mode`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PathMode {
    /// Use the precomputed boundary-distance heuristic when no overrides are active (fastest).
    #[default]
    Guided,
    /// Always reconstruct shortest paths via local unguided search (matching
    /// [`SparseMwpmGraph::pair_path`]), so equal-weight tie-breaking does not depend on whether
    /// any weight overrides were supplied.
    Unguided,
}

/// Callback invoked once per vertex the first time it is claimed during
/// [`SparseMwpmGraph::run_logged`], before its incident edges are read.
///
/// Implementations may update incident edge weights in place via [`SparseMwpmGraph::set_edge`].
pub trait Prep {
    fn prep(&self, u: u32, g: &SparseMwpmGraph);
}

/// Sparse undirected weighted matching graph in CSR layout (`O(V + E)` memory, zero APSP).
///
/// Edge weights are stored in relaxed [`AtomicU32`] slots so [`Self::set_edge`] can update
/// weights in place during single-threaded [`Self::run_logged`] callbacks while keeping the
/// graph `Send + Sync` for read-only sharing across worker threads. Callers must not mutate
/// weights concurrently from multiple threads while another thread is reading the same graph.
#[derive(Debug)]
pub struct SparseMwpmGraph {
    n_nodes: u32,
    n_input_edges: u32,
    /// CSR offsets (`n_nodes + 1`) over interior undirected edges.
    adj_off: Vec<u32>,
    /// Neighbor vertex id (`0..n_nodes`).
    adj_to: Vec<u32>,
    /// Doubled even integer edge weight (`2 * w`).
    adj_w2: Vec<AtomicU32>,
    /// Original edge index passed to [`Self::from_edges`].
    adj_eid: Vec<u32>,
    /// Minimum doubled boundary edge weight per vertex (`NONE` if no direct boundary edge).
    bnd_w2: Vec<AtomicU32>,
    /// Original edge index for the direct boundary edge at each vertex (`NONE` if absent).
    bnd_eid: Vec<u32>,
    /// Lookup from original input edge index to its live CSR slots:
    /// `(NONE, NONE)` if shadowed/self-loop, `(u, BOUNDARY)` if direct boundary edge at `u`,
    /// or `(pu, pv)` for interior CSR positions.
    eid_slot: Vec<(u32, u32)>,
    /// Exact shortest doubled path distance from each vertex to `BOUNDARY` (`u64::MAX` if unreachable).
    bnd_dist_w2: Vec<u64>,
    /// Next vertex on shortest path toward `BOUNDARY` (`BOUNDARY` for direct edge, `NONE` if unreachable).
    bnd_parent: Vec<u32>,
    /// Original edge index for `(u -> bnd_parent[u])` (`NONE` if unreachable).
    bnd_parent_eid: Vec<u32>,
    /// Global minimum doubled interior edge weight (for exact 1-hop triangle fast path).
    min_edge_w2: u32,
    /// Original interior/boundary doubled edge weights (used to track live `set_edge` edits).
    orig_adj_w2: Vec<u32>,
    orig_bnd_w2: Vec<u32>,
    /// Count of active edges whose current weight differs from initial `from_edges` weight.
    dirty_edges: AtomicU32,
}

impl Clone for SparseMwpmGraph {
    fn clone(&self) -> Self {
        Self {
            n_nodes: self.n_nodes,
            n_input_edges: self.n_input_edges,
            adj_off: self.adj_off.clone(),
            adj_to: self.adj_to.clone(),
            adj_w2: self.adj_w2.iter().map(|w| AtomicU32::new(w.load(Ordering::Relaxed))).collect(),
            adj_eid: self.adj_eid.clone(),
            bnd_w2: self.bnd_w2.iter().map(|w| AtomicU32::new(w.load(Ordering::Relaxed))).collect(),
            bnd_eid: self.bnd_eid.clone(),
            eid_slot: self.eid_slot.clone(),
            bnd_dist_w2: self.bnd_dist_w2.clone(),
            bnd_parent: self.bnd_parent.clone(),
            bnd_parent_eid: self.bnd_parent_eid.clone(),
            min_edge_w2: self.min_edge_w2,
            orig_adj_w2: self.orig_adj_w2.clone(),
            orig_bnd_w2: self.orig_bnd_w2.clone(),
            dirty_edges: AtomicU32::new(self.dirty_edges.load(Ordering::Relaxed)),
        }
    }
}

impl SparseMwpmGraph {
    /// Build a sparse matching graph from `(u, v, weight)` undirected edges (`v == BOUNDARY` or
    /// `u == BOUNDARY` marks a boundary edge).
    ///
    /// Parallel edges sharing the same unordered endpoint pair (or boundary vertex) keep the
    /// minimum weight (first input edge wins exact ties). Returned edge ids in
    /// [`Self::decode_edges`] refer to indices into `edges`.
    pub fn from_edges(n_nodes: usize, edges: &[(u32, u32, u32)]) -> Result<Self> {
        if n_nodes > MAX_TAGGED_ID {
            return Err(XtimError::InvalidArg("too many nodes for SparseMwpmGraph".into()));
        }
        // `<= 2^31 - 3` edges keeps every `u32` CSR offset (`<= 2 * #edges`) and edge id `< NONE`.
        if edges.len() > MAX_TAGGED_ID {
            return Err(XtimError::InvalidArg("too many edges for SparseMwpmGraph".into()));
        }
        let n = n_nodes as u32;
        let mut bnd_w2 = vec![NONE; n_nodes];
        let mut bnd_eid = vec![NONE; n_nodes];

        #[derive(Clone, Copy)]
        struct RawEdge {
            u: u32,
            v: u32,
            w2: u32,
            eid: u32,
        }
        let mut raw = Vec::with_capacity(edges.len());
        for (idx, &(u_in, v_in, w)) in edges.iter().enumerate() {
            if w > MAX_EDGE_WEIGHT {
                return Err(XtimError::InvalidArg(format!(
                    "edge {idx} weight {w} exceeds MAX_EDGE_WEIGHT ({MAX_EDGE_WEIGHT})"
                )));
            }
            let w2 = w * 2;
            let eid = idx as u32;
            if u_in == BOUNDARY && v_in == BOUNDARY {
                continue;
            }
            if u_in == BOUNDARY || v_in == BOUNDARY {
                let node = if u_in == BOUNDARY { v_in } else { u_in };
                if node >= n {
                    return Err(XtimError::InvalidArg(format!(
                        "boundary edge {idx} vertex {node} out of range ({n})"
                    )));
                }
                if w2 < bnd_w2[node as usize] {
                    bnd_w2[node as usize] = w2;
                    bnd_eid[node as usize] = eid;
                }
                continue;
            }
            if u_in >= n || v_in >= n {
                return Err(XtimError::InvalidArg(format!(
                    "edge {idx} ({u_in}, {v_in}) out of range ({n})"
                )));
            }
            if u_in == v_in {
                continue;
            }
            let (u, v) = if u_in < v_in { (u_in, v_in) } else { (v_in, u_in) };
            raw.push(RawEdge { u, v, w2, eid });
        }

        // Deduplicate parallel interior edges keeping minimum `(w2, eid)`.
        raw.sort_unstable_by_key(|e| (e.u, e.v, e.w2, e.eid));
        let mut dedup: Vec<RawEdge> = Vec::with_capacity(raw.len());
        for e in raw {
            if let Some(prev) = dedup.last() {
                if prev.u == e.u && prev.v == e.v {
                    continue;
                }
            }
            dedup.push(e);
        }

        let mut deg = vec![0u32; n_nodes];
        for e in &dedup {
            deg[e.u as usize] += 1;
            deg[e.v as usize] += 1;
        }
        let mut adj_off = vec![0u32; n_nodes + 1];
        for i in 0..n_nodes {
            adj_off[i + 1] = adj_off[i] + deg[i];
        }
        let m2 = adj_off[n_nodes] as usize;
        let mut adj_to = vec![0u32; m2];
        let mut adj_w2 = vec![0u32; m2];
        let mut adj_eid = vec![0u32; m2];
        let mut cur = adj_off[..n_nodes].to_vec();
        let mut min_edge_w2 = u32::MAX;
        let mut eid_slot = vec![(NONE, NONE); edges.len()];
        for u in 0..n_nodes {
            let be = bnd_eid[u];
            if be != NONE {
                eid_slot[be as usize] = (u as u32, BOUNDARY);
            }
        }
        for e in &dedup {
            if e.w2 < min_edge_w2 {
                min_edge_w2 = e.w2;
            }
            let pu = cur[e.u as usize] as usize;
            cur[e.u as usize] += 1;
            adj_to[pu] = e.v;
            adj_w2[pu] = e.w2;
            adj_eid[pu] = e.eid;

            let pv = cur[e.v as usize] as usize;
            cur[e.v as usize] += 1;
            adj_to[pv] = e.u;
            adj_w2[pv] = e.w2;
            adj_eid[pv] = e.eid;

            eid_slot[e.eid as usize] = (pu as u32, pv as u32);
        }
        // Multi-source Dijkstra from `BOUNDARY`: builds exact `O(1)` boundary distance / `O(path)`
        // parent tree and provides a consistent A* heuristic `|dB[u] - dB[dst]|` for interior paths.
        let mut bnd_dist_w2 = vec![u64::MAX; n_nodes];
        let mut bnd_parent = vec![NONE; n_nodes];
        let mut bnd_parent_eid = vec![NONE; n_nodes];
        let mut heap: MinHeap4<(u64, u32)> = MinHeap4::default();
        for u in 0..n_nodes {
            let bw = bnd_w2[u];
            if bw != NONE {
                let d0 = bw as u64;
                bnd_dist_w2[u] = d0;
                bnd_parent[u] = BOUNDARY;
                bnd_parent_eid[u] = bnd_eid[u];
                heap.push((d0, u as u32));
            }
        }
        while let Some((du, u)) = heap.pop() {
            if du > bnd_dist_w2[u as usize] {
                continue;
            }
            let lo = adj_off[u as usize] as usize;
            let hi = adj_off[u as usize + 1] as usize;
            for k in lo..hi {
                let nb = adj_to[k];
                let nd = du + adj_w2[k] as u64;
                if nd < bnd_dist_w2[nb as usize] {
                    bnd_dist_w2[nb as usize] = nd;
                    bnd_parent[nb as usize] = u;
                    bnd_parent_eid[nb as usize] = adj_eid[k];
                    heap.push((nd, nb));
                }
            }
        }

        let orig_adj_w2 = adj_w2.clone();
        let orig_bnd_w2 = bnd_w2.clone();
        Ok(Self {
            n_nodes: n,
            n_input_edges: edges.len() as u32,
            adj_off,
            adj_to,
            adj_w2: adj_w2.into_iter().map(AtomicU32::new).collect(),
            adj_eid,
            bnd_w2: bnd_w2.into_iter().map(AtomicU32::new).collect(),
            bnd_eid,
            eid_slot,
            bnd_dist_w2,
            bnd_parent,
            bnd_parent_eid,
            min_edge_w2,
            orig_adj_w2,
            orig_bnd_w2,
            dirty_edges: AtomicU32::new(0),
        })
    }

    #[inline(always)]
    fn has_live_edits(&self) -> bool {
        self.dirty_edges.load(Ordering::Relaxed) != 0
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.n_nodes as usize
    }

    #[inline]
    pub fn num_input_edges(&self) -> usize {
        self.n_input_edges as usize
    }

    /// Exact shortest-path weight from `node` to [`BOUNDARY`] (in caller integer weight units),
    /// or `None` if `node` is out of range or has no path to [`BOUNDARY`]. `O(1)` when no edge
    /// weights have been edited via [`set_edge`](Self::set_edge); falls back to live-weight
    /// Dijkstra when live edits are active.
    #[inline]
    pub fn dist_to_boundary(&self, node: u32) -> Option<u64> {
        if node >= self.n_nodes {
            return None;
        }
        if !self.has_live_edits() {
            let d2 = self.bnd_dist_w2[node as usize];
            return if d2 == u64::MAX { None } else { Some(d2 >> 1) };
        }
        let n = self.n_nodes as usize;
        let mut dist = vec![u64::MAX; n];
        let mut heap: MinHeap4<(u64, u32)> = MinHeap4::default();
        let mut best_bnd = u64::MAX;
        dist[node as usize] = 0;
        heap.push((0, node));
        while let Some((du, u)) = heap.pop() {
            if du >= best_bnd {
                break;
            }
            if du > dist[u as usize] {
                continue;
            }
            let bw = self.bnd_w2[u as usize].load(Ordering::Relaxed);
            if bw != u32::MAX {
                let cand = du + bw as u64;
                if cand < best_bnd {
                    best_bnd = cand;
                }
            }
            let lo = self.adj_off[u as usize] as usize;
            let hi = self.adj_off[u as usize + 1] as usize;
            for k in lo..hi {
                let nb = self.adj_to[k];
                let nd = du + self.adj_w2[k].load(Ordering::Relaxed) as u64;
                if nd < dist[nb as usize] && nd < best_bnd {
                    dist[nb as usize] = nd;
                    heap.push((nd, nb));
                }
            }
        }
        if best_bnd == u64::MAX { None } else { Some(best_bnd >> 1) }
    }

    /// Exact shortest-path weights from `src` to every vertex in `0..num_nodes()` (in caller
    /// integer weight units, `None` if unreachable via interior edges). Useful for precomputing
    /// distances from a fixed observable/virtual defect vertex once at setup.
    pub fn single_source_distances(&self, src: u32) -> Result<Vec<Option<u64>>> {
        if src >= self.n_nodes {
            return Err(XtimError::InvalidArg(format!(
                "source vertex {src} out of range ({})",
                self.n_nodes
            )));
        }
        let n = self.n_nodes as usize;
        let mut dist = vec![u64::MAX; n];
        let mut heap: MinHeap4<(u64, u32)> = MinHeap4::default();
        dist[src as usize] = 0;
        heap.push((0, src));
        while let Some((du, u)) = heap.pop() {
            if du > dist[u as usize] {
                continue;
            }
            let lo = self.adj_off[u as usize] as usize;
            let hi = self.adj_off[u as usize + 1] as usize;
            for k in lo..hi {
                let nb = self.adj_to[k];
                let nd = du + self.adj_w2[k].load(Ordering::Relaxed) as u64;
                if nd < dist[nb as usize] {
                    dist[nb as usize] = nd;
                    heap.push((nd, nb));
                }
            }
        }
        Ok(dist
            .into_iter()
            .map(|d2| if d2 == u64::MAX { None } else { Some(d2 >> 1) })
            .collect())
    }

    /// Exact shortest-path weight between `src` and `dst` if strictly `< max_w` (in caller integer
    /// weight units), returning `Ok(None)` if unreachable or distance `>= max_w`. Uses the
    /// precomputed boundary-distance A* heuristic with zero heap allocations after warmup.
    pub fn dist_between_bounded(
        &self,
        src: u32,
        dst: u32,
        max_w: u64,
        scratch: &mut SparseMwpmScratch,
    ) -> Result<Option<u64>> {
        if src >= self.n_nodes || dst >= self.n_nodes {
            return Err(XtimError::InvalidArg(format!(
                "vertex ({src}, {dst}) out of range ({})",
                self.n_nodes
            )));
        }
        // Every finite doubled path weight is bounded by `2 * MAX_EDGE_WEIGHT * n_nodes <= 4.3e18 < u64::MAX`,
        // so any `max_w >= u64::MAX / 2` cannot cap any finite path.
        let cap_w2 = if max_w >= (u64::MAX >> 1) {
            None
        } else {
            Some(max_w << 1)
        };
        Ok(self
            .shortest_path_between_opt(src, dst, cap_w2, scratch, None)
            .map(|w2| w2 >> 1))
    }

    /// Solve exact MWPM on `defects`, writing matched defect pairs `(u, v)` (`v == BOUNDARY` for a
    /// boundary match, `u < v` for interior pairs) into `out_pairs` and returning the exact total
    /// matched weight (in the caller's original integer weight units).
    pub fn decode_pairs(
        &self,
        defects: &[u32],
        scratch: &mut SparseMwpmScratch,
        out_pairs: &mut Vec<(u32, u32)>,
    ) -> Result<u64> {
        out_pairs.clear();
        if defects.is_empty() {
            scratch.last_dual_w2 = 0;
            return Ok(0);
        }
        if defects.len() == 1 {
            let d0 = defects[0];
            if d0 >= self.n_nodes {
                return Err(XtimError::InvalidArg(format!(
                    "defect {d0} out of range ({})",
                    self.n_nodes
                )));
            }
            let w2 = if self.has_live_edits() {
                self.shortest_path_to_boundary_local(d0, scratch, None)?
            } else {
                self.shortest_path_to_boundary(d0, None)?
            };
            out_pairs.push((d0, BOUNDARY));
            scratch.last_dual_w2 = w2 as i64;
            return Ok(w2 / 2);
        }
        match self.run_sparse_blossom(defects, None, None, scratch, out_pairs)? {
            BoundedMatch::Exact(w) => Ok(w),
            BoundedMatch::AtLeast(_) => unreachable!("unbounded run cannot early-exit"),
        }
    }

    /// Solve exact MWPM on `defects` with a strict upper bound `cap` (in caller integer weight
    /// units): returns [`BoundedMatch::Exact(w)`] with `w < cap` and populates `out_pairs`, OR
    /// early-exits via Edmonds–Johnson weak LP duality as soon as the live feasible dual objective
    /// reaches `>= 2 * cap`, returning [`BoundedMatch::AtLeast(lb)`] with `lb >= cap` and clearing
    /// `out_pairs`.
    ///
    /// Note: [`Self::verify_last_dual_certificate`] is valid only after `Exact(_)` (an `AtLeast(_)`
    /// early exit resets the flooder scratch). For unmatchable components, returns `AtLeast` if the
    /// live dual reaches `2 * cap` first (including `cap == 0`), or `Err` if search exhausts the
    /// component before reaching `cap`.
    pub fn decode_pairs_bounded(
        &self,
        defects: &[u32],
        cap: u64,
        scratch: &mut SparseMwpmScratch,
        out_pairs: &mut Vec<(u32, u32)>,
    ) -> Result<BoundedMatch> {
        out_pairs.clear();
        if defects.is_empty() {
            scratch.last_dual_w2 = 0;
            return Ok(if 0 < cap {
                BoundedMatch::Exact(0)
            } else {
                BoundedMatch::AtLeast(0)
            });
        }
        if defects.len() == 1 {
            let d0 = defects[0];
            if d0 >= self.n_nodes {
                return Err(XtimError::InvalidArg(format!(
                    "defect {d0} out of range ({})",
                    self.n_nodes
                )));
            }
            if cap == 0 {
                scratch.last_dual_w2 = 0;
                return Ok(BoundedMatch::AtLeast(0));
            }
            let w2 = if self.has_live_edits() {
                self.shortest_path_to_boundary_local(d0, scratch, None)?
            } else {
                self.shortest_path_to_boundary(d0, None)?
            };
            let w = w2 >> 1;
            if w < cap {
                out_pairs.push((d0, BOUNDARY));
                scratch.last_dual_w2 = w2 as i64;
                return Ok(BoundedMatch::Exact(w));
            }
            scratch.last_dual_w2 = 0;
            return Ok(BoundedMatch::AtLeast(w));
        }
        let cap_w2 = (cap as i128) * 2;
        self.run_sparse_blossom(defects, Some(cap_w2), None, scratch, out_pairs)
    }

    /// Solve exact MWPM on `defects` and reconstruct the exact shortest-path graph edge indices
    /// (referring to the `edges` slice passed to [`Self::from_edges`]) into `out_edges`, returning
    /// the exact total matched weight.
    pub fn decode_edges(
        &self,
        defects: &[u32],
        scratch: &mut SparseMwpmScratch,
        out_edges: &mut Vec<u32>,
    ) -> Result<u64> {
        out_edges.clear();
        if defects.is_empty() {
            scratch.last_dual_w2 = 0;
            return Ok(0);
        }
        if defects.len() == 1 {
            let d0 = defects[0];
            if d0 >= self.n_nodes {
                return Err(XtimError::InvalidArg(format!(
                    "defect {d0} out of range ({})",
                    self.n_nodes
                )));
            }
            let w2 = if self.has_live_edits() {
                self.shortest_path_to_boundary_local(d0, scratch, Some(out_edges))?
            } else {
                self.shortest_path_to_boundary(d0, Some(out_edges))?
            };
            scratch.last_dual_w2 = w2 as i64;
            return Ok(w2 / 2);
        }

        let mut pairs = std::mem::take(&mut scratch.pairs_tmp);
        let res = self.run_sparse_blossom(defects, None, None, scratch, &mut pairs);
        let matched_w = match res {
            Ok(BoundedMatch::Exact(w)) => w,
            Ok(BoundedMatch::AtLeast(_)) => unreachable!("unbounded run cannot early-exit"),
            Err(e) => {
                scratch.pairs_tmp = pairs;
                return Err(e);
            }
        };

        let mut primal_w2 = 0u64;
        let mut path_res = Ok(());
        let live = self.has_live_edits();
        for &(u, v) in &pairs {
            let step = if v == BOUNDARY {
                if live {
                    self.shortest_path_to_boundary_local(u, scratch, Some(out_edges))
                } else {
                    self.shortest_path_to_boundary(u, Some(out_edges))
                }
            } else if live {
                self.shortest_path_between_unguided(u, v, scratch, Some(out_edges))
            } else {
                self.shortest_path_between(u, v, scratch, Some(out_edges))
            };
            match step {
                Ok(w2) => primal_w2 += w2,
                Err(e) => {
                    path_res = Err(e);
                    break;
                }
            }
        }
        scratch.pairs_tmp = pairs;
        if let Err(e) = path_res {
            out_edges.clear();
            return Err(e);
        }

        debug_assert_eq!(
            primal_w2,
            matched_w * 2,
            "Sparse Blossom primal/dual mismatch: primal_w2={primal_w2} vs dual_w2={}",
            matched_w * 2
        );
        Ok(primal_w2 / 2)
    }

    /// Solve exact MWPM on `defects` with temporary per-shot edge weight overrides
    /// `(edge_id, new_weight)` applied in `O(overrides.len())` without rebuilding the CSR graph or
    /// recomputing the global boundary-distance table.
    ///
    /// Restores every original weight before returning (including on error). When multiple
    /// overrides touch the same `edge_id`, the last entry wins. Shadowed parallel edges or
    /// self-loops discarded during [`Self::from_edges`] cannot be overridden in place and return
    /// an error.
    pub fn decode_edges_with_overrides(
        &mut self,
        defects: &[u32],
        overrides: &[(u32, u32)],
        scratch: &mut SparseMwpmScratch,
        out_edges: &mut Vec<u32>,
    ) -> Result<u64> {
        self.decode_edges_with_overrides_mode(defects, overrides, PathMode::Guided, scratch, out_edges)
    }

    /// Like [`Self::decode_edges_with_overrides`], with an explicit [`PathMode`] controlling
    /// shortest-path reconstruction when `overrides` is empty.
    pub fn decode_edges_with_overrides_mode(
        &mut self,
        defects: &[u32],
        overrides: &[(u32, u32)],
        mode: PathMode,
        scratch: &mut SparseMwpmScratch,
        out_edges: &mut Vec<u32>,
    ) -> Result<u64> {
        if overrides.is_empty() && mode == PathMode::Guided {
            return self.decode_edges(defects, scratch, out_edges);
        }
        out_edges.clear();
        for &(eid, new_w) in overrides {
            if new_w > MAX_EDGE_WEIGHT {
                return Err(XtimError::InvalidArg(format!(
                    "override edge {eid} weight {new_w} exceeds MAX_EDGE_WEIGHT ({MAX_EDGE_WEIGHT})"
                )));
            }
            let Some(&(a, b)) = self.eid_slot.get(eid as usize) else {
                return Err(XtimError::InvalidArg(format!(
                    "override edge {eid} out of range ({})",
                    self.n_input_edges
                )));
            };
            if a == NONE && b == NONE {
                return Err(XtimError::InvalidArg(format!(
                    "override edge {eid} is shadowed or a self-loop"
                )));
            }
        }
        if defects.is_empty() {
            scratch.last_dual_w2 = 0;
            return Ok(0);
        }

        struct OverrideGuard<'a> {
            graph: &'a SparseMwpmGraph,
            saved: Vec<(u32, u32, u32)>,
        }
        impl Drop for OverrideGuard<'_> {
            fn drop(&mut self) {
                while let Some((a, b, old_w2)) = self.saved.pop() {
                    if b == BOUNDARY {
                        self.graph.bnd_w2[a as usize].store(old_w2, Ordering::Relaxed);
                    } else {
                        self.graph.adj_w2[a as usize].store(old_w2, Ordering::Relaxed);
                        self.graph.adj_w2[b as usize].store(old_w2, Ordering::Relaxed);
                    }
                }
            }
        }

        let mut saved = std::mem::take(&mut scratch.override_saved);
        saved.clear();
        let mut guard = OverrideGuard { graph: self, saved };
        for &(eid, new_w) in overrides {
            let (a, b) = self.eid_slot[eid as usize];
            let new_w2 = new_w * 2;
            if b == BOUNDARY {
                let old_w2 = self.bnd_w2[a as usize].load(Ordering::Relaxed);
                guard.saved.push((a, BOUNDARY, old_w2));
                self.bnd_w2[a as usize].store(new_w2, Ordering::Relaxed);
            } else {
                let old_w2 = self.adj_w2[a as usize].load(Ordering::Relaxed);
                guard.saved.push((a, b, old_w2));
                self.adj_w2[a as usize].store(new_w2, Ordering::Relaxed);
                self.adj_w2[b as usize].store(new_w2, Ordering::Relaxed);
            }
        }

        let res: Result<u64> = if defects.len() == 1 {
            let d0 = defects[0];
            if d0 >= self.n_nodes {
                Err(XtimError::InvalidArg(format!(
                    "defect {d0} out of range ({})",
                    self.n_nodes
                )))
            } else {
                self.shortest_path_to_boundary_local(d0, scratch, Some(out_edges))
                    .map(|w2| {
                        scratch.last_dual_w2 = w2 as i64;
                        w2 / 2
                    })
            }
        } else {
            let mut pairs = std::mem::take(&mut scratch.pairs_tmp);
            let sb = self.run_sparse_blossom(defects, None, None, scratch, &mut pairs);
            let out = match sb {
                Ok(BoundedMatch::Exact(matched_w)) => {
                    let mut primal_w2 = 0u64;
                    let mut path_res = Ok(());
                    for &(u, v) in &pairs {
                        let step = if v == BOUNDARY {
                            self.shortest_path_to_boundary_local(u, scratch, Some(out_edges))
                        } else {
                            self.shortest_path_between_unguided(u, v, scratch, Some(out_edges))
                        };
                        match step {
                            Ok(w2) => primal_w2 += w2,
                            Err(e) => {
                                path_res = Err(e);
                                break;
                            }
                        }
                    }
                    match path_res {
                        Ok(()) => {
                            debug_assert_eq!(
                                primal_w2,
                                matched_w * 2,
                                "Sparse Blossom override primal/dual mismatch: primal_w2={primal_w2} vs dual_w2={}",
                                matched_w * 2
                            );
                            Ok(primal_w2 / 2)
                        }
                        Err(e) => {
                            out_edges.clear();
                            Err(e)
                        }
                    }
                }
                Ok(BoundedMatch::AtLeast(_)) => unreachable!("unbounded run cannot early-exit"),
                Err(e) => Err(e),
            };
            scratch.pairs_tmp = pairs;
            out
        };

        // Restore weights and recycle `saved` buffer (Drop handles unwinding on panic too).
        while let Some((a, b, old_w2)) = guard.saved.pop() {
            if b == BOUNDARY {
                self.bnd_w2[a as usize].store(old_w2, Ordering::Relaxed);
            } else {
                self.adj_w2[a as usize].store(old_w2, Ordering::Relaxed);
                self.adj_w2[b as usize].store(old_w2, Ordering::Relaxed);
            }
        }
        scratch.override_saved = std::mem::take(&mut guard.saved);
        res
    }

    /// Match `defects` while logging cluster structure in `sc` (`touch_log`, `leaf_of`, `last_t`,
    /// and union-find components via [`SparseMwpmScratch::find`] / [`SparseMwpmScratch::join`]).
    ///
    /// `prep` is called once for each vertex the moment it is first claimed, before its incident
    /// edges are read, allowing live edge-weight updates via [`Self::set_edge`]. The log remains
    /// readable on `sc` until the next solver run on `sc`.
    pub fn run_logged(
        &self,
        defects: &[u32],
        prep: &dyn Prep,
        sc: &mut SparseMwpmScratch,
        out_pairs: &mut Vec<(u32, u32)>,
    ) -> Result<u64> {
        let r = self.run_sparse_blossom(defects, None, Some(prep), sc, out_pairs);
        sc.log_on = false;
        match r? {
            BoundedMatch::Exact(w) => Ok(w),
            BoundedMatch::AtLeast(_) => unreachable!("unbounded run cannot early-exit"),
        }
    }

    /// Append the edge ids of a shortest path for matched pair `(u, v)` (`v == BOUNDARY` for a
    /// boundary match) into `out`, returning the doubled path weight (`2 * w`).
    ///
    /// Uses local unguided Dijkstra against live edge weights (safe after [`Self::set_edge`]).
    pub fn pair_path(
        &self,
        u: u32,
        v: u32,
        sc: &mut SparseMwpmScratch,
        out: &mut Vec<u32>,
    ) -> Result<u64> {
        if u >= self.n_nodes || (v != BOUNDARY && v >= self.n_nodes) {
            return Err(XtimError::InvalidArg(format!(
                "pair_path: vertex ({u}, {v}) out of range ({})",
                self.n_nodes
            )));
        }
        if v == BOUNDARY {
            self.shortest_path_to_boundary_local(u, sc, Some(out))
        } else {
            self.shortest_path_between_unguided(u, v, sc, Some(out))
        }
    }

    /// Iterator over `(neighbour, doubled_weight)` for interior edges incident to vertex `u`.
    #[inline(always)]
    pub fn neighbours(&self, u: u32) -> impl Iterator<Item = (u32, u32)> + '_ {
        let r = self.adj_off[u as usize] as usize..self.adj_off[u as usize + 1] as usize;
        self.adj_to[r.clone()]
            .iter()
            .zip(&self.adj_w2[r])
            .map(|(&a, w)| (a, w.load(Ordering::Relaxed)))
    }

    /// Iterator over `(neighbour, doubled_weight, edge_id)` for interior edges incident to `u`.
    #[inline(always)]
    pub fn star(&self, u: u32) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
        let r = self.adj_off[u as usize] as usize..self.adj_off[u as usize + 1] as usize;
        self.adj_to[r.clone()]
            .iter()
            .zip(&self.adj_w2[r.clone()])
            .zip(&self.adj_eid[r])
            .map(|((&a, w), &e)| (a, w.load(Ordering::Relaxed), e))
    }

    /// `(doubled_weight, edge_id)` of the direct boundary edge at vertex `u`, if any.
    #[inline(always)]
    pub fn boundary_edge(&self, u: u32) -> Option<(u32, u32)> {
        let e = self.bnd_eid[u as usize];
        (e != NONE).then(|| (self.bnd_w2[u as usize].load(Ordering::Relaxed), e))
    }

    /// Iterator over all active edge ids incident to vertex `u` (direct boundary edge included).
    #[inline(always)]
    pub fn edges_at(&self, u: u32) -> impl Iterator<Item = u32> + '_ {
        let r = self.adj_off[u as usize] as usize..self.adj_off[u as usize + 1] as usize;
        self.adj_eid[r]
            .iter()
            .copied()
            .chain(Some(self.bnd_eid[u as usize]).filter(|&e| e != NONE))
    }

    /// Update the integer weight of active edge `eid` to `w` (`<= MAX_EDGE_WEIGHT`), returning
    /// its previous weight.
    ///
    /// Does not rebuild the static boundary-distance table; use with [`Self::run_logged`] /
    /// [`Self::pair_path`] or restore original weights before calling [`Self::decode_edges`].
    #[inline(always)]
    pub fn set_edge(&self, eid: u32, w: u32) -> u32 {
        assert!(
            w <= MAX_EDGE_WEIGHT,
            "edge {eid} weight {w} exceeds MAX_EDGE_WEIGHT ({MAX_EDGE_WEIGHT})"
        );
        let &(a, b) = self
            .eid_slot
            .get(eid as usize)
            .unwrap_or_else(|| panic!("edge id {eid} out of range ({})", self.eid_slot.len()));
        assert!(a != NONE, "cannot set weight of shadowed or self-loop edge {eid}");
        let w2 = 2 * w;
        if b == BOUNDARY {
            let old = self.bnd_w2[a as usize].load(Ordering::Relaxed);
            let orig = self.orig_bnd_w2[a as usize];
            if old == orig && w2 != orig {
                self.dirty_edges.fetch_add(1, Ordering::Relaxed);
            } else if old != orig && w2 == orig {
                self.dirty_edges.fetch_sub(1, Ordering::Relaxed);
            }
            self.bnd_w2[a as usize].store(w2, Ordering::Relaxed);
            old / 2
        } else {
            let old = self.adj_w2[a as usize].load(Ordering::Relaxed);
            let orig = self.orig_adj_w2[a as usize];
            if old == orig && w2 != orig {
                self.dirty_edges.fetch_add(1, Ordering::Relaxed);
            } else if old != orig && w2 == orig {
                self.dirty_edges.fetch_sub(1, Ordering::Relaxed);
            }
            self.adj_w2[a as usize].store(w2, Ordering::Relaxed);
            self.adj_w2[b as usize].store(w2, Ordering::Relaxed);
            old / 2
        }
    }

    /// Current integer weight of active edge `eid`.
    #[inline(always)]
    pub fn edge_w(&self, eid: u32) -> u32 {
        let &(a, b) = self
            .eid_slot
            .get(eid as usize)
            .unwrap_or_else(|| panic!("edge id {eid} out of range ({})", self.eid_slot.len()));
        assert!(a != NONE, "cannot read weight of shadowed or self-loop edge {eid}");
        let w2 = if b == BOUNDARY {
            self.bnd_w2[a as usize].load(Ordering::Relaxed)
        } else {
            self.adj_w2[a as usize].load(Ordering::Relaxed)
        };
        w2 / 2
    }

    /// Core exact Sparse Blossom dual-growth & alternating-forest solver using single-event-per-node
    /// scheduling (`node_next_time[u] <= t*(u)` invariant) and packed `u64` 4-ary heap events.
    ///
    /// When `cap_w2` is `Some(c)`, early-exits as soon as the live feasible dual objective
    /// `dual_base + dual_slope * t >= c` (by weak LP duality, no valid matching weighs `< c / 2`).
    fn run_sparse_blossom(
        &self,
        defects: &[u32],
        cap_w2: Option<i128>,
        prep: Option<&dyn Prep>,
        sc: &mut SparseMwpmScratch,
        out_pairs: &mut Vec<(u32, u32)>,
    ) -> Result<BoundedMatch> {
        sc.reset_flooder(self.n_nodes as usize);
        sc.log_on = prep.is_some();
        if sc.log_on {
            if sc.prep_seen.len() < self.n_nodes as usize {
                sc.prep_seen.resize(self.n_nodes as usize, 0);
            }
            sc.prep_tick = sc.prep_tick.wrapping_add(1);
            if sc.prep_tick == 0 {
                sc.prep_seen.fill(0);
                sc.prep_tick = 1;
            }
        }
        out_pairs.clear();

        // 1) Initialize one leaf `+1` region and one 1-node tree per defect at `time = 0`.
        for (di, &v) in defects.iter().enumerate() {
            if v >= self.n_nodes {
                sc.reset_flooder(self.n_nodes as usize);
                return Err(XtimError::InvalidArg(format!(
                    "defect {v} out of range ({})",
                    self.n_nodes
                )));
            }
            if sc.nodes[v as usize].region != NONE {
                sc.reset_flooder(self.n_nodes as usize);
                return Err(XtimError::InvalidArg(format!("duplicate defect vertex {v}")));
            }
            let rid = sc.alloc_region(false, 0, 1, di as u32);
            sc.regions[rid as usize].shell_area.push(v);
            sc.tree_roots.push(rid);
            sc.nodes[v as usize] = NodeState {
                region: rid,
                source: v,
                next_slot: NONE,
                arrived_radius: 0,
                next_time: i64::MAX,
            };
            sc.touched_nodes.push(v);
            if let Some(p) = prep {
                let tick = sc.prep_tick;
                if sc.prep_seen[v as usize] != tick {
                    sc.prep_seen[v as usize] = tick;
                    sc.touch_log.push((v, rid, 0));
                    p.prep(v, self);
                }
            }
        }

        // Check `t = 0` bound (e.g. `cap == 0`) only after validating all defect vertices.
        if let Some(cap) = cap_w2 {
            if sc.dual_base >= cap {
                let lb = (((sc.dual_base + 1) >> 1).min(u64::MAX as i128)) as u64;
                sc.reset_flooder(self.n_nodes as usize);
                return Ok(BoundedMatch::AtLeast(lb));
            }
        }

        // Schedule ONE earliest event per initial defect at `time = 0` (also tightens `+1` neighbors).
        for &v in defects {
            self.schedule_node_best(v, 0, sc);
        }

        // 2) Main chronological event loop. `sc.dual_slope` equals the exact count of active
        //    alternating trees: once it reaches 0, every defect is matched and remaining heap
        //    entries are guaranteed stale.
        let mut cur_time = 0i64;
        while sc.dual_slope > 0 {
            let Some(ev) = sc.heap.pop() else {
                break;
            };
            debug_assert!(ev.time >= cur_time, "non-monotone event time {} < {cur_time}", ev.time);
            cur_time = ev.time;
            if let Some(cap) = cap_w2 {
                let dual_now = sc.dual_base + (sc.dual_slope as i128) * (cur_time as i128);
                if dual_now >= cap {
                    let lb = (((dual_now + 1) >> 1).min(u64::MAX as i128)) as u64;
                    sc.reset_flooder(self.n_nodes as usize);
                    return Ok(BoundedMatch::AtLeast(lb));
                }
            }
            let id = ev.tag_id & ID_MASK;
            if (ev.tag_id & EV_SHRINK_BIT) == 0 {
                self.process_node_event(id, cur_time, prep, sc);
            } else {
                self.process_shrink_event(id, cur_time, sc);
            }
        }

        // 3) Verify every top-level active region is frozen & matched, sum exact duals, and expand.
        let mut dual_w2 = 0i64;
        let n_reg = sc.regions.len();
        for rid in 0..n_reg {
            let r = &sc.regions[rid];
            if !r.alive {
                continue;
            }
            if r.blossom_parent == NONE {
                if r.rate != 0 || r.matched_to == NONE {
                    sc.reset_flooder(self.n_nodes as usize);
                    return Err(XtimError::InvalidArg(
                        "unmatchable defect component (no path to boundary or partner)".into(),
                    ));
                }
                dual_w2 += r.base_radius;
            } else {
                debug_assert_eq!(r.rate, 0);
                dual_w2 += r.base_radius;
            }
        }
        debug_assert_eq!(sc.dual_slope, 0, "nonzero dual_slope after completion");
        debug_assert_eq!(
            sc.dual_base, dual_w2 as i128,
            "live dual_base {} drifted from exact sum {dual_w2}",
            sc.dual_base
        );
        debug_assert!(dual_w2 >= 0 && (dual_w2 & 1) == 0);

        if let Some(cap) = cap_w2 {
            if (dual_w2 as i128) >= cap {
                sc.reset_flooder(self.n_nodes as usize);
                return Ok(BoundedMatch::AtLeast((dual_w2 / 2) as u64));
            }
        }

        let mut stack = std::mem::take(&mut sc.expand_stack);
        stack.clear();
        for rid in 0..n_reg {
            let r = &sc.regions[rid];
            if !r.alive || r.blossom_parent != NONE {
                continue;
            }
            let mate = r.matched_to;
            let e = r.match_edge;
            if mate == BOUNDARY {
                debug_assert_eq!(e.loc_to, BOUNDARY);
                out_pairs.push((e.loc_from, BOUNDARY));
            } else if (rid as u32) < mate {
                out_pairs.push((e.loc_from.min(e.loc_to), e.loc_from.max(e.loc_to)));
                if sc.regions[mate as usize].is_blossom {
                    stack.push((mate, e.loc_to));
                }
            } else {
                continue;
            }
            if r.is_blossom {
                stack.push((rid as u32, e.loc_from));
            }
        }
        if !stack.is_empty() {
            let mut chain = std::mem::take(&mut sc.dfs_stack);
            expand_blossoms(sc, &mut stack, &mut chain, out_pairs);
            sc.dfs_stack = chain;
        }
        sc.expand_stack = stack;

        sc.last_dual_w2 = dual_w2;
        Ok(BoundedMatch::Exact((dual_w2 / 2) as u64))
    }

    /// Return `(top_region, cov_at_t, top_rate)` for graph node `u` at global time `t`.
    /// Fast-paths the 99% non-blossom case (`blossom_parent == NONE`) inline.
    #[inline(always)]
    fn node_state_at(u: u32, t: i64, sc: &SparseMwpmScratch) -> (u32, i64, i8) {
        let ns = &sc.nodes[u as usize];
        let r0 = ns.region;
        if r0 == NONE {
            return (NONE, 0, 0);
        }
        let reg0 = &sc.regions[r0 as usize];
        let p0 = reg0.blossom_parent;
        if p0 == NONE {
            return (r0, reg0.radius_at(t) - ns.arrived_radius, reg0.rate);
        }
        Self::node_state_nested(p0, reg0.base_radius - ns.arrived_radius, t, sc)
    }

    #[cold]
    #[inline(never)]
    fn node_state_nested(
        mut r: u32,
        mut acc: i64,
        t: i64,
        sc: &SparseMwpmScratch,
    ) -> (u32, i64, i8) {
        loop {
            let reg = &sc.regions[r as usize];
            let p = reg.blossom_parent;
            if p == NONE {
                return (r, acc + reg.radius_at(t), reg.rate);
            }
            debug_assert_eq!(reg.rate, 0);
            acc += reg.base_radius;
            r = p;
        }
    }

    /// Scan node `u`'s boundary + incident edges once to schedule its SINGLE earliest outgoing
    /// event (`EV_NODE(u)`), while simultaneously tightening any `+1` neighbor whose collision with
    /// `u` became earlier than its currently scheduled event.
    ///
    /// Works for BOTH `rate(u) == +1` (schedules `u` AND tightens `+1` neighbors) AND
    /// `rate(u) == 0` / unowned (`-1 -> 0` or `-1 -> NONE`, where `u` itself does not grow but
    /// `+1` neighbors of `u` can now collide with `u`!).
    #[inline]
    fn schedule_node_best(&self, u: u32, t: i64, sc: &mut SparseMwpmScratch) {
        let (ru, cu, rate_u) = Self::node_state_at(u, t, sc);
        let u_grows = ru != NONE && rate_u == 1;

        let mut best_t = i64::MAX;
        let mut best_slot = NONE;
        if u_grows {
            let bw2 = self.bnd_w2[u as usize].load(Ordering::Relaxed);
            if bw2 != NONE {
                let slack = (bw2 as i64) - cu;
                debug_assert!(slack >= 0, "dual infeasibility on boundary({u}): bw2={bw2}, cu={cu}");
                best_t = t + slack;
                best_slot = BOUNDARY;
            }
        }

        let lo = self.adj_off[u as usize] as usize;
        let hi = self.adj_off[u as usize + 1] as usize;
        for k in lo..hi {
            let nb = self.adj_to[k];
            let w2 = self.adj_w2[k].load(Ordering::Relaxed) as i64;
            let nb_reg = sc.nodes[nb as usize].region;
            if nb_reg == NONE {
                if u_grows {
                    let slack = w2 - cu;
                    debug_assert!(slack >= 0);
                    let th = t + slack;
                    if th < best_t {
                        best_t = th;
                        best_slot = k as u32;
                    }
                }
                continue;
            }
            let (rv, cv, rate_v) = Self::node_state_at(nb, t, sc);
            if ru == rv {
                continue;
            }
            let net = (rate_u as i64) + (rate_v as i64);
            if net <= 0 {
                continue;
            }
            let slack = w2 - cu - cv;
            debug_assert!(
                slack >= 0,
                "dual infeasibility on edge ({u}, {nb}): w2={w2}, cu={cu}, cv={cv}"
            );
            let dt = if net == 2 {
                debug_assert_eq!(slack & 1, 0, "odd slack {slack} between two +1 regions");
                slack >> 1
            } else {
                slack
            };
            let th = t + dt;
            if u_grows && th < best_t {
                best_t = th;
                best_slot = k as u32;
            }
            // Maintain invariant `node_next_time[nb] <= t*(nb)` for every `+1` neighbor `nb`!
            if rate_v == 1 && th < sc.nodes[nb as usize].next_time {
                sc.nodes[nb as usize].next_time = th;
                sc.nodes[nb as usize].next_slot = NONE;
                sc.heap.push(make_event(th, EV_NODE_BIT, nb));
            }
        }

        if u_grows {
            sc.nodes[u as usize].next_time = best_t;
            sc.nodes[u as usize].next_slot = best_slot;
            if best_t != i64::MAX {
                sc.heap.push(make_event(best_t, EV_NODE_BIT, u));
            }
        } else if ru != NONE {
            sc.nodes[u as usize].next_time = i64::MAX;
            sc.nodes[u as usize].next_slot = NONE;
        }
    }

    /// Reschedule outgoing events for every graph node belonging to `region` (including nested petals).
    fn reschedule_region_outgoing(&self, region: u32, t: i64, sc: &mut SparseMwpmScratch) {
        sc.dfs_stack.clear();
        sc.dfs_stack.push(region);
        while let Some(r) = sc.dfs_stack.pop() {
            let n_shell = sc.regions[r as usize].shell_area.len();
            for i in 0..n_shell {
                let u = sc.regions[r as usize].shell_area[i];
                self.schedule_node_best(u, t, sc);
            }
            if sc.regions[r as usize].is_blossom {
                let n_pet = sc.regions[r as usize].petals.len();
                for i in 0..n_pet {
                    let p = sc.regions[r as usize].petals[i];
                    sc.dfs_stack.push(p);
                }
            }
        }
    }

    /// Schedule the next `EV_SHRINK` event for a top-level shrinking (`rate == -1`) region `r`.
    #[inline]
    fn schedule_shrink(r: u32, t: i64, sc: &mut SparseMwpmScratch) {
        let reg = &sc.regions[r as usize];
        debug_assert_eq!(reg.blossom_parent, NONE);
        debug_assert_eq!(reg.rate, -1);
        let cur_r = reg.radius_at(t);
        let target_r = if reg.is_blossom {
            if let Some(&last_v) = reg.shell_area.last() {
                sc.nodes[last_v as usize].arrived_radius
            } else {
                0
            }
        } else if reg.shell_area.len() > 1 {
            let last_v = *reg.shell_area.last().unwrap();
            sc.nodes[last_v as usize].arrived_radius
        } else {
            0
        };
        let dt = cur_r - target_r;
        debug_assert!(dt >= 0, "shrink target {target_r} > cur_r {cur_r} on region {r}");
        sc.heap.push(make_event(t + dt, EV_SHRINK_BIT, r));
    }

    /// Update `r`'s growth rate from `old_rate` to `new_rate` continuously at time `t`, rescheduling
    /// outgoing events whenever `new_rate > old_rate` and scheduling shrink when `new_rate == -1`.
    #[inline]
    fn set_region_rate(&self, r: u32, new_rate: i8, t: i64, sc: &mut SparseMwpmScratch) {
        let old_rate = sc.set_rate_raw(r, new_rate, t);
        if new_rate == -1 {
            Self::schedule_shrink(r, t, sc);
        } else if new_rate > old_rate {
            self.reschedule_region_outgoing(r, t, sc);
        }
    }

    /// Process a popped `EV_NODE(u)` event at global time `t`.
    fn process_node_event(&self, u: u32, t: i64, prep: Option<&dyn Prep>, sc: &mut SparseMwpmScratch) {
        // 1-instruction stale-event filter!
        if sc.nodes[u as usize].next_time != t {
            return;
        }
        let (ru, cu, rate_u) = Self::node_state_at(u, t, sc);
        if ru == NONE || rate_u != 1 {
            sc.nodes[u as usize].next_time = i64::MAX;
            sc.nodes[u as usize].next_slot = NONE;
            return;
        }

        // Fast-path O(1) check on the cached `next_slot`!
        let cached = sc.nodes[u as usize].next_slot;
        if cached == BOUNDARY {
            let bw2 = self.bnd_w2[u as usize].load(Ordering::Relaxed);
            if bw2 != NONE && cu == bw2 as i64 {
                sc.nodes[u as usize].next_time = i64::MAX;
                sc.nodes[u as usize].next_slot = NONE;
                let edge = CompressedEdge {
                    loc_from: sc.nodes[u as usize].source,
                    loc_to: BOUNDARY,
                };
                self.handle_region_hit_boundary(ru, edge, t, sc);
                return;
            }
        } else if cached != NONE {
            let k = cached as usize;
            let v = self.adj_to[k];
            let w2 = self.adj_w2[k].load(Ordering::Relaxed) as i64;
            let (rv, cv, rate_v) = Self::node_state_at(v, t, sc);
            if ru != rv && (rate_u as i64) + (rate_v as i64) > 0 && cu + cv == w2 {
                self.fire_node_collision(u, ru, v, rv, t, prep, sc);
                // If `u` is still `+1` (e.g. claimed `v` or formed a blossom), schedule its next event.
                let (ru2, _, rate_u2) = Self::node_state_at(u, t, sc);
                if ru2 != NONE && rate_u2 == 1 {
                    self.schedule_node_best(u, t, sc);
                } else {
                    sc.nodes[u as usize].next_time = i64::MAX;
                    sc.nodes[u as usize].next_slot = NONE;
                }
                return;
            }
        }

        // Either `cached == NONE` (tightened by a neighbor) or the cached target was postponed/stale:
        // scan `u`'s outgoing edges once — if any target is tight right now (`slack == 0`), fire it
        // immediately; otherwise record and schedule the exact next earliest target!
        let mut best_t = i64::MAX;
        let mut best_slot = NONE;
        let bw2 = self.bnd_w2[u as usize].load(Ordering::Relaxed);
        if bw2 != NONE {
            let slack = (bw2 as i64) - cu;
            debug_assert!(slack >= 0);
            if slack == 0 {
                sc.nodes[u as usize].next_time = i64::MAX;
                sc.nodes[u as usize].next_slot = NONE;
                let edge = CompressedEdge {
                    loc_from: sc.nodes[u as usize].source,
                    loc_to: BOUNDARY,
                };
                self.handle_region_hit_boundary(ru, edge, t, sc);
                return;
            }
            best_t = t + slack;
            best_slot = BOUNDARY;
        }

        let lo = self.adj_off[u as usize] as usize;
        let hi = self.adj_off[u as usize + 1] as usize;
        for k in lo..hi {
            let v = self.adj_to[k];
            let w2 = self.adj_w2[k].load(Ordering::Relaxed) as i64;
            let (rv, cv, rate_v) = Self::node_state_at(v, t, sc);
            if ru == rv {
                continue;
            }
            let net = 1 + (rate_v as i64);
            if net <= 0 {
                continue;
            }
            let slack = w2 - cu - cv;
            debug_assert!(slack >= 0, "dual infeasibility ({u}, {v}): w2={w2}, cu={cu}, cv={cv}");
            if slack == 0 {
                self.fire_node_collision(u, ru, v, rv, t, prep, sc);
                let (ru2, _, rate_u2) = Self::node_state_at(u, t, sc);
                if ru2 != NONE && rate_u2 == 1 {
                    self.schedule_node_best(u, t, sc);
                } else {
                    sc.nodes[u as usize].next_time = i64::MAX;
                    sc.nodes[u as usize].next_slot = NONE;
                }
                return;
            }
            let dt = if net == 2 {
                debug_assert_eq!(slack & 1, 0);
                slack >> 1
            } else {
                slack
            };
            let th = t + dt;
            if th < best_t {
                best_t = th;
                best_slot = k as u32;
            }
        }

        sc.nodes[u as usize].next_time = best_t;
        sc.nodes[u as usize].next_slot = best_slot;
        if best_t != i64::MAX {
            sc.heap.push(make_event(best_t, EV_NODE_BIT, u));
        }
    }

    /// Execute a validated tight collision (`slack == 0`) from `+1` node `u` (`ru`) to `v` (`rv`).
    #[inline]
    fn fire_node_collision(
        &self,
        u: u32,
        ru: u32,
        v: u32,
        rv: u32,
        t: i64,
        prep: Option<&dyn Prep>,
        sc: &mut SparseMwpmScratch,
    ) {
        if rv == NONE {
            // `ru` (`+1`) claims unowned node `v`.
            let rad_u = sc.regions[ru as usize].radius_at(t);
            let src = sc.nodes[u as usize].source;
            sc.nodes[v as usize] = NodeState {
                region: ru,
                source: src,
                next_slot: NONE,
                arrived_radius: rad_u,
                next_time: i64::MAX,
            };
            sc.regions[ru as usize].shell_area.push(v);
            sc.touched_nodes.push(v);
            if let Some(p) = prep {
                let tick = sc.prep_tick;
                if sc.prep_seen[v as usize] != tick {
                    sc.prep_seen[v as usize] = tick;
                    sc.touch_log.push((v, ru, t));
                    p.prep(v, self);
                }
            }
            self.schedule_node_best(v, t, sc);
        } else {
            let edge = CompressedEdge {
                loc_from: sc.nodes[u as usize].source,
                loc_to: sc.nodes[v as usize].source,
            };
            self.handle_region_hit_region(ru, rv, edge, t, sc);
        }
    }

    fn process_shrink_event(&self, r: u32, t: i64, sc: &mut SparseMwpmScratch) {
        if !sc.regions[r as usize].alive
            || sc.regions[r as usize].blossom_parent != NONE
            || sc.regions[r as usize].rate != -1
        {
            return; // stale event
        }
        let cur_r = sc.regions[r as usize].radius_at(t);
        let min_shell = usize::from(!sc.regions[r as usize].is_blossom);

        // Release all exterior shell nodes whose arrival radius has been reached.
        let mut released_any = false;
        while sc.regions[r as usize].shell_area.len() > min_shell {
            let v = *sc.regions[r as usize].shell_area.last().unwrap();
            let arr = sc.nodes[v as usize].arrived_radius;
            if arr < cur_r {
                break;
            }
            debug_assert_eq!(arr, cur_r, "overshot shrink release on node {v}");
            sc.regions[r as usize].shell_area.pop();
            sc.nodes[v as usize].region = NONE;
            sc.nodes[v as usize].next_time = i64::MAX;
            sc.nodes[v as usize].next_slot = NONE;
            released_any = true;
            // Tighten any `+1` neighbor of `v` that can now flood into unowned `v`.
            self.schedule_node_best(v, t, sc);
        }

        if sc.regions[r as usize].shell_area.len() == min_shell && cur_r == 0 {
            if sc.regions[r as usize].is_blossom {
                self.handle_blossom_shatter(r, t, sc);
            } else {
                self.handle_zero_radius_leaf(r, t, sc);
            }
            return;
        }

        if released_any {
            Self::schedule_shrink(r, t, sc);
        }
    }

    // ========================================================================
    // Layer 2: Alternating Forest & Blossom Operations
    // ========================================================================

    fn collect_path_to_root(start: u32, sc: &SparseMwpmScratch, out: &mut Vec<u32>) {
        out.clear();
        let mut cur = start;
        while cur != NONE {
            out.push(cur);
            cur = sc.regions[cur as usize].parent;
        }
    }

    /// Dissolve alternating tree `tid`, freezing every node (`rate = 0`) and rescheduling nodes
    /// that transitioned `-1 -> 0`. Off-path pairs remain matched & frozen.
    fn dissolve_tree(&self, tid: u32, t: i64, sc: &mut SparseMwpmScratch) {
        let root = sc.tree_roots[tid as usize];
        debug_assert_ne!(root, NONE);
        sc.tree_roots[tid as usize] = NONE;

        // Fast path for the ~85% case of a 1-node tree!
        if sc.regions[root as usize].first_child == NONE {
            let reg = &mut sc.regions[root as usize];
            reg.tree_id = NONE;
            reg.parent = NONE;
            reg.next_sibling = NONE;
            reg.prev_sibling = NONE;
            self.set_region_rate(root, 0, t, sc);
            return;
        }

        sc.tree_nodes_buf.clear();
        sc.dfs_stack.clear();
        sc.dfs_stack.push(root);
        while let Some(u) = sc.dfs_stack.pop() {
            sc.tree_nodes_buf.push(u);
            let mut c = sc.regions[u as usize].first_child;
            while c != NONE {
                sc.dfs_stack.push(c);
                c = sc.regions[c as usize].next_sibling;
            }
        }
        let n_nodes = sc.tree_nodes_buf.len();
        for i in 0..n_nodes {
            let u = sc.tree_nodes_buf[i];
            let reg = &mut sc.regions[u as usize];
            reg.tree_id = NONE;
            reg.parent = NONE;
            reg.first_child = NONE;
            reg.next_sibling = NONE;
            reg.prev_sibling = NONE;
        }
        for i in 0..n_nodes {
            let u = sc.tree_nodes_buf[i];
            self.set_region_rate(u, 0, t, sc);
        }
    }

    fn flip_path_matching(
        path: &[u32],
        saved_edges: &[CompressedEdge],
        sc: &mut SparseMwpmScratch,
    ) {
        debug_assert_eq!(path.len() % 2, 1);
        let mut i = 1usize;
        while i + 1 < path.len() {
            let a = path[i];
            let b = path[i + 1];
            let e = saved_edges[i];
            sc.regions[a as usize].matched_to = b;
            sc.regions[a as usize].match_edge = e;
            sc.regions[b as usize].matched_to = a;
            sc.regions[b as usize].match_edge = e.reversed();
            i += 2;
        }
    }

    fn handle_region_hit_boundary(
        &self,
        r: u32,
        edge: CompressedEdge,
        t: i64,
        sc: &mut SparseMwpmScratch,
    ) {
        let tid = sc.regions[r as usize].tree_id;
        debug_assert_ne!(tid, NONE);
        debug_assert!(sc.regions[r as usize].is_outer);

        // Fast path when `r` is the root of its tree (common case!).
        if sc.regions[r as usize].parent == NONE {
            self.dissolve_tree(tid, t, sc);
            sc.regions[r as usize].matched_to = BOUNDARY;
            sc.regions[r as usize].match_edge = edge;
            return;
        }

        let mut path = std::mem::take(&mut sc.path_u);
        let mut edges = std::mem::take(&mut sc.path_u_edges);
        Self::collect_path_to_root(r, sc, &mut path);
        edges.clear();
        for &u in &path {
            edges.push(sc.regions[u as usize].parent_edge);
        }

        self.dissolve_tree(tid, t, sc);
        sc.regions[r as usize].matched_to = BOUNDARY;
        sc.regions[r as usize].match_edge = edge;
        Self::flip_path_matching(&path, &edges, sc);

        sc.path_u = path;
        sc.path_u_edges = edges;
    }

    fn handle_region_hit_region(
        &self,
        mut ru: u32,
        mut rv: u32,
        mut edge: CompressedEdge,
        t: i64,
        sc: &mut SparseMwpmScratch,
    ) {
        if sc.log_on {
            sc.join(ru, rv);
        }
        let mut tu = sc.regions[ru as usize].tree_id;
        let mut tv = sc.regions[rv as usize].tree_id;

        // Case 2A: one frozen (`NONE`) and one `+1` in a tree.
        if tu == NONE || tv == NONE {
            if tu == NONE {
                std::mem::swap(&mut ru, &mut rv);
                std::mem::swap(&mut tu, &mut tv);
                edge = edge.reversed();
            }
            debug_assert!(tu != NONE && tv == NONE);
            debug_assert!(sc.regions[ru as usize].is_outer);
            let mate = sc.regions[rv as usize].matched_to;
            debug_assert_ne!(mate, NONE);

            if mate == BOUNDARY {
                if sc.regions[ru as usize].parent == NONE {
                    self.dissolve_tree(tu, t, sc);
                    sc.regions[ru as usize].matched_to = rv;
                    sc.regions[ru as usize].match_edge = edge;
                    sc.regions[rv as usize].matched_to = ru;
                    sc.regions[rv as usize].match_edge = edge.reversed();
                    return;
                }
                let mut path = std::mem::take(&mut sc.path_u);
                let mut edges = std::mem::take(&mut sc.path_u_edges);
                Self::collect_path_to_root(ru, sc, &mut path);
                edges.clear();
                for &u in &path {
                    edges.push(sc.regions[u as usize].parent_edge);
                }

                self.dissolve_tree(tu, t, sc);
                sc.regions[ru as usize].matched_to = rv;
                sc.regions[ru as usize].match_edge = edge;
                sc.regions[rv as usize].matched_to = ru;
                sc.regions[rv as usize].match_edge = edge.reversed();
                Self::flip_path_matching(&path, &edges, sc);

                sc.path_u = path;
                sc.path_u_edges = edges;
            } else {
                // Grow tree `tu`: `rv` becomes `-1` child of `ru`, `mate` becomes `+1` child of `rv`.
                let m_edge_from_mate = sc.regions[mate as usize].match_edge;
                sc.regions[rv as usize].tree_id = tu;
                sc.regions[rv as usize].is_outer = false;
                sc.regions[rv as usize].parent = ru;
                sc.regions[rv as usize].parent_edge = edge.reversed();
                sc.attach_child(ru, rv);

                sc.regions[mate as usize].tree_id = tu;
                sc.regions[mate as usize].is_outer = true;
                sc.regions[mate as usize].parent = rv;
                sc.regions[mate as usize].parent_edge = m_edge_from_mate;
                sc.attach_child(rv, mate);

                self.set_region_rate(rv, -1, t, sc);
                self.set_region_rate(mate, 1, t, sc);
            }
            return;
        }

        // Case 2B: both `+1` in alternating trees.
        debug_assert!(sc.regions[ru as usize].is_outer && sc.regions[rv as usize].is_outer);
        if tu != tv {
            // Fast path when both `ru` and `rv` are roots (~85% of all augmentations!).
            if sc.regions[ru as usize].parent == NONE && sc.regions[rv as usize].parent == NONE {
                self.dissolve_tree(tu, t, sc);
                self.dissolve_tree(tv, t, sc);
                sc.regions[ru as usize].matched_to = rv;
                sc.regions[ru as usize].match_edge = edge;
                sc.regions[rv as usize].matched_to = ru;
                sc.regions[rv as usize].match_edge = edge.reversed();
                return;
            }

            let mut pu = std::mem::take(&mut sc.path_u);
            let mut eu = std::mem::take(&mut sc.path_u_edges);
            let mut pv = std::mem::take(&mut sc.path_v);
            let mut ev = std::mem::take(&mut sc.path_v_edges);

            Self::collect_path_to_root(ru, sc, &mut pu);
            eu.clear();
            for &u in &pu {
                eu.push(sc.regions[u as usize].parent_edge);
            }
            Self::collect_path_to_root(rv, sc, &mut pv);
            ev.clear();
            for &v in &pv {
                ev.push(sc.regions[v as usize].parent_edge);
            }

            self.dissolve_tree(tu, t, sc);
            self.dissolve_tree(tv, t, sc);

            sc.regions[ru as usize].matched_to = rv;
            sc.regions[ru as usize].match_edge = edge;
            sc.regions[rv as usize].matched_to = ru;
            sc.regions[rv as usize].match_edge = edge.reversed();
            Self::flip_path_matching(&pu, &eu, sc);
            Self::flip_path_matching(&pv, &ev, sc);

            sc.path_u = pu;
            sc.path_u_edges = eu;
            sc.path_v = pv;
            sc.path_v_edges = ev;
        } else {
            self.form_blossom(ru, rv, edge, t, sc);
        }
    }

    fn form_blossom(
        &self,
        ru: u32,
        rv: u32,
        closing_edge: CompressedEdge,
        t: i64,
        sc: &mut SparseMwpmScratch,
    ) {
        let tid = sc.regions[ru as usize].tree_id;
        debug_assert_eq!(tid, sc.regions[rv as usize].tree_id);

        let tick = sc.next_reg_tick();
        let mut a = ru;
        let mut b = rv;
        let lca = loop {
            if a != NONE {
                if sc.reg_vis[a as usize] == tick {
                    break a;
                }
                sc.reg_vis[a as usize] = tick;
                a = sc.regions[a as usize].parent;
            }
            if b != NONE {
                if sc.reg_vis[b as usize] == tick {
                    break b;
                }
                sc.reg_vis[b as usize] = tick;
                b = sc.regions[b as usize].parent;
            }
        };
        debug_assert!(sc.regions[lca as usize].is_outer);

        sc.path_u.clear();
        let mut cur = ru;
        while cur != lca {
            sc.path_u.push(cur);
            cur = sc.regions[cur as usize].parent;
        }
        sc.path_u.reverse();

        sc.path_v.clear();
        cur = rv;
        while cur != lca {
            sc.path_v.push(cur);
            cur = sc.regions[cur as usize].parent;
        }

        let lca_parent = sc.regions[lca as usize].parent;
        let lca_parent_edge = sc.regions[lca as usize].parent_edge;
        let lca_matched = sc.regions[lca as usize].matched_to;
        let lca_match_edge = sc.regions[lca as usize].match_edge;

        let z = sc.alloc_region(true, -t, 1, tid);
        if sc.log_on {
            sc.leaf_of[z as usize] = sc.leaf_of[lca as usize];
        }
        sc.regions[z as usize].is_outer = true;
        sc.regions[z as usize].parent = lca_parent;
        sc.regions[z as usize].parent_edge = lca_parent_edge;
        sc.regions[z as usize].matched_to = lca_matched;
        sc.regions[z as usize].match_edge = lca_match_edge;

        if lca_parent != NONE {
            sc.detach_child(lca_parent, lca);
            sc.attach_child(lca_parent, z);
            sc.regions[lca_parent as usize].matched_to = z;
            sc.regions[lca_parent as usize].match_edge = lca_match_edge.reversed();
        } else {
            sc.tree_roots[tid as usize] = z;
        }

        let mut petals = std::mem::take(&mut sc.regions[z as usize].petals);
        let mut petal_edges = std::mem::take(&mut sc.regions[z as usize].petal_edges);
        petals.clear();
        petal_edges.clear();

        petals.push(lca);
        for &p in &sc.path_u {
            petal_edges.push(sc.regions[p as usize].parent_edge.reversed());
            petals.push(p);
        }
        petal_edges.push(closing_edge);
        for &p in &sc.path_v {
            petals.push(p);
            petal_edges.push(sc.regions[p as usize].parent_edge);
        }
        debug_assert_eq!(petals.len(), petal_edges.len());
        debug_assert!(petals.len() >= 3 && petals.len() % 2 == 1);

        let cyc_tick = sc.next_reg_tick();
        for &p in &petals {
            sc.reg_vis[p as usize] = cyc_tick;
        }

        // Phase 1: reparent off-cycle tree children before clearing any sibling pointers.
        for &p in &petals {
            let mut c = sc.regions[p as usize].first_child;
            while c != NONE {
                let next = sc.regions[c as usize].next_sibling;
                if sc.reg_vis[c as usize] != cyc_tick {
                    sc.detach_child(p, c);
                    sc.regions[c as usize].parent = z;
                    sc.attach_child(z, c);
                }
                c = next;
            }
        }

        // Phase 2: freeze every petal inside `z`, clear its tree links, and record previously `-1` petals.
        sc.shrunk_petals_buf.clear();
        for &p in &petals {
            let old_rate = sc.set_rate_raw(p, 0, t);
            if old_rate == -1 {
                sc.shrunk_petals_buf.push(p);
            }
            let reg = &mut sc.regions[p as usize];
            reg.blossom_parent = z;
            reg.tree_id = NONE;
            reg.parent = NONE;
            reg.first_child = NONE;
            reg.next_sibling = NONE;
            reg.prev_sibling = NONE;
        }

        sc.regions[z as usize].petals = petals;
        sc.regions[z as usize].petal_edges = petal_edges;

        let n_sh = sc.shrunk_petals_buf.len();
        for i in 0..n_sh {
            let p = sc.shrunk_petals_buf[i];
            self.reschedule_region_outgoing(p, t, sc);
        }
    }

    fn handle_zero_radius_leaf(&self, b: u32, t: i64, sc: &mut SparseMwpmScratch) {
        let a = sc.regions[b as usize].parent;
        let c = sc.regions[b as usize].matched_to;
        debug_assert!(a != NONE && c != NONE);
        debug_assert!(sc.regions[a as usize].is_outer && sc.regions[c as usize].is_outer);
        debug_assert_eq!(sc.regions[c as usize].parent, b);

        let closing = CompressedEdge {
            loc_from: sc.regions[b as usize].match_edge.loc_to,
            loc_to: sc.regions[b as usize].parent_edge.loc_to,
        };
        self.form_blossom(c, a, closing, t, sc);
    }

    fn handle_blossom_shatter(&self, z: u32, t: i64, sc: &mut SparseMwpmScratch) {
        debug_assert!(sc.regions[z as usize].is_blossom);
        debug_assert!(sc.regions[z as usize].shell_area.is_empty());
        debug_assert_eq!(sc.regions[z as usize].radius_at(t), 0);
        debug_assert!(!sc.regions[z as usize].is_outer);

        let tid = sc.regions[z as usize].tree_id;
        let p_node = sc.regions[z as usize].parent;
        let p_edge = sc.regions[z as usize].parent_edge;
        let m_node = sc.regions[z as usize].matched_to;
        let m_edge = sc.regions[z as usize].match_edge;
        debug_assert!(tid != NONE && p_node != NONE && m_node != NONE);
        debug_assert_eq!(sc.regions[z as usize].first_child, m_node);
        debug_assert_eq!(sc.regions[m_node as usize].next_sibling, NONE);

        sc.detach_child(p_node, z);
        sc.detach_child(z, m_node);
        debug_assert_eq!(sc.regions[z as usize].rate, -1);
        debug_assert_eq!(sc.regions[z as usize].base_radius, t);
        sc.dual_base -= sc.regions[z as usize].base_radius as i128;
        sc.dual_slope -= sc.regions[z as usize].rate as i64;
        sc.regions[z as usize].alive = false;
        sc.regions[z as usize].tree_id = NONE;
        sc.regions[z as usize].rate = 0;

        let petals = std::mem::take(&mut sc.regions[z as usize].petals);
        let petal_edges = std::mem::take(&mut sc.regions[z as usize].petal_edges);
        let len = petals.len();
        debug_assert!(len >= 3 && len % 2 == 1);

        for &pet in &petals {
            sc.regions[pet as usize].blossom_parent = NONE;
            debug_assert_eq!(sc.regions[pet as usize].rate, 0);
            sc.set_rate_raw(pet, -1, t);
        }

        let entry_pet = sc.top_region_of_defect(p_edge.loc_from);
        let exit_pet = sc.top_region_of_defect(m_edge.loc_from);
        let entry_idx = petals.iter().position(|&x| x == entry_pet).expect("entry petal missing");
        let exit_idx = petals.iter().position(|&x| x == exit_pet).expect("exit petal missing");

        let fwd = (exit_idx + len - entry_idx) % len;
        let go_fwd = (fwd & 1) == 0;
        let path_steps = if go_fwd { fwd } else { len - fwd };
        debug_assert_eq!(path_steps & 1, 0);

        let step_next = |idx: usize, forward: bool| -> usize {
            if forward {
                (idx + 1) % len
            } else {
                (idx + len - 1) % len
            }
        };
        let edge_between = |idx: usize, forward: bool| -> CompressedEdge {
            if forward {
                petal_edges[idx]
            } else {
                let prev = (idx + len - 1) % len;
                petal_edges[prev].reversed()
            }
        };

        let v0 = petals[entry_idx];
        sc.regions[v0 as usize].tree_id = tid;
        sc.regions[v0 as usize].is_outer = false;
        sc.regions[v0 as usize].parent = p_node;
        sc.regions[v0 as usize].parent_edge = p_edge;
        sc.attach_child(p_node, v0);

        let mut cur_idx = entry_idx;
        let mut s = 0usize;
        while s < path_steps {
            let u = petals[cur_idx];
            let e_uv = edge_between(cur_idx, go_fwd);
            let next_idx = step_next(cur_idx, go_fwd);
            let v = petals[next_idx];
            let e_vw = edge_between(next_idx, go_fwd);
            let next2_idx = step_next(next_idx, go_fwd);
            let w = petals[next2_idx];

            sc.regions[u as usize].matched_to = v;
            sc.regions[u as usize].match_edge = e_uv;

            sc.regions[v as usize].tree_id = tid;
            sc.regions[v as usize].is_outer = true;
            sc.regions[v as usize].parent = u;
            sc.regions[v as usize].parent_edge = e_uv.reversed();
            sc.regions[v as usize].matched_to = u;
            sc.regions[v as usize].match_edge = e_uv.reversed();
            sc.attach_child(u, v);

            sc.regions[w as usize].tree_id = tid;
            sc.regions[w as usize].is_outer = false;
            sc.regions[w as usize].parent = v;
            sc.regions[w as usize].parent_edge = e_vw.reversed();
            sc.attach_child(v, w);

            cur_idx = next2_idx;
            s += 2;
        }
        debug_assert_eq!(cur_idx, exit_idx);

        let v_exit = petals[exit_idx];
        sc.regions[v_exit as usize].matched_to = m_node;
        sc.regions[v_exit as usize].match_edge = m_edge;
        sc.regions[m_node as usize].parent = v_exit;
        sc.regions[m_node as usize].parent_edge = m_edge.reversed();
        sc.regions[m_node as usize].matched_to = v_exit;
        sc.regions[m_node as usize].match_edge = m_edge.reversed();
        sc.attach_child(v_exit, m_node);

        cur_idx = entry_idx;
        for step in 0..=path_steps {
            let u = petals[cur_idx];
            if (step & 1) == 0 {
                Self::schedule_shrink(u, t, sc);
            } else {
                self.set_region_rate(u, 1, t, sc);
            }
            cur_idx = step_next(cur_idx, go_fwd);
        }

        let off_count = len - (path_steps + 1);
        debug_assert_eq!(off_count & 1, 0);
        let mut idx = step_next(exit_idx, go_fwd);
        let mut k = 0usize;
        while k < off_count {
            let a = petals[idx];
            let e_ab = edge_between(idx, go_fwd);
            let idx2 = step_next(idx, go_fwd);
            let b = petals[idx2];

            sc.regions[a as usize].tree_id = NONE;
            sc.regions[a as usize].parent = NONE;
            sc.regions[a as usize].matched_to = b;
            sc.regions[a as usize].match_edge = e_ab;

            sc.regions[b as usize].tree_id = NONE;
            sc.regions[b as usize].parent = NONE;
            sc.regions[b as usize].matched_to = a;
            sc.regions[b as usize].match_edge = e_ab.reversed();

            self.set_region_rate(a, 0, t, sc);
            self.set_region_rate(b, 0, t, sc);

            idx = step_next(idx2, go_fwd);
            k += 2;
        }
        debug_assert_eq!(idx, entry_idx);

        sc.regions[z as usize].petals = petals;
        sc.regions[z as usize].petal_edges = petal_edges;
    }

    // ========================================================================
    // Shortest-Path Edge Reconstruction (`O(path)` boundary tree + A* interior)
    // ========================================================================

    #[inline]
    fn shortest_path_to_boundary(
        &self,
        src: u32,
        out_edges: Option<&mut Vec<u32>>,
    ) -> Result<u64> {
        let d = self.bnd_dist_w2[src as usize];
        if d == u64::MAX {
            return Err(XtimError::InvalidArg(format!(
                "defect {src} has no path to boundary"
            )));
        }
        if let Some(out) = out_edges {
            let start = out.len();
            let mut cur = src;
            while cur != BOUNDARY {
                out.push(self.bnd_parent_eid[cur as usize]);
                cur = self.bnd_parent[cur as usize];
            }
            out[start..].reverse();
        }
        Ok(d)
    }

    fn shortest_path_between(
        &self,
        src: u32,
        dst: u32,
        sc: &mut SparseMwpmScratch,
        out_edges: Option<&mut Vec<u32>>,
    ) -> Result<u64> {
        self.shortest_path_between_opt(src, dst, None, sc, out_edges)
            .ok_or_else(|| {
                XtimError::InvalidArg(format!(
                    "no path between matched defects {src} and {dst}"
                ))
            })
    }

    /// Exact shortest path between `src` and `dst` in doubled units (`w2`), returning `None` if
    /// unreachable or if `cap_w2 = Some(c)` and the exact distance is `>= c`. Uses the precomputed
    /// boundary-distance metric as a consistent A* heuristic `h(u) = |dB[u] - dB[dst]|`.
    fn shortest_path_between_opt(
        &self,
        src: u32,
        dst: u32,
        cap_w2: Option<u64>,
        sc: &mut SparseMwpmScratch,
        out_edges: Option<&mut Vec<u32>>,
    ) -> Option<u64> {
        let limit = cap_w2.unwrap_or(u64::MAX);
        if src == dst {
            return if 0 < limit { Some(0) } else { None };
        }
        let d_src = self.bnd_dist_w2[src as usize];
        let d_dst = self.bnd_dist_w2[dst as usize];
        // Boundary reachability is a connected-component invariant on an undirected graph.
        if (d_src == u64::MAX) != (d_dst == u64::MAX) {
            return None;
        }
        let use_h = d_dst != u64::MAX;
        let h_src = if use_h { d_src.abs_diff(d_dst) } else { 0 };
        if h_src >= limit {
            return None;
        }

        let lo = self.adj_off[src as usize] as usize;
        let hi = self.adj_off[src as usize + 1] as usize;
        let mut direct_w2 = NONE;
        let mut direct_eid = NONE;
        let mut min_other_w2 = u32::MAX;
        for k in lo..hi {
            let nb = self.adj_to[k];
            let w2 = self.adj_w2[k].load(Ordering::Relaxed);
            if nb == dst {
                direct_w2 = w2;
                direct_eid = self.adj_eid[k];
            } else if w2 < min_other_w2 {
                min_other_w2 = w2;
            }
        }
        if direct_w2 != NONE
            && (direct_w2 as u64) <= (min_other_w2 as u64).saturating_add(self.min_edge_w2 as u64)
        {
            if (direct_w2 as u64) >= limit {
                return None;
            }
            if let Some(out) = out_edges {
                out.push(direct_eid);
            }
            return Some(direct_w2 as u64);
        }

        sc.ensure_dijk_len(self.n_nodes as usize);
        let tick = sc.next_dijk_tick();
        sc.dijk_heap.clear();
        sc.dijk_seen[src as usize] = tick;
        sc.dijk_dist[src as usize] = 0;
        sc.dijk_prev_node[src as usize] = NONE;
        sc.dijk_prev_eid[src as usize] = NONE;
        sc.dijk_heap.push((h_src, src));

        let mut best_dst = limit;
        let mut found_dst = false;
        if direct_w2 != NONE && (direct_w2 as u64) < best_dst {
            sc.dijk_seen[dst as usize] = tick;
            sc.dijk_dist[dst as usize] = direct_w2 as u64;
            sc.dijk_prev_node[dst as usize] = src;
            sc.dijk_prev_eid[dst as usize] = direct_eid;
            best_dst = direct_w2 as u64;
            found_dst = true;
        }

        while let Some((fu, u)) = sc.dijk_heap.pop() {
            if fu >= best_dst {
                break;
            }
            let gu = sc.dijk_dist[u as usize];
            let hu = if use_h {
                self.bnd_dist_w2[u as usize].abs_diff(d_dst)
            } else {
                0
            };
            if fu > gu.saturating_add(hu) {
                continue;
            }
            let lo = self.adj_off[u as usize] as usize;
            let hi = self.adj_off[u as usize + 1] as usize;
            for k in lo..hi {
                let nb = self.adj_to[k];
                let nd = gu + self.adj_w2[k].load(Ordering::Relaxed) as u64;
                let h_nb = if use_h {
                    let d_nb = self.bnd_dist_w2[nb as usize];
                    debug_assert_ne!(d_nb, u64::MAX);
                    d_nb.abs_diff(d_dst)
                } else {
                    0
                };
                let f_nb = nd.saturating_add(h_nb);
                if f_nb < best_dst
                    && (sc.dijk_seen[nb as usize] != tick || nd < sc.dijk_dist[nb as usize])
                {
                    sc.dijk_seen[nb as usize] = tick;
                    sc.dijk_dist[nb as usize] = nd;
                    sc.dijk_prev_node[nb as usize] = u;
                    sc.dijk_prev_eid[nb as usize] = self.adj_eid[k];
                    if nb == dst {
                        best_dst = nd;
                        found_dst = true;
                    } else {
                        sc.dijk_heap.push((f_nb, nb));
                    }
                }
            }
        }

        if !found_dst {
            return None;
        }
        if let Some(out) = out_edges {
            let mut cur = dst;
            while cur != src {
                out.push(sc.dijk_prev_eid[cur as usize]);
                cur = sc.dijk_prev_node[cur as usize];
            }
        }
        Some(best_dst)
    }

    /// Exact local Dijkstra from `src` to [`BOUNDARY`] using only live `(adj_w2, bnd_w2, bnd_eid)`
    /// (safe when edge weights are temporarily overridden without rebuilding `bnd_dist_w2`).
    fn shortest_path_to_boundary_local(
        &self,
        src: u32,
        sc: &mut SparseMwpmScratch,
        out_edges: Option<&mut Vec<u32>>,
    ) -> Result<u64> {
        // Exact O(deg) 1-hop direct-boundary fast path: safe under arbitrary non-negative overrides
        // (even 0-weight overrides elsewhere), since any >=2-hop path leaves `src` via a neighbor
        // edge of weight >= `min_out`.
        let direct_bw2 = self.bnd_w2[src as usize].load(Ordering::Relaxed);
        if direct_bw2 != NONE {
            let lo = self.adj_off[src as usize] as usize;
            let hi = self.adj_off[src as usize + 1] as usize;
            let mut min_out = u32::MAX;
            for k in lo..hi {
                let w2 = self.adj_w2[k].load(Ordering::Relaxed);
                if w2 < min_out {
                    min_out = w2;
                }
            }
            if direct_bw2 <= min_out {
                if let Some(out) = out_edges {
                    out.push(self.bnd_eid[src as usize]);
                }
                return Ok(direct_bw2 as u64);
            }
        }
        sc.ensure_dijk_len(self.n_nodes as usize);
        let tick = sc.next_dijk_tick();
        sc.dijk_heap.clear();
        sc.dijk_seen[src as usize] = tick;
        sc.dijk_dist[src as usize] = 0;
        sc.dijk_prev_node[src as usize] = NONE;
        sc.dijk_prev_eid[src as usize] = NONE;
        sc.dijk_heap.push((0, src));

        let mut best_bnd = u64::MAX;
        let mut best_node = NONE;
        let mut best_eid = NONE;

        while let Some((du, u)) = sc.dijk_heap.pop() {
            if du >= best_bnd {
                break;
            }
            if du > sc.dijk_dist[u as usize] {
                continue;
            }
            let bw2 = self.bnd_w2[u as usize].load(Ordering::Relaxed);
            if bw2 != NONE {
                let cand = du.saturating_add(bw2 as u64);
                if cand < best_bnd {
                    best_bnd = cand;
                    best_node = u;
                    best_eid = self.bnd_eid[u as usize];
                }
            }
            let lo = self.adj_off[u as usize] as usize;
            let hi = self.adj_off[u as usize + 1] as usize;
            for k in lo..hi {
                let nb = self.adj_to[k];
                let nd = du.saturating_add(self.adj_w2[k].load(Ordering::Relaxed) as u64);
                if nd < best_bnd
                    && (sc.dijk_seen[nb as usize] != tick || nd < sc.dijk_dist[nb as usize])
                {
                    sc.dijk_seen[nb as usize] = tick;
                    sc.dijk_dist[nb as usize] = nd;
                    sc.dijk_prev_node[nb as usize] = u;
                    sc.dijk_prev_eid[nb as usize] = self.adj_eid[k];
                    sc.dijk_heap.push((nd, nb));
                }
            }
        }

        if best_node == NONE {
            return Err(XtimError::InvalidArg(format!(
                "defect {src} has no path to boundary"
            )));
        }
        if let Some(out) = out_edges {
            let start = out.len();
            out.push(best_eid);
            let mut cur = best_node;
            while cur != src {
                out.push(sc.dijk_prev_eid[cur as usize]);
                cur = sc.dijk_prev_node[cur as usize];
            }
            out[start..].reverse();
        }
        Ok(best_bnd)
    }

    /// Exact local Dijkstra from `src` to `dst` using only live `adj_w2` (no A* heuristic or
    /// `min_edge_w2` shortcut; safe under temporary edge-weight overrides).
    fn shortest_path_between_unguided(
        &self,
        src: u32,
        dst: u32,
        sc: &mut SparseMwpmScratch,
        out_edges: Option<&mut Vec<u32>>,
    ) -> Result<u64> {
        if src == dst {
            return Ok(0);
        }
        // Exact O(deg) 1-hop fast path safe under arbitrary non-negative edge overrides (even 0):
        // any >= 2-hop path from `src` to `dst` uses a non-(src,dst) edge out of `src` (>= min_s)
        // AND a distinct non-(src,dst) edge into `dst` (>= min_d), so its total weight >= min_s + min_d.
        let lo_s = self.adj_off[src as usize] as usize;
        let hi_s = self.adj_off[src as usize + 1] as usize;
        let mut direct_w2 = NONE;
        let mut direct_eid = NONE;
        let mut min_other_s = u32::MAX;
        for k in lo_s..hi_s {
            let nb = self.adj_to[k];
            let w2 = self.adj_w2[k].load(Ordering::Relaxed);
            if nb == dst {
                if w2 < direct_w2 {
                    direct_w2 = w2;
                    direct_eid = self.adj_eid[k];
                }
            } else if w2 < min_other_s {
                min_other_s = w2;
            }
        }
        if direct_w2 != NONE {
            let lo_d = self.adj_off[dst as usize] as usize;
            let hi_d = self.adj_off[dst as usize + 1] as usize;
            let mut min_other_d = u32::MAX;
            for k in lo_d..hi_d {
                if self.adj_to[k] != src {
                    let w2 = self.adj_w2[k].load(Ordering::Relaxed);
                    if w2 < min_other_d {
                        min_other_d = w2;
                    }
                }
            }
            if (direct_w2 as u64) <= (min_other_s as u64).saturating_add(min_other_d as u64) {
                if let Some(out) = out_edges {
                    out.push(direct_eid);
                }
                return Ok(direct_w2 as u64);
            }
        }
        sc.ensure_dijk_len(self.n_nodes as usize);
        let tick = sc.next_dijk_tick();
        sc.dijk_heap.clear();
        sc.dijk_seen[src as usize] = tick;
        sc.dijk_dist[src as usize] = 0;
        sc.dijk_prev_node[src as usize] = NONE;
        sc.dijk_prev_eid[src as usize] = NONE;
        sc.dijk_heap.push((0, src));

        let mut best_dst = u64::MAX;
        let mut found_dst = false;

        while let Some((du, u)) = sc.dijk_heap.pop() {
            if du >= best_dst {
                break;
            }
            if du > sc.dijk_dist[u as usize] {
                continue;
            }
            let lo = self.adj_off[u as usize] as usize;
            let hi = self.adj_off[u as usize + 1] as usize;
            for k in lo..hi {
                let nb = self.adj_to[k];
                let nd = du.saturating_add(self.adj_w2[k].load(Ordering::Relaxed) as u64);
                if nd < best_dst
                    && (sc.dijk_seen[nb as usize] != tick || nd < sc.dijk_dist[nb as usize])
                {
                    sc.dijk_seen[nb as usize] = tick;
                    sc.dijk_dist[nb as usize] = nd;
                    sc.dijk_prev_node[nb as usize] = u;
                    sc.dijk_prev_eid[nb as usize] = self.adj_eid[k];
                    if nb == dst {
                        best_dst = nd;
                        found_dst = true;
                    } else {
                        sc.dijk_heap.push((nd, nb));
                    }
                }
            }
        }

        if !found_dst {
            return Err(XtimError::InvalidArg(format!(
                "no path between matched defects {src} and {dst}"
            )));
        }
        if let Some(out) = out_edges {
            let mut cur = dst;
            while cur != src {
                out.push(sc.dijk_prev_eid[cur as usize]);
                cur = sc.dijk_prev_node[cur as usize];
            }
        }
        Ok(best_dst)
    }

    /// Assert an independent LP optimality certificate on the dual solution left in `scratch` by
    /// the most recent [`Self::decode_pairs`], [`Self::decode_edges`], or
    /// [`Self::decode_pairs_bounded`] (only when it returned [`BoundedMatch::Exact`]) call on
    /// `defects`.
    ///
    /// Certificate (Edmonds–Johnson `T`-join LP, `T = defects`, boundary = free vertex): every
    /// region `R` of radius `y_R` is decomposed into layers `s in (0, y_R]`, each a `T`-odd node set
    /// `S_R(s) = {nodes of R's sub-petals} ∪ {x owned by R : arrived(x) < s}` with dual density `ds`.
    /// This function checks that
    /// - the region family is structurally sound (every defect owns its leaf; every blossom has an
    ///   odd number `>= 3` of live petals; shells and node ownership agree), so every layer is `T`-odd;
    /// - every dual is non-negative (`y_R >= 0`, `0 <= arrived(x) <= y_owner(x)`);
    /// - EVERY graph edge `(u, v)` — including edges between sub-petals inside a surviving blossom,
    ///   and edges inside a single region's shell — is crossed by total layer dual `<= w2(u, v)`
    ///   (exact crossing computed at the lowest common blossom ancestor), and every boundary edge
    ///   by `<= bw2(u)`;
    /// - the dual objective `sum_R y_R` equals `2 * matched_weight`.
    ///
    /// By weak LP duality no `T`-join (hence no defect matching) weighs less than `matched_weight`,
    /// so any primal solution achieving `matched_weight` is a certified minimum-weight matching.
    pub fn verify_last_dual_certificate(
        &self,
        defects: &[u32],
        sc: &SparseMwpmScratch,
        matched_weight: u64,
    ) {
        if defects.len() <= 1 {
            assert_eq!(matched_weight as i64 * 2, sc.last_dual_w2);
            return;
        }
        let m = defects.len();
        let n_reg = sc.regions.len();
        assert!(n_reg >= m, "fewer regions ({n_reg}) than defects ({m})");

        // 1) Structural soundness + non-negative duals + dual objective. `petal_of` checks that the
        //    blossom petal lists and `blossom_parent` pointers are an exact bijection (no duplicate or
        //    unlisted petal), so every blossom holds an odd number of disjoint `T`-odd sub-regions.
        let mut petal_of = vec![NONE; n_reg];
        for (rid, r) in sc.regions.iter().enumerate() {
            if r.alive && r.is_blossom {
                for &p in &r.petals {
                    assert_eq!(petal_of[p as usize], NONE, "region {p} listed as a petal twice");
                    petal_of[p as usize] = rid as u32;
                }
            }
        }
        let mut dual_w2 = 0i64;
        let mut n_owned = 0usize;
        for (rid, r) in sc.regions.iter().enumerate() {
            if !r.alive {
                continue;
            }
            assert_eq!(r.rate, 0, "region {rid} not frozen at end");
            assert!(r.base_radius >= 0, "region {rid} has negative radius {}", r.base_radius);
            assert_eq!(r.is_blossom, rid >= m, "region {rid} leaf/blossom kind mismatch");
            if r.is_blossom {
                assert!(
                    r.petals.len() >= 3 && r.petals.len() % 2 == 1,
                    "blossom {rid} has {} petals",
                    r.petals.len()
                );
                for &p in &r.petals {
                    let pr = &sc.regions[p as usize];
                    assert!(pr.alive && pr.blossom_parent == rid as u32, "bad petal {p} of {rid}");
                }
            } else {
                let d = defects[rid];
                assert_eq!(r.shell_area.first(), Some(&d), "leaf {rid} lost its defect {d}");
            }
            assert_eq!(petal_of[rid], r.blossom_parent, "region {rid} petal/parent mismatch");
            for &x in &r.shell_area {
                let ns = &sc.nodes[x as usize];
                assert_eq!(ns.region, rid as u32, "shell node {x} not owned by region {rid}");
                assert!(
                    ns.arrived_radius >= 0 && ns.arrived_radius <= r.base_radius,
                    "node {x} arrival {} outside [0, {}] of region {rid}",
                    ns.arrived_radius,
                    r.base_radius
                );
            }
            n_owned += r.shell_area.len();
            dual_w2 += r.base_radius;
        }
        for (di, &d) in defects.iter().enumerate() {
            let ns = &sc.nodes[d as usize];
            assert!(ns.region == di as u32 && ns.arrived_radius == 0, "defect {d} not owned by leaf {di}");
        }
        assert_eq!(
            (0..self.n_nodes).filter(|&u| sc.nodes[u as usize].region != NONE).count(),
            n_owned,
            "graph nodes owned by dead regions"
        );
        assert_eq!(
            2 * matched_weight as i64,
            dual_w2,
            "nonzero duality gap: 2*primal={} vs dual={dual_w2}",
            2 * matched_weight
        );

        // 2) Per-region blossom depth and summed radius of strict blossom ancestors (children have
        //    smaller ids than their blossom parents, so a reverse sweep sees parents first).
        let mut depth = vec![0u32; n_reg];
        let mut above = vec![0i64; n_reg];
        for rid in (0..n_reg).rev() {
            let p = sc.regions[rid].blossom_parent;
            if sc.regions[rid].alive && p != NONE {
                assert!((p as usize) > rid, "blossom parent {p} allocated before child {rid}");
                depth[rid] = depth[p as usize] + 1;
                above[rid] = above[p as usize] + sc.regions[p as usize].base_radius;
            }
        }
        // Total layer dual of all regions containing node `x` (owned by `o`; `NONE` = unowned).
        let cov = |x: u32, o: u32| -> i64 {
            if o == NONE {
                0
            } else {
                sc.regions[o as usize].base_radius - sc.nodes[x as usize].arrived_radius
                    + above[o as usize]
            }
        };
        // Exact total layer dual crossing graph edge `(u, v)`.
        let crossing = |u: u32, v: u32| -> i64 {
            let (ou, ov) = (sc.nodes[u as usize].region, sc.nodes[v as usize].region);
            if ou == NONE || ov == NONE {
                return cov(u, ou) + cov(v, ov);
            }
            let (mut a, mut b) = (ou, ov);
            while depth[a as usize] > depth[b as usize] {
                a = sc.regions[a as usize].blossom_parent;
            }
            while depth[b as usize] > depth[a as usize] {
                b = sc.regions[b as usize].blossom_parent;
            }
            while a != b && a != NONE {
                a = sc.regions[a as usize].blossom_parent;
                b = sc.regions[b as usize].blossom_parent;
            }
            if a == NONE {
                return cov(u, ou) + cov(v, ov);
            }
            // Lowest common region `a`: only layers of `a` and of regions strictly below it separate.
            let lvl = sc.regions[a as usize].base_radius + above[a as usize];
            let side = |x: u32, o: u32| -> (i64, i64) {
                if o == a {
                    (0, sc.nodes[x as usize].arrived_radius)
                } else {
                    (cov(x, o) - lvl, 0)
                }
            };
            let (bu, au) = side(u, ou);
            let (bv, av) = side(v, ov);
            bu + bv + (au - av).abs()
        };

        // 3) Dual feasibility of EVERY boundary and interior graph edge.
        for u in 0..self.n_nodes {
            let bw2 = self.bnd_w2[u as usize].load(Ordering::Relaxed);
            if bw2 != NONE {
                let c = cov(u, sc.nodes[u as usize].region);
                assert!(c <= bw2 as i64, "boundary dual violation at {u}: cov={c} > bw2={bw2}");
            }
            let lo = self.adj_off[u as usize] as usize;
            let hi = self.adj_off[u as usize + 1] as usize;
            for k in lo..hi {
                let v = self.adj_to[k];
                if u < v {
                    let c = crossing(u, v);
                    let w2 = self.adj_w2[k].load(Ordering::Relaxed) as i64;
                    assert!(c <= w2, "edge ({u}, {v}) dual violation: crossing={c} > w2={w2}");
                }
            }
        }
    }
}

/// Expand every matched blossom on `stack` (`(blossom, entry defect)`) into the internal defect
/// pairs of its petal cycle. Iterative (no recursion-depth limit on deeply nested blossoms) and
/// `O(total regions)`: each `(top, loc)` walks the chain of regions containing `loc` once and
/// expands every blossom on that chain around its entry petal.
fn expand_blossoms(
    sc: &SparseMwpmScratch,
    stack: &mut Vec<(u32, u32)>,
    chain: &mut Vec<u32>,
    out_pairs: &mut Vec<(u32, u32)>,
) {
    while let Some((top, loc)) = stack.pop() {
        chain.clear();
        let mut c = sc.nodes[loc as usize].region;
        while c != top {
            chain.push(c);
            c = sc.regions[c as usize].blossom_parent;
            debug_assert_ne!(c, NONE, "entry defect {loc} not inside blossom {top}");
        }
        let mut b = top;
        for &pet in chain.iter().rev() {
            let reg = &sc.regions[b as usize];
            let (petals, edges) = (&reg.petals, &reg.petal_edges);
            let len = petals.len();
            let idx = petals.iter().position(|&x| x == pet).expect("entry petal not in blossom");
            let mut step = 1usize;
            while step < len {
                let i = (idx + step) % len;
                let j = (idx + step + 1) % len;
                let e = edges[i];
                out_pairs.push((e.loc_from.min(e.loc_to), e.loc_from.max(e.loc_to)));
                if sc.regions[petals[i] as usize].is_blossom {
                    stack.push((petals[i], e.loc_from));
                }
                if sc.regions[petals[j] as usize].is_blossom {
                    stack.push((petals[j], e.loc_to));
                }
                step += 2;
            }
            b = pet;
        }
    }
}

// ============================================================================
// Internal Scratch & State Types
// ============================================================================

#[derive(Clone, Copy, Debug, Default)]
struct CompressedEdge {
    loc_from: u32,
    loc_to: u32,
}

impl CompressedEdge {
    #[inline(always)]
    fn reversed(self) -> Self {
        Self {
            loc_from: self.loc_to,
            loc_to: self.loc_from,
        }
    }
}

/// 32-byte per-node state (2 nodes per cache line; reset ONLY for `touched_nodes`).
#[derive(Clone, Copy, Debug)]
struct NodeState {
    region: u32,
    source: u32,
    next_slot: u32,
    arrived_radius: i64,
    next_time: i64,
}

impl Default for NodeState {
    fn default() -> Self {
        Self {
            region: NONE,
            source: NONE,
            next_slot: NONE,
            arrived_radius: 0,
            next_time: i64::MAX,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct Region {
    alive: bool,
    is_blossom: bool,
    is_outer: bool,
    rate: i8,
    base_radius: i64,
    blossom_parent: u32,
    tree_id: u32,
    parent: u32,
    parent_edge: CompressedEdge,
    matched_to: u32,
    match_edge: CompressedEdge,
    first_child: u32,
    next_sibling: u32,
    prev_sibling: u32,
    shell_area: Vec<u32>,
    petals: Vec<u32>,
    petal_edges: Vec<CompressedEdge>,
}

impl Region {
    #[inline(always)]
    fn radius_at(&self, t: i64) -> i64 {
        self.base_radius + (self.rate as i64) * t
    }
}

/// Reusable zero-allocation scratch workspace for [`SparseMwpmGraph`].
#[derive(Clone, Debug, Default)]
pub struct SparseMwpmScratch {
    nodes: Vec<NodeState>,
    touched_nodes: Vec<u32>,
    regions: Vec<Region>,
    region_pool: Vec<Region>,
    tree_roots: Vec<u32>,
    heap: MinHeap4<QueuedEvent>,
    reg_vis: Vec<u32>,
    reg_tick: u32,
    path_u: Vec<u32>,
    path_u_edges: Vec<CompressedEdge>,
    path_v: Vec<u32>,
    path_v_edges: Vec<CompressedEdge>,
    dfs_stack: Vec<u32>,
    tree_nodes_buf: Vec<u32>,
    shrunk_petals_buf: Vec<u32>,
    expand_stack: Vec<(u32, u32)>,
    pairs_tmp: Vec<(u32, u32)>,
    dijk_seen: Vec<u32>,
    dijk_tick: u32,
    dijk_dist: Vec<u64>,
    dijk_prev_node: Vec<u32>,
    dijk_prev_eid: Vec<u32>,
    dijk_heap: MinHeap4<(u64, u32)>,
    override_saved: Vec<(u32, u32, u32)>,
    dual_base: i128,
    dual_slope: i64,
    last_dual_w2: i64,
    /// Cluster-logging flag active during [`SparseMwpmGraph::run_logged`].
    log_on: bool,
    prep_seen: Vec<u32>,
    prep_tick: u32,
    /// `(node, claiming_region, time)` in the order nodes were first claimed during `run_logged`.
    pub touch_log: Vec<(u32, u32, i64)>,
    /// Region id -> defect index (in the input `defects` slice) of its component.
    pub leaf_of: Vec<u32>,
    uf: Vec<u32>,
    /// Defect index -> latest time any region with that `leaf_of` changed its dual growth rate.
    pub last_t: Vec<i64>,
}

impl SparseMwpmScratch {
    /// Representative of defect component `a` in the cluster union-find from the last `run_logged`.
    #[inline]
    pub fn find(&mut self, mut a: u32) -> u32 {
        while self.uf[a as usize] != a {
            self.uf[a as usize] = self.uf[self.uf[a as usize] as usize];
            a = self.uf[a as usize];
        }
        a
    }

    /// Merge the components of regions `ra` and `rb` in the cluster union-find.
    pub fn join(&mut self, ra: u32, rb: u32) {
        let (a, b) = (self.leaf_of[ra as usize], self.leaf_of[rb as usize]);
        let (a, b) = (self.find(a), self.find(b));
        self.uf[a.max(b) as usize] = a.min(b);
    }

    fn reset_flooder(&mut self, n_nodes: usize) {
        self.log_on = false;
        if self.nodes.len() < n_nodes {
            self.nodes.resize(n_nodes, NodeState::default());
        }
        for &v in &self.touched_nodes {
            let ns = &mut self.nodes[v as usize];
            ns.region = NONE;
            ns.next_time = i64::MAX;
            ns.next_slot = NONE;
        }
        self.touched_nodes.clear();
        for mut r in self.regions.drain(..) {
            r.shell_area.clear();
            r.petals.clear();
            r.petal_edges.clear();
            self.region_pool.push(r);
        }
        self.tree_roots.clear();
        self.heap.clear();
        self.reg_vis.clear();
        self.touch_log.clear();
        self.leaf_of.clear();
        self.uf.clear();
        self.last_t.clear();
        self.dual_base = 0;
        self.dual_slope = 0;
        self.last_dual_w2 = 0;
    }

    #[inline(always)]
    fn set_rate_raw(&mut self, r: u32, new_rate: i8, t: i64) -> i8 {
        let reg = &mut self.regions[r as usize];
        let old = reg.rate;
        if old != new_rate {
            let delta = (old as i64) - (new_rate as i64);
            let shift = delta * t;
            reg.base_radius += shift;
            reg.rate = new_rate;
            self.dual_base += shift as i128;
            self.dual_slope -= delta;
            if self.log_on {
                let l = self.leaf_of[r as usize] as usize;
                self.last_t[l] = self.last_t[l].max(t);
            }
        }
        old
    }

    fn alloc_region(&mut self, is_blossom: bool, base_radius: i64, rate: i8, tree_id: u32) -> u32 {
        // Region ids share the 31-bit event tag space; never let one alias `EV_SHRINK_BIT`.
        assert!(self.regions.len() < MAX_TAGGED_ID, "Sparse Blossom region id space exhausted");
        let id = self.regions.len() as u32;
        let mut r = self.region_pool.pop().unwrap_or_default();
        r.alive = true;
        r.is_blossom = is_blossom;
        r.is_outer = true;
        r.rate = rate;
        r.base_radius = base_radius;
        r.blossom_parent = NONE;
        r.tree_id = tree_id;
        r.parent = NONE;
        r.parent_edge = CompressedEdge::default();
        r.matched_to = NONE;
        r.match_edge = CompressedEdge::default();
        r.first_child = NONE;
        r.next_sibling = NONE;
        r.prev_sibling = NONE;
        r.shell_area.clear();
        r.petals.clear();
        r.petal_edges.clear();
        self.regions.push(r);
        self.reg_vis.push(0);
        if self.log_on {
            self.leaf_of.push(id);
            self.uf.push(id);
            self.last_t.push(0);
        }
        self.dual_base += base_radius as i128;
        self.dual_slope += rate as i64;
        id
    }

    #[inline(always)]
    fn next_reg_tick(&mut self) -> u32 {
        self.reg_tick = self.reg_tick.wrapping_add(1);
        if self.reg_tick == 0 {
            self.reg_vis.fill(0);
            self.reg_tick = 1;
        }
        self.reg_tick
    }

    #[inline(always)]
    fn attach_child(&mut self, p: u32, c: u32) {
        let old_first = self.regions[p as usize].first_child;
        self.regions[c as usize].prev_sibling = NONE;
        self.regions[c as usize].next_sibling = old_first;
        if old_first != NONE {
            self.regions[old_first as usize].prev_sibling = c;
        }
        self.regions[p as usize].first_child = c;
    }

    #[inline(always)]
    fn detach_child(&mut self, p: u32, c: u32) {
        let prev = self.regions[c as usize].prev_sibling;
        let next = self.regions[c as usize].next_sibling;
        if prev != NONE {
            self.regions[prev as usize].next_sibling = next;
        } else {
            debug_assert_eq!(self.regions[p as usize].first_child, c);
            self.regions[p as usize].first_child = next;
        }
        if next != NONE {
            self.regions[next as usize].prev_sibling = prev;
        }
        self.regions[c as usize].prev_sibling = NONE;
        self.regions[c as usize].next_sibling = NONE;
    }

    #[inline(always)]
    fn top_region_of_defect(&self, defect: u32) -> u32 {
        let mut r = self.nodes[defect as usize].region;
        debug_assert_ne!(r, NONE);
        while self.regions[r as usize].blossom_parent != NONE {
            r = self.regions[r as usize].blossom_parent;
        }
        r
    }

    #[inline]
    fn ensure_dijk_len(&mut self, n: usize) {
        if self.dijk_seen.len() < n {
            self.dijk_seen.resize(n, 0);
            self.dijk_dist.resize(n, 0);
            self.dijk_prev_node.resize(n, NONE);
            self.dijk_prev_eid.resize(n, NONE);
        }
    }

    #[inline(always)]
    fn next_dijk_tick(&mut self) -> u32 {
        self.dijk_tick = self.dijk_tick.wrapping_add(1);
        if self.dijk_tick == 0 {
            self.dijk_seen.fill(0);
            self.dijk_tick = 1;
        }
        self.dijk_tick
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::open_port::ShotRng;

    fn dp_oracle_mwpm(n: usize, edges: &[(u32, u32, u32)], defects: &[u32]) -> u64 {
        const INF: u64 = 1u64 << 55;
        let mut d = vec![vec![INF; n + 1]; n + 1];
        for i in 0..=n {
            d[i][i] = 0;
        }
        for &(u, v, w) in edges {
            let ui = if u == BOUNDARY { n } else { u as usize };
            let vi = if v == BOUNDARY { n } else { v as usize };
            let wu = w as u64;
            if wu < d[ui][vi] {
                d[ui][vi] = wu;
                d[vi][ui] = wu;
            }
        }
        for k in 0..n {
            for i in 0..=n {
                let dik = d[i][k];
                if dik >= INF {
                    continue;
                }
                for j in 0..=n {
                    let cand = dik + d[k][j];
                    if cand < d[i][j] {
                        d[i][j] = cand;
                    }
                }
            }
        }
        let m = defects.len();
        let mut dp = vec![INF; 1usize << m];
        dp[0] = 0;
        for mask in 1..(1usize << m) {
            let i = mask.trailing_zeros() as usize;
            let rem = mask ^ (1 << i);
            let di = defects[i] as usize;
            let mut best = d[di][n].saturating_add(dp[rem]);
            let mut sub = rem;
            while sub != 0 {
                let j = sub.trailing_zeros() as usize;
                sub &= sub - 1;
                let dj = defects[j] as usize;
                best = best.min(d[di][dj].saturating_add(dp[rem ^ (1 << j)]));
            }
            dp[mask] = best;
        }
        dp[(1 << m) - 1]
    }

    fn verify_edge_solution(
        n: usize,
        edges: &[(u32, u32, u32)],
        defects: &[u32],
        out_edges: &[u32],
        got_w: u64,
    ) {
        let mut parity = vec![false; n];
        let mut w_sum = 0u64;
        for &eid in out_edges {
            let (u, v, w) = edges[eid as usize];
            w_sum += w as u64;
            if u != BOUNDARY {
                parity[u as usize] ^= true;
            }
            if v != BOUNDARY {
                parity[v as usize] ^= true;
            }
        }
        assert_eq!(w_sum, got_w, "reconstructed edge weight sum != reported weight");
        let mut want = vec![false; n];
        for &d in defects {
            want[d as usize] = true;
        }
        assert_eq!(parity, want, "reconstructed edges do not match defect parity");
    }

    #[test]
    fn sparse_blossom_zero_radius_leaf_and_blossom_traps() {
        let mut sc = SparseMwpmScratch::default();
        let mut out_e = Vec::new();

        let edges1 = vec![
            (0, 1, 10),
            (1, 2, 2),
            (2, 3, 20),
            (0, BOUNDARY, 1000),
            (3, BOUNDARY, 1000),
        ];
        let g1 = SparseMwpmGraph::from_edges(4, &edges1).unwrap();
        let defs1 = [0, 1, 2, 3];
        let w1 = g1.decode_edges(&defs1, &mut sc, &mut out_e).unwrap();
        assert_eq!(w1, 30);
        verify_edge_solution(4, &edges1, &defs1, &out_e, w1);
        g1.verify_last_dual_certificate(&defs1, &sc, w1);

        let edges2 = vec![
            (0, BOUNDARY, 15),
            (0, 1, 10),
            (1, 2, 2),
            (2, BOUNDARY, 100),
        ];
        let g2 = SparseMwpmGraph::from_edges(3, &edges2).unwrap();
        let defs2 = [0, 1, 2];
        let w2 = g2.decode_edges(&defs2, &mut sc, &mut out_e).unwrap();
        assert_eq!(w2, 17);
        verify_edge_solution(3, &edges2, &defs2, &out_e, w2);
        g2.verify_last_dual_certificate(&defs2, &sc, w2);

        let edges3 = vec![
            (0, 4, 5),
            (4, 1, 5),
            (1, 5, 1),
            (5, 2, 1),
            (1, 3, 5),
            (0, BOUNDARY, 100),
            (2, BOUNDARY, 100),
            (3, BOUNDARY, 100),
        ];
        let g3 = SparseMwpmGraph::from_edges(6, &edges3).unwrap();
        let defs3 = [0, 1, 2, 3];
        let w3 = g3.decode_edges(&defs3, &mut sc, &mut out_e).unwrap();
        assert_eq!(w3, dp_oracle_mwpm(6, &edges3, &defs3));
        verify_edge_solution(6, &edges3, &defs3, &out_e, w3);
        g3.verify_last_dual_certificate(&defs3, &sc, w3);

        let edges4 = vec![
            (0, 1, 0),
            (1, 2, 0),
            (2, 3, 4),
            (0, BOUNDARY, 3),
            (3, BOUNDARY, 10),
        ];
        let g4 = SparseMwpmGraph::from_edges(4, &edges4).unwrap();
        let defs4 = [0, 1, 2, 3];
        let w4 = g4.decode_edges(&defs4, &mut sc, &mut out_e).unwrap();
        assert_eq!(w4, dp_oracle_mwpm(4, &edges4, &defs4));
        verify_edge_solution(4, &edges4, &defs4, &out_e, w4);
        g4.verify_last_dual_certificate(&defs4, &sc, w4);

        let edges5 = vec![(0, BOUNDARY, 3), (0, 1, 5), (1, BOUNDARY, 100)];
        let g5 = SparseMwpmGraph::from_edges(2, &edges5).unwrap();
        let defs5 = [0, 1];
        let w5 = g5.decode_edges(&defs5, &mut sc, &mut out_e).unwrap();
        assert_eq!(w5, 5);
        verify_edge_solution(2, &edges5, &defs5, &out_e, w5);
        g5.verify_last_dual_certificate(&defs5, &sc, w5);

        assert!(g5.decode_edges(&[0, 0], &mut sc, &mut out_e).is_err());
        assert!(g5.decode_edges(&[2], &mut sc, &mut out_e).is_err());
        let g_no_bnd = SparseMwpmGraph::from_edges(3, &[(0, 1, 5), (1, 2, 5)]).unwrap();
        assert!(g_no_bnd.decode_edges(&[0, 1, 2], &mut sc, &mut out_e).is_err());
        let w5b = g5.decode_edges(&defs5, &mut sc, &mut out_e).unwrap();
        assert_eq!(w5b, 5);
    }

    #[test]
    fn sparse_blossom_random_graphs_vs_dp_oracle_and_dual_certificates() {
        let mut rng = ShotRng::new(0x5A12_B105);
        let mut sc = SparseMwpmScratch::default();
        let mut out_e = Vec::new();

        for case in 0..1500usize {
            let n = 4 + (case % 18);
            let mode = (case / 18) % 5;
            let mut edges = Vec::new();
            for u in 0..n {
                if mode != 4 && (u == 0 || u + 1 == n || rng.next_u64() % 4 == 0) {
                    let bw = match mode {
                        0 => (rng.next_u64() % 4) as u32,
                        1 => 1 + (rng.next_u64() % 6) as u32,
                        2 => 1 + (rng.next_u64() % 200) as u32,
                        _ => 5 + (rng.next_u64() % 30) as u32,
                    };
                    edges.push((u as u32, BOUNDARY, bw));
                }
                for v in (u + 1)..n {
                    let prob = if mode == 3 { 75 } else { 35 };
                    if v == u + 1 || rng.next_u64() % 100 < prob {
                        let w = match mode {
                            0 => (rng.next_u64() % 4) as u32,
                            1 => 1 + (rng.next_u64() % 5) as u32,
                            2 => 1 + (rng.next_u64() % 200) as u32,
                            _ => 1 + (rng.next_u64() % 15) as u32,
                        };
                        edges.push((u as u32, v as u32, w));
                    }
                }
            }
            let g = SparseMwpmGraph::from_edges(n, &edges).unwrap();

            let max_m = n.min(12);
            let mut m = 1 + (rng.next_u64() as usize) % max_m;
            if mode == 4 && (m & 1) == 1 {
                m = if m + 1 <= max_m { m + 1 } else { m - 1 };
                if m == 0 {
                    continue;
                }
            }
            let mut defs = Vec::with_capacity(m);
            while defs.len() < m {
                let d = (rng.next_u64() as usize % n) as u32;
                if !defs.contains(&d) {
                    defs.push(d);
                }
            }

            let want = dp_oracle_mwpm(n, &edges, &defs);
            let got = g
                .decode_edges(&defs, &mut sc, &mut out_e)
                .unwrap_or_else(|e| panic!("case {case} (n={n} m={m} mode={mode}) failed: {e}"));
            assert_eq!(got, want, "case {case} (n={n} m={m} mode={mode}): got={got} want={want}");
            verify_edge_solution(n, &edges, &defs, &out_e, got);
            g.verify_last_dual_certificate(&defs, &sc, got);
        }
    }

    #[test]
    fn sparse_blossom_large_3d_grid_certified() {
        let (lx, ly, lz) = (12usize, 12usize, 12usize);
        let n = lx * ly * lz;
        let idx = |x: usize, y: usize, z: usize| ((z * ly + y) * lx + x) as u32;
        let mut rng = ShotRng::new(0x3D12_3456);
        let mut edges = Vec::new();
        for z in 0..lz {
            for y in 0..ly {
                for x in 0..lx {
                    let u = idx(x, y, z);
                    if x == 0 || x + 1 == lx {
                        edges.push((u, BOUNDARY, 550 + (rng.next_u64() % 100) as u32));
                    }
                    if x + 1 < lx {
                        edges.push((u, idx(x + 1, y, z), 550 + (rng.next_u64() % 100) as u32));
                    }
                    if y + 1 < ly {
                        edges.push((u, idx(x, y + 1, z), 550 + (rng.next_u64() % 100) as u32));
                    }
                    if z + 1 < lz {
                        edges.push((u, idx(x, y, z + 1), 580 + (rng.next_u64() % 100) as u32));
                        if x + 1 < lx {
                            edges.push((u, idx(x + 1, y, z + 1), 680 + (rng.next_u64() % 100) as u32));
                        }
                    }
                }
            }
        }
        let g = SparseMwpmGraph::from_edges(n, &edges).unwrap();
        let mut sc = SparseMwpmScratch::default();
        let mut out_e = Vec::new();
        for shot in 0..30usize {
            let m = 20 + (shot * 5);
            let mut defs = Vec::with_capacity(m);
            while defs.len() < m {
                let d = (rng.next_u64() as usize % n) as u32;
                if !defs.contains(&d) {
                    defs.push(d);
                }
            }
            let w = g.decode_edges(&defs, &mut sc, &mut out_e).unwrap();
            verify_edge_solution(n, &edges, &defs, &out_e, w);
            g.verify_last_dual_certificate(&defs, &sc, w);
        }
    }

    #[test]
    fn sparse_blossom_nested_blossom_traps_and_petersen_certified() {
        let mut rng = ShotRng::new(0x0DD_C7C1E);
        let mut sc = SparseMwpmScratch::default();
        let mut out_e = Vec::new();
        let mut n_checked = 0usize;
        let mut n_surviving_blossoms = 0usize;

        let mut check = |n: usize, edges: &[(u32, u32, u32)], defs: &[u32], tag: &str| {
            let g = SparseMwpmGraph::from_edges(n, edges).unwrap();
            let w = g
                .decode_edges(defs, &mut sc, &mut out_e)
                .unwrap_or_else(|e| panic!("{tag}: decode failed: {e}"));
            verify_edge_solution(n, edges, defs, &out_e, w);
            g.verify_last_dual_certificate(defs, &sc, w);
            if defs.len() <= 12 {
                assert_eq!(w, dp_oracle_mwpm(n, edges, defs), "{tag}: weight vs DP oracle");
            }
            if sc.regions.iter().any(|r| r.alive && r.is_blossom) {
                n_surviving_blossoms += 1;
            }
            n_checked += 1;
        };

        // Odd rings of odd rings with boundary attachments (forces nested blossom formation & shattering).
        for &(outer, inner) in &[(3usize, 3usize), (5, 3), (3, 5), (5, 5), (7, 3), (3, 7), (1, 9), (1, 11)] {
            let n = outer * inner;
            for &(w_in, w_out) in &[(2u32, 3u32), (3, 2), (5, 4), (4, 5), (10, 9), (1, 1)] {
                let mut edges = Vec::new();
                for c in 0..outer {
                    for i in 0..inner {
                        edges.push(((c * inner + i) as u32, (c * inner + (i + 1) % inner) as u32, w_in));
                    }
                    edges.push((
                        (c * inner) as u32,
                        (((c + 1) % outer) * inner + inner / 2) as u32,
                        w_out,
                    ));
                }
                // Boundary edge on vertex 0 with large weight forces all odd-ring defects to form nested blossoms.
                edges.push((0, BOUNDARY, 50));
                let all_defs: Vec<u32> = (0..n as u32).collect();
                check(n, &edges, &all_defs, &format!("ring {outer}x{inner} ({w_in},{w_out})"));
                // Also add a pendant defect forcing augmentation & shattering through the nested blossoms.
                edges.push((n as u32, (rng.next_u64() as usize % n) as u32, w_out + 1));
                let all_defs2: Vec<u32> = (0..(n + 1) as u32).collect();
                check(n + 1, &edges, &all_defs2, &format!("ring+pendant {outer}x{inner}"));
            }
        }

        // Generalized Petersen graphs `GP(k, s)` with equal, small-integer, and wide weights.
        for &(k, s) in &[(5usize, 2usize), (7, 2), (7, 3), (11, 3), (15, 2), (21, 5)] {
            for mode in 0..3 {
                let mut edges = Vec::new();
                for i in 0..k {
                    for (u, v) in [(i, (i + 1) % k), (k + i, k + (i + s) % k), (i, k + i)] {
                        let w = match mode {
                            0 => 2,
                            1 => 1 + (rng.next_u64() % 4) as u32,
                            _ => 1 + (rng.next_u64() % 100_000) as u32,
                        };
                        edges.push((u as u32, v as u32, w));
                    }
                }
                let defs: Vec<u32> = (0..(2 * k) as u32).collect();
                check(2 * k, &edges, &defs, &format!("GP({k},{s}) mode {mode}"));
                // Odd subset with boundary edge forces blossom contraction + boundary hit.
                edges.push((0, BOUNDARY, 50_000));
                check(2 * k, &edges, &defs[..2 * k - 1], &format!("GP({k},{s}) odd mode {mode}"));
            }
        }
        assert!(n_surviving_blossoms > 0, "stress traps never formed a blossom");
        assert!(n_checked >= 120);
    }

    #[test]
    fn sparse_blossom_large_weights_and_cross_graph_scratch_reuse() {
        // Exercise near-MAX_EDGE_WEIGHT chains (timestamps > 2^35!) and reuse ONE scratch across
        // large -> small -> empty -> m=1 -> error -> large graphs.
        let big = MAX_EDGE_WEIGHT;
        let n = 60usize;
        let mut edges = Vec::new();
        for i in 0..(n - 1) {
            edges.push((i as u32, (i + 1) as u32, big));
        }
        edges.push((0, BOUNDARY, big));
        let g_big = SparseMwpmGraph::from_edges(n, &edges).unwrap();
        let g_small = SparseMwpmGraph::from_edges(
            4,
            &[(0, 1, 7), (1, 2, 3), (2, 3, 9), (0, BOUNDARY, 20), (3, BOUNDARY, 20)],
        )
        .unwrap();

        let mut sc = SparseMwpmScratch::default();
        let mut out = Vec::new();
        let mut pairs = Vec::new();

        // Chain of 59 edges of weight 1e9 => doubled distance 1.18e11 > 2^35!
        let w_big = g_big.decode_edges(&[0, 59], &mut sc, &mut out).unwrap();
        assert_eq!(w_big, 59 * big as u64);
        assert_eq!(out.len(), 59);
        g_big.verify_last_dual_certificate(&[0, 59], &sc, w_big);

        // Reuse same scratch on a 4-node graph, empty, m=1, error, and back to big graph.
        assert_eq!(g_small.decode_edges(&[], &mut sc, &mut out).unwrap(), 0);
        assert!(out.is_empty());
        assert_eq!(g_small.decode_pairs(&[1], &mut sc, &mut pairs).unwrap(), 27);
        assert_eq!(pairs, vec![(1, BOUNDARY)]);
        assert!(g_small.decode_edges(&[0, 0], &mut sc, &mut out).is_err());
        let w_s = g_small.decode_edges(&[0, 1, 2, 3], &mut sc, &mut out).unwrap();
        assert_eq!(w_s, 16);
        g_small.verify_last_dual_certificate(&[0, 1, 2, 3], &sc, w_s);
        let w_big2 = g_big.decode_edges(&[5, 55], &mut sc, &mut out).unwrap();
        assert_eq!(w_big2, 50 * big as u64);
        g_big.verify_last_dual_certificate(&[5, 55], &sc, w_big2);
    }

    // ------------------------------------------------------------------------
    // Adversarial fuzzing
    // ------------------------------------------------------------------------

    #[derive(Default)]
    struct FuzzStats {
        instances: usize,
        oracle_checked: usize,
        unmatchable: usize,
        surviving_blossoms: usize,
        shattered_blossoms: usize,
    }

    /// All-pairs distance (`n + 1` incl. boundary at index `n`, `u64::MAX` = unreachable).
    fn apsp(n: usize, edges: &[(u32, u32, u32)]) -> Vec<Vec<u64>> {
        const INF: u64 = u64::MAX;
        let mut d = vec![vec![INF; n + 1]; n + 1];
        for (i, row) in d.iter_mut().enumerate() {
            row[i] = 0;
        }
        for &(u, v, w) in edges {
            let ui = if u == BOUNDARY { n } else { u as usize };
            let vi = if v == BOUNDARY { n } else { v as usize };
            d[ui][vi] = d[ui][vi].min(w as u64);
            d[vi][ui] = d[vi][ui].min(w as u64);
        }
        for k in 0..n {
            for i in 0..=n {
                if d[i][k] == INF {
                    continue;
                }
                for j in 0..=n {
                    if d[k][j] != INF && d[i][k] + d[k][j] < d[i][j] {
                        d[i][j] = d[i][k] + d[k][j];
                    }
                }
            }
        }
        d
    }

    /// Exact DP MWPM oracle from a precomputed APSP table (`None` = no perfect matching).
    fn dp_from_apsp(d: &[Vec<u64>], n: usize, defects: &[u32]) -> Option<u64> {
        const INF: u64 = u64::MAX;
        let m = defects.len();
        let mut dp = vec![INF; 1usize << m];
        dp[0] = 0;
        for mask in 1..(1usize << m) {
            let i = mask.trailing_zeros() as usize;
            let rem = mask ^ (1 << i);
            let di = defects[i] as usize;
            let add = |a: u64, b: u64| if a == INF || b == INF { INF } else { a + b };
            let mut best = add(d[di][n], dp[rem]);
            let mut sub = rem;
            while sub != 0 {
                let j = sub.trailing_zeros() as usize;
                sub &= sub - 1;
                best = best.min(add(d[di][defects[j] as usize], dp[rem ^ (1 << j)]));
            }
            dp[mask] = best;
        }
        let r = dp[(1 << m) - 1];
        (r != INF).then_some(r)
    }

    /// Independent matchability test: every connected component holding an odd number of defects
    /// must contain a boundary edge.
    fn matchable(n: usize, edges: &[(u32, u32, u32)], defs: &[u32]) -> bool {
        let mut parent: Vec<usize> = (0..n).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for &(u, v, _) in edges {
            if u != BOUNDARY && v != BOUNDARY {
                let (a, b) = (find(&mut parent, u as usize), find(&mut parent, v as usize));
                parent[a] = b;
            }
        }
        let mut odd = vec![false; n];
        let mut has_bnd = vec![false; n];
        for &d in defs {
            let r = find(&mut parent, d as usize);
            odd[r] ^= true;
        }
        for &(u, v, _) in edges {
            if (u == BOUNDARY) != (v == BOUNDARY) {
                let x = if u == BOUNDARY { v } else { u };
                let r = find(&mut parent, x as usize);
                has_bnd[r] = true;
            }
        }
        (0..n).all(|r| !odd[r] || has_bnd[r])
    }

    /// Decode one instance through BOTH entry points and check everything we can.
    fn fuzz_check(
        n: usize,
        edges: &[(u32, u32, u32)],
        defs: &[u32],
        sc: &mut SparseMwpmScratch,
        st: &mut FuzzStats,
        tag: &str,
    ) {
        let g = SparseMwpmGraph::from_edges(n, edges).unwrap();
        let mut out_e = vec![7u32; 3];
        let mut pairs = vec![(1u32, 2u32)];
        let oracle_ok = defs.len() <= 14 && n <= 48;
        let d = if oracle_ok { Some(apsp(n, edges)) } else { None };
        let want = d.as_ref().map(|d| dp_from_apsp(d, n, defs));
        st.instances += 1;

        let want = want.or_else(|| (!matchable(n, edges, defs)).then_some(None));
        let res = g.decode_edges(defs, sc, &mut out_e);
        match (&res, want) {
            (Err(_), Some(None)) => {
                st.unmatchable += 1;
                st.oracle_checked += 1;
                assert!(out_e.is_empty(), "{tag}: stale out_edges after Err");
                assert!(g.decode_pairs(defs, sc, &mut pairs).is_err(), "{tag}: pairs ok on unmatchable");
                return;
            }
            (Err(e), _) => panic!("{tag}: decode_edges failed: {e} (oracle {want:?})"),
            (Ok(w), Some(None)) => panic!("{tag}: decoded weight {w} on unmatchable instance"),
            _ => {}
        }
        let w = res.unwrap();
        if let Some(Some(want)) = want {
            assert_eq!(w, want, "{tag}: decode_edges weight != DP oracle");
            st.oracle_checked += 1;
        }
        verify_edge_solution(n, edges, defs, &out_e, w);
        g.verify_last_dual_certificate(defs, sc, w);
        if sc.regions.iter().any(|r| r.alive && r.is_blossom) {
            st.surviving_blossoms += 1;
        }
        if defs.len() >= 2 && sc.regions.iter().any(|r| !r.alive && r.is_blossom) {
            st.shattered_blossoms += 1;
        }

        let wp = g
            .decode_pairs(defs, sc, &mut pairs)
            .unwrap_or_else(|e| panic!("{tag}: decode_pairs failed: {e}"));
        assert_eq!(wp, w, "{tag}: decode_pairs weight != decode_edges weight");
        g.verify_last_dual_certificate(defs, sc, wp);
        let mut seen = vec![0u8; n];
        for &(a, b) in &pairs {
            seen[a as usize] += 1;
            if b != BOUNDARY {
                assert!(a < b, "{tag}: interior pair ({a}, {b}) not ordered");
                seen[b as usize] += 1;
            }
        }
        for (v, &c) in seen.iter().enumerate() {
            let want_c = u8::from(defs.contains(&(v as u32)));
            assert_eq!(c, want_c, "{tag}: node {v} matched {c} times (want {want_c})");
        }
        if let Some(d) = &d {
            let sum: u64 = pairs
                .iter()
                .map(|&(a, b)| d[a as usize][if b == BOUNDARY { n } else { b as usize }])
                .sum();
            assert_eq!(sum, wp, "{tag}: pair distances do not sum to reported weight");
        }
    }

    fn rand_weight(rng: &mut ShotRng, mode: usize) -> u32 {
        let r = rng.next_u64();
        match mode {
            0 => 0,
            1 => (r % 2) as u32,
            2 => (r % 4) as u32,
            3 => 1 + (r % 5) as u32,
            4 => (r % 30) as u32,
            5 => 1 + (r % 1000) as u32,
            6 => MAX_EDGE_WEIGHT - (r % 4) as u32,
            7 => {
                if r % 3 == 0 {
                    0
                } else {
                    MAX_EDGE_WEIGHT - ((r >> 8) % 1000) as u32
                }
            }
            _ => [0u32, 1, 2, 10, 11, 12, 1000][(r % 7) as usize],
        }
    }

    fn rand_defects(rng: &mut ShotRng, n: usize, m: usize) -> Vec<u32> {
        let mut defs = Vec::with_capacity(m);
        while defs.len() < m.min(n) {
            let d = (rng.next_u64() % n as u64) as u32;
            if !defs.contains(&d) {
                defs.push(d);
            }
        }
        defs
    }

    /// Generate one adversarial instance from family `fam`.
    fn gen_instance(rng: &mut ShotRng, fam: usize) -> (usize, Vec<(u32, u32, u32)>, Vec<u32>) {
        let wmode = (rng.next_u64() % 9) as usize;
        let mut edges = Vec::new();
        let bnd = |edges: &mut Vec<(u32, u32, u32)>, rng: &mut ShotRng, u: usize, p: u64| {
            if rng.next_u64() % 100 < p {
                let w = rand_weight(rng, wmode);
                if rng.next_u64() % 2 == 0 {
                    edges.push((u as u32, BOUNDARY, w));
                } else {
                    edges.push((BOUNDARY, u as u32, w));
                }
            }
        };
        let n;
        match fam {
            // Random sparse / dense graphs with random boundary density (incl. none).
            0 | 1 => {
                n = 2 + (rng.next_u64() % 22) as usize;
                let p_e = [15u64, 30, 60, 90][(rng.next_u64() % 4) as usize];
                let p_b = [0u64, 5, 20, 60, 100][(rng.next_u64() % 5) as usize];
                for u in 0..n {
                    bnd(&mut edges, rng, u, p_b);
                    for v in (u + 1)..n {
                        if (fam == 1 && v == u + 1) || rng.next_u64() % 100 < p_e {
                            edges.push((u as u32, v as u32, rand_weight(rng, wmode)));
                        }
                    }
                }
                // Parallel edges, self-loops, and boundary-boundary edges.
                for _ in 0..(rng.next_u64() % 4) {
                    let u = (rng.next_u64() % n as u64) as u32;
                    let v = (rng.next_u64() % n as u64) as u32;
                    edges.push((u, v, rand_weight(rng, wmode)));
                }
                if rng.next_u64() % 8 == 0 {
                    edges.push((BOUNDARY, BOUNDARY, 0));
                }
            }
            // Paths with alternating heavy/light weights (zero-radius leaves: `A --10-- B --2-- C`).
            2 => {
                n = 3 + (rng.next_u64() % 16) as usize;
                for u in 0..n - 1 {
                    let w = if u % 2 == 0 {
                        8 + (rng.next_u64() % 5) as u32
                    } else {
                        (rng.next_u64() % 4) as u32
                    };
                    edges.push((u as u32, (u + 1) as u32, w));
                }
                for u in 0..n {
                    bnd(&mut edges, rng, u, if u == 0 || u + 1 == n { 100 } else { 15 });
                }
                for _ in 0..(rng.next_u64() % 3) {
                    let u = (rng.next_u64() % n as u64) as u32;
                    let v = (rng.next_u64() % n as u64) as u32;
                    edges.push((u, v, 5 + (rng.next_u64() % 20) as u32));
                }
            }
            // Odd cycles of odd cycles (nested blossoms) + pendants + sparse boundary.
            3 => {
                let outer = [1usize, 3, 5][(rng.next_u64() % 3) as usize];
                let inner = [3usize, 5][(rng.next_u64() % 2) as usize];
                n = outer * inner + (rng.next_u64() % 3) as usize;
                for c in 0..outer {
                    for i in 0..inner {
                        let a = c * inner + i;
                        let b = c * inner + (i + 1) % inner;
                        edges.push((a as u32, b as u32, rand_weight(rng, wmode)));
                    }
                    if outer > 1 {
                        let a = c * inner;
                        let b = ((c + 1) % outer) * inner + inner / 2;
                        edges.push((a as u32, b as u32, rand_weight(rng, wmode)));
                    }
                }
                for p in outer * inner..n {
                    let t = (rng.next_u64() % (outer * inner) as u64) as u32;
                    edges.push((p as u32, t, rand_weight(rng, wmode)));
                }
                for u in 0..n {
                    bnd(&mut edges, rng, u, 10);
                }
            }
            // Small 2D / 3D grids with boundary columns.
            4 => {
                let lx = 2 + (rng.next_u64() % 4) as usize;
                let ly = 2 + (rng.next_u64() % 3) as usize;
                let lz = 1 + (rng.next_u64() % 3) as usize;
                n = lx * ly * lz;
                let id = |x: usize, y: usize, z: usize| ((z * ly + y) * lx + x) as u32;
                for z in 0..lz {
                    for y in 0..ly {
                        for x in 0..lx {
                            if x == 0 || x + 1 == lx {
                                bnd(&mut edges, rng, id(x, y, z) as usize, 90);
                            }
                            if x + 1 < lx {
                                edges.push((id(x, y, z), id(x + 1, y, z), rand_weight(rng, wmode)));
                            }
                            if y + 1 < ly {
                                edges.push((id(x, y, z), id(x, y + 1, z), rand_weight(rng, wmode)));
                            }
                            if z + 1 < lz {
                                edges.push((id(x, y, z), id(x, y, z + 1), rand_weight(rng, wmode)));
                            }
                        }
                    }
                }
            }
            // Disconnected components (boundary only on some of them).
            5 => {
                let n1 = 1 + (rng.next_u64() % 9) as usize;
                let n2 = 1 + (rng.next_u64() % 9) as usize;
                n = n1 + n2;
                for (lo, hi) in [(0, n1), (n1, n)] {
                    let p_b = if rng.next_u64() % 2 == 0 { 0 } else { 30 };
                    for u in lo..hi {
                        bnd(&mut edges, rng, u, p_b);
                        for v in (u + 1)..hi {
                            if v == u + 1 || rng.next_u64() % 100 < 40 {
                                edges.push((u as u32, v as u32, rand_weight(rng, wmode)));
                            }
                        }
                    }
                }
            }
            // Large sparse random graphs (certificate-only: `m` up to `n / 2`).
            7 => {
                n = 50 + (rng.next_u64() % 250) as usize;
                let deg = 2 + (rng.next_u64() % 4) as usize;
                let p_b = [0u64, 2, 10, 50][(rng.next_u64() % 4) as usize];
                for u in 0..n {
                    bnd(&mut edges, rng, u, p_b);
                    if u + 1 < n {
                        edges.push((u as u32, (u + 1) as u32, rand_weight(rng, wmode)));
                    }
                    for _ in 1..deg {
                        let v = (rng.next_u64() % n as u64) as u32;
                        edges.push((u as u32, v, rand_weight(rng, wmode)));
                    }
                }
                let m = 2 + (rng.next_u64() % (n as u64 / 2)) as usize;
                let defs = rand_defects(rng, n, m);
                return (n, edges, defs);
            }
            // Complete graphs with tiny weights (blossom-heavy, many exact ties).
            _ => {
                n = 3 + (rng.next_u64() % 11) as usize;
                for u in 0..n {
                    bnd(&mut edges, rng, u, 25);
                    for v in (u + 1)..n {
                        edges.push((u as u32, v as u32, (rng.next_u64() % 3) as u32 * 2 + 1));
                    }
                }
            }
        }
        let m = match rng.next_u64() % 4 {
            0 => n.min(14),
            1 => 2,
            _ => 1 + (rng.next_u64() % n.min(14) as u64) as usize,
        };
        let defs = rand_defects(rng, n, m);
        (n, edges, defs)
    }

    fn run_fuzz(seed: u64, iters: usize) -> FuzzStats {
        let mut rng = ShotRng::new(seed);
        let mut sc = SparseMwpmScratch::default();
        let mut st = FuzzStats::default();
        for it in 0..iters {
            let fam = it % 8;
            let (n, edges, defs) = gen_instance(&mut rng, fam);
            fuzz_check(n, &edges, &defs, &mut sc, &mut st, &format!("seed {seed:#x} it {it} fam {fam}"));
        }
        st
    }

    #[test]
    fn sparse_blossom_adversarial_fuzz_vs_dp_oracle_and_hardened_certificate() {
        let iters: usize = std::env::var("MWPM_FUZZ_ITERS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(if cfg!(debug_assertions) { 4_000 } else { 40_000 });
        let seed: u64 = std::env::var("MWPM_FUZZ_SEED")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0xF022_A11C);
        let st = run_fuzz(seed, iters);
        eprintln!(
            "mwpm fuzz: {} instances, {} oracle-checked, {} unmatchable, {} w/ surviving blossoms, {} w/ shattered blossoms",
            st.instances, st.oracle_checked, st.unmatchable, st.surviving_blossoms, st.shattered_blossoms
        );
        assert!(st.surviving_blossoms > 0 && st.shattered_blossoms > 0 && st.unmatchable > 0);
    }

    #[test]
    fn sparse_blossom_api_edge_cases_and_tick_wraparound() {
        let mut sc = SparseMwpmScratch::default();
        let mut out = vec![99u32];
        let mut pairs = vec![(9u32, 9u32)];

        // Empty graph / no edges / boundary-boundary edges / invalid inputs.
        let g0 = SparseMwpmGraph::from_edges(0, &[(BOUNDARY, BOUNDARY, 3)]).unwrap();
        assert_eq!(g0.decode_edges(&[], &mut sc, &mut out).unwrap(), 0);
        assert!(out.is_empty());
        assert!(g0.decode_pairs(&[0], &mut sc, &mut pairs).is_err() && pairs.is_empty());
        assert!(g0.decode_edges(&[0, 1], &mut sc, &mut out).is_err() && out.is_empty());
        assert!(SparseMwpmGraph::from_edges(2, &[(0, 1, MAX_EDGE_WEIGHT + 1)]).is_err());
        assert!(SparseMwpmGraph::from_edges(2, &[(0, 2, 1)]).is_err());
        assert!(SparseMwpmGraph::from_edges(2, &[(BOUNDARY, 2, 1)]).is_err());
        assert!(SparseMwpmGraph::from_edges(2, &[(2, 2, 1)]).is_err());
        let g_iso = SparseMwpmGraph::from_edges(3, &[]).unwrap();
        assert!(g_iso.decode_edges(&[1], &mut sc, &mut out).is_err() && out.is_empty());
        assert!(g_iso.decode_edges(&[0, 2], &mut sc, &mut out).is_err() && out.is_empty());

        // Self-loops ignored; parallel edges keep the min weight with first-index tie-breaking,
        // for interior edges in either orientation and for `(u, B)` vs `(B, u)` boundary edges.
        let edges = [
            (0, 0, 0),
            (1, 0, 5),
            (0, 1, 3),
            (1, 0, 3),
            (BOUNDARY, 1, 4),
            (1, BOUNDARY, 4),
            (0, BOUNDARY, 9),
        ];
        let g = SparseMwpmGraph::from_edges(2, &edges).unwrap();
        assert_eq!(g.decode_edges(&[0, 1], &mut sc, &mut out).unwrap(), 3);
        assert_eq!(out, vec![2]);
        assert_eq!(g.decode_edges(&[1], &mut sc, &mut out).unwrap(), 4);
        assert_eq!(out, vec![4]);
        assert_eq!(g.decode_edges(&[0], &mut sc, &mut out).unwrap(), 7);
        assert_eq!(out, vec![4, 2]);
        g.verify_last_dual_certificate(&[0], &sc, 7);

        // Dijkstra visit-tick wraparound with poisoned stale marks (`u32::MAX -> 0 -> 1`).
        let path: Vec<_> = (0..5u32).map(|i| (i, i + 1, 1)).chain([(5, BOUNDARY, 1)]).collect();
        let gp = SparseMwpmGraph::from_edges(6, &path).unwrap();
        assert_eq!(gp.decode_edges(&[0, 3], &mut sc, &mut out).unwrap(), 3);
        for k in 0..4u32 {
            sc.dijk_tick = u32::MAX - 1;
            sc.dijk_seen.iter_mut().for_each(|s| *s = k % 2 + 1);
            sc.dijk_dist.iter_mut().for_each(|d| *d = 0);
            assert_eq!(gp.decode_edges(&[0, 3], &mut sc, &mut out).unwrap(), 3);
            verify_edge_solution(6, &path, &[0, 3], &out, 3);
            assert_eq!(gp.decode_edges(&[0], &mut sc, &mut out).unwrap(), 6);
            verify_edge_solution(6, &path, &[0], &out, 6);
        }

        // Region visit-tick wraparound in the middle of blossom formation (2 ticks per blossom).
        let ring: Vec<_> = (0..5u32).map(|i| (i, (i + 1) % 5, 2)).chain([(0, BOUNDARY, 50)]).collect();
        let gr = SparseMwpmGraph::from_edges(5, &ring).unwrap();
        for start in [u32::MAX - 3, u32::MAX - 2, u32::MAX - 1, u32::MAX] {
            sc.reg_tick = start;
            let w = gr.decode_edges(&[0, 1, 2, 3, 4], &mut sc, &mut out).unwrap();
            assert_eq!(w, 54);
            verify_edge_solution(5, &ring, &[0, 1, 2, 3, 4], &out, w);
            gr.verify_last_dual_certificate(&[0, 1, 2, 3, 4], &sc, w);
        }
    }

    /// The pre-audit certificate: skipped every edge whose endpoints share a top-level region.
    fn legacy_certificate_accepts(g: &SparseMwpmGraph, sc: &SparseMwpmScratch, w: u64) -> bool {
        let mut dual = 0i64;
        for r in sc.regions.iter().filter(|r| r.alive) {
            if r.rate != 0 || r.base_radius < 0 {
                return false;
            }
            dual += r.base_radius;
        }
        if dual != 2 * w as i64 {
            return false;
        }
        for u in 0..g.n_nodes {
            let (ru, cu, _) = SparseMwpmGraph::node_state_at(u, 0, sc);
            let bw2 = g.bnd_w2[u as usize].load(Ordering::Relaxed);
            if ru != NONE && (cu < 0 || (bw2 != NONE && cu > bw2 as i64)) {
                return false;
            }
            for k in g.adj_off[u as usize] as usize..g.adj_off[u as usize + 1] as usize {
                let (rv, cv, _) = SparseMwpmGraph::node_state_at(g.adj_to[k], 0, sc);
                if ru != rv && cu + cv > g.adj_w2[k].load(Ordering::Relaxed) as i64 {
                    return false;
                }
            }
        }
        true
    }

    fn certificate_rejects(g: &SparseMwpmGraph, defs: &[u32], sc: &SparseMwpmScratch, w: u64) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            g.verify_last_dual_certificate(defs, sc, w)
        }))
        .is_err()
    }

    #[test]
    fn hardened_certificate_rejects_infeasible_duals_inside_regions() {
        let mut sc = SparseMwpmScratch::default();
        let mut out = Vec::new();

        // A) 5-cycle of defects (w = 2) + far boundary: one surviving blossom `Z` (radius 98, empty
        //    shell). Shift 1 unit of dual from `Z` onto petal `P`: objective & every coverage seen
        //    from outside `Z` are unchanged, but the tight internal petal edges are now violated.
        let edges: Vec<_> = (0..5u32)
            .map(|i| (i, (i + 1) % 5, 2))
            .chain([(0, BOUNDARY, 50)])
            .collect();
        let defs = [0u32, 1, 2, 3, 4];
        let g = SparseMwpmGraph::from_edges(5, &edges).unwrap();
        let w = g.decode_edges(&defs, &mut sc, &mut out).unwrap();
        assert_eq!(w, 54);
        g.verify_last_dual_certificate(&defs, &sc, w);
        let z = sc.regions.iter().position(|r| r.alive && r.is_blossom).unwrap();
        assert!(sc.regions[z].base_radius >= 1 && sc.regions[z].shell_area.is_empty());
        let mut bad = sc.clone();
        let p = bad.regions[z].petals[0] as usize;
        bad.regions[p].base_radius += 1;
        bad.regions[z].base_radius -= 1;
        assert!(legacy_certificate_accepts(&g, &bad, w), "legacy check should miss petal shift");
        assert!(certificate_rejects(&g, &defs, &bad, w), "petal dual shift not rejected");
        // A') Duplicate petal entry (`[p0, p0, p2, p3, p4]`: an even, non-`T`-odd petal family).
        let mut bad = sc.clone();
        bad.regions[z].petals[1] = bad.regions[z].petals[0];
        assert!(certificate_rejects(&g, &defs, &bad, w), "duplicate petal not rejected");

        // B) Path `0 - 1 - 2 - 3 - 4` (w = 1), defects {0, 4}: leaf 0 owns shell [0, 1, 2] with
        //    arrivals [0, 2, 4]. Raising arrival(1) to 4 breaks edge (0, 1) INSIDE leaf 0.
        let edges: Vec<_> = (0..4u32).map(|i| (i, i + 1, 1)).collect();
        let g = SparseMwpmGraph::from_edges(5, &edges).unwrap();
        let defs = [0u32, 4];
        let w = g.decode_edges(&defs, &mut sc, &mut out).unwrap();
        assert_eq!(w, 4);
        g.verify_last_dual_certificate(&defs, &sc, w);
        let leaf = sc.nodes[1].region as usize;
        assert_eq!(sc.nodes[0].region as usize, leaf);
        let mut bad = sc.clone();
        bad.nodes[1].arrived_radius = bad.regions[leaf].base_radius;
        assert!(legacy_certificate_accepts(&g, &bad, w), "legacy check should miss shell arrival");
        assert!(certificate_rejects(&g, &defs, &bad, w), "intra-shell arrival violation not rejected");

        // C) Structural corruption: defect detached from its leaf, and a node owned by a dead region.
        let mut bad = sc.clone();
        bad.regions[0].shell_area.swap(0, 1);
        assert!(certificate_rejects(&g, &defs, &bad, w), "leaf without its defect not rejected");
        let mut bad = sc.clone();
        bad.regions[leaf].alive = false;
        assert!(certificate_rejects(&g, &defs, &bad, w), "dead region ownership not rejected");
    }

    /// Tower of `k` linearly nested blossoms: base triangle `{0,1,2}` + spine `0 - p_1 - ... - p_k`,
    /// with a matched defect pair `(x_j, y_j)` hanging off each `p_j` (absorbed one level at a time).
    fn nested_tower(k: usize) -> (usize, Vec<(u32, u32, u32)>, Vec<u32>) {
        let mut edges = vec![(0u32, 1u32, 1u32), (1, 2, 1), (0, 2, 1)];
        let mut defs = vec![0u32, 1, 2];
        let mut prev = 0u32;
        let mut n = 3u32;
        for _ in 0..k {
            let (p, x, y) = (n, n + 1, n + 2);
            n += 3;
            edges.extend_from_slice(&[(prev, p, 1), (p, x, 1), (p, y, 1), (x, y, 1)]);
            defs.extend_from_slice(&[x, y]);
            prev = p;
        }
        edges.push((prev, BOUNDARY, 1));
        (n as usize, edges, defs)
    }

    #[test]
    fn sparse_blossom_deep_nested_tower_no_stack_overflow() {
        let (n, edges, defs) = nested_tower(30_000);
        let g = SparseMwpmGraph::from_edges(n, &edges).unwrap();
        let mut sc = SparseMwpmScratch::default();
        let mut out = Vec::new();
        let w = g.decode_edges(&defs, &mut sc, &mut out).unwrap();
        assert_eq!(w, 60_002);
        // Blossom parents are allocated after their petals: one reverse sweep yields all depths.
        let mut depth = vec![0usize; sc.regions.len()];
        for r in (0..sc.regions.len()).rev() {
            let p = sc.regions[r].blossom_parent;
            if sc.regions[r].alive && p != NONE {
                depth[r] = depth[p as usize] + 1;
            }
        }
        assert_eq!(depth.iter().max(), Some(&30_001), "tower did not nest linearly");
        verify_edge_solution(n, &edges, &defs, &out, w);
        g.verify_last_dual_certificate(&defs, &sc, w);
        let mut pairs = Vec::new();
        assert_eq!(g.decode_pairs(&defs, &mut sc, &mut pairs).unwrap(), w);
        assert_eq!(pairs.len(), (defs.len() + 1) / 2);
    }

    #[test]
    fn bounded_mwpm_and_distance_apis_exact_and_early_exit() {
        // 1) Zero-weight edge cycle + disconnected boundary-free component + blossom triangle.
        let edges: Vec<(u32, u32, u32)> = vec![
            // Component A (with boundary, zero-weight cycle 0-1-2-0 -> boundary at 0):
            (0, BOUNDARY, 0),
            (0, 1, 0),
            (1, 2, 0),
            (2, 0, 0),
            (2, 3, 5),
            (3, 4, 3),
            (4, 5, 3),
            (3, 5, 3), // odd triangle
            // Component B (NO boundary at all):
            (6, 7, 4),
            (7, 8, 2),
        ];
        let g = SparseMwpmGraph::from_edges(9, &edges).unwrap();
        assert_eq!(g.dist_to_boundary(0), Some(0));
        assert_eq!(g.dist_to_boundary(1), Some(0));
        assert_eq!(g.dist_to_boundary(2), Some(0));
        assert_eq!(g.dist_to_boundary(3), Some(5));
        assert_eq!(g.dist_to_boundary(4), Some(8));
        assert_eq!(g.dist_to_boundary(6), None);
        assert_eq!(g.dist_to_boundary(9), None);

        let d_from_3 = g.single_source_distances(3).unwrap();
        assert_eq!(d_from_3, vec![Some(5), Some(5), Some(5), Some(0), Some(3), Some(3), None, None, None]);
        assert!(g.single_source_distances(9).is_err());

        let mut sc = SparseMwpmScratch::default();
        assert_eq!(g.dist_between_bounded(0, 4, 8, &mut sc).unwrap(), None);
        assert_eq!(g.dist_between_bounded(0, 4, 9, &mut sc).unwrap(), Some(8));
        assert_eq!(g.dist_between_bounded(6, 8, 6, &mut sc).unwrap(), None);
        assert_eq!(g.dist_between_bounded(6, 8, 7, &mut sc).unwrap(), Some(6));
        assert_eq!(g.dist_between_bounded(0, 6, u64::MAX, &mut sc).unwrap(), None);
        assert_eq!(g.dist_between_bounded(3, 3, 0, &mut sc).unwrap(), None);
        assert_eq!(g.dist_between_bounded(3, 3, 1, &mut sc).unwrap(), Some(0));
        assert!(g.dist_between_bounded(0, 9, 10, &mut sc).is_err());

        // Validation on `decode_pairs_bounded` even when `cap == 0`.
        let mut pairs = Vec::new();
        assert!(g.decode_pairs_bounded(&[9], 0, &mut sc, &mut pairs).is_err());
        assert!(g.decode_pairs_bounded(&[1, 1], 0, &mut sc, &mut pairs).is_err());
        assert!(g.decode_pairs_bounded(&[1, 9], 0, &mut sc, &mut pairs).is_err());
        assert_eq!(g.decode_pairs_bounded(&[], 0, &mut sc, &mut pairs).unwrap(), BoundedMatch::AtLeast(0));
        assert_eq!(g.decode_pairs_bounded(&[], 1, &mut sc, &mut pairs).unwrap(), BoundedMatch::Exact(0));
        assert_eq!(g.decode_pairs_bounded(&[0], 0, &mut sc, &mut pairs).unwrap(), BoundedMatch::AtLeast(0));
        assert_eq!(g.decode_pairs_bounded(&[0], 1, &mut sc, &mut pairs).unwrap(), BoundedMatch::Exact(0));
        assert_eq!(pairs, vec![(0, BOUNDARY)]);
        assert_eq!(g.decode_pairs_bounded(&[6], 0, &mut sc, &mut pairs).unwrap(), BoundedMatch::AtLeast(0));
        assert!(g.decode_pairs_bounded(&[6], 100, &mut sc, &mut pairs).is_err());

        // Odd triangle {3, 4, 5}: exact OPT = (4, 5)=3 + (3, B)=5 = 8.
        let tri_defs = [3u32, 4, 5];
        assert_eq!(g.decode_pairs(&tri_defs, &mut sc, &mut pairs).unwrap(), 8);
        assert_eq!(g.decode_pairs_bounded(&tri_defs, 0, &mut sc, &mut pairs).unwrap(), BoundedMatch::AtLeast(0));
        assert!(pairs.is_empty());
        for cap in 1..=8 {
            match g.decode_pairs_bounded(&tri_defs, cap, &mut sc, &mut pairs).unwrap() {
                BoundedMatch::AtLeast(lb) => {
                    assert!(lb >= cap && lb <= 8, "bad lower bound {lb} for cap {cap}, opt 8");
                    assert!(pairs.is_empty());
                }
                BoundedMatch::Exact(w) => panic!("unexpected Exact({w}) for cap {cap} <= opt 8"),
            }
        }
        assert_eq!(
            g.decode_pairs_bounded(&tri_defs, 9, &mut sc, &mut pairs).unwrap(),
            BoundedMatch::Exact(8)
        );
        g.verify_last_dual_certificate(&tri_defs, &sc, 8);
        assert_eq!(
            g.decode_pairs_bounded(&tri_defs, u64::MAX, &mut sc, &mut pairs).unwrap(),
            BoundedMatch::Exact(8)
        );

        // 2) Randomized fuzz across 600 graphs (including blossoms, shatterings, and zero-weights),
        //    verifying `decode_pairs_bounded` at `cap in {0, opt/2, opt-1, opt, opt+1, u64::MAX}`
        //    and `dist_between_bounded` against exact single-source Dijkstra.
        let mut rng = ShotRng::new(0xB00D_ED01);
        let mut exact_pairs = Vec::new();
        let mut bnd_pairs = Vec::new();
        let mut saw_blossom_shatter = false;
        let mut saw_early_exit = false;
        for trial in 0..600 {
            let n = 4 + (rng.next_u64() as usize % 12);
            let mut es = Vec::new();
            let m = n + (rng.next_u64() as usize % (n * 2));
            for _ in 0..m {
                let u = (rng.next_u64() as usize % n) as u32;
                let v = if rng.next_u64() % 5 == 0 {
                    BOUNDARY
                } else {
                    (rng.next_u64() as usize % n) as u32
                };
                let w = if trial % 7 == 0 && rng.next_u64() % 4 == 0 {
                    0
                } else {
                    1 + (rng.next_u64() % 20) as u32
                };
                es.push((u, v, w));
            }
            let gr = SparseMwpmGraph::from_edges(n, &es).unwrap();

            // Verify A* `dist_between_bounded` against exact `single_source_distances`.
            let s0 = (rng.next_u64() as usize % n) as u32;
            let exact_d = gr.single_source_distances(s0).unwrap();
            for t0 in 0..n as u32 {
                match exact_d[t0 as usize] {
                    None => {
                        assert_eq!(gr.dist_between_bounded(s0, t0, u64::MAX, &mut sc).unwrap(), None);
                    }
                    Some(d) => {
                        assert_eq!(gr.dist_between_bounded(s0, t0, d, &mut sc).unwrap(), None);
                        assert_eq!(gr.dist_between_bounded(s0, t0, d + 1, &mut sc).unwrap(), Some(d));
                    }
                }
            }

            let mut defs = Vec::new();
            for u in 0..n as u32 {
                if rng.next_u64() % 2 == 0 {
                    defs.push(u);
                }
            }
            let Ok(opt) = gr.decode_pairs(&defs, &mut sc, &mut exact_pairs) else {
                // Unmatchable graph: bounded must return either `AtLeast(lb >= cap)` or `Err`.
                if let Ok(bm) = gr.decode_pairs_bounded(&defs, 5, &mut sc, &mut bnd_pairs) {
                    match bm {
                        BoundedMatch::AtLeast(lb) => {
                            assert!(lb >= 5);
                            assert!(bnd_pairs.is_empty());
                        }
                        BoundedMatch::Exact(w) => panic!("unmatchable graph returned Exact({w})"),
                    }
                }
                continue;
            };
            if sc.regions.iter().any(|r| !r.alive && r.is_blossom) {
                saw_blossom_shatter = true;
            }
            for &cap in &[0, opt / 2, opt.saturating_sub(1), opt, opt + 1, u64::MAX] {
                let got = gr.decode_pairs_bounded(&defs, cap, &mut sc, &mut bnd_pairs).unwrap();
                if opt < cap {
                    assert_eq!(got, BoundedMatch::Exact(opt), "trial {trial} cap {cap} opt {opt}");
                    gr.verify_last_dual_certificate(&defs, &sc, opt);
                    assert_eq!(bnd_pairs.len(), exact_pairs.len());
                } else {
                    match got {
                        BoundedMatch::AtLeast(lb) => {
                            assert!(
                                lb >= cap && lb <= opt,
                                "trial {trial} cap {cap} opt {opt}: invalid dual bound {lb}"
                            );
                            assert!(bnd_pairs.is_empty());
                            if cap > 0 && cap < opt {
                                saw_early_exit = true;
                            }
                        }
                        BoundedMatch::Exact(w) => {
                            panic!("trial {trial} cap {cap} opt {opt}: unexpected Exact({w})");
                        }
                    }
                }
            }
        }
        assert!(saw_early_exit, "fuzz must exercise non-trivial early exits");
        assert!(saw_blossom_shatter, "fuzz must exercise blossom shattering");
    }

    #[test]
    fn sparse_blossom_edge_overrides_match_rebuilt_graph_and_restore() {
        let mut rng = ShotRng::new(0xC044_E1A7_E001);
        let mut sc = SparseMwpmScratch::default();
        let mut sc_ref = SparseMwpmScratch::default();
        let mut out_ov = Vec::new();
        let mut out_ref = Vec::new();
        let mut out_orig = Vec::new();

        for trial in 0..200 {
            let n = 6 + (rng.next_u64() % 10) as usize;
            let mut edges: Vec<(u32, u32, u32)> = Vec::new();
            // Unique unordered edges (no shadowed parallels) + boundary edges.
            for u in 0..n {
                if rng.next_u64() % 3 == 0 {
                    let w = 1 + (rng.next_u64() % 30) as u32;
                    edges.push((u as u32, BOUNDARY, w));
                }
                for v in (u + 1)..n {
                    if rng.next_u64() % 3 == 0 {
                        let w = 1 + (rng.next_u64() % 30) as u32;
                        edges.push((u as u32, v as u32, w));
                    }
                }
            }
            if edges.is_empty() {
                edges.push((0, BOUNDARY, 5));
            }
            let mut g = SparseMwpmGraph::from_edges(n, &edges).unwrap();

            // Pick 1..=6 defects.
            let mut defs = Vec::new();
            for u in 0..n {
                if rng.next_u64() % 3 == 0 && defs.len() < 6 {
                    defs.push(u as u32);
                }
            }
            let orig_res = g.decode_edges(&defs, &mut sc, &mut out_orig);

            // Pick 1..=5 random overrides (including zero weights and duplicate eid!).
            let k = 1 + (rng.next_u64() % 5) as usize;
            let mut overrides = Vec::with_capacity(k + 1);
            let mut mod_edges = edges.clone();
            for _ in 0..k {
                let eid = (rng.next_u64() % edges.len() as u64) as u32;
                let nw = if rng.next_u64() % 5 == 0 {
                    0
                } else {
                    (rng.next_u64() % 40) as u32
                };
                overrides.push((eid, nw));
                mod_edges[eid as usize].2 = nw;
            }
            // Also duplicate the first override to verify last-write-wins + reverse restore!
            let dup_eid = overrides[0].0;
            let dup_w = (rng.next_u64() % 25) as u32;
            overrides.push((dup_eid, dup_w));
            mod_edges[dup_eid as usize].2 = dup_w;

            let g_ref = SparseMwpmGraph::from_edges(n, &mod_edges).unwrap();
            let ref_res = g_ref.decode_edges(&defs, &mut sc_ref, &mut out_ref);
            let ov_res = g.decode_edges_with_overrides(&defs, &overrides, &mut sc, &mut out_ov);

            match (ref_res, ov_res) {
                (Ok(rw), Ok(ow)) => {
                    assert_eq!(ow, rw, "trial {trial}: override weight mismatch");
                    verify_edge_solution(n, &mod_edges, &defs, &out_ov, ow);
                    if defs.len() <= 10 {
                        let dp_w = dp_oracle_mwpm(n, &mod_edges, &defs);
                        assert_eq!(ow, dp_w, "trial {trial}: mismatch vs DP oracle");
                    }
                }
                (Err(_), Err(_)) => {}
                (a, b) => panic!("trial {trial}: mismatch ref={a:?} vs ov={b:?}"),
            }

            // Verify exact restoration of original graph weights after overrides!
            let mut out_after = Vec::new();
            let after_res = g.decode_edges(&defs, &mut sc, &mut out_after);
            assert_eq!(
                orig_res.ok(),
                after_res.ok(),
                "trial {trial}: graph weights not restored after overrides"
            );
        }

        // Error-path validation: out-of-range & shadowed parallel edge must return Err and restore.
        let par_edges = vec![(0, 1, 5), (0, 1, 10), (0, BOUNDARY, 4)];
        let mut gp = SparseMwpmGraph::from_edges(2, &par_edges).unwrap();
        assert!(gp
            .decode_edges_with_overrides(&[0], &[(1, 2)], &mut sc, &mut out_ov)
            .is_err());
        assert!(gp
            .decode_edges_with_overrides(&[0], &[(99, 2)], &mut sc, &mut out_ov)
            .is_err());
        assert_eq!(gp.decode_edges(&[0], &mut sc, &mut out_ov).unwrap(), 4);
    }

    #[test]
    fn run_logged_prep_graph_access_and_path_mode() {
        fn assert_sync_send_clone<T: Send + Sync + Clone>() {}
        assert_sync_send_clone::<SparseMwpmGraph>();
        assert_sync_send_clone::<SparseMwpmScratch>();

        struct NoopPrep;
        impl Prep for NoopPrep {
            fn prep(&self, _u: u32, _g: &SparseMwpmGraph) {}
        }

        // Graph with two separated components:
        // Component A (nodes 0..=4): odd triangle 0-1-2 (blossom) + tail 2-3-4-B.
        // Component B (nodes 5..=7): path 5-6-7 with boundary at 7.
        let edges = vec![
            (0, 1, 2),          // eid 0
            (1, 2, 2),          // eid 1
            (2, 0, 2),          // eid 2
            (2, 3, 3),          // eid 3
            (3, 4, 3),          // eid 4
            (4, BOUNDARY, 4),   // eid 5
            (5, 6, 3),          // eid 6
            (6, 7, 3),          // eid 7
            (7, BOUNDARY, 2),   // eid 8
        ];
        let g = SparseMwpmGraph::from_edges(8, &edges).unwrap();
        let mut sc = SparseMwpmScratch::default();

        // 1. Graph-access helpers: neighbours, star, boundary_edge, edges_at, edge_w, set_edge.
        assert_eq!(g.boundary_edge(4), Some((8, 5)));
        assert_eq!(g.boundary_edge(0), None);
        assert_eq!(g.edge_w(3), 3);
        assert_eq!(g.edge_w(5), 4);
        let mut n2: Vec<(u32, u32)> = g.neighbours(2).collect();
        n2.sort_unstable();
        assert_eq!(n2, vec![(0, 4), (1, 4), (3, 6)]);
        let mut s2: Vec<(u32, u32, u32)> = g.star(2).collect();
        s2.sort_unstable();
        assert_eq!(s2, vec![(0, 4, 2), (1, 4, 1), (3, 6, 3)]);
        let mut e4: Vec<u32> = g.edges_at(4).collect();
        e4.sort_unstable();
        assert_eq!(e4, vec![4, 5]);

        // set_edge returns old weight and updates all accessors (interior and boundary).
        assert_eq!(g.set_edge(3, 7), 3);
        assert_eq!(g.edge_w(3), 7);
        assert!(g.neighbours(2).any(|(nb, w2)| nb == 3 && w2 == 14));
        assert!(g.neighbours(3).any(|(nb, w2)| nb == 2 && w2 == 14));
        assert_eq!(g.set_edge(3, 3), 7);
        assert_eq!(g.set_edge(5, 9), 4);
        assert_eq!(g.boundary_edge(4), Some((18, 5)));
        assert_eq!(g.set_edge(5, 4), 9);

        // 2. pair_path on interior multi-hop path and boundary path.
        let mut path = Vec::new();
        let w2_int = g.pair_path(0, 4, &mut sc, &mut path).unwrap();
        assert_eq!(w2_int, 16); // 0-2 (2) + 2-3 (3) + 3-4 (3) = 8 => doubled 16
        assert_eq!(path.iter().map(|&e| u64::from(g.edge_w(e))).sum::<u64>() * 2, w2_int);
        path.clear();
        let w2_bnd = g.pair_path(5, BOUNDARY, &mut sc, &mut path).unwrap();
        assert_eq!(w2_bnd, 16); // 5-6 (3) + 6-7 (3) + 7-B (2) = 8 => doubled 16
        assert_eq!(path, vec![6, 7, 8]);

        // 3. run_logged with no-op Prep matches decode_pairs and logs clusters accurately.
        let defs = [0u32, 1, 2, 5, 7];
        let mut pairs_plain = Vec::new();
        let w_plain = g.decode_pairs(&defs, &mut sc, &mut pairs_plain).unwrap();
        let mut pairs_logged = Vec::new();
        let w_logged = g.run_logged(&defs, &NoopPrep, &mut sc, &mut pairs_logged).unwrap();
        assert_eq!(w_logged, w_plain);
        pairs_plain.sort_unstable();
        pairs_logged.sort_unstable();
        assert_eq!(pairs_logged, pairs_plain);

        // Initial defects are logged at t = 0 and separated components remain distinct in UF.
        for (i, &d) in defs.iter().enumerate() {
            assert!(sc.touch_log.iter().any(|&(v, r, t)| v == d && r == i as u32 && t == 0));
        }
        // Component A defects {0,1,2} collided (blossom) -> same UF component.
        assert_eq!(sc.find(0), sc.find(1));
        assert_eq!(sc.find(1), sc.find(2));
        // Component B defects {5,7} (indices 3, 4) did not collide with Component A.
        assert_ne!(sc.find(0), sc.find(3));
        assert_ne!(sc.find(0), sc.find(4));
        assert!(sc.last_t.iter().any(|&t| t > 0));

        // 4. Live-reweighting Prep: originally (0,1)=10, (0,B)=4, (1,B)=4 -> match both to B (w=8).
        // When vertex 0 is claimed, Prep lowers edge (0,1) from 10 to 3 -> match (0,1) (w=3)!
        struct LowerEdgePrep {
            trigger: u32,
            eid: u32,
            new_w: u32,
        }
        impl Prep for LowerEdgePrep {
            fn prep(&self, u: u32, g: &SparseMwpmGraph) {
                if u == self.trigger {
                    g.set_edge(self.eid, self.new_w);
                }
            }
        }
        let g2 = SparseMwpmGraph::from_edges(
            2,
            &[(0, 1, 10), (0, BOUNDARY, 4), (1, BOUNDARY, 4)],
        )
        .unwrap();
        let mut p_before = Vec::new();
        assert_eq!(g2.decode_pairs(&[0, 1], &mut sc, &mut p_before).unwrap(), 8);
        assert_eq!(p_before, vec![(0, BOUNDARY), (1, BOUNDARY)]);

        let prep = LowerEdgePrep { trigger: 0, eid: 0, new_w: 3 };
        let mut p_after = Vec::new();
        let w_after = g2.run_logged(&[0, 1], &prep, &mut sc, &mut p_after).unwrap();
        assert_eq!(w_after, 3);
        assert_eq!(p_after, vec![(0, 1)]);
        g2.verify_last_dual_certificate(&[0, 1], &sc, w_after);

        // Restore weight -> original matching returns.
        assert_eq!(g2.set_edge(0, 10), 3);
        assert_eq!(g2.decode_pairs(&[0, 1], &mut sc, &mut p_before).unwrap(), 8);

        // 5. PathMode::Guided (default) vs PathMode::Unguided on an equal-weight diamond tie.
        let mut g3 = SparseMwpmGraph::from_edges(
            4,
            &[
                (0, 1, 3),        // eid 0
                (1, 3, 3),        // eid 1
                (0, 2, 3),        // eid 2
                (2, 3, 3),        // eid 3
                (0, BOUNDARY, 10),
                (3, BOUNDARY, 10),
            ],
        )
        .unwrap();
        let (mut e_def, mut e_guided, mut e_unguided, mut e_pair) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let w_d = g3.decode_edges_with_overrides(&[0, 3], &[], &mut sc, &mut e_def).unwrap();
        let w_g = g3
            .decode_edges_with_overrides_mode(&[0, 3], &[], PathMode::Guided, &mut sc, &mut e_guided)
            .unwrap();
        let w_u = g3
            .decode_edges_with_overrides_mode(&[0, 3], &[], PathMode::Unguided, &mut sc, &mut e_unguided)
            .unwrap();
        let w2_p = g3.pair_path(0, 3, &mut sc, &mut e_pair).unwrap();
        assert_eq!(w_d, 6);
        assert_eq!(w_g, 6);
        assert_eq!(w_u, 6);
        assert_eq!(w2_p, 12);
        assert_eq!(e_def, e_guided);
        assert_eq!(e_unguided, e_pair);
    }

    /// Heavy multi-seed fuzz (`cargo test [--release] --lib heavy_fuzz -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn sparse_blossom_heavy_fuzz() {
        let per_seed = if cfg!(debug_assertions) { 25_000 } else { 250_000 };
        for seed in [1u64, 0xBAD_5EED, 0xDEAD_BEEF, 0x0123_4567_89AB_CDEF] {
            let st = run_fuzz(seed, per_seed);
            eprintln!(
                "seed {seed:#x}: {} instances, {} oracle-checked, {} unmatchable, {} surviving-blossom, {} shattered",
                st.instances, st.oracle_checked, st.unmatchable, st.surviving_blossoms, st.shattered_blossoms
            );
        }
    }
}
