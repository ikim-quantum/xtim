//! Exact Gidney–Jones–Shutty (2024) Magic-State Cultivation + Grafting (`d_color = 3 -> d_surface`)
//! with TRUE non-Clifford `T`/`T_DAG` gates for circuit compilation, sampling, exact coherent
//! `Z_4` state extraction, and scoring (using the Clifford `S` twin solely to build the linear
//! matching graph), Desaturation + Complementary-Gap Sparse Blossom MWPM decoding, and end-to-end
//! `d = 7` rotated surface-code logical rotation synthesis consuming real cultivated + grafted
//! magic states.
//!
//! Geometry follows `Strilanc/magic-state-cultivation` (Apache-2.0):
//! 1. Stage 1 (`d_color = 3`): unitary injection into the 7-qubit color code + injection-verification
//!    superdense SE + double-checked `H_XY` cat-state check (`15` real `T`/`T_DAG` gates).
//! 2. Stage 2 (`graft`): initialize surrounding `d_surface × d_surface` rotated surface-code qubits
//!    in `RX` (`y >= 0`) and `RZ` (`y < 0`) (matching `_escape_stage.py` `make_grow_chunk`), run
//!    `r_growing` hybrid superdense+shingle+seam rounds (`code2`), ablate red-`X` and green-`Z`
//!    color stabilizers and split left-boundary green-`Z` into 2-body `Z` edges (`code3`, a
//!    distance-`d_surface` matchable CSS code), and run `r_end` matchable rounds on `code3`.
//! 3. Decode & score: post-select cultivation and ablatable corner detectors (matching
//!    `_desaturation_sampler.py` `(color=='r' and basis=='X') or (color=='g' and basis=='Z')`),
//!    apply exact two-colouring observable gauge relabelling to interior `obs=1` edges (avoiding
//!    extra postselection or gap bias), run 2-parity hidden-node Dijkstra boundary clipping and
//!    virtual-pair-node Sparse Blossom MWPM (`decode_pairs`) twice (`L = 0` vs `L = 1`) for exact
//!    complementary gap `Δw` (dB), and evaluate exact non-Clifford fidelity `F = <T_DAG|rho|T_DAG>`
//!    and exact coherent 1-qubit pure states via `XdemSampler` + `Z_4` Gauss sum.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::time::Instant;

use xtim_rs::mwpm::{SparseMwpmGraph, SparseMwpmScratch, BOUNDARY};
use xtim_rs::open_port::{
    compile_open_port, xor_reduce_usize, Basis as OpBasis, BitMask, CodeBlock, Contract, Cx,
    FrameRegister, LPauli, LogicalCircuit, LogicalState, OpenPortGadget, OpenPortModel,
    OpenPortSpec, SeamSpec, ShotRng, SubgraphSpec, WindowMwpmScratch, WindowMwpmSet, WindowStep,
};
use xtim_rs::{
    compile_stim_to_xdem, CompileOptions, Correction, XdemFile, XdemSampler, DEFAULT_CACHE_CAP,
};

fn is_release() -> bool {
    !cfg!(debug_assertions)
}

type Coord = (i32, i32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Basis {
    X,
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Color {
    R,
    G,
    B,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum CycleKind {
    Superdense,
    BellFlaggedX,
    BellFlaggedZ,
    SuperdenseBoundaryEdge,
    Shingle,
    ShingleBoundary,
    PentagonAboveColorCode,
    TriangleAboveColorCode,
}

#[derive(Clone, Debug)]
struct Tile {
    measure: Coord,
    data: Vec<Coord>,
    basis: Basis,
    color: Option<Color>,
    cycle: CycleKind,
    lost_to_transition: bool,
}

impl Tile {
    fn data_set(&self) -> BTreeSet<Coord> {
        self.data.iter().copied().collect()
    }
}

#[derive(Clone, Debug)]
struct StabilizerPatch {
    tiles: Vec<Tile>,
    obs_x: BTreeSet<Coord>,
    obs_z: BTreeSet<Coord>,
}

impl StabilizerPatch {
    fn data_set(&self) -> BTreeSet<Coord> {
        let mut s = BTreeSet::new();
        for t in &self.tiles {
            for &q in &t.data {
                s.insert(q);
            }
        }
        s
    }

    fn used_set(&self) -> BTreeSet<Coord> {
        let mut s = self.data_set();
        for t in &self.tiles {
            s.insert(t.measure);
        }
        s
    }

    fn tile_by_measure(&self, m: Coord) -> Option<&Tile> {
        self.tiles.iter().find(|t| t.measure == m)
    }

    /// Verify CSS commutation, stabilizer independence (`n_data - 1`), and `X_L`/`Z_L` anticommutation.
    fn verify_css(&self) {
        let data: Vec<Coord> = self.data_set().into_iter().collect();
        let d2i: HashMap<Coord, usize> = data.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        let x_tiles: Vec<&Tile> = self.tiles.iter().filter(|t| t.basis == Basis::X && !t.data.is_empty()).collect();
        let z_tiles: Vec<&Tile> = self.tiles.iter().filter(|t| t.basis == Basis::Z && !t.data.is_empty()).collect();

        // No duplicate measure qubits, and measure qubits are disjoint from data qubits.
        let mut mseen = BTreeSet::new();
        for t in &self.tiles {
            assert!(mseen.insert(t.measure), "duplicate measure qubit {:?}", t.measure);
            assert!(!d2i.contains_key(&t.measure), "measure qubit {:?} overlaps data qubit", t.measure);
        }
        // X-Z stabilizer commutation.
        for xt in &x_tiles {
            let xs = xt.data_set();
            for zt in &z_tiles {
                let ov = zt.data.iter().filter(|q| xs.contains(q)).count();
                assert_eq!(ov & 1, 0, "X tile {:?} and Z tile {:?} anticommute", xt.measure, zt.measure);
            }
        }
        // Logicals commute with stabilizers and anticommute with each other.
        for xt in &x_tiles {
            let ov = xt.data.iter().filter(|q| self.obs_z.contains(q)).count();
            assert_eq!(ov & 1, 0, "X tile {:?} anticommutes with Z_L", xt.measure);
        }
        for zt in &z_tiles {
            let ov = zt.data.iter().filter(|q| self.obs_x.contains(q)).count();
            assert_eq!(ov & 1, 0, "Z tile {:?} anticommutes with X_L", zt.measure);
        }
        let log_ov = self.obs_x.iter().filter(|q| self.obs_z.contains(q)).count();
        assert_eq!(log_ov & 1, 1, "X_L and Z_L must anticommute (overlap {log_ov})");
        for q in self.obs_x.iter().chain(&self.obs_z) {
            assert!(d2i.contains_key(q), "logical qubit {q:?} not in data set");
        }
        let rx = gf2_rank(data.len(), &x_tiles.iter().map(|t| coords_to_mask(&t.data, &d2i)).collect::<Vec<_>>());
        let rz = gf2_rank(data.len(), &z_tiles.iter().map(|t| coords_to_mask(&t.data, &d2i)).collect::<Vec<_>>());
        assert_eq!(
            rx + rz + 1,
            data.len(),
            "expected k=1 CSS code: rx={rx}, rz={rz}, n_data={}",
            data.len()
        );
    }

    /// Return true iff every data qubit sits in at most 2 X-checks and at most 2 Z-checks.
    fn is_matchable_css(&self) -> bool {
        let mut x_deg: HashMap<Coord, usize> = HashMap::new();
        let mut z_deg: HashMap<Coord, usize> = HashMap::new();
        for t in &self.tiles {
            if t.data.is_empty() {
                continue;
            }
            let map = if t.basis == Basis::X { &mut x_deg } else { &mut z_deg };
            for &q in &t.data {
                *map.entry(q).or_insert(0) += 1;
            }
        }
        x_deg.values().all(|&c| c <= 2) && z_deg.values().all(|&c| c <= 2)
    }

    /// Exact code-capacity distance when matchable (shortest path on the X- and Z-matching graphs).
    fn matchable_distance(&self) -> (usize, usize) {
        assert!(self.is_matchable_css(), "code is not matchable");
        let dist_for = |check_basis: Basis, obs: &BTreeSet<Coord>| -> usize {
            // Stabilizers of `check_basis` detect errors of the opposite basis; `obs` is of `check_basis`
            // (so opposite-basis errors anticommute with `obs` iff they have odd overlap with `obs`).
            let checks: Vec<&Tile> = self
                .tiles
                .iter()
                .filter(|t| t.basis == check_basis && !t.data.is_empty())
                .collect();
            let n_v = checks.len();
            let mut q_checks: HashMap<Coord, Vec<usize>> = HashMap::new();
            for (ci, t) in checks.iter().enumerate() {
                for &q in &t.data {
                    q_checks.entry(q).or_default().push(ci);
                }
            }
            // Graph over vertices `0..=n_v` (`n_v` = boundary), parity bit `0/1` for crossing `obs`.
            // Shortest cycle from `(n_v, 0)` to `(n_v, 1)` = minimum weight logical operator!
            let mut adj: Vec<Vec<(usize, u8)>> = vec![Vec::new(); n_v + 1];
            for (&q, cs) in &q_checks {
                let flip = u8::from(obs.contains(&q));
                match cs.len() {
                    1 => {
                        let u = cs[0];
                        adj[u].push((n_v, flip));
                        adj[n_v].push((u, flip));
                    }
                    2 => {
                        let (u, v) = (cs[0], cs[1]);
                        adj[u].push((v, flip));
                        adj[v].push((u, flip));
                    }
                    _ => unreachable!(),
                }
            }
            // Also check any qubit with 0 checks (would be weight-1 logical if in `obs`).
            for &q in &self.data_set() {
                if !q_checks.contains_key(&q) && obs.contains(&q) {
                    return 1;
                }
            }
            let mut best = usize::MAX;
            let mut dist = vec![[usize::MAX; 2]; n_v + 1];
            let mut queue = std::collections::VecDeque::new();
            for start in 0..=n_v {
                for d in &mut dist {
                    *d = [usize::MAX; 2];
                }
                queue.clear();
                dist[start][0] = 0;
                queue.push_back((start, 0u8));
                while let Some((u, p)) = queue.pop_front() {
                    let du = dist[u][p as usize];
                    if du >= best {
                        continue;
                    }
                    for &(v, f) in &adj[u] {
                        let np = p ^ f;
                        if v == start && np == 1 {
                            best = best.min(du + 1);
                            continue;
                        }
                        if du + 1 < dist[v][np as usize] {
                            dist[v][np as usize] = du + 1;
                            queue.push_back((v, np));
                        }
                    }
                }
            }
            best
        };
        // Z-distance = min weight Z_L (checked by X stabilizers, anticommutes with X_L)
        let dz = dist_for(Basis::X, &self.obs_x);
        // X-distance = min weight X_L (checked by Z stabilizers, anticommutes with Z_L)
        let dx = dist_for(Basis::Z, &self.obs_z);
        (dx, dz)
    }
}

fn coords_to_mask(coords: &[Coord], map: &HashMap<Coord, usize>) -> Vec<u64> {
    let mut w = vec![0u64; map.len().div_ceil(64).max(1)];
    for c in coords {
        let idx = map[c];
        w[idx >> 6] |= 1u64 << (idx & 63);
    }
    w
}

fn gf2_rank(n_cols: usize, rows: &[Vec<u64>]) -> usize {
    let nw = n_cols.div_ceil(64).max(1);
    let mut pivs: Vec<(usize, Vec<u64>)> = Vec::new();
    for r in rows {
        let mut v = vec![0u64; nw];
        v[..r.len()].copy_from_slice(r);
        for (p, pr) in &pivs {
            if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                for i in 0..nw {
                    v[i] ^= pr[i];
                }
            }
        }
        if let Some(p) = first_one(&v) {
            pivs.push((p, v));
        }
    }
    pivs.len()
}

fn first_one(v: &[u64]) -> Option<usize> {
    for (wi, &w) in v.iter().enumerate() {
        if w != 0 {
            return Some(wi * 64 + w.trailing_zeros() as usize);
        }
    }
    None
}

/// Solve `target = XOR_{i in result} basis[i]` over GF(2), returning `Some(indices)` if in span.
fn gf2_solve(n_cols: usize, basis: &[Vec<u64>], target: &[u64]) -> Option<Vec<usize>> {
    let nw = n_cols.div_ceil(64).max(1);
    let bw = basis.len().div_ceil(64).max(1);
    let mut pivs: Vec<(usize, Vec<u64>, Vec<u64>)> = Vec::new();
    for (bi, r) in basis.iter().enumerate() {
        let mut v = vec![0u64; nw];
        v[..r.len()].copy_from_slice(r);
        let mut c = vec![0u64; bw];
        c[bi >> 6] |= 1u64 << (bi & 63);
        for (p, pr, pc) in &pivs {
            if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                for i in 0..nw {
                    v[i] ^= pr[i];
                }
                for i in 0..bw {
                    c[i] ^= pc[i];
                }
            }
        }
        if let Some(p) = first_one(&v) {
            pivs.push((p, v, c));
        }
    }
    let mut v = vec![0u64; nw];
    v[..target.len()].copy_from_slice(target);
    let mut c = vec![0u64; bw];
    for (p, pr, pc) in &pivs {
        if (v[p >> 6] >> (p & 63)) & 1 != 0 {
            for i in 0..nw {
                v[i] ^= pr[i];
            }
            for i in 0..bw {
                c[i] ^= pc[i];
            }
        }
    }
    if first_one(&v).is_some() {
        return None;
    }
    let mut out = Vec::new();
    for (wi, &word) in c.iter().enumerate() {
        let mut x = word;
        while x != 0 {
            out.push(wi * 64 + x.trailing_zeros() as usize);
            x &= x - 1;
        }
    }
    Some(out)
}

// ============================================================================
// Exact Gidney-Jones-Shutty Lattice Constructions
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ObsLoc {
    All,
    XTopZBottomRight,
    Transition,
    Right,
}

fn make_color_code(base_width: i32, obs_loc: ObsLoc) -> StabilizerPatch {
    let is_in = |(x, y): Coord| -> bool {
        y >= 0 && 3 * x >= 2 * y - 1 && 3 * x <= -3 + base_width * 6 - 2 * y
    };
    let hex_offsets: [Coord; 6] = [(2, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1)];
    let mut tiles = Vec::new();
    for x in 0..(base_width * 2) {
        for y in 0..(base_width * 2) {
            if x % 2 != 1 || y % 2 != (x / 2) % 2 {
                continue;
            }
            let c_idx = (y / 2 - i32::from((x / 2) % 2 == 1)).rem_euclid(3);
            let color = match c_idx {
                0 => Color::R,
                1 => Color::G,
                _ => Color::B,
            };
            let data: Vec<Coord> = hex_offsets
                .iter()
                .map(|&(dx, dy)| (x + dx, y + dy))
                .filter(|&q| is_in(q))
                .collect();
            if data.len() != 4 && data.len() != 6 {
                continue;
            }
            tiles.push(Tile {
                measure: (x, y),
                data: data.clone(),
                basis: Basis::X,
                color: Some(color),
                cycle: CycleKind::Superdense,
                lost_to_transition: false,
            });
            tiles.push(Tile {
                measure: (x + 1, y),
                data,
                basis: Basis::Z,
                color: Some(color),
                cycle: CycleKind::Superdense,
                lost_to_transition: false,
            });
        }
    }
    let all_data: BTreeSet<Coord> = tiles.iter().flat_map(|t| t.data.iter().copied()).collect();
    let max_y_q = *all_data.iter().max_by_key(|q| q.1).unwrap();
    let mut bottom_right: BTreeSet<Coord> = tiles
        .iter()
        .filter(|t| t.color == Some(Color::B) && t.basis == Basis::X && t.data.len() == 4)
        .flat_map(|t| [(t.measure.0, t.measure.1 + 1), (t.measure.0 + 1, t.measure.1 - 1)])
        .collect();
    bottom_right.insert(max_y_q);
    let top: BTreeSet<Coord> = all_data.iter().copied().filter(|q| q.1 == 0).collect();

    let (obs_x, obs_z) = match obs_loc {
        ObsLoc::All => (all_data.clone(), all_data),
        ObsLoc::XTopZBottomRight => (top, bottom_right),
        _ => unreachable!(),
    };
    StabilizerPatch { tiles, obs_x, obs_z }
}

/// Rotated surface code transformed by `e * (1 - 1j)` into pure integer coordinates `(x+y, y-x)`.
fn make_surface_code(width: i32, height: i32) -> StabilizerPatch {
    let mut tiles = Vec::new();
    for x in -1..width {
        for y in -1..height {
            let basis = if (x + y).rem_euclid(2) == 0 { Basis::Z } else { Basis::X };
            if (x < 0 || x >= width - 1) && basis == Basis::X {
                continue;
            }
            if (y < 0 || y >= height - 1) && basis == Basis::Z {
                continue;
            }
            // Data qubits pre-transform: (x, y), (x+1, y), (x, y+1), (x+1, y+1) in [0,w) x [0,h).
            let raw = [(x + 1, y + 1), (x, y + 1), (x, y), (x + 1, y)];
            let data: Vec<Coord> = raw
                .into_iter()
                .filter(|&(dx, dy)| dx >= 0 && dx < width && dy >= 0 && dy < height)
                .map(|(dx, dy)| (dx + dy, dy - dx))
                .collect();
            if data.len() != 2 && data.len() != 4 {
                continue;
            }
            let measure = (x + y + 1, y - x);
            tiles.push(Tile {
                measure,
                data,
                basis,
                color: None,
                cycle: CycleKind::Shingle,
                lost_to_transition: false,
            });
        }
    }
    let obs_x: BTreeSet<Coord> = (0..height).map(|y| (y, y)).collect();
    let obs_z: BTreeSet<Coord> = (0..width).map(|x| (x, -x)).collect();
    StabilizerPatch { tiles, obs_x, obs_z }
}

fn make_hybrid_color_surface_code(dcolor: i32, dsurface: i32, obs_loc: ObsLoc) -> StabilizerPatch {
    assert!(dsurface >= 2 * dcolor, "dsurface={dsurface} < 2*dcolor");
    let color_code = make_color_code(dcolor, ObsLoc::XTopZBottomRight);
    let surface_code = make_surface_code(dsurface, dsurface);

    let mut tiles = Vec::new();
    for tile in &color_code.tiles {
        if tile.basis == Basis::X && tile.data.len() == 4 && tile.color == Some(Color::B) {
            let m = tile.measure;
            let mut ext = tile.clone();
            ext.data = [(-1, 0), (0, 1), (1, 1), (2, 0), (0, -1), (1, -1)]
                .into_iter()
                .map(|(dx, dy)| (m.0 + dx, m.1 + dy))
                .collect();
            tiles.push(ext);

            let mut m2 = m;
            for k in 0..(m.0 - dcolor + 1) {
                m2.1 += 2;
                tiles.push(Tile {
                    measure: (m2.0 + 1, m2.1),
                    data: [(-1, 0), (0, -1), (0, 1), (1, -1)]
                        .into_iter()
                        .map(|(dx, dy)| (m2.0 + dx, m2.1 + dy))
                        .collect(),
                    basis: Basis::Z,
                    color: if k == 0 { Some(Color::R) } else { None },
                    cycle: CycleKind::Superdense,
                    lost_to_transition: false,
                });
                tiles.push(Tile {
                    measure: m2,
                    data: [(1, -1), (1, 1), (0, 1), (2, 0)]
                        .into_iter()
                        .map(|(dx, dy)| (m2.0 + dx, m2.1 + dy))
                        .collect(),
                    basis: Basis::X,
                    color: None,
                    cycle: CycleKind::Superdense,
                    lost_to_transition: false,
                });
            }
            m2.1 += 2;
            tiles.push(Tile {
                measure: (m2.0 + 1, m2.1),
                data: [(m2.0, m2.1 - 1), (m2.0 + 1, m2.1 - 1)].to_vec(),
                basis: Basis::Z,
                color: None,
                cycle: CycleKind::Superdense,
                lost_to_transition: false,
            });
            tiles.push(Tile {
                measure: m2,
                data: Vec::new(),
                basis: Basis::X,
                color: None,
                cycle: CycleKind::Superdense,
                lost_to_transition: false,
            });
        } else if tile.basis == Basis::Z && tile.data.len() == 4 && tile.color == Some(Color::R) {
            let m = (tile.measure.0 - 1, tile.measure.1);
            let mut ext = tile.clone();
            ext.data = [(-1, 0), (0, 1), (1, 1), (2, 0), (2, -1), (0, -1)]
                .into_iter()
                .map(|(dx, dy)| (m.0 + dx, m.1 + dy))
                .collect();
            tiles.push(ext);

            let m2 = (m.0 + 3, m.1 - 1);
            tiles.push(Tile {
                measure: m2,
                data: [(-1, 0), (0, 1), (-1, 1), (0, -1), (1, 0)]
                    .into_iter()
                    .map(|(dx, dy)| (m2.0 + dx, m2.1 + dy))
                    .collect(),
                basis: Basis::X,
                color: Some(Color::G),
                cycle: CycleKind::PentagonAboveColorCode,
                lost_to_transition: false,
            });

            let m3 = (m2.0 - 2, m2.1);
            tiles.push(Tile {
                measure: m3,
                data: [(1, 0), (-1, 0), (0, -1)]
                    .into_iter()
                    .map(|(dx, dy)| (m3.0 + dx, m3.1 + dy))
                    .collect(),
                basis: Basis::X,
                color: None,
                cycle: CycleKind::TriangleAboveColorCode,
                lost_to_transition: false,
            });
        } else {
            tiles.push(tile.clone());
        }
    }

    let mut used = BTreeSet::new();
    for t in &tiles {
        used.insert(t.measure);
        for &q in &t.data {
            used.insert(q);
        }
    }
    for tile in &surface_code.tiles {
        if !used.contains(&tile.measure) {
            let mut t = tile.clone();
            t.cycle = if t.data.len() == 4 {
                CycleKind::Shingle
            } else {
                CycleKind::ShingleBoundary
            };
            tiles.push(t);
        }
    }

    let data_set: BTreeSet<Coord> = tiles.iter().flat_map(|t| t.data.iter().copied()).collect();
    let (obs_x, obs_z) = match obs_loc {
        ObsLoc::Right => {
            let mut by_y: BTreeMap<i32, i32> = BTreeMap::new();
            for &(x, y) in &data_set {
                by_y.entry(y).and_modify(|mx| *mx = (*mx).max(x)).or_insert(x);
            }
            let ox = by_y.iter().filter(|&(&y, _)| y <= 0).map(|(&y, &x)| (x, y)).collect();
            let oz = by_y.iter().filter(|&(&y, _)| y >= 0).map(|(&y, &x)| (x, y)).collect();
            (ox, oz)
        }
        ObsLoc::Transition => {
            let mut ox = color_code.obs_x.clone();
            let mut oz = color_code.obs_z.clone();
            for &(x, y) in &data_set {
                if y == 0 && x > dcolor * 2 - 2 {
                    ox.insert((x, y));
                }
                if y == -1 && x > dcolor * 2 - 2 {
                    oz.insert((x, y));
                }
            }
            (ox, oz)
        }
        _ => unreachable!(),
    };

    StabilizerPatch { tiles, obs_x, obs_z }
}

fn make_post_escape_matchable_code(dcolor: i32, dsurface: i32) -> StabilizerPatch {
    let grown = make_hybrid_color_surface_code(dcolor, dsurface, ObsLoc::Right);

    let left_boundary_greens: BTreeSet<Coord> = grown
        .tiles
        .iter()
        .filter(|t| t.basis == Basis::Z && t.color == Some(Color::G) && t.data.len() == 4)
        .map(|t| t.measure)
        .collect();
    let near_left_boundary_blues: BTreeSet<Coord> = grown
        .tiles
        .iter()
        .filter(|t| {
            t.basis == Basis::Z
                && t.color == Some(Color::B)
                && left_boundary_greens.contains(&(t.measure.0 - 2, t.measure.1 + 1))
        })
        .map(|t| t.measure)
        .collect();
    let bottom_blues: BTreeSet<Coord> = grown
        .tiles
        .iter()
        .filter(|t| t.basis == Basis::Z && t.color == Some(Color::B) && t.data.len() == 4)
        .map(|t| t.measure)
        .collect();
    let near_bottom_greens: BTreeSet<Coord> = grown
        .tiles
        .iter()
        .filter(|t| {
            t.basis == Basis::Z
                && t.color == Some(Color::G)
                && bottom_blues.contains(&(t.measure.0 + 2, t.measure.1 - 1))
        })
        .map(|t| t.measure)
        .collect();
    let near_left_boundary_greens: BTreeSet<Coord> = grown
        .tiles
        .iter()
        .filter(|t| {
            t.basis == Basis::Z
                && t.color == Some(Color::G)
                && t.data.len() == 6
                && near_left_boundary_blues.contains(&(t.measure.0, t.measure.1 + 2))
                && !near_bottom_greens.contains(&t.measure)
        })
        .map(|t| t.measure)
        .collect();

    let mut tiles = Vec::new();
    for tile in &grown.tiles {
        let m = tile.measure;
        if near_left_boundary_greens.contains(&m) {
            let mut t = tile.clone();
            t.data = vec![(m.0, m.1 + 1), (m.0 - 1, m.1 + 1)];
            t.lost_to_transition = true;
            tiles.push(t);
        } else if left_boundary_greens.contains(&m) {
            let mut t_edge = tile.clone();
            t_edge.measure = (m.0 - 1, m.1 + 1);
            t_edge.data = vec![(m.0, m.1 + 1), (m.0 - 1, m.1 - 1)];
            t_edge.cycle = CycleKind::SuperdenseBoundaryEdge;
            tiles.push(t_edge);

            let mut t_keep = tile.clone();
            t_keep.data = vec![(m.0 + 1, m.1), (m.0, m.1 - 1)];
            tiles.push(t_keep);
        } else if near_left_boundary_blues.contains(&m) || bottom_blues.contains(&m) {
            let mut dropped = BTreeSet::from([(m.0 - 2, m.1), (m.0 - 1, m.1 + 1)]);
            if near_left_boundary_greens.contains(&(m.0, m.1 - 2)) {
                dropped.insert((m.0, m.1 - 1));
                dropped.insert((m.0 - 1, m.1 - 1));
            }
            let mut ds = tile.data_set();
            for q in dropped {
                if !ds.remove(&q) {
                    ds.insert(q);
                }
            }
            let mut t = tile.clone();
            t.data = ds.into_iter().collect();
            tiles.push(t);
        } else if near_bottom_greens.contains(&m) {
            let mut lost = true;
            if left_boundary_greens.contains(&(m.0 - 4, m.1)) {
                if let Some(other) = grown.tile_by_measure((m.0 - 2, m.1 - 3)) {
                    if other.data.len() != 5 {
                        lost = false;
                    }
                }
            }
            let mut t = tile.clone();
            t.data = vec![(m.0 + 1, m.1), (m.0, m.1 - 1)];
            t.lost_to_transition = lost;
            tiles.push(t);
        } else if tile.color == Some(Color::R) {
            let mut t = tile.clone();
            if t.basis == Basis::X {
                t.data.clear();
            }
            t.cycle = CycleKind::BellFlaggedZ;
            tiles.push(t);
        } else if tile.color == Some(Color::G) && tile.data.len() != 5 {
            let mut t = tile.clone();
            if t.basis == Basis::Z {
                t.data.clear();
            }
            t.cycle = CycleKind::BellFlaggedX;
            tiles.push(t);
        } else {
            tiles.push(tile.clone());
        }
    }

    // Desaturate tile colors in post-escape matchable code.
    for t in &mut tiles {
        t.color = None;
    }

    StabilizerPatch {
        tiles,
        obs_x: grown.obs_x,
        obs_z: grown.obs_z,
    }
}

// ============================================================================
// Exact GJS End-to-End Cultivation + Grafting Stim Circuit Builder
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DetRole {
    /// Stage-1 cultivation or round-0 code1->code2 seam detector (postselected & hidden).
    /// `basis` is `Some(X/Z)` when the check is pure CSS, or `None` for mixed `H_XY` cat checks.
    Cultivation { basis: Option<Basis> },
    /// Ablatable color-code detector (`red-X` or `green-Z`) in `r_growing` rounds — postselected
    /// AND visible to the Desaturation matcher (exact GJS `_desaturation_sampler.py`).
    AblatableCorner { basis: Basis, color: Color },
    /// Matchable / hybrid escape detector.
    Escape { basis: Basis, color: Option<Color> },
}

struct BuiltCultGraft {
    stim: String,
    n_qubits: usize,
    det_roles: Vec<DetRole>,
    det_info: Vec<String>,
}

const CORR_TAG_P_XL: f64 = 1e-30;
const CORR_TAG_P_ZL: f64 = 2e-30;
const GAP_WEIGHT_SCALE: f64 = 1000.0;

fn fmt_qs(qs: &[usize]) -> String {
    qs.iter().map(|q| q.to_string()).collect::<Vec<_>>().join(" ")
}

fn fmt_pairs(pairs: &[(usize, usize)]) -> String {
    pairs.iter().map(|(a, b)| format!("{a} {b}")).collect::<Vec<_>>().join(" ")
}

/// Emit one noisy `TICK` under Gidney's uniform depolarizing noise model:
/// - `R` -> `X_ERROR(p)`, `RX` -> `Z_ERROR(p)`
/// - `CX` -> `DEPOLARIZE2(p)`
/// - `M`/`MX` -> `X_ERROR(p)`/`Z_ERROR(p)` before measurement (plus idle `DEPOLARIZE1(p)` on all active qubits)
/// - `1Q` gates & idle active qubits -> `DEPOLARIZE1(p)`.
struct CircuitEmitter {
    stim: String,
    active: Vec<usize>,
    p: f64,
    n_meas: usize,
    det_roles: Vec<DetRole>,
    det_info: Vec<String>,
}

impl CircuitEmitter {
    fn new(p: f64) -> Self {
        Self {
            stim: String::with_capacity(1 << 16),
            active: Vec::new(),
            p,
            n_meas: 0,
            det_roles: Vec::new(),
            det_info: Vec::new(),
        }
    }

    fn activate(&mut self, qs: &[usize]) {
        for &q in qs {
            if !self.active.contains(&q) {
                self.active.push(q);
            }
        }
        self.active.sort_unstable();
    }

    fn idle_except(&self, busy: &[usize]) -> Vec<usize> {
        self.active.iter().copied().filter(|q| !busy.contains(q)).collect()
    }

    fn tick_reset(&mut self, rz: &[usize], rx: &[usize]) {
        self.activate(rz);
        self.activate(rx);
        if !rx.is_empty() {
            self.stim.push_str(&format!("RX {}\n", fmt_qs(rx)));
        }
        if !rz.is_empty() {
            self.stim.push_str(&format!("R {}\n", fmt_qs(rz)));
        }
        if self.p > 0.0 {
            if !rz.is_empty() {
                self.stim.push_str(&format!("X_ERROR({}) {}\n", self.p, fmt_qs(rz)));
            }
            if !rx.is_empty() {
                self.stim.push_str(&format!("Z_ERROR({}) {}\n", self.p, fmt_qs(rx)));
            }
            let mut busy = Vec::with_capacity(rz.len() + rx.len());
            busy.extend_from_slice(rz);
            busy.extend_from_slice(rx);
            let idle = self.idle_except(&busy);
            if !idle.is_empty() {
                self.stim.push_str(&format!("DEPOLARIZE1({}) {}\n", self.p, fmt_qs(&idle)));
            }
        }
        self.stim.push_str("TICK\n");
    }

    fn tick_cx(&mut self, pairs: &[(usize, usize)]) {
        if pairs.is_empty() {
            return;
        }
        let mut seen = BTreeSet::new();
        let mut busy = Vec::with_capacity(pairs.len() * 2);
        for &(a, b) in pairs {
            assert_ne!(a, b, "CX self-loop on {a}");
            assert!(seen.insert(a), "CX collision on qubit {a}");
            assert!(seen.insert(b), "CX collision on qubit {b}");
            busy.push(a);
            busy.push(b);
        }
        self.stim.push_str(&format!("CX {}\n", fmt_pairs(pairs)));
        if self.p > 0.0 {
            self.stim.push_str(&format!("DEPOLARIZE2({}) {}\n", self.p, fmt_pairs(pairs)));
            let idle = self.idle_except(&busy);
            if !idle.is_empty() {
                self.stim.push_str(&format!("DEPOLARIZE1({}) {}\n", self.p, fmt_qs(&idle)));
            }
        }
        self.stim.push_str("TICK\n");
    }

    fn tick_1q_gate(&mut self, gate_lines: &[(&str, &[usize])]) {
        for &(g, qs) in gate_lines {
            if !qs.is_empty() {
                self.stim.push_str(&format!("{g} {}\n", fmt_qs(qs)));
            }
        }
        if self.p > 0.0 && !self.active.is_empty() {
            self.stim.push_str(&format!("DEPOLARIZE1({}) {}\n", self.p, fmt_qs(&self.active)));
        }
        self.stim.push_str("TICK\n");
    }

    fn tick_meas(&mut self, mz: &[usize], mx: &[usize]) -> (Vec<usize>, Vec<usize>) {
        let mut rec_z = Vec::with_capacity(mz.len());
        let mut rec_x = Vec::with_capacity(mx.len());
        if !mz.is_empty() {
            if self.p > 0.0 {
                self.stim.push_str(&format!("X_ERROR({}) {}\n", self.p, fmt_qs(mz)));
            }
            self.stim.push_str(&format!("M {}\n", fmt_qs(mz)));
            for _ in mz {
                rec_z.push(self.n_meas);
                self.n_meas += 1;
            }
        }
        if !mx.is_empty() {
            if self.p > 0.0 {
                self.stim.push_str(&format!("Z_ERROR({}) {}\n", self.p, fmt_qs(mx)));
            }
            self.stim.push_str(&format!("MX {}\n", fmt_qs(mx)));
            for _ in mx {
                rec_x.push(self.n_meas);
                self.n_meas += 1;
            }
        }
        if self.p > 0.0 && !self.active.is_empty() {
            self.stim.push_str(&format!("DEPOLARIZE1({}) {}\n", self.p, fmt_qs(&self.active)));
        }
        self.stim.push_str("TICK\n");
        (rec_z, rec_x)
    }

    fn emit_detector(&mut self, recs: &[usize], role: DetRole, info: String) -> usize {
        let id = self.det_roles.len();
        self.stim.push_str("DETECTOR");
        for &r in recs {
            let back = self.n_meas - r;
            self.stim.push_str(&format!(" rec[-{back}]"));
        }
        self.stim.push('\n');
        self.det_roles.push(role);
        self.det_info.push(info);
        id
    }

    fn emit_mpp(&mut self, pauli_str: &str) -> usize {
        self.stim.push_str(&format!("MPP {pauli_str}\n"));
        let r = self.n_meas;
        self.n_meas += 1;
        r
    }

    fn emit_observable(&mut self, obs_id: usize, recs: &[usize]) {
        self.stim.push_str(&format!("OBSERVABLE_INCLUDE({obs_id})"));
        for &r in recs {
            let back = self.n_meas - r;
            self.stim.push_str(&format!(" rec[-{back}]"));
        }
        self.stim.push('\n');
    }
}

/// Result of one GJS hybrid/matchable round:
/// - `meas_recs`: `tile.measure -> rec_id` (raw measurement outcome of that tile = `measure_flow` of input stabilizer)
/// - `prep_recs`: `tile.measure -> Vec<rec_id>` (exact `prepare_flow`: measurement recs giving the
///   eigenvalue of that output stabilizer AFTER the round, computed automatically by forward Clifford
///   propagation of the initialized ancilla stabilizers `RX`/`RZ` through the 8 `CX` layers!).
struct HybridRoundOut {
    meas_recs: BTreeMap<Coord, usize>,
    prep_recs: BTreeMap<Coord, Vec<usize>>,
}

/// Emit one GJS hybrid/matchable round (`make_hybrid_code_round_chunk`), returning both its
/// `measure_flow` (`meas_recs`) and exact forward-propagated `prepare_flow` (`prep_recs`).
fn emit_hybrid_round(
    em: &mut CircuitEmitter,
    code: &StabilizerPatch,
    c2q: &BTreeMap<Coord, usize>,
) -> HybridRoundOut {
    let mut bell_pairs: Vec<(Coord, Coord)> = Vec::new();
    for t in &code.tiles {
        if t.basis == Basis::X
            && matches!(
                t.cycle,
                CycleKind::Superdense | CycleKind::BellFlaggedX | CycleKind::BellFlaggedZ
            )
        {
            bell_pairs.push((t.measure, (t.measure.0 + 1, t.measure.1)));
        }
    }

    let mut cx: [Vec<(Coord, Coord)>; 8] = Default::default();
    cx[0] = bell_pairs.clone();
    cx[7] = bell_pairs;

    for tile in &code.tiles {
        let ds = tile.data_set();
        let tile_cx = |out: &mut Vec<(Coord, Coord)>, a: Coord, b: Coord, rev: bool| {
            let (u, v) = if rev { (b, a) } else { (a, b) };
            if ds.contains(&u) || ds.contains(&v) {
                out.push((u, v));
            }
        };
        let m = tile.measure;
        match (tile.basis, tile.cycle) {
            (Basis::X, CycleKind::Superdense | CycleKind::BellFlaggedX) => {
                tile_cx(&mut cx[1], m, (m.0 - 1, m.1), false);
                tile_cx(&mut cx[1], (m.0 + 1, m.1), (m.0 + 2, m.1), false);
                tile_cx(&mut cx[2], m, (m.0, m.1 + 1), false);
                tile_cx(&mut cx[2], (m.0 + 1, m.1), (m.0 + 1, m.1 + 1), false);
                tile_cx(&mut cx[3], m, (m.0, m.1 - 1), false);
                tile_cx(&mut cx[3], (m.0 + 1, m.1), (m.0 + 1, m.1 - 1), false);
            }
            (Basis::Z, CycleKind::Shingle) => {
                tile_cx(&mut cx[3], (m.0, m.1 - 1), m, false);
                tile_cx(&mut cx[4], (m.0 + 1, m.1), m, false);
                tile_cx(&mut cx[5], (m.0 - 1, m.1), m, false);
                tile_cx(&mut cx[7], (m.0, m.1 + 1), m, false);
            }
            (Basis::X, CycleKind::Shingle) => {
                tile_cx(&mut cx[3], m, (m.0, m.1 - 1), false);
                tile_cx(&mut cx[4], m, (m.0 - 1, m.1), false);
                tile_cx(&mut cx[5], m, (m.0 + 1, m.1), false);
                tile_cx(&mut cx[7], m, (m.0, m.1 + 1), false);
            }
            (b, CycleKind::ShingleBoundary) => {
                let rev = b == Basis::Z;
                let dy = if ds.contains(&(m.0, m.1 - 1)) { -1 } else { 1 };
                let dx = if ds.contains(&(m.0 - 1, m.1)) { -1 } else { 1 };
                tile_cx(&mut cx[0], m, (m.0, m.1 + dy), rev);
                tile_cx(&mut cx[1], m, (m.0 + dx, m.1), rev);
            }
            (Basis::X, CycleKind::PentagonAboveColorCode) => {
                cx[0].push((m, (m.0 + 1, m.1)));
                cx[2].push(((m.0 - 1, m.1), (m.0 - 1, m.1 + 1)));
                cx[2].push((m, (m.0, m.1 + 1)));
                cx[3].push((m, (m.0, m.1 - 1)));
                cx[4].push((m, (m.0 - 1, m.1)));
                cx[5].push(((m.0 - 1, m.1), (m.0 - 1, m.1 + 1)));
            }
            (Basis::X, CycleKind::TriangleAboveColorCode) => {
                cx[0].push((m, (m.0 + 1, m.1)));
                cx[2].push((m, (m.0, m.1 - 1)));
                cx[3].push((m, (m.0 - 1, m.1)));
            }
            (Basis::Z, CycleKind::Superdense | CycleKind::BellFlaggedZ) => {
                let mx = (m.0 - 1, m.1);
                tile_cx(&mut cx[4], mx, (mx.0 - 1, mx.1), true);
                tile_cx(&mut cx[4], (mx.0 + 1, mx.1), (mx.0 + 2, mx.1), true);
                tile_cx(&mut cx[5], mx, (mx.0, mx.1 + 1), true);
                tile_cx(&mut cx[5], (mx.0 + 1, mx.1), (mx.0 + 1, mx.1 + 1), true);
                tile_cx(&mut cx[6], mx, (mx.0, mx.1 - 1), true);
                tile_cx(&mut cx[6], (mx.0 + 1, mx.1), (mx.0 + 1, mx.1 - 1), true);
            }
            (Basis::X, CycleKind::BellFlaggedZ) | (Basis::Z, CycleKind::BellFlaggedX) => {}
            (Basis::Z, CycleKind::SuperdenseBoundaryEdge) => {
                cx[2].push(((m.0, m.1 - 1), m));
                cx[3].push(((m.0 + 1, m.1), m));
                cx[4].push(((m.0, m.1 - 2), (m.0, m.1 - 1)));
                cx[5].push(((m.0, m.1 - 1), m));
                cx[6].push(((m.0, m.1 - 2), (m.0, m.1 - 1)));
            }
            other => panic!("unexpected tile (basis, cycle): {other:?}"),
        }
    }

    let mx_coords: Vec<Coord> = code.tiles.iter().filter(|t| t.basis == Basis::X).map(|t| t.measure).collect();
    let mz_coords: Vec<Coord> = code.tiles.iter().filter(|t| t.basis == Basis::Z).map(|t| t.measure).collect();
    let mx_qs: Vec<usize> = mx_coords.iter().map(|c| c2q[c]).collect();
    let mz_qs: Vec<usize> = mz_coords.iter().map(|c| c2q[c]).collect();

    em.tick_reset(&mz_qs, &mx_qs);
    for layer in &cx {
        let pairs: Vec<(usize, usize)> = layer.iter().map(|&(a, b)| (c2q[&a], c2q[&b])).collect();
        em.tick_cx(&pairs);
    }
    let (rz, rx) = em.tick_meas(&mz_qs, &mx_qs);

    let mut meas_recs = BTreeMap::new();
    for (&c, &r) in mz_coords.iter().zip(&rz) {
        meas_recs.insert(c, r);
    }
    for (&c, &r) in mx_coords.iter().zip(&rx) {
        meas_recs.insert(c, r);
    }

    // Compute exact `prepare_flow` for every tile by propagating each initialized ancilla
    // stabilizer (`X(m)` for `RX` tiles, `Z(m)` for `RZ` tiles) forward through `cx[0]..cx[7]`.
    // Because the circuit is pure CNOT (`X` -> `X`, `Z` -> `Z`), each basis propagates cleanly!
    let data_set = code.data_set();
    let mx_set: BTreeSet<Coord> = mx_coords.iter().copied().collect();
    let mz_set: BTreeSet<Coord> = mz_coords.iter().copied().collect();
    let mut prep_recs: BTreeMap<Coord, Vec<usize>> = BTreeMap::new();

    for t in &code.tiles {
        let mut supp = BTreeSet::new();
        supp.insert(t.measure);
        for layer in &cx {
            for &(c, tgt) in layer {
                match t.basis {
                    Basis::X => {
                        if supp.contains(&c) {
                            if !supp.remove(&tgt) {
                                supp.insert(tgt);
                            }
                        }
                    }
                    Basis::Z => {
                        if supp.contains(&tgt) {
                            if !supp.remove(&c) {
                                supp.insert(c);
                            }
                        }
                    }
                }
            }
        }
        let mut out_data = BTreeSet::new();
        let mut out_recs = Vec::new();
        for q in supp {
            if data_set.contains(&q) {
                out_data.insert(q);
            } else if (t.basis == Basis::X && mx_set.contains(&q))
                || (t.basis == Basis::Z && mz_set.contains(&q))
            {
                out_recs.push(meas_recs[&q]);
            } else {
                panic!(
                    "ancilla {:?} ({:?}) leaked onto unmeasured/wrong-basis qubit {q:?}",
                    t.measure, t.basis
                );
            }
        }
        assert_eq!(
            out_data,
            t.data_set(),
            "prepare_flow data mismatch on tile {:?} ({:?})",
            t.measure,
            t.basis
        );
        prep_recs.insert(t.measure, out_recs);
    }

    HybridRoundOut { meas_recs, prep_recs }
}

fn tile_det_role(t: &Tile) -> DetRole {
    match (t.basis, t.color) {
        (Basis::X, Some(Color::R)) => DetRole::AblatableCorner { basis: Basis::X, color: Color::R },
        (Basis::Z, Some(Color::G)) => DetRole::AblatableCorner { basis: Basis::Z, color: Color::G },
        (basis, color) => DetRole::Escape { basis, color },
    }
}

/// Build the complete Gidney–Jones–Shutty `inject[unitary] + double-cat cultivate(d=3) + graft(3 -> d_surface)`
/// Stim circuit with uniform depolarizing noise `p`, supporting both:
/// - `use_t_gates = true`: TRUE non-Clifford `|T>` state (`15` `T`/`T_DAG` gates + final `TPP` check)
/// - `use_t_gates = false`: Gidney's Clifford `|+i>` stand-in (`S`/`S_DAG` + final `MPP Y_L`)
fn build_gjs_cultivation_grafting(
    dsurface: i32,
    r_growing: usize,
    r_end: usize,
    p: f64,
    use_t_gates: bool,
) -> BuiltCultGraft {
    assert!(dsurface >= 6 && r_growing >= 1);
    let code1 = make_color_code(3, ObsLoc::XTopZBottomRight);
    let code2_trans = make_hybrid_color_surface_code(3, dsurface, ObsLoc::Transition);
    let code2 = make_hybrid_color_surface_code(3, dsurface, ObsLoc::Right);
    let code3 = make_post_escape_matchable_code(3, dsurface);

    // Assign canonical qubit indices: keep exact 0..15 numbering for the d=3 cultivation patch,
    // then assign deterministic coordinate-sorted indices to all remaining grafting qubits.
    let cult_coords: [Coord; 15] = [
        (0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (1, 3),
        (2, 0), (2, 1), (2, 2), (2, 3),
        (3, 0), (3, 1), (3, 2),
        (4, 0), (4, 1),
    ];
    let mut c2q: BTreeMap<Coord, usize> = BTreeMap::new();
    for (i, &c) in cult_coords.iter().enumerate() {
        c2q.insert(c, i);
    }
    let mut all_coords: BTreeSet<Coord> = BTreeSet::new();
    all_coords.extend(code1.used_set());
    all_coords.extend(code2.used_set());
    all_coords.extend(code3.used_set());
    for c in all_coords {
        let next_id = c2q.len();
        c2q.entry(c).or_insert(next_id);
    }
    let n_qubits = c2q.len();

    let mut em = CircuitEmitter::new(p);

    // ------------------------------------------------------------------------
    // Stage 1: Exact GJS d=3 unitary injection + superdense SE + double-cat check
    // ------------------------------------------------------------------------
    // Activate the 15 cultivation qubits (note qubits 1 and 9 idle during initial reset, matching GJS).
    em.activate(&(0..15).collect::<Vec<_>>());
    em.tick_reset(&[11, 8, 6], &[7, 10, 12, 3, 2, 4, 14, 0, 5, 13]);
    em.tick_cx(&[(7, 11), (10, 6), (12, 8)]);
    em.tick_cx(&[(7, 8), (10, 11)]);
    em.tick_cx(&[(7, 6), (12, 11)]);
    em.tick_cx(&[(2, 6), (4, 8), (14, 11)]);
    em.tick_cx(&[(6, 2), (8, 4), (11, 14)]);
    em.tick_cx(&[(3, 4), (13, 14)]);
    em.tick_cx(&[(3, 2), (14, 13)]);
    em.tick_cx(&[(4, 3)]);
    em.tick_cx(&[(2, 3)]);
    if use_t_gates {
        em.tick_1q_gate(&[("T_DAG", &[3])]);
    } else {
        em.tick_1q_gate(&[("S_DAG", &[3])]);
    }
    em.tick_cx(&[(2, 3)]);
    em.tick_cx(&[(4, 3)]);
    em.tick_cx(&[(0, 2), (5, 4)]);
    em.tick_cx(&[(2, 0), (4, 5)]);

    // Injection-verification superdense cycle.
    em.tick_reset(&[6, 14, 8, 9], &[2, 11, 4]);
    em.tick_cx(&[(2, 6), (4, 8), (5, 9), (11, 14)]);
    em.tick_cx(&[(2, 0), (6, 10), (8, 12), (9, 5), (11, 7)]);
    em.tick_cx(&[(2, 3), (6, 7), (8, 9), (11, 12)]);
    em.tick_cx(&[(4, 3), (8, 7), (11, 10), (14, 13)]);
    em.tick_cx(&[(3, 4), (7, 8), (10, 11), (13, 14)]);
    em.tick_cx(&[(0, 2), (7, 11), (10, 6), (12, 8)]);
    em.tick_cx(&[(3, 2), (7, 6), (9, 8), (12, 11)]);
    em.tick_cx(&[(2, 6), (4, 8), (11, 14)]);
    let (rz0, rx0) = em.tick_meas(&[6, 14, 8, 5], &[2, 11, 4]);
    // rz0 = [Z_red(2,0), Z_blue(4,1), Z_green(2,2), flag(1,3)]
    // rx0 = [X_red(1,0), X_blue(3,1), X_green(1,2)]
    for (k, &r) in rz0.iter().enumerate() {
        em.emit_detector(&[r], DetRole::Cultivation { basis: Some(Basis::Z) }, format!("cult_init_z{k}"));
    }
    for (k, &r) in rx0.iter().enumerate() {
        em.emit_detector(&[r], DetRole::Cultivation { basis: Some(Basis::X) }, format!("cult_init_x{k}"));
    }
    let (rec_z_red, rec_z_blue, rec_z_green) = (rz0[0], rz0[1], rz0[2]);
    let (rec_x_red, rec_x_blue, rec_x_green) = (rx0[0], rx0[1], rx0[2]);

    // Double-checked H_XY cat-state check.
    let d3_data = [0, 3, 7, 9, 10, 12, 13];
    em.tick_reset(&[], &[14, 11, 6, 2, 8, 1]);
    if use_t_gates {
        em.tick_1q_gate(&[("T_DAG", &d3_data)]);
    } else {
        em.tick_1q_gate(&[("S_DAG", &d3_data)]);
    }
    em.tick_cx(&[(1, 0), (2, 3), (6, 7), (8, 9), (11, 10), (14, 13)]);
    em.tick_cx(&[(3, 1), (7, 8), (11, 14)]);
    em.tick_cx(&[(7, 3), (11, 12)]);
    em.tick_cx(&[(7, 11)]);
    let (_, rx_flag) = em.tick_meas(&[], &[7]);
    let rec_flag = rx_flag[0];
    em.tick_reset(&[], &[7]);
    em.tick_cx(&[(7, 11)]);
    em.tick_cx(&[(7, 3), (11, 12)]);
    em.tick_cx(&[(3, 1), (7, 8), (11, 14)]);
    em.tick_cx(&[(1, 0), (2, 3), (6, 7), (8, 9), (11, 10), (14, 13)]);
    if use_t_gates {
        em.tick_1q_gate(&[("T", &d3_data)]);
    } else {
        em.tick_1q_gate(&[("S", &d3_data)]);
    }
    let (_, rx_cat) = em.tick_meas(&[], &[14, 11, 6, 2, 8, 1]);
    em.emit_detector(&[rec_x_blue, rec_x_green, rec_flag], DetRole::Cultivation { basis: None }, "cult_cat_flag".into());
    em.emit_detector(&[rx_cat[0]], DetRole::Cultivation { basis: None }, "cult_cat_0".into());
    em.emit_detector(&[rx_cat[1]], DetRole::Cultivation { basis: None }, "cult_cat_1".into());
    em.emit_detector(&[rx_cat[2], rec_flag], DetRole::Cultivation { basis: None }, "cult_cat_2".into());
    em.emit_detector(&[rx_cat[3]], DetRole::Cultivation { basis: None }, "cult_cat_3".into());
    em.emit_detector(&[rx_cat[4]], DetRole::Cultivation { basis: None }, "cult_cat_4".into());
    em.emit_detector(&[rx_cat[5]], DetRole::Cultivation { basis: None }, "cult_cat_5".into());

    // State of code1 stabilizers right after double-cat check:
    let mut prev_code1_recs: BTreeMap<Coord, Vec<usize>> = BTreeMap::new();
    prev_code1_recs.insert((1, 0), vec![rec_x_red, rec_flag]);
    prev_code1_recs.insert((1, 2), vec![rec_x_green, rec_flag]);
    prev_code1_recs.insert((3, 1), vec![rec_x_blue, rec_flag]);
    prev_code1_recs.insert((2, 0), vec![rec_z_red]);
    prev_code1_recs.insert((2, 2), vec![rec_z_green]);
    prev_code1_recs.insert((4, 1), vec![rec_z_blue]);

    // Observable frame for `code1b` (`obs_location = XTopZBottomRight`):
    // - `X_L(top) = X_L(all) * X_green`
    // - `Z_L(bottom-right) = Z_L(all) * Z_red`
    // And after double-cat: `Y_L(all) = rec_x_blue ^ rec_x_green ^ rx_cat[0] ^ rx_cat[1] ^ rx_cat[4] ^ rx_cat[5]`.
    let mut obs_recs: Vec<usize> = vec![
        rec_x_blue, rec_x_green, rx_cat[0], rx_cat[1], rx_cat[4], rx_cat[5],
    ];
    // Reflow from `code1a (all)` -> `code1b (x-top-z-bottom-right)`: multiply by `X_green` and `Z_red`!
    obs_recs.extend_from_slice(&prev_code1_recs[&(1, 2)]);
    obs_recs.extend_from_slice(&prev_code1_recs[&(2, 0)]);

    // ------------------------------------------------------------------------
    // Stage 2: Grow `code1 -> code2` (initialize surrounding surface-code data qubits)
    // ------------------------------------------------------------------------
    let c1_data = code1.data_set();
    let c2_data = code2.data_set();
    let mut init_basis: BTreeMap<Coord, Basis> = BTreeMap::new();
    let (mut new_rz, mut new_rx) = (Vec::new(), Vec::new());
    for &q in c2_data.difference(&c1_data) {
        if q.1 < 0 {
            init_basis.insert(q, Basis::Z);
            new_rz.push(c2q[&q]);
        } else {
            init_basis.insert(q, Basis::X);
            new_rx.push(c2q[&q]);
        }
    }
    // Activate all code2/code3 qubits now as we grow into the full patch.
    let all_patch_qs: Vec<usize> = (0..n_qubits).collect();
    em.activate(&all_patch_qs);
    em.tick_reset(&new_rz, &new_rx);

    // Round 0 of `code2` (growing + obs transition `code2_trans -> code2` right boundary).
    let r0 = emit_hybrid_round(&mut em, &code2, &c2q);
    for t in &code2.tiles {
        let r_cur = r0.meas_recs[&t.measure];
        if t.data.is_empty() {
            em.emit_detector(&[r_cur], tile_det_role(t), format!("r0_flag_{:?}_{:?}", t.basis, t.measure));
            continue;
        }
        let det = t.data.iter().all(|q| init_basis.get(q).copied().unwrap_or(t.basis) == t.basis);
        if det {
            let mut recs = vec![r_cur];
            // In GJS (`make_chunk_d3_double_cat_check` + `flow_to_extra_coords`), the 6 round-0
            // detectors stitched to `code1` outgoing flows inherit `stage=cultivation` (`coords[4] = -9`)
            // and MUST be postselected to catch faults in the final `T^⊗7` layer of double-cat check!
            let role = if let Some(prev) = prev_code1_recs.get(&t.measure) {
                recs.extend_from_slice(prev);
                DetRole::Cultivation { basis: Some(t.basis) }
            } else {
                tile_det_role(t)
            };
            em.emit_detector(&recs, role, format!("r0_{:?}_{:?}", t.basis, t.measure));
        }
    }

    // Solve `obs(code2_right) ^ obs(code2_trans)` in terms of `code2` round-0 stabilizer measurements!
    // IMPORTANT: `obs_right` after round 0 is related to `obs_trans` before round 0 by the *output*
    // stabilizers (`r0.prep_recs` if we tracked post-round, or `r0.meas_recs` for pre-round since
    // `code2` round 0 preserves `X_L(right)` and `Z_L(right)` directly!).
    let c2_data_vec: Vec<Coord> = c2_data.iter().copied().collect();
    let c2_d2i: HashMap<Coord, usize> = c2_data_vec.iter().enumerate().map(|(i, &c)| (c, i)).collect();
    let x2_tiles: Vec<&Tile> = code2.tiles.iter().filter(|t| t.basis == Basis::X && !t.data.is_empty()).collect();
    let z2_tiles: Vec<&Tile> = code2.tiles.iter().filter(|t| t.basis == Basis::Z && !t.data.is_empty()).collect();
    let x2_masks: Vec<Vec<u64>> = x2_tiles.iter().map(|t| coords_to_mask(&t.data, &c2_d2i)).collect();
    let z2_masks: Vec<Vec<u64>> = z2_tiles.iter().map(|t| coords_to_mask(&t.data, &c2_d2i)).collect();

    let diff_x: Vec<Coord> = code2.obs_x.symmetric_difference(&code2_trans.obs_x).copied().collect();
    let diff_z: Vec<Coord> = code2.obs_z.symmetric_difference(&code2_trans.obs_z).copied().collect();
    let x_sweep = gf2_solve(c2_data_vec.len(), &x2_masks, &coords_to_mask(&diff_x, &c2_d2i))
        .expect("X_L(right) ^ X_L(transition) must lie in code2 X-stabilizer span");
    let z_sweep = gf2_solve(c2_data_vec.len(), &z2_masks, &coords_to_mask(&diff_z, &c2_d2i))
        .expect("Z_L(right) ^ Z_L(transition) must lie in code2 Z-stabilizer span");
    let mut z_frame_recs: Vec<usize> = vec![rec_z_red];
    for idx in x_sweep {
        obs_recs.push(r0.meas_recs[&x2_tiles[idx].measure]);
    }
    for idx in z_sweep {
        let r = r0.meas_recs[&z2_tiles[idx].measure];
        z_frame_recs.push(r);
        if !use_t_gates {
            obs_recs.push(r);
        }
    }
    let mut prev_prep = r0.prep_recs;

    // Remaining `r_growing - 1` hybrid rounds on `code2`.
    for rg in 1..r_growing {
        let cur = emit_hybrid_round(&mut em, &code2, &c2q);
        for t in &code2.tiles {
            let r_cur = cur.meas_recs[&t.measure];
            if t.data.is_empty() {
                em.emit_detector(&[r_cur], tile_det_role(t), format!("r{rg}_flag_{:?}_{:?}", t.basis, t.measure));
            } else {
                let mut recs = vec![r_cur];
                recs.extend_from_slice(&prev_prep[&t.measure]);
                em.emit_detector(&recs, tile_det_role(t), format!("r{rg}_{:?}_{:?}", t.basis, t.measure));
            }
        }
        prev_prep = cur.prep_recs;
    }

    // ------------------------------------------------------------------------
    // Stage 3: Ablation transition `code2 -> code3` (matchable post-escape code)
    // ------------------------------------------------------------------------
    let cur = emit_hybrid_round(&mut em, &code3, &c2q);
    for t in &code3.tiles {
        if t.data.is_empty() {
            em.emit_detector(&[cur.meas_recs[&t.measure]], tile_det_role(t), format!("trans_flag_{:?}_{:?}", t.basis, t.measure));
        }
    }
    let c3_data_vec: Vec<Coord> = code3.data_set().into_iter().collect();
    let c3_d2i: HashMap<Coord, usize> = c3_data_vec.iter().enumerate().map(|(i, &c)| (c, i)).collect();
    for basis in [Basis::X, Basis::Z] {
        let c3_tiles: Vec<&Tile> = code3
            .tiles
            .iter()
            .filter(|t| t.basis == basis && !t.data.is_empty())
            .collect();
        let c3_masks: Vec<Vec<u64>> = c3_tiles.iter().map(|t| coords_to_mask(&t.data, &c3_d2i)).collect();
        for t2 in code2.tiles.iter().filter(|t| t.basis == basis && !t.data.is_empty()) {
            let should_discard = code3
                .tile_by_measure(t2.measure)
                .map_or(true, |t3| t3.data.is_empty() || t3.lost_to_transition);
            if should_discard {
                continue;
            }
            if let Some(decomp) = gf2_solve(c3_data_vec.len(), &c3_masks, &coords_to_mask(&t2.data, &c3_d2i)) {
                let mut recs = prev_prep[&t2.measure].clone();
                for idx in decomp {
                    recs.push(cur.meas_recs[&c3_tiles[idx].measure]);
                }
                let role = if matches!(tile_det_role(t2), DetRole::AblatableCorner { .. }) {
                    tile_det_role(t2)
                } else {
                    DetRole::Escape { basis, color: None }
                };
                em.emit_detector(&recs, role, format!("trans_{:?}_{:?}", basis, t2.measure));
            }
        }
    }
    prev_prep = cur.prep_recs;

    // `r_end` matchable rounds on `code3`.
    for re in 0..r_end {
        let cur = emit_hybrid_round(&mut em, &code3, &c2q);
        for t in &code3.tiles {
            let r_cur = cur.meas_recs[&t.measure];
            if t.data.is_empty() {
                em.emit_detector(&[r_cur], DetRole::Escape { basis: t.basis, color: None }, format!("end{re}_flag_{:?}_{:?}", t.basis, t.measure));
            } else {
                let mut recs = vec![r_cur];
                recs.extend_from_slice(&prev_prep[&t.measure]);
                em.emit_detector(&recs, DetRole::Escape { basis: t.basis, color: None }, format!("end{re}_{:?}_{:?}", t.basis, t.measure));
            }
        }
        prev_prep = cur.prep_recs;
    }

    // ------------------------------------------------------------------------
    // Noiseless closing `code3` stabilizer checks + logical `|T>` / `|+i>` observable
    // ------------------------------------------------------------------------
    for t in &code3.tiles {
        if t.data.is_empty() {
            continue;
        }
        let ch = if t.basis == Basis::X { 'X' } else { 'Z' };
        let pauli = t
            .data
            .iter()
            .map(|c| format!("{ch}{}", c2q[c]))
            .collect::<Vec<_>>()
            .join("*");
        let r_end_mpp = em.emit_mpp(&pauli);
        let mut recs = vec![r_end_mpp];
        recs.extend_from_slice(&prev_prep[&t.measure]);
        em.emit_detector(&recs, DetRole::Escape { basis: t.basis, color: None }, format!("close_{:?}_{:?}", t.basis, t.measure));
    }

    // Build `Y_L = i X_L Z_L` (product of `code3.obs_x` and `code3.obs_z`) and `Z_L = code3.obs_z`.
    let zl_str = code3
        .obs_z
        .iter()
        .map(|c| format!("Z{}", c2q[c]))
        .collect::<Vec<_>>()
        .join("*");
    let mut yl_terms = Vec::new();
    for &c in code3.obs_x.union(&code3.obs_z) {
        let in_x = code3.obs_x.contains(&c);
        let in_z = code3.obs_z.contains(&c);
        let ch = match (in_x, in_z) {
            (true, true) => 'Y',
            (true, false) => 'X',
            (false, true) => 'Z',
            _ => unreachable!(),
        };
        yl_terms.push(format!("{ch}{}", c2q[&c]));
    }
    let yl_str = yl_terms.join("*");

    let ox_qs: Vec<usize> = code3.obs_x.iter().map(|c| c2q[c]).collect();
    let oz_qs: Vec<usize> = code3.obs_z.iter().map(|c| c2q[c]).collect();

    if use_t_gates {
        // Close the `Z_L` Pauli frame (`X_L^{z_frame}`) so `Z_L(right)` always has deterministic `+`
        // sign relative to `Z_L(code1)` before applying logical `TPP_DAG(Z_L)`.
        obs_recs.push(rec_z_red); // cancels the earlier `rec_z_red` mod 2
        for &r in &z_frame_recs {
            let back = em.n_meas - r;
            em.stim.push_str("CX");
            for &q in &ox_qs {
                em.stim.push_str(&format!(" rec[-{back}] {q}"));
            }
            em.stim.push('\n');
        }
        // Inject two tagged virtual Pauli-frame correction lines right before `TPP_DAG(Z_L)`.
        // Their probabilities are zeroed in the compiled `XdemFile` before sampling so they never
        // fire spontaneously, while allowing exact pre-readout `X_L` and `Z_L` corrections in
        // `XdemSampler::score_lines` (essential because `X_L` does not commute with `TPP_DAG(Z_L)`).
        let xl_corr = ox_qs.iter().map(|q| format!("X{q}")).collect::<Vec<_>>().join(" ");
        let zl_corr = oz_qs.iter().map(|q| format!("Z{q}")).collect::<Vec<_>>().join(" ");
        em.stim.push_str(&format!("CORRELATED_ERROR({CORR_TAG_P_XL:e}) {xl_corr}\n"));
        em.stim.push_str(&format!("CORRELATED_ERROR({CORR_TAG_P_ZL:e}) {zl_corr}\n"));

        // Logical `T_DAG_L` maps `|T_DAG>_L = T_DAG_L |+>_L` to `S_DAG_L |+>_L = |-i>_L`
        // (exact eigenstate of `Y_L`).
        em.stim.push_str(&format!("TPP_DAG {zl_str}\n"));
    }
    let r_obs = em.emit_mpp(&yl_str);
    // XOR-reduce `obs_recs` mod 2 before emitting `OBSERVABLE_INCLUDE(0)`.
    obs_recs.push(r_obs);
    obs_recs.sort_unstable();
    let mut reduced = Vec::with_capacity(obs_recs.len());
    let mut i = 0;
    while i < obs_recs.len() {
        let mut j = i + 1;
        while j < obs_recs.len() && obs_recs[j] == obs_recs[i] {
            j += 1;
        }
        if (j - i) & 1 == 1 {
            reduced.push(obs_recs[i]);
        }
        i = j;
    }
    em.emit_observable(0, &reduced);

    BuiltCultGraft {
        stim: em.stim,
        n_qubits,
        det_roles: em.det_roles,
        det_info: em.det_info,
    }
}

#[test]
fn gjs_grafted_codes_verify_stabilizers_distance_and_xdem_compile() {
    for d2 in [6i32, 7, 9] {
        make_color_code(3, ObsLoc::All).verify_css();
        make_color_code(3, ObsLoc::XTopZBottomRight).verify_css();
        make_hybrid_color_surface_code(3, d2, ObsLoc::Transition).verify_css();
        let c2 = make_hybrid_color_surface_code(3, d2, ObsLoc::Right);
        c2.verify_css();
        let c3 = make_post_escape_matchable_code(3, d2);
        c3.verify_css();
        assert!(c3.is_matchable_css(), "d2={d2}: code3 must be matchable CSS");
        let (dx, dz) = c3.matchable_distance();
        assert_eq!((dx, dz), (d2 as usize, d2 as usize), "d2={d2}: code3 distance mismatch");
        println!(
            "code3(d1=3, d2={d2}): n_data={}, tiles={}, matchable_dist=({dx}, {dz}) OK",
            c3.data_set().len(),
            c3.tiles.len()
        );
    }

    // Verify exact noiseless AND noisy `xdem` compilation for BOTH TRUE `T` and Clifford `S`!
    for &d2 in &[7i32, 9] {
        for &use_t in &[false, true] {
            let built0 = build_gjs_cultivation_grafting(d2, 2, 2, 0.0, use_t);
            let mut res0 = compile_stim_to_xdem(&built0.stim, CompileOptions::default())
                .unwrap_or_else(|e| panic!("noiseless d2={d2} use_t={use_t} compile failed: {e}"));
            assert_eq!(res0.file.d, built0.det_roles.len());
            assert_eq!(res0.file.o, 1);
            if use_t {
                let (lxl, lzl) = strip_corr_tag_lines(&mut res0.file);
                assert_ne!(lxl, lzl);
            }

            let t0 = Instant::now();
            let built = build_gjs_cultivation_grafting(d2, 2, 2, 1e-3, use_t);
            let mut res = compile_stim_to_xdem(&built.stim, CompileOptions::default())
                .unwrap_or_else(|e| panic!("noisy d2={d2} use_t={use_t} compile failed: {e}"));
            let comp_ms = t0.elapsed().as_secs_f64() * 1e3;
            if use_t {
                let (lxl, lzl) = strip_corr_tag_lines(&mut res.file);
                assert_ne!(lxl, lzl);
            }

            // Quick noiseless sampling check: 100% pass, 1.0 exact fidelity!
            let mut s0 = XdemSampler::new(res0.file, DEFAULT_CACHE_CAP).unwrap();
            let out0 = s0.sample(16, 7, 1, 0, true).unwrap();
            assert!(out0.dets.iter().all(|&b| b == 0));
            let f0 = out0.fired.as_ref().unwrap();
            let zero_off = vec![0i64; 17];
            let mut sc = vec![0.0f64; 16];
            s0.score_lines(16, &out0.dets, &f0.off, &f0.ids, &zero_off, &[], Correction::None, &mut sc, None, None)
                .unwrap();
            for &val in &sc {
                assert!((val - 1.0).abs() < 1e-12, "d2={d2} use_t={use_t}: noiseless F={val}");
            }

            let tag = if use_t { "TRUE T " } else { "Cliff S" };
            println!(
                "GJS d1=3 -> d2={d2:2} [{tag}]: nq={:3}, D={:3}, axes={:2}, gauge={:2}, hidden={:2}, lines={:5}, comp={comp_ms:.1} ms",
                built.n_qubits,
                res.file.d,
                res.file.axes.len(),
                res.file.r,
                res.file.m,
                res.file.num_lines()
            );
        }
    }
}

// ============================================================================
// Pure-Rust Desaturation + Complementary-Gap Sparse Blossom MWPM Decoder
// ============================================================================

/// Locate the two tagged pre-readout virtual correction lines (`X_L` and `Z_L`) in a `TRUE T`
/// compiled `XdemFile`, verify they did not merge with any physical fault, and zero their sampling
/// probabilities so they never fire spontaneously.
fn strip_corr_tag_lines(file: &mut XdemFile) -> (i32, i32) {
    let mut line_xl = None;
    let mut line_zl = None;
    let d = file.d as i32;
    for li in 0..file.num_lines() {
        let p = file.p[li];
        if (p - CORR_TAG_P_XL).abs() < 1e-35 {
            let flips = &file.flip_cols[file.flip_off[li] as usize..file.flip_off[li + 1] as usize];
            let taus = &file.tau_ax[file.tau_off[li] as usize..file.tau_off[li + 1] as usize];
            let rots = &file.rot[file.rot_off[li] as usize..file.rot_off[li + 1] as usize];
            let lates = &file.late[file.late_off[li] as usize..file.late_off[li + 1] as usize];
            assert_eq!(flips, &[d], "X_L corr line must flip exactly L0 and 0 detectors: flips={flips:?}");
            assert!(rots.is_empty(), "X_L corr line must have 0 early rotations: rots={rots:?}");
            assert_eq!(
                lates.len(),
                1,
                "X_L corr line must carry exactly 1 late rotation on TPP_DAG(Z_L): lates={lates:?}"
            );
            assert_eq!(
                taus,
                &[lates[0].axis],
                "X_L corr line tau must match its single late TPP_DAG(Z_L) axis"
            );
            assert!(line_xl.replace(li as i32).is_none(), "duplicate X_L corr line");
            file.p[li] = 0.0;
        } else if (p - CORR_TAG_P_ZL).abs() < 1e-35 {
            let flips = &file.flip_cols[file.flip_off[li] as usize..file.flip_off[li + 1] as usize];
            let taus = &file.tau_ax[file.tau_off[li] as usize..file.tau_off[li + 1] as usize];
            let rots = &file.rot[file.rot_off[li] as usize..file.rot_off[li + 1] as usize];
            let lates = &file.late[file.late_off[li] as usize..file.late_off[li + 1] as usize];
            assert_eq!(flips, &[d], "Z_L corr line must flip exactly L0 and 0 detectors");
            assert!(taus.is_empty() && rots.is_empty() && lates.is_empty(), "Z_L corr line must commute with TPP_DAG(Z_L)");
            assert!(line_zl.replace(li as i32).is_none(), "duplicate Z_L corr line");
            file.p[li] = 0.0;
        }
    }
    (
        line_xl.expect("missing X_L virtual correction line"),
        line_zl.expect("missing Z_L virtual correction line"),
    )
}

#[inline]
fn prob_to_ln_odds(p: f64) -> f64 {
    let pc = p.clamp(1e-300, 0.5 - 1e-12);
    ((1.0 - pc) / pc).ln()
}

/// Exact log-odds weight of the XOR of two independent Bernoulli errors with log-odds `w1, w2 > 0`,
/// avoiding `p = 1e-15` underflow saturation for deep clipped paths.
#[inline]
fn combine_ln_odds(w1: f64, w2: f64) -> f64 {
    let (lo, hi) = if w1 <= w2 { (w1, w2) } else { (w2, w1) };
    if lo >= 28.0 {
        (lo - (1.0 + (-(hi - lo)).exp()).ln()).max(1e-6)
    } else {
        let p1 = 1.0 / (1.0 + lo.exp());
        let p2 = 1.0 / (1.0 + hi.exp());
        let pc = (p1 + p2 - 2.0 * p1 * p2).clamp(1e-300, 0.5 - 1e-12);
        ((1.0 - pc) / pc).ln()
    }
}

#[inline]
fn ln_odds_to_u32(w: f64) -> u32 {
    (w * GAP_WEIGHT_SCALE)
        .round()
        .clamp(1.0, xtim_rs::mwpm::MAX_EDGE_WEIGHT as f64) as u32
}

struct BasisGapMatcher {
    /// Global detector id -> local vertex id (`u32::MAX` if not in this basis).
    det_to_local: Vec<u32>,
    /// Observable gauge relabelling bit `s[u]` for each real local vertex `u < n_base`
    /// (from 2-colouring interior `obs=1` edges so no interior edge flips the observable).
    obs_gauge_flip: Vec<bool>,
    /// Virtual observable vertex (`n_verts - 1`).
    v_obs: u32,
    graph: SparseMwpmGraph,
    /// Distinct interior 2-det `obs=1` edges cleanly absorbed by the 2-colouring gauge transform.
    relabelled_2det_obs: Vec<(usize, usize)>,
    /// Interior 2-det `obs=1` edges that formed an odd `obs`-parity cycle and were postselected
    /// (matching GJS `_desaturation_sampler.py`).
    odd_cycle_postselected: Vec<(usize, usize)>,
}

impl BasisGapMatcher {
    fn decode_with_gap(
        &self,
        local_defs: &[u32],
        scratch: &mut SparseMwpmScratch,
        out_pairs: &mut Vec<(u32, u32)>,
        defs_obs_buf: &mut Vec<u32>,
    ) -> (bool, f64) {
        let gauge_par = local_defs
            .iter()
            .fold(false, |acc, &u| acc ^ self.obs_gauge_flip[u as usize]);
        let w0_res = if local_defs.is_empty() {
            Ok(0u64)
        } else {
            let r = self.graph.decode_pairs(local_defs, scratch, out_pairs);
            if cfg!(debug_assertions) {
                if let Ok(w) = r {
                    self.graph.verify_last_dual_certificate(local_defs, scratch, w);
                }
            }
            r
        };
        defs_obs_buf.clear();
        defs_obs_buf.extend_from_slice(local_defs);
        defs_obs_buf.push(self.v_obs);
        let w1_res = self.graph.decode_pairs(defs_obs_buf, scratch, out_pairs);
        if cfg!(debug_assertions) {
            if let Ok(w) = w1_res {
                self.graph.verify_last_dual_certificate(defs_obs_buf, scratch, w);
            }
        }
        let db_per_w = 10.0 / (std::f64::consts::LN_10 * GAP_WEIGHT_SCALE);
        match (w0_res, w1_res) {
            (Ok(w0), Ok(w1)) => ((w1 < w0) ^ gauge_par, w0.abs_diff(w1) as f64 * db_per_w),
            (Ok(_), Err(_)) => (gauge_par, f64::INFINITY),
            (Err(_), Ok(_)) => (!gauge_par, f64::INFINITY),
            (Err(_), Err(_)) => (false, f64::NEG_INFINITY),
        }
    }
}

struct DesaturationGapDecoder {
    /// Mask of length `D` (`1` = postselected to `0`, `0` = decoded).
    postselect_mask: Vec<u8>,
    /// Decodes `X`-stabilizer defects -> `Z_L` error prediction + `gap_z_db`.
    z_err_matcher: BasisGapMatcher,
    /// Decodes `Z`-stabilizer defects -> `X_L` error prediction + `gap_x_db`.
    x_err_matcher: BasisGapMatcher,
}

#[derive(Default)]
struct GapDecodeScratch {
    defs_x: Vec<u32>,
    defs_z: Vec<u32>,
    defs_obs: Vec<u32>,
    mwpm: SparseMwpmScratch,
    out_pairs: Vec<(u32, u32)>,
}

impl DesaturationGapDecoder {
    /// Build decoupled `X`- and `Z`-basis Desaturation Sparse Blossom matchers from the Clifford `S`
    /// twin's `XdemFile`.
    ///
    /// Improvements over a naive PyMatching `_desaturation_sampler.py` port:
    /// - Interior same-basis 2-det `obs=1` edges are absorbed via an exact 2-colouring observable
    ///   gauge transform `S` (no extra postselection, no gap bias, exact complementary gap).
    /// - Hidden-node Dijkstra tracks BOTH `(node, obs=0)` and `(node, obs=1)` parities in exact
    ///   log-odds weight space (no `p=1e-15` saturation) and stays within the target basis.
    /// - Single-basis `obs` lookup retains a 2-bit mask `(obs0, obs1)` so mixed `Y`-error
    ///   decompositions never drop or misattribute valid observable variants.
    fn from_clifford_dem(dem: &XdemFile, roles: &[DetRole]) -> Self {
        let d = dem.d;
        assert_eq!(roles.len(), d);
        assert_eq!(dem.axes.len(), 0, "expected Clifford S twin DEM");

        let mut hidden = vec![false; d];
        let mut hidden_basis: Vec<Option<Basis>> = vec![None; d];
        let mut postselect_mask = vec![0u8; d];
        let mut det_basis = vec![None; d];
        let mut det_color = vec![None; d];
        for (di, &role) in roles.iter().enumerate() {
            match role {
                DetRole::Cultivation { basis } => {
                    hidden[di] = true;
                    hidden_basis[di] = basis;
                    postselect_mask[di] = 1;
                }
                DetRole::AblatableCorner { basis, color } => {
                    postselect_mask[di] = 1;
                    det_basis[di] = Some(basis);
                    det_color[di] = Some(color);
                }
                DetRole::Escape { basis, color } => {
                    det_basis[di] = Some(basis);
                    det_color[di] = color;
                }
            }
        }

        // Parse DEM error lines.
        struct DemLine {
            p: f64,
            dets: Vec<usize>,
            obs: bool,
        }
        let mut lines = Vec::with_capacity(dem.num_lines());
        for li in 0..dem.num_lines() {
            let p = dem.p[li];
            if !(p > 0.0) {
                continue;
            }
            let cols = &dem.flip_cols[dem.flip_off[li] as usize..dem.flip_off[li + 1] as usize];
            let mut dets = Vec::new();
            let mut obs = false;
            for &c in cols {
                let cu = c as usize;
                if cu < d {
                    dets.push(cu);
                } else {
                    obs = true;
                }
            }
            dets.sort_unstable();
            lines.push(DemLine { p, dets, obs });
        }

        let mut build_basis = |target_basis: Basis| -> BasisGapMatcher {
            let mut local_hidden = hidden.clone();
            let mut odd_cycle_postselected: Vec<(usize, usize)> = Vec::new();

            loop {
                // Single-basis 2-bit observable lookup (`bit 0 = obs0 seen`, `bit 1 = obs1 seen`)
                // on currently visible detectors for exact `Y`-error decomposition.
                let mut single_obs: HashMap<Vec<usize>, u8> = HashMap::new();
                for ln in &lines {
                    if ln.dets.is_empty() || ln.dets.iter().any(|&di| local_hidden[di]) {
                        continue;
                    }
                    if let Some(b) = det_basis[ln.dets[0]] {
                        if ln.dets.iter().all(|&di| det_basis[di] == Some(b)) {
                            *single_obs.entry(ln.dets.clone()).or_insert(0) |=
                                1u8 << usize::from(ln.obs);
                        }
                    }
                }

                let mut det_to_local = vec![u32::MAX; d];
                let mut n_base = 0u32;
                for di in 0..d {
                    if det_basis[di] == Some(target_basis) && !local_hidden[di] {
                        det_to_local[di] = n_base;
                        n_base += 1;
                    }
                }

                // Allocate virtual pair nodes ONLY for pairs that participate in an RGB 3-det line.
                let mut virtual_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();
                for ln in &lines {
                    if ln.dets.len() != 3
                        || ln.dets.iter().any(|&di| local_hidden[di] || det_basis[di] != Some(target_basis))
                    {
                        continue;
                    }
                    let cs = [det_color[ln.dets[0]], det_color[ln.dets[1]], det_color[ln.dets[2]]];
                    if cs.contains(&Some(Color::R))
                        && cs.contains(&Some(Color::G))
                        && cs.contains(&Some(Color::B))
                        && !ln.obs
                    {
                        let (a, b, c) = (ln.dets[0], ln.dets[1], ln.dets[2]);
                        virtual_pairs.insert((a, b));
                        virtual_pairs.insert((a, c));
                        virtual_pairs.insert((b, c));
                    }
                }

                let mut pair_to_virt: HashMap<(usize, usize), u32> = HashMap::new();
                let mut next_v = n_base;
                for pair in virtual_pairs {
                    pair_to_virt.insert(pair, next_v);
                    next_v += 1;
                }
                let v_obs = next_v;
                let n_verts = (next_v + 1) as usize;

                // Collect raw interior `(u, v, obs, w_ln)` and boundary `(u, obs, w_ln)` edges
                // before applying the exact 2-colouring observable gauge transform.
                let mut raw_interior: Vec<(u32, u32, bool, f64)> = Vec::new();
                let mut raw_boundary: Vec<(u32, bool, f64)> = Vec::new();
                let mut obs1_det_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

                for ln in &lines {
                    if ln.dets.iter().any(|&di| local_hidden[di]) {
                        continue;
                    }
                    let mut my = Vec::new();
                    let mut oth = Vec::new();
                    let mut valid = true;
                    for &di in &ln.dets {
                        match det_basis[di] {
                            Some(b) if b == target_basis => my.push(di),
                            Some(_) => oth.push(di),
                            None => {
                                valid = false;
                                break;
                            }
                        }
                    }
                    if !valid || my.is_empty() {
                        continue;
                    }
                    let w_ln = prob_to_ln_odds(ln.p);
                    if oth.is_empty() {
                        if my.len() == 2 && pair_to_virt.contains_key(&(my[0], my[1])) {
                            let u = det_to_local[my[0]];
                            let v = det_to_local[my[1]];
                            let vp = pair_to_virt[&(my[0], my[1])];
                            if ln.obs {
                                obs1_det_pairs.insert((my[0], my[1]));
                            }
                            raw_interior.push((u, v, ln.obs, w_ln));
                            raw_boundary.push((vp, ln.obs, w_ln));
                        } else if my.len() == 3 {
                            let cs = [det_color[my[0]], det_color[my[1]], det_color[my[2]]];
                            if cs.contains(&Some(Color::R))
                                && cs.contains(&Some(Color::G))
                                && cs.contains(&Some(Color::B))
                                && !ln.obs
                            {
                                let (a, b, c) = (my[0], my[1], my[2]);
                                raw_interior.push((det_to_local[a], pair_to_virt[&(b, c)], false, w_ln));
                                raw_interior.push((det_to_local[b], pair_to_virt[&(a, c)], false, w_ln));
                                raw_interior.push((det_to_local[c], pair_to_virt[&(a, b)], false, w_ln));
                            }
                        } else if my.len() == 1 {
                            raw_boundary.push((det_to_local[my[0]], ln.obs, w_ln));
                        } else if my.len() == 2 {
                            if ln.obs {
                                obs1_det_pairs.insert((my[0], my[1]));
                            }
                            raw_interior.push((det_to_local[my[0]], det_to_local[my[1]], ln.obs, w_ln));
                        }
                    } else if my.len() <= 2 && oth.len() <= 2 {
                        if let (Some(&m_my), Some(&m_oth)) =
                            (single_obs.get(&my), single_obs.get(&oth))
                        {
                            let mut chosen_ob: Option<bool> = None;
                            let mut ambiguous = false;
                            for ob_my in [false, true] {
                                if (m_my & (1u8 << usize::from(ob_my))) == 0 {
                                    continue;
                                }
                                let ob_oth = ob_my ^ ln.obs;
                                if (m_oth & (1u8 << usize::from(ob_oth))) != 0 {
                                    if chosen_ob.is_some() {
                                        ambiguous = true;
                                    } else {
                                        chosen_ob = Some(ob_my);
                                    }
                                }
                            }
                            if let (Some(ob_my), false) = (chosen_ob, ambiguous) {
                                if my.len() == 1 {
                                    raw_boundary.push((det_to_local[my[0]], ob_my, w_ln));
                                } else {
                                    if ob_my {
                                        obs1_det_pairs.insert((my[0], my[1]));
                                    }
                                    raw_interior.push((det_to_local[my[0]], det_to_local[my[1]], ob_my, w_ln));
                                }
                            }
                        }
                    }
                }

                // 2-colouring observable gauge transform over all interior edges `(u, v, obs)` on
                // `0..v_obs`: finds `gauge_s[u] in {false, true}` with `gauge_s[u] ^ gauge_s[v] == obs`.
                let nv_int = v_obs as usize;
                let mut int_adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); nv_int];
                for &(u, v, obs, _) in &raw_interior {
                    int_adj[u as usize].push((v as usize, obs));
                    int_adj[v as usize].push((u as usize, obs));
                }
                let mut color: Vec<Option<bool>> = vec![None; nv_int];
                let mut comp_id: Vec<usize> = vec![usize::MAX; nv_int];
                let mut bad_comps: BTreeSet<usize> = BTreeSet::new();
                let mut queue = std::collections::VecDeque::new();
                let mut next_comp = 0usize;
                for start in 0..nv_int {
                    if color[start].is_some() {
                        continue;
                    }
                    let cid = next_comp;
                    next_comp += 1;
                    color[start] = Some(false);
                    comp_id[start] = cid;
                    queue.push_back(start);
                    while let Some(u) = queue.pop_front() {
                        let cu = color[u].unwrap();
                        for &(v, obs) in &int_adj[u] {
                            let want = cu ^ obs;
                            match color[v] {
                                None => {
                                    color[v] = Some(want);
                                    comp_id[v] = cid;
                                    queue.push_back(v);
                                }
                                Some(cv) if cv != want => {
                                    bad_comps.insert(cid);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if !bad_comps.is_empty() {
                    // Fallback strictly for `obs=1` interior edges inside inconsistent (odd-cycle)
                    // connected components; consistent components are left untouched.
                    let mut hid_any = false;
                    for &(a, b) in &obs1_det_pairs {
                        let la = det_to_local[a] as usize;
                        if la < nv_int && bad_comps.contains(&comp_id[la]) {
                            local_hidden[a] = true;
                            local_hidden[b] = true;
                            postselect_mask[a] = 1;
                            postselect_mask[b] = 1;
                            odd_cycle_postselected.push((a, b));
                            hid_any = true;
                        }
                    }
                    assert!(hid_any, "odd cycle without any obs=1 interior edges in inconsistent component");
                    continue;
                }
                let gauge_s: Vec<bool> = color.into_iter().map(|c| c.unwrap_or(false)).collect();

                // 2-parity Dijkstra across hidden and visible same-basis nodes (plus basis-less
                // `H_XY` cat checks) so BOTH `(vis, BOUNDARY)` and `(vis, v_obs)` clipped boundary
                // edges are retained in exact log-odds weight space.
                let node_ok = |u: usize| -> bool {
                    if local_hidden[u] {
                        hidden_basis[u].is_none() || hidden_basis[u] == Some(target_basis)
                    } else {
                        det_basis[u] == Some(target_basis)
                    }
                };
                const DIJK_SCALE: f64 = 1e6;
                let mut h_adj: Vec<Vec<(usize, f64, usize)>> = vec![Vec::new(); d];
                let mut heap: BinaryHeap<Reverse<(u64, usize, usize)>> = BinaryHeap::new();
                let mut dist = vec![[f64::INFINITY; 2]; d];
                for ln in &lines {
                    let w_ln = prob_to_ln_odds(ln.p);
                    if ln.dets.len() == 1 {
                        let u = ln.dets[0];
                        if node_ok(u) {
                            let ob = usize::from(ln.obs);
                            if w_ln < dist[u][ob] {
                                dist[u][ob] = w_ln;
                                heap.push(Reverse(((w_ln * DIJK_SCALE).round() as u64, u, ob)));
                            }
                        }
                    } else if ln.dets.len() == 2 {
                        let (u, v) = (ln.dets[0], ln.dets[1]);
                        if node_ok(u) && node_ok(v) {
                            let ob = usize::from(ln.obs);
                            h_adj[u].push((v, w_ln, ob));
                            h_adj[v].push((u, w_ln, ob));
                        }
                    }
                }
                while let Some(Reverse((dq, u, ou))) = heap.pop() {
                    let du = dist[u][ou];
                    if dq > (du * DIJK_SCALE).round() as u64 {
                        continue;
                    }
                    for &(v, w, ov) in &h_adj[u] {
                        let nd = du + w;
                        let nv = ou ^ ov;
                        if nd + 1e-12 < dist[v][nv] {
                            dist[v][nv] = nd;
                            heap.push(Reverse(((nd * DIJK_SCALE).round() as u64, v, nv)));
                        }
                    }
                }
                for ln in &lines {
                    if ln.dets.len() == 2 {
                        let (a, b) = (ln.dets[0], ln.dets[1]);
                        let (vis, hid) = if !local_hidden[a] && local_hidden[b] {
                            (a, b)
                        } else if local_hidden[a] && !local_hidden[b] {
                            (b, a)
                        } else {
                            continue;
                        };
                        if det_basis[vis] == Some(target_basis) && node_ok(hid) {
                            let w_step = prob_to_ln_odds(ln.p);
                            for p_hid in [0usize, 1usize] {
                                if dist[hid][p_hid].is_finite() {
                                    raw_boundary.push((
                                        det_to_local[vis],
                                        ln.obs ^ (p_hid == 1),
                                        w_step + dist[hid][p_hid],
                                    ));
                                }
                            }
                        }
                    }
                }

                // Fold parallel edges directly in log-odds weight domain after gauge relabelling.
                let mut edge_weights: HashMap<(u32, u32), f64> = HashMap::new();
                let mut add_w = |a: u32, b: u32, w: f64| {
                    let key = if b == BOUNDARY || a <= b { (a, b) } else { (b, a) };
                    edge_weights
                        .entry(key)
                        .and_modify(|acc| *acc = combine_ln_odds(*acc, w))
                        .or_insert(w);
                };
                for &(u, v, obs, w) in &raw_interior {
                    debug_assert_eq!(obs ^ gauge_s[u as usize] ^ gauge_s[v as usize], false);
                    add_w(u, v, w);
                }
                for &(u, obs, w) in &raw_boundary {
                    let obs_g = obs ^ gauge_s[u as usize];
                    let dst = if obs_g { v_obs } else { BOUNDARY };
                    add_w(u, dst, w);
                }

                let mut raw_edges: Vec<(u32, u32, u32)> = edge_weights
                    .into_iter()
                    .map(|((u, v), w)| (u, v, ln_odds_to_u32(w)))
                    .collect();
                raw_edges.sort_unstable();
                let graph = SparseMwpmGraph::from_edges(n_verts, &raw_edges).unwrap();
                let obs_gauge_flip = gauge_s[..n_base as usize].to_vec();
                return BasisGapMatcher {
                    det_to_local,
                    obs_gauge_flip,
                    v_obs,
                    graph,
                    relabelled_2det_obs: obs1_det_pairs.into_iter().collect(),
                    odd_cycle_postselected,
                };
            }
        };

        let z_err_matcher = build_basis(Basis::X);
        let x_err_matcher = build_basis(Basis::Z);
        Self {
            postselect_mask,
            z_err_matcher,
            x_err_matcher,
        }
    }

    /// Decode a packed detector bit-row (little-endian bits `0..D`), returning
    /// `(x_flip, z_flip, gap_x_db, gap_z_db)`.
    fn decode_packed_row(&self, row: &[u8], sc: &mut GapDecodeScratch) -> (bool, bool, f64, f64) {
        sc.defs_x.clear();
        sc.defs_z.clear();
        let d = self.postselect_mask.len();
        for (bi, &byte) in row.iter().enumerate() {
            let mut b = byte;
            while b != 0 {
                let bit = b.trailing_zeros() as usize;
                b &= b - 1;
                let di = bi * 8 + bit;
                if di >= d {
                    break;
                }
                let vx = self.z_err_matcher.det_to_local[di];
                if vx != u32::MAX {
                    sc.defs_x.push(vx);
                }
                let vz = self.x_err_matcher.det_to_local[di];
                if vz != u32::MAX {
                    sc.defs_z.push(vz);
                }
            }
        }
        let (z_flip, gap_z_db) = self
            .z_err_matcher
            .decode_with_gap(&sc.defs_x, &mut sc.mwpm, &mut sc.out_pairs, &mut sc.defs_obs);
        let (x_flip, gap_x_db) = self
            .x_err_matcher
            .decode_with_gap(&sc.defs_z, &mut sc.mwpm, &mut sc.out_pairs, &mut sc.defs_obs);
        (x_flip, z_flip, gap_x_db, gap_z_db)
    }
}

/// Evaluate one deterministic fault combination `fault_ids` on a `TRUE T` or `Clifford S`
/// cultivation+grafting `XdemSampler`, returning `None` if discarded by postselection, or
/// `Some((fidelity, gap_db))` after Desaturation Sparse Blossom decoding & physical `X_L`/`Z_L` correction.
fn eval_single_fault_combo(
    sampler: &mut XdemSampler,
    file: &XdemFile,
    dec: &DesaturationGapDecoder,
    corr_lines: Option<(i32, i32)>,
    fault_ids: &[i32],
    sc: &mut GapDecodeScratch,
) -> Option<(f64, f64, bool)> {
    let d = file.d;
    let det_bytes = d.div_ceil(8);
    let mut det_row = vec![0u8; det_bytes];
    for &li in fault_ids {
        let cols = &file.flip_cols[file.flip_off[li as usize] as usize..file.flip_off[li as usize + 1] as usize];
        for &c in cols {
            let cu = c as usize;
            if cu < d {
                det_row[cu >> 3] ^= 1u8 << (cu & 7);
            }
        }
    }
    for di in 0..d {
        if dec.postselect_mask[di] != 0 && ((det_row[di >> 3] >> (di & 7)) & 1) != 0 {
            return None;
        }
    }
    let (x_flip, z_flip, gx, gz) = dec.decode_packed_row(&det_row, sc);
    // Apply physical Pauli-frame correction lines directly into `fired_ids` (before `TPP_DAG(Z_L)`)
    // so `X_L` cancels before the non-Clifford rotation!
    let mut combined: Vec<i32> = fault_ids.to_vec();
    if let Some((lxl, lzl)) = corr_lines {
        if x_flip {
            combined.push(lxl);
        }
        if z_flip {
            combined.push(lzl);
        }
    }
    let fired_off = [0i64, combined.len() as i64];
    let zero_off = [0i64, 0];
    let mut out_sc = [0.0f64; 1];
    sampler
        .score_lines(
            1,
            &det_row,
            &fired_off,
            &combined,
            &zero_off,
            &[],
            Correction::None,
            &mut out_sc,
            None,
            None,
        )
        .unwrap();
    let f = if corr_lines.is_some() {
        out_sc[0]
    } else if x_flip ^ z_flip {
        1.0 - out_sc[0]
    } else {
        out_sc[0]
    };
    Some((f, gx.min(gz), x_flip || z_flip))
}

#[test]
fn gjs_cultivation_grafting_weight1_ft_d7_true_t() {
    let d2 = 7i32;
    let built_s = build_gjs_cultivation_grafting(d2, 2, 2, 1e-3, false);
    let res_s = compile_stim_to_xdem(&built_s.stim, CompileOptions::default()).unwrap();
    let dec = DesaturationGapDecoder::from_clifford_dem(&res_s.file, &built_s.det_roles);
    let fmt_pairs_info = |pairs: &[(usize, usize)]| -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|&(a, b)| (built_s.det_info[a].clone(), built_s.det_info[b].clone()))
            .collect()
    };
    println!(
        "d2={d2} Desaturation decoder: postselected={}/{}, odd_cycle_postselected=(X:{:?}, Z:{:?}), gauge_relabelled=(X:{:?}, Z:{:?})",
        dec.postselect_mask.iter().filter(|&&b| b != 0).count(),
        dec.postselect_mask.len(),
        fmt_pairs_info(&dec.z_err_matcher.odd_cycle_postselected),
        fmt_pairs_info(&dec.x_err_matcher.odd_cycle_postselected),
        fmt_pairs_info(&dec.z_err_matcher.relabelled_2det_obs),
        fmt_pairs_info(&dec.x_err_matcher.relabelled_2det_obs),
    );
    assert!(
        dec.z_err_matcher.odd_cycle_postselected.is_empty(),
        "unexpected X-basis odd-cycle postselection: {:?}",
        fmt_pairs_info(&dec.z_err_matcher.odd_cycle_postselected)
    );
    assert!(
        dec.x_err_matcher.odd_cycle_postselected.len() <= 1,
        "unexpected extra Z-basis odd-cycle postselection: {:?}",
        fmt_pairs_info(&dec.x_err_matcher.odd_cycle_postselected)
    );
    // Verify `code3(3, 6)` idle memory rounds compile cleanly with 0 non-deterministic detectors
    // (confirming forward-propagated `prepare_flow` detectors on trapezoid/pentagon chains).
    {
        let c3 = make_post_escape_matchable_code(3, 6);
        let mut c2q = BTreeMap::new();
        for c in c3.used_set() {
            let id = c2q.len();
            c2q.insert(c, id);
        }
        let mut em = CircuitEmitter::new(1e-3);
        em.activate(&(0..c2q.len()).collect::<Vec<_>>());
        let mut prev_prep: BTreeMap<Coord, Vec<usize>> = BTreeMap::new();
        for t in &c3.tiles {
            if t.data.is_empty() { continue; }
            let ch = if t.basis == Basis::X { 'X' } else { 'Z' };
            let ps = t.data.iter().map(|c| format!("{ch}{}", c2q[c])).collect::<Vec<_>>().join("*");
            prev_prep.insert(t.measure, vec![em.emit_mpp(&ps)]);
        }
        for r in 0..3 {
            let cur = emit_hybrid_round(&mut em, &c3, &c2q);
            for t in &c3.tiles {
                let rc = cur.meas_recs[&t.measure];
                if t.data.is_empty() {
                    em.emit_detector(&[rc], DetRole::Escape { basis: t.basis, color: None }, format!("i{r}_f"));
                } else {
                    let mut recs = vec![rc];
                    recs.extend_from_slice(&prev_prep[&t.measure]);
                    em.emit_detector(&recs, DetRole::Escape { basis: t.basis, color: None }, format!("i{r}"));
                }
            }
            prev_prep = cur.prep_recs;
        }
        for t in &c3.tiles {
            if t.data.is_empty() { continue; }
            let ch = if t.basis == Basis::X { 'X' } else { 'Z' };
            let ps = t.data.iter().map(|c| format!("{ch}{}", c2q[c])).collect::<Vec<_>>().join("*");
            let re = em.emit_mpp(&ps);
            let mut recs = vec![re];
            recs.extend_from_slice(&prev_prep[&t.measure]);
            em.emit_detector(&recs, DetRole::Escape { basis: t.basis, color: None }, "ic".into());
        }
        let r_idle = compile_stim_to_xdem(&em.stim, CompileOptions::default()).unwrap();
        assert_eq!(r_idle.file.d, em.det_roles.len());
    }
    let mut s_sampler = XdemSampler::new(res_s.file.clone(), DEFAULT_CACHE_CAP).unwrap();
    let mut sc = GapDecodeScratch::default();
    let mut s_fail = 0usize;
    let mut s_pass = 0usize;
    let mut s_disc = 0usize;
    for li in 0..res_s.file.num_lines() {
        if !(res_s.file.p[li] > 0.0) { continue; }
        match eval_single_fault_combo(&mut s_sampler, &res_s.file, &dec, None, &[li as i32], &mut sc) {
            None => s_disc += 1,
            Some((f, gap, _)) => {
                if (1.0 - f).abs() > 1e-12 {
                    if s_fail < 5 {
                        let cols = &res_s.file.flip_cols[res_s.file.flip_off[li] as usize..res_s.file.flip_off[li + 1] as usize];
                        let info_hit: Vec<(i32, &str)> = cols
                            .iter()
                            .map(|&c| (c, built_s.det_info.get(c as usize).map_or("L0", String::as_str)))
                            .collect();
                        println!("CLIFF-S w1 FAIL line={li} p={:.4e} f={f} gap={gap:.1}dB cols={info_hit:?}", res_s.file.p[li]);
                    }
                    s_fail += 1;
                } else {
                    s_pass += 1;
                }
            }
        }
    }
    println!("CLIFF-S w1 summary: pass={s_pass}, disc={s_disc}, fail={s_fail}");

    let built_t = build_gjs_cultivation_grafting(d2, 2, 2, 1e-3, true);
    let mut res_t = compile_stim_to_xdem(&built_t.stim, CompileOptions::default()).unwrap();
    let (lxl, lzl) = strip_corr_tag_lines(&mut res_t.file);
    let file_t = res_t.file;
    println!(
        "lxl={lxl} flips={:?} tau={:?} rot={:?} late={:?}",
        &file_t.flip_cols[file_t.flip_off[lxl as usize] as usize..file_t.flip_off[lxl as usize + 1] as usize],
        &file_t.tau_ax[file_t.tau_off[lxl as usize] as usize..file_t.tau_off[lxl as usize + 1] as usize],
        &file_t.rot[file_t.rot_off[lxl as usize] as usize..file_t.rot_off[lxl as usize + 1] as usize],
        &file_t.late[file_t.late_off[lxl as usize] as usize..file_t.late_off[lxl as usize + 1] as usize],
    );
    println!(
        "lzl={lzl} flips={:?} tau={:?} rot={:?} late={:?}",
        &file_t.flip_cols[file_t.flip_off[lzl as usize] as usize..file_t.flip_off[lzl as usize + 1] as usize],
        &file_t.tau_ax[file_t.tau_off[lzl as usize] as usize..file_t.tau_off[lzl as usize + 1] as usize],
        &file_t.rot[file_t.rot_off[lzl as usize] as usize..file_t.rot_off[lzl as usize + 1] as usize],
        &file_t.late[file_t.late_off[lzl as usize] as usize..file_t.late_off[lzl as usize + 1] as usize],
    );
    let mut sampler = XdemSampler::new(file_t.clone(), DEFAULT_CACHE_CAP).unwrap();

    // Check EVERY single non-rotating AND rotating fault line in the entire 102-qubit d=7
    // cultivation+grafting TRUE-T circuit (weight 1): every surviving non-postselected single fault
    // must decode to exact F = 1.000000000000!
    let mut checked = 0usize;
    let mut discarded = 0usize;
    let mut corrected = 0usize;
    let mut t_fail = 0usize;
    for li in 0..file_t.num_lines() {
        if !(file_t.p[li] > 0.0) {
            continue;
        }
        let rots = &file_t.rot[file_t.rot_off[li] as usize..file_t.rot_off[li + 1] as usize];
        let lates = &file_t.late[file_t.late_off[li] as usize..file_t.late_off[li + 1] as usize];
        if !rots.is_empty() || !lates.is_empty() {
            let comp = xtim_rs::compose(&file_t, &[li as i32]).unwrap();
            let lw = xtim_rs::law(&file_t, &comp).unwrap();
            let k = lw.coins.len();
            assert!(k <= 12, "unexpectedly large single-fault coin rank {k}");
            let mut det_row = vec![0u8; file_t.d.div_ceil(8)];
            let mut det_mult: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
            for mask in 0usize..(1usize << k) {
                det_row.fill(0);
                let mut ps_hit = false;
                for di in 0..file_t.d {
                    let mut bit = ((lw.offset.w[di >> 6] >> (di & 63)) & 1) != 0;
                    for (ci, c) in lw.coins.iter().enumerate() {
                        if (mask >> ci) & 1 != 0 {
                            bit ^= ((c.w[di >> 6] >> (di & 63)) & 1) != 0;
                        }
                    }
                    if bit {
                        if dec.postselect_mask[di] != 0 {
                            ps_hit = true;
                            break;
                        }
                        det_row[di >> 3] |= 1u8 << (di & 7);
                    }
                }
                if ps_hit {
                    continue;
                }
                *det_mult.entry(det_row.clone()).or_insert(0) += 1;
            }
            let pr_one = (0.5f64).powi(k as i32);
            let mut p_pass = 0.0;
            let mut p_err = 0.0;
            for (det_row, mult) in det_mult {
                let pr = (mult as f64) * pr_one;
                p_pass += pr;
                let (x_flip, z_flip, _, _) = dec.decode_packed_row(&det_row, &mut sc);
                if x_flip || z_flip {
                    corrected += 1;
                }
                let mut combined = vec![li as i32];
                if x_flip { combined.push(lxl); }
                if z_flip { combined.push(lzl); }
                let mut out_sc = [0.0f64; 1];
                sampler
                    .score_lines(
                        1,
                        &det_row,
                        &[0, combined.len() as i64],
                        &combined,
                        &[0, 0],
                        &[],
                        Correction::None,
                        &mut out_sc,
                        None,
                        None,
                    )
                    .unwrap();
                p_err += pr * (1.0 - out_sc[0]).max(0.0);
            }
            if p_pass < 1e-12 {
                discarded += 1;
            } else if p_err >= 1e-12 {
                if t_fail < 10 {
                    let cols = &file_t.flip_cols[file_t.flip_off[li] as usize..file_t.flip_off[li + 1] as usize];
                    let roles_hit: Vec<(i32, Option<DetRole>)> = cols.iter().map(|&c| (c, built_t.det_roles.get(c as usize).copied())).collect();
                    println!("TRUE-T rot w1 FAIL line={li} p={:.4e} p_err={p_err:.4} p_pass={p_pass:.4} rots={rots:?} lates={lates:?} cols={roles_hit:?}", file_t.p[li]);
                }
                t_fail += 1;
            } else {
                checked += 1;
            }
            continue;
        }
        match eval_single_fault_combo(&mut sampler, &file_t, &dec, Some((lxl, lzl)), &[li as i32], &mut sc) {
            None => discarded += 1,
            Some((f, _gap, did_corr)) => {
                if did_corr {
                    corrected += 1;
                }
                if (1.0 - f).abs() >= 1e-12 {
                    if t_fail < 10 {
                        let cols = &file_t.flip_cols[file_t.flip_off[li] as usize..file_t.flip_off[li + 1] as usize];
                        let roles_hit: Vec<(i32, Option<DetRole>)> = cols.iter().map(|&c| (c, built_t.det_roles.get(c as usize).copied())).collect();
                        println!("TRUE-T plain w1 FAIL line={li} p={:.4e} f={f} cols={roles_hit:?}", file_t.p[li]);
                    }
                    t_fail += 1;
                } else {
                    checked += 1;
                }
            }
        }
    }
    println!(
        "GJS d1=3->d2={d2} TRUE-T w1 summary: checked={checked}, discarded={discarded}, corrected={corrected}, fail={t_fail}"
    );
    assert_eq!(s_fail, 0, "Cliff-S had {s_fail} weight-1 failures");
    assert_eq!(t_fail, 0, "TRUE-T had {t_fail} weight-1 failures");
    assert!(checked > 1000 && discarded > 50);
}

/// Exhaustive weight-2 fault-tolerance audit on `d1 = 3 -> d2 = 7`: checks EVERY pair `(li1, li2)`
/// of Clifford-`S` Pauli fault lines sharing at least one detector (including postselected
/// cultivation/seam/corner detectors that cancel between the two faults and survive postselection),
/// classifying post-transition `code3` (`end*`/`close_*`, including the `code3` corner) vs
/// cultivation/growing-seam pairs and measuring complementary-gap rejection
/// (`cargo test --release --test open_port_cultivation_grafting -- --ignored --nocapture`).
#[test]
#[ignore]
fn gjs_cultivation_grafting_weight2_ft_d7_shared_detectors() {
    let d2 = 7i32;
    let built_s = build_gjs_cultivation_grafting(d2, 2, 2, 1e-3, false);
    let res_s = compile_stim_to_xdem(&built_s.stim, CompileOptions::default()).unwrap();
    let file = &res_s.file;
    let dec = DesaturationGapDecoder::from_clifford_dem(file, &built_s.det_roles);
    let d = file.d;

    // Group active lines by EVERY detector `cu < d` they touch (including postselected detectors,
    // so pairs whose shared postselected detector cancels are fully audited).
    let mut det_to_lines: Vec<Vec<usize>> = vec![Vec::new(); d];
    let mut line_is_code3_end_close = vec![false; file.num_lines()];
    let mut line_dets: Vec<Vec<usize>> = vec![Vec::new(); file.num_lines()];
    let mut line_obs = vec![false; file.num_lines()];
    for li in 0..file.num_lines() {
        if !(file.p[li] > 0.0) {
            continue;
        }
        let cols = &file.flip_cols[file.flip_off[li] as usize..file.flip_off[li + 1] as usize];
        let mut all_end = true;
        for &c in cols {
            let cu = c as usize;
            if cu < d {
                line_dets[li].push(cu);
                det_to_lines[cu].push(li);
                let info = &built_s.det_info[cu];
                if !info.starts_with("end") && !info.starts_with("close_") {
                    all_end = false;
                }
            } else {
                line_obs[li] = true;
            }
        }
        line_is_code3_end_close[li] = all_end && !line_dets[li].is_empty();
    }

    // Collect all unique pairs `(a, b)` sharing at least one detector.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for ls in &det_to_lines {
        for i in 0..ls.len() {
            for j in (i + 1)..ls.len() {
                let (a, b) = if ls[i] < ls[j] { (ls[i], ls[j]) } else { (ls[j], ls[i]) };
                pairs.push((a, b));
            }
        }
    }
    pairs.sort_unstable();
    pairs.dedup();

    let det_bytes = d.div_ceil(8);
    let mut det_row = vec![0u8; det_bytes];
    let mut sc = GapDecodeScratch::default();
    let mut total = 0usize;
    let mut code3_end_close_pairs = 0usize;
    let mut discarded = 0usize;
    let mut pass = 0usize;
    let mut fail_all = 0usize;
    let mut fail_code3_end_close = 0usize;
    let mut fail_ge10 = 0usize;
    let mut fail_ge15 = 0usize;
    let mut fail_ge20 = 0usize;
    let mut max_fail_gap = 0.0f64;
    let mut sample_fails: Vec<String> = Vec::new();

    for (a, b) in pairs {
        total += 1;
        let is_end_close = line_is_code3_end_close[a] && line_is_code3_end_close[b];
        if is_end_close {
            code3_end_close_pairs += 1;
        }
        det_row.fill(0);
        for &di in &line_dets[a] {
            det_row[di >> 3] ^= 1u8 << (di & 7);
        }
        for &di in &line_dets[b] {
            det_row[di >> 3] ^= 1u8 << (di & 7);
        }
        let mut ps_hit = false;
        for di in 0..d {
            if dec.postselect_mask[di] != 0 && ((det_row[di >> 3] >> (di & 7)) & 1) != 0 {
                ps_hit = true;
                break;
            }
        }
        if ps_hit {
            discarded += 1;
            continue;
        }
        let (xf, zf, gx, gz) = dec.decode_packed_row(&det_row, &mut sc);
        let actual = line_obs[a] ^ line_obs[b];
        let pred = xf ^ zf;
        if actual == pred {
            pass += 1;
        } else {
            let gap = gx.min(gz);
            fail_all += 1;
            if is_end_close {
                fail_code3_end_close += 1;
            }
            if gap >= 10.0 { fail_ge10 += 1; }
            if gap >= 15.0 { fail_ge15 += 1; }
            if gap >= 20.0 { fail_ge20 += 1; }
            if gap > max_fail_gap { max_fail_gap = gap; }
            if sample_fails.len() < 10 {
                let ia: Vec<&str> = line_dets[a].iter().map(|&c| built_s.det_info[c].as_str()).collect();
                let ib: Vec<&str> = line_dets[b].iter().map(|&c| built_s.det_info[c].as_str()).collect();
                sample_fails.push(format!("({a}, {b}) gap={gap:.1}dB a={ia:?} obs={} b={ib:?} obs={}", line_obs[a], line_obs[b]));
            }
        }
    }
    println!(
        "\nGJS d1=3->d2={d2} exhaustive shared-detector weight-2 audit: pairs={total} (code3_end_close={code3_end_close_pairs}), disc={discarded}, pass={pass}, fail={fail_all} (code3_end_close_fail={fail_code3_end_close}, gap>=10dB:{fail_ge10}, >=15dB:{fail_ge15}, >=20dB:{fail_ge20}, max_fail_gap={max_fail_gap:.1}dB)"
    );
    for s in &sample_fails {
        println!("   w2 fail sample: {s}");
    }
    assert!(code3_end_close_pairs > 10_000, "expected substantial code3 end/close weight-2 coverage, got {code3_end_close_pairs}");
    assert_eq!(fail_code3_end_close, 0, "post-transition code3 (d=7) must have 0 weight-2 failures");
}

#[test]
fn gjs_cultivation_grafting_true_t_vs_clifford_s_and_complementary_gap() {
    let configs: &[(i32, f64, usize)] = if is_release() {
        &[
            (7, 5e-4, 50_000),
            (7, 1e-3, 50_000),
            (7, 2e-3, 50_000),
            (9, 1e-3, 50_000),
            (9, 2e-3, 50_000),
            (11, 2e-3, 50_000),
        ]
    } else {
        &[(7, 2e-3, 3_000)]
    };
    let gap_cutoffs_db = [0.0f64, 10.0, 15.0, 20.0, 25.0, 30.0];

    println!(
        "\n=== Gidney-Jones-Shutty Cultivation (d1=3) + Grafting (d2) | TRUE T vs Clifford S ==="
    );
    for &(d2, p, n_shots) in configs {
        let built_s = build_gjs_cultivation_grafting(d2, 2, 2, p, false);
        let t_cs = Instant::now();
        let res_s = compile_stim_to_xdem(&built_s.stim, CompileOptions::default()).unwrap();
        let comp_s_ms = t_cs.elapsed().as_secs_f64() * 1e3;
        let dec = DesaturationGapDecoder::from_clifford_dem(&res_s.file, &built_s.det_roles);

        let built_t = build_gjs_cultivation_grafting(d2, 2, 2, p, true);
        let t_ct = Instant::now();
        let mut res_t = compile_stim_to_xdem(&built_t.stim, CompileOptions::default()).unwrap();
        let comp_t_ms = t_ct.elapsed().as_secs_f64() * 1e3;
        let (lxl, lzl) = strip_corr_tag_lines(&mut res_t.file);

        for &(label, use_t) in &[("Cliff S", false), ("TRUE T ", true)] {
            let file = if use_t { res_t.file.clone() } else { res_s.file.clone() };
            let mut sampler = XdemSampler::new(file, DEFAULT_CACHE_CAP).unwrap();

            let ts = Instant::now();
            let ps = sampler
                .sample_ps(
                    n_shots,
                    0xC017 ^ (d2 as u64) ^ (p.to_bits() >> 20) ^ u64::from(use_t),
                    4,
                    &dec.postselect_mask,
                    0,
                    true,
                )
                .unwrap();
            let sample_ms = ts.elapsed().as_secs_f64() * 1e3;
            let kept = ps.counts.passed as usize;
            let det_bytes = ps.det_bytes;

            let td = Instant::now();
            let mut sc = GapDecodeScratch::default();
            let mut x_flips = Vec::with_capacity(kept);
            let mut z_flips = Vec::with_capacity(kept);
            let mut gaps_db = Vec::with_capacity(kept);
            for i in 0..kept {
                let row = &ps.dets[i * det_bytes..(i + 1) * det_bytes];
                let (xf, zf, gx, gz) = dec.decode_packed_row(row, &mut sc);
                x_flips.push(xf);
                z_flips.push(zf);
                gaps_db.push(gx.min(gz));
            }
            let decode_ms = td.elapsed().as_secs_f64() * 1e3;

            let t_sc = Instant::now();
            let fids = if use_t {
                let fired = ps.fired.as_ref().unwrap();
                let mut comb_off = Vec::with_capacity(kept + 1);
                let mut comb_ids: Vec<i32> = Vec::with_capacity(fired.ids.len() + kept);
                comb_off.push(0);
                for i in 0..kept {
                    let s0 = fired.off[i] as usize;
                    let s1 = fired.off[i + 1] as usize;
                    comb_ids.extend_from_slice(&fired.ids[s0..s1]);
                    if x_flips[i] { comb_ids.push(lxl); }
                    if z_flips[i] { comb_ids.push(lzl); }
                    comb_off.push(comb_ids.len() as i64);
                }
                let zero_off = vec![0i64; kept + 1];
                let mut scores = vec![0.0f64; kept];
                sampler
                    .score_lines(
                        kept,
                        &ps.dets,
                        &comb_off,
                        &comb_ids,
                        &zero_off,
                        &[],
                        Correction::None,
                        &mut scores,
                        None,
                        None,
                    )
                    .unwrap();
                scores
            } else {
                let ob = ps.obs_bytes;
                (0..kept)
                    .map(|i| {
                        let actual = (ps.obs[i * ob] & 1) != 0;
                        let pred = x_flips[i] ^ z_flips[i];
                        if actual == pred { 1.0 } else { 0.0 }
                    })
                    .collect()
            };
            let score_ms = t_sc.elapsed().as_secs_f64() * 1e3;

            let comp_ms = if use_t { comp_t_ms } else { comp_s_ms };
            println!(
                "d2={d2:2} p={p:.1e} [{label}] nq={:3} D={:3} | comp={comp_ms:4.1}ms samp={sample_ms:4.1}ms dec={decode_ms:6.1}ms score={score_ms:4.1}ms | keep={:5.2}%",
                built_t.n_qubits,
                built_t.det_roles.len(),
                100.0 * kept as f64 / n_shots as f64
            );
            let mut summary = String::from("   gap>=dB:");
            let mut raw_inf = f64::INFINITY;
            let mut raw_err_mass = 0.0f64;
            for &cut in &gap_cutoffs_db {
                let mut cnt = 0usize;
                let mut sum_inf = 0.0f64;
                for i in 0..kept {
                    if gaps_db[i] >= cut {
                        cnt += 1;
                        sum_inf += (1.0 - fids[i]).max(0.0);
                    }
                }
                let keep_pct = 100.0 * cnt as f64 / n_shots as f64;
                let inf = if cnt > 0 { sum_inf / cnt as f64 } else { f64::NAN };
                summary.push_str(&format!("  [{cut:2.0}: {keep_pct:4.1}% {inf:.2e}]"));
                if cut == 0.0 {
                    raw_inf = inf;
                    raw_err_mass = sum_inf;
                } else if cut == 20.0 && is_release() && cnt >= 1000 && raw_err_mass >= 20.0 {
                    assert!(
                        inf * 2.0 < raw_inf,
                        "d2={d2} p={p} {label}: expected >=2x infidelity drop at 20dB ({inf:.3e} vs {raw_inf:.3e})"
                    );
                }
            }
            println!("{summary}");
        }
    }
}

// ============================================================================
// Exact Coherent Z_4 Statevector Extraction from Cultivated+Grafted `XdemFile`
// ============================================================================

#[inline]
fn i_pow(ph: u8) -> Cx {
    match ph & 3 {
        0 => Cx::new(1.0, 0.0),
        1 => Cx::new(0.0, 1.0),
        2 => Cx::new(-1.0, 0.0),
        _ => Cx::new(0.0, -1.0),
    }
}

/// Compute the exact ensemble of normalized 1-qubit pure magic states `|psi_s> = a|0> + b|1>`
/// with Born probabilities `w_s` (summing to 1) across all orthogonal environment sectors,
/// plus the exact average fidelity `F = sum_s w_s |<T_DAG|psi_s>|^2`, from an `XdemFile` ending
/// in noiseless `TPP_DAG(Z_L); MPP(Y_L)` (`O = 1`), where `a_last` is the axis index of `TPP_DAG(Z_L)`.
///
/// Algebraically, `E = P_flip * Q_even * prod_{j in odd} (I + i^{e_j} Q_j) / sqrt(2)`.
/// Every `u in {0, 1}^{|odd|}` satisfying the detector equations maps `|psi_0>` into an exact
/// computational environment sector `(kappa(u) ^ [k_last if obs_rot], hidden(u))` with Z_4 phase
/// `i^{sum_j (e_j + 2 b_j) + [2 b_last if obs_rot]}`, and `P_flip` acts on the left in `{|-i>, |+i>}`
/// according to `(c.flip[d], c.tau[a_last])` (which uniquely identifies `{I, Z_L, Y_L, X_L}`).
fn extract_tdag_sectors_from_xdem(
    file: &XdemFile,
    a_last: usize,
    comb_ids: &[i32],
    det_row: &[u8],
) -> (Vec<(f64, [Cx; 2])>, f64) {
    let d = file.d;
    let c = xtim_rs::compose(file, comb_ids).unwrap();
    let base_obs_p = (d >> 6) < c.flip.w.len() && ((c.flip.w[d >> 6] >> (d & 63)) & 1) != 0;
    let tau_last =
        (a_last >> 6) < c.tau.len() && ((c.tau[a_last >> 6] >> (a_last & 63)) & 1) != 0;

    let mut even_det = vec![0u64; d.div_ceil(64).max(1)];
    let mut even_obs = false;
    let mut odd: Vec<(usize, u8)> = Vec::new();
    for &(ax_i, e) in &c.eta {
        if e == 2 {
            let ax = &file.axes[ax_i];
            for wi in 0..even_det.len().min(ax.img.w.len()) {
                even_det[wi] ^= ax.img.w[wi];
            }
            if (d >> 6) < ax.img.w.len() && ((ax.img.w[d >> 6] >> (d & 63)) & 1) != 0 {
                even_obs ^= true;
            }
        } else {
            odd.push((ax_i, e));
        }
    }

    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let em_ipi4 = Cx::new(inv_s2, -inv_s2);
    let to_comp_basis = |c0: Cx, c1: Cx| -> [Cx; 2] {
        // |T_DAG>   = (|0> + e^{-i pi/4} |1>) / sqrt(2)
        // Z|T_DAG>  = (|0> - e^{-i pi/4} |1>) / sqrt(2)
        let a = Cx::new((c0.re + c1.re) * inv_s2, (c0.im + c1.im) * inv_s2);
        let diff = Cx::new((c0.re - c1.re) * inv_s2, (c0.im - c1.im) * inv_s2);
        let b = diff * em_ipi4;
        [a, b]
    };
    let apply_p_flip = |r0: Cx, r1: Cx| -> [Cx; 2] {
        match (base_obs_p, tau_last) {
            (false, false) => [r0, r1],  // I
            (true, false) => [r1, r0],   // Z_L
            (false, true) => [r0, -r1],  // Y_L
            (true, true) => [r1, -r0],   // X_L
        }
    };

    let want_det_bit = |di: usize| -> u8 {
        let c_bit = if (di >> 6) < c.flip.w.len() {
            ((c.flip.w[di >> 6] >> (di & 63)) & 1) as u8
        } else {
            0
        };
        let e_bit = ((even_det[di >> 6] >> (di & 63)) & 1) as u8;
        ((det_row[di >> 3] >> (di & 7)) & 1) ^ c_bit ^ e_bit
    };

    if odd.is_empty() {
        for di in 0..d {
            assert_eq!(want_det_bit(di), 0, "untouched detector {di} mismatch (odd empty)");
        }
        let [r0, r1] = if !even_obs {
            [Cx::ONE, Cx::ZERO]
        } else {
            [Cx::ZERO, Cx::ONE]
        };
        let [c0, c1] = apply_p_flip(r0, r1);
        return (vec![(1.0, to_comp_basis(c0, c1))], c0.norm_sqr());
    }

    let k = odd.len();
    assert!(k <= 64, "odd-axis count {k} exceeds 64");
    assert!(file.r <= 64, "gauge width {} exceeds 64", file.r);

    // Build GF(2) linear system `A u = want_det` over active detector rows ONLY.
    let mut active_dets: BTreeSet<usize> = BTreeSet::new();
    for &(ax_i, _) in &odd {
        let img = &file.axes[ax_i].img;
        for (wi, &word) in img.w.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let col = wi * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                if col < d {
                    active_dets.insert(col);
                }
            }
        }
    }
    for di in 0..d {
        if !active_dets.contains(&di) {
            assert_eq!(want_det_bit(di), 0, "untouched detector {di} mismatch in extractor");
        }
    }
    let mut rows: Vec<(u64, u8)> = Vec::with_capacity(active_dets.len());
    for &di in &active_dets {
        let mut mask = 0u64;
        for (j, &(ax_i, _)) in odd.iter().enumerate() {
            if ((file.axes[ax_i].img.w[di >> 6] >> (di & 63)) & 1) != 0 {
                mask |= 1u64 << j;
            }
        }
        rows.push((mask, want_det_bit(di)));
    }

    // RREF over GF(2) on `k` columns.
    let mut piv_col: Vec<usize> = Vec::new();
    let mut piv_row: Vec<(u64, u8)> = Vec::new();
    for (mut m, mut r) in rows {
        for (&pc, &(pm, pr)) in piv_col.iter().zip(&piv_row) {
            if (m >> pc) & 1 != 0 {
                m ^= pm;
                r ^= pr;
            }
        }
        if m == 0 {
            assert_eq!(r, 0, "inconsistent detector outcome in extract_tdag_state_from_xdem");
            continue;
        }
        let pc = m.trailing_zeros() as usize;
        for (pm, pr) in &mut piv_row {
            if (*pm >> pc) & 1 != 0 {
                *pm ^= m;
                *pr ^= r;
            }
        }
        piv_col.push(pc);
        piv_row.push((m, r));
    }
    let mut is_piv = vec![false; k];
    for &pc in &piv_col {
        is_piv[pc] = true;
    }
    let mut u0 = 0u64;
    for (&pc, &(_, pr)) in piv_col.iter().zip(&piv_row) {
        if pr != 0 {
            u0 |= 1u64 << pc;
        }
    }
    let mut null_basis: Vec<u64> = Vec::new();
    for free in 0..k {
        if !is_piv[free] {
            let mut v = 1u64 << free;
            for (&pc, &(pm, _)) in piv_col.iter().zip(&piv_row) {
                if (pm >> free) & 1 != 0 {
                    v |= 1u64 << pc;
                }
            }
            null_basis.push(v);
        }
    }

    let k_last = file.axes[a_last].k.first().copied().unwrap_or(0);
    let b_last = file.axes[a_last].b;
    let mut ax_obs = vec![false; k];
    let mut ax_k = vec![0u64; k];
    let mut ax_ph = vec![0u8; k];
    for (j, &(ax_i, e)) in odd.iter().enumerate() {
        let ax = &file.axes[ax_i];
        ax_obs[j] = (d >> 6) < ax.img.w.len() && ((ax.img.w[d >> 6] >> (d & 63)) & 1) != 0;
        ax_k[j] = ax.k.first().copied().unwrap_or(0);
        ax_ph[j] = (e + 2 * ax.b) & 3;
    }

    // Group strictly by computational gauge sector `kv = kappa(u) ^ [k_last if obs]` (`ax.hidden`
    // is the Z-support of stabilizer cycles used by `Correction::Optimal`, NOT an orthogonal register!).
    let mut sec_map: BTreeMap<u64, [Cx; 2]> = BTreeMap::new();
    let t = null_basis.len();
    assert!(t <= 16, "nullspace dim {t} too large");
    for mask in 0usize..(1usize << t) {
        let mut u = u0;
        for (bi, &bv) in null_basis.iter().enumerate() {
            if (mask >> bi) & 1 != 0 {
                u ^= bv;
            }
        }
        let mut obs = even_obs;
        let mut kv = 0u64;
        let mut ph = 0u8;
        let mut x = u;
        while x != 0 {
            let j = x.trailing_zeros() as usize;
            x &= x - 1;
            obs ^= ax_obs[j];
            kv ^= ax_k[j];
            ph = (ph + ax_ph[j]) & 3;
        }
        if obs {
            kv ^= k_last;
            ph = (ph + 2 * b_last) & 3;
        }
        let z = i_pow(ph);
        let entry = sec_map.entry(kv).or_insert([Cx::ZERO; 2]);
        entry[usize::from(obs)] += z;
    }

    let mut raw_sectors: Vec<(f64, [Cx; 2])> = Vec::with_capacity(sec_map.len());
    let mut tot_n0 = 0.0f64;
    let mut tot_n = 0.0f64;
    for [r0, r1] in sec_map.into_values() {
        let [c0, c1] = apply_p_flip(r0, r1);
        let n0 = c0.norm_sqr();
        let n1 = c1.norm_sqr();
        let w = n0 + n1;
        if w > 1e-24 {
            tot_n0 += n0;
            tot_n += w;
            let inv_norm = 1.0 / w.sqrt();
            raw_sectors.push((w, to_comp_basis(c0.scale(inv_norm), c1.scale(inv_norm))));
        }
    }
    assert!(tot_n > 1e-18, "zero total amplitude in extract_tdag_state_from_xdem");
    for (w, _) in &mut raw_sectors {
        *w /= tot_n;
    }
    (raw_sectors, tot_n0 / tot_n)
}

fn extract_tdag_state_from_xdem(
    file: &XdemFile,
    a_last: usize,
    comb_ids: &[i32],
    det_row: &[u8],
    rng: &mut ShotRng,
) -> ([Cx; 2], f64) {
    let (sectors, fid) = extract_tdag_sectors_from_xdem(file, a_last, comb_ids, det_row);
    let target = rng.next_f64();
    let mut acc = 0.0;
    let mut chosen = sectors.last().unwrap().1;
    for &(w, st) in &sectors {
        acc += w;
        if acc >= target {
            chosen = st;
            break;
        }
    }
    (chosen, fid)
}

#[test]
fn magic_state_z4_extractor_matches_dense_oracle_with_phase() {
    let bloch = |st: [Cx; 2]| -> (f64, f64, f64) {
        let a = st[0];
        let b = st[1];
        let ab = a.conj() * b;
        (2.0 * ab.re, 2.0 * ab.im, a.norm_sqr() - b.norm_sqr())
    };
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let find_line_by_p = |file: &XdemFile, want_p: f64| -> usize {
        let matches: Vec<usize> = (0..file.num_lines())
            .filter(|&li| (file.p[li] - want_p).abs() < want_p * 1e-6)
            .collect();
        assert_eq!(matches.len(), 1, "expected unique line with p={want_p:e}, got {matches:?}");
        matches[0]
    };

    // 1) Dense 1-qubit oracle: prepare `T_DAG |+>` with post-`T_DAG` Pauli faults (`I, Z, X, Y`).
    let cases: &[(&str, (f64, f64, f64))] = &[
        ("", (inv_s2, -inv_s2, 0.0)),
        ("Z_ERROR(0.01) 0\n", (-inv_s2, inv_s2, 0.0)),
        ("X_ERROR(0.01) 0\n", (inv_s2, inv_s2, 0.0)),
        ("Y_ERROR(0.01) 0\n", (-inv_s2, -inv_s2, 0.0)),
    ];
    let mut rng = ShotRng::new(0x1234);
    for &(err_line, want_bloch) in cases {
        let extra_tag = if err_line.starts_with("X_ERROR") { "" } else { "X_ERROR(1e-30) 0\n" };
        let stim = format!(
            "H 0\nT_DAG 0\n{err_line}{extra_tag}TPP_DAG Z0\nMPP Y0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
        );
        let res = compile_stim_to_xdem(&stim, CompileOptions::default()).unwrap();
        let x_li = if extra_tag.is_empty() {
            find_line_by_p(&res.file, 0.01)
        } else {
            find_line_by_p(&res.file, 1e-30)
        };
        let a_last = res.file.late[res.file.late_off[x_li] as usize].axis as usize;
        let ids: Vec<i32> = if err_line.is_empty() {
            vec![]
        } else {
            vec![find_line_by_p(&res.file, 0.01) as i32]
        };
        let (st, fid) = extract_tdag_state_from_xdem(&res.file, a_last, &ids, &[], &mut rng);
        let got = bloch(st);
        assert!(
            (got.0 - want_bloch.0).abs() < 1e-12
                && (got.1 - want_bloch.1).abs() < 1e-12
                && (got.2 - want_bloch.2).abs() < 1e-12,
            "Bloch mismatch for `{err_line}`: got={got:?}, want={want_bloch:?}, fid={fid}"
        );
    }

    // 1b) Genuine 2-qubit diagonal coherent NON-Pauli off-equator + multi-fault + nontrivial-`b`
    //     oracles (`X 1` / `Z 0` flips exercise `b_j = 1`, `b_last = 1`, AND `[0, 1]` multi-faults
    //     exercise `e == 2` + `odd` + `P_flip` simultaneously!).
    {
        let apply_1q_2q = |st: &mut [Cx; 4], op: &str| match op {
            "I" => {}
            "X0" => { st.swap(0, 1); st.swap(2, 3); }
            "Z0" => { st[1] = -st[1]; st[3] = -st[3]; }
            "Y0" => {
                let (a0, a1, a2, a3) = (st[0], st[1], st[2], st[3]);
                st[0] = a1 * Cx::new(0.0, -1.0); st[1] = a0 * Cx::I;
                st[2] = a3 * Cx::new(0.0, -1.0); st[3] = a2 * Cx::I;
            }
            "X1" => { st.swap(0, 2); st.swap(1, 3); }
            "Z1" => { st[2] = -st[2]; st[3] = -st[3]; }
            "Y1" => {
                let (a0, a1, a2, a3) = (st[0], st[1], st[2], st[3]);
                st[0] = a2 * Cx::new(0.0, -1.0); st[2] = a0 * Cx::I;
                st[1] = a3 * Cx::new(0.0, -1.0); st[3] = a1 * Cx::I;
            }
            _ => unreachable!(),
        };
        let exact_2q_post = |with_t1: bool, err0: &str, err1: &str, err2: &str, want_det: u8| -> Option<[Cx; 2]> {
            let mut st = [Cx::real(0.5); 4]; // |++>
            let td = Cx::new(inv_s2, -inv_s2);
            let t = Cx::new(inv_s2, inv_s2);
            apply_1q_2q(&mut st, err0);
            st[1] *= td; st[3] *= td; // T_DAG 0
            if with_t1 {
                st[2] *= td; st[3] *= td; // T_DAG 1
            }
            st[3] *= Cx::new(0.0, -1.0); // CS_DAG 0 1
            apply_1q_2q(&mut st, err1);
            st[3] *= Cx::I; // CS 0 1
            if with_t1 {
                st[2] *= t; st[3] *= t; // T 1
            }
            apply_1q_2q(&mut st, err2);
            let sgn = if want_det == 0 { 1.0 } else { -1.0 };
            let a = (st[0] + st[2].scale(sgn)).scale(inv_s2);
            let b = (st[1] + st[3].scale(sgn)).scale(inv_s2);
            let n2 = a.norm_sqr() + b.norm_sqr();
            if n2 < 1e-12 {
                return None;
            }
            let inv = 1.0 / n2.sqrt();
            Some([a.scale(inv), b.scale(inv)])
        };
        let mut saw_off_equator = false;
        let mut saw_even2_and_odd = false;
        for with_t1 in [false, true] {
            let pre_t1 = if with_t1 { "T_DAG 1\n" } else { "" };
            let post_t1 = if with_t1 { "T 1\n" } else { "" };
            let stim = format!(
                "H 0 1\nX_ERROR(0.009) 0\nT_DAG 0\n{pre_t1}CS_DAG 0 1\n\
                 X_ERROR(0.011) 0\nY_ERROR(0.012) 0\nX_ERROR(0.013) 1\nY_ERROR(0.014) 1\n\
                 CS 0 1\n{post_t1}\
                 X_ERROR(0.021) 0\nZ_ERROR(0.022) 0\nY_ERROR(0.023) 0\n\
                 MX 1\nDETECTOR rec[-1]\nTPP_DAG Z0\nMPP Y0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
            );
            let res = compile_stim_to_xdem(&stim, CompileOptions::default()).unwrap();
            let x_post_li = find_line_by_p(&res.file, 0.021);
            let a_last = res.file.late[res.file.late_off[x_post_li] as usize].axis as usize;
            let e0_specs = [("I", None), ("X0", Some(find_line_by_p(&res.file, 0.009) as i32))];
            let e1_specs = [
                ("I", None),
                ("X0", Some(find_line_by_p(&res.file, 0.011) as i32)),
                ("Y0", Some(find_line_by_p(&res.file, 0.012) as i32)),
                ("X1", Some(find_line_by_p(&res.file, 0.013) as i32)),
                ("Y1", Some(find_line_by_p(&res.file, 0.014) as i32)),
            ];
            let e2_specs = [
                ("I", None),
                ("X0", Some(find_line_by_p(&res.file, 0.021) as i32)),
                ("Z0", Some(find_line_by_p(&res.file, 0.022) as i32)),
                ("Y0", Some(find_line_by_p(&res.file, 0.023) as i32)),
            ];
            for &(t0, l0) in &e0_specs {
                for &(t1, l1) in &e1_specs {
                    for &(t2, l2) in &e2_specs {
                        let mut ids = Vec::new();
                        if let Some(i0) = l0 { ids.push(i0); }
                        if let Some(i1) = l1 { ids.push(i1); }
                        if let Some(i2) = l2 { ids.push(i2); }
                        let comp = xtim_rs::compose(&res.file, &ids).unwrap();
                        if comp.eta.iter().any(|&(_, e)| e == 2)
                            && comp.eta.iter().any(|&(_, e)| (e & 1) == 1)
                        {
                            saw_even2_and_odd = true;
                        }
                        for det_val in [0u8, 1u8] {
                            if let Some(exact_st) = exact_2q_post(with_t1, t0, t1, t2, det_val) {
                                let want_bloch = bloch(exact_st);
                                if want_bloch.2.abs() > 0.9 {
                                    saw_off_equator = true;
                                }
                                let (st, fid) = extract_tdag_state_from_xdem(
                                    &res.file, a_last, &ids, &[det_val], &mut rng,
                                );
                                let got = bloch(st);
                                assert!(
                                    (got.0 - want_bloch.0).abs() < 1e-12
                                        && (got.1 - want_bloch.1).abs() < 1e-12
                                        && (got.2 - want_bloch.2).abs() < 1e-12,
                                    "2q Bloch mismatch (with_t1={with_t1}, {t0}+{t1}+{t2}, det={det_val}): got={got:?}, want={want_bloch:?}, fid={fid}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(saw_off_equator, "expected genuinely off-equator (<Z> = +-1) test states");
        assert!(saw_even2_and_odd, "expected simultaneous e==2 + odd + P_flip combinations");
    }

    // 1c) Explicit `b_j == 1` AND `b_last == 1` oracle: prepare `|T_DAG>_0 ⊗ |->_1`, apply
    //     `TPP_DAG X1*Z0; TPP X1*Z0` around faults (`P(X_1*Z_0) * P(Z_0) = -Z_1` acts as `-1` on
    //     `|00>`). Ordering `T_DAG 0` first puts `b=1` on `X1*Z0`, while ordering `TPP_DAG X1*Z0`
    //     first puts `b_last=1` directly on `a_last = Z0`!
    {
        let mut saw_b_other_one = false;
        let mut saw_b_last_one = false;
        let apply_tpp_x1z0 = |st: &mut [Cx; 4], dag: bool| {
            let sgn = if dag { 1.0 } else { -1.0 };
            let c = std::f64::consts::FRAC_PI_8.cos();
            let s = std::f64::consts::FRAC_PI_8.sin() * sgn;
            let ep = Cx::new(c, s);
            let em = Cx::new(c, -s);
            let p0 = (st[0] + st[2]).scale(inv_s2);
            let m0 = (st[0] - st[2]).scale(inv_s2);
            let p1 = (st[1] + st[3]).scale(inv_s2);
            let m1 = (st[1] - st[3]).scale(inv_s2);
            let (p0, p1) = (p0 * ep, p1 * em);
            let (m0, m1) = (m0 * em, m1 * ep);
            st[0] = (p0 + m0).scale(inv_s2);
            st[2] = (p0 - m0).scale(inv_s2);
            st[1] = (p1 + m1).scale(inv_s2);
            st[3] = (p1 - m1).scale(inv_s2);
        };
        let apply_p = |st: &mut [Cx; 4], op: &str| match op {
            "I" => {}
            "X0" => { st.swap(0, 1); st.swap(2, 3); }
            "Z0" => { st[1] = -st[1]; st[3] = -st[3]; }
            "Y0" => {
                let (a0, a1, a2, a3) = (st[0], st[1], st[2], st[3]);
                st[0] = a1 * Cx::new(0.0, -1.0); st[1] = a0 * Cx::I;
                st[2] = a3 * Cx::new(0.0, -1.0); st[3] = a2 * Cx::I;
            }
            "Z1" => { st[2] = -st[2]; st[3] = -st[3]; }
            _ => unreachable!(),
        };
        let td = Cx::new(inv_s2, -inv_s2);
        for tpp_first in [false, true] {
            let prep = if tpp_first {
                "TPP_DAG X1*Z0\nT_DAG 0\n"
            } else {
                "T_DAG 0\nTPP_DAG X1*Z0\n"
            };
            let stim = format!(
                "H 0\nX 1\nH 1\n{prep}\
                 X_ERROR(0.011) 0\nY_ERROR(0.012) 0\nZ_ERROR(0.013) 1\n\
                 TPP X1*Z0\nX_ERROR(0.021) 0\nZ_ERROR(0.022) 0\n\
                 MX 1\nDETECTOR rec[-1]\nTPP_DAG Z0\nMPP Y0\nOBSERVABLE_INCLUDE(0) rec[-1]\n"
            );
            let res = compile_stim_to_xdem(&stim, CompileOptions::default()).unwrap();
            let x_post_li = find_line_by_p(&res.file, 0.021);
            let a_last = res.file.late[res.file.late_off[x_post_li] as usize].axis as usize;
            if res.file.axes[a_last].b == 1 {
                saw_b_last_one = true;
            }
            if res.file.axes.iter().enumerate().any(|(i, a)| i != a_last && a.b == 1) {
                saw_b_other_one = true;
            }
            let e1_list = [
                ("I", None),
                ("X0", Some(find_line_by_p(&res.file, 0.011) as i32)),
                ("Y0", Some(find_line_by_p(&res.file, 0.012) as i32)),
                ("Z1", Some(find_line_by_p(&res.file, 0.013) as i32)),
            ];
            let e2_list = [
                ("I", None),
                ("X0", Some(find_line_by_p(&res.file, 0.021) as i32)),
                ("Z0", Some(find_line_by_p(&res.file, 0.022) as i32)),
            ];
            for &(t1, l1) in &e1_list {
                for &(t2, l2) in &e2_list {
                    let mut st = [Cx::real(0.5), Cx::real(0.5) * td, Cx::real(-0.5), Cx::real(-0.5) * td];
                    apply_tpp_x1z0(&mut st, true);
                    apply_p(&mut st, t1);
                    apply_tpp_x1z0(&mut st, false);
                    apply_p(&mut st, t2);
                    let mut ids = Vec::new();
                    if let Some(i1) = l1 { ids.push(i1); }
                    if let Some(i2) = l2 { ids.push(i2); }
                    for det_val in [0u8, 1u8] {
                        let sgn = if (1 ^ det_val) == 0 { 1.0 } else { -1.0 };
                        let a = (st[0] + st[2].scale(sgn)).scale(inv_s2);
                        let b = (st[1] + st[3].scale(sgn)).scale(inv_s2);
                        let n2 = a.norm_sqr() + b.norm_sqr();
                        if n2 < 1e-12 {
                            continue;
                        }
                        let want_bloch = bloch([a.scale(1.0 / n2.sqrt()), b.scale(1.0 / n2.sqrt())]);
                        let (got_st, fid) = extract_tdag_state_from_xdem(
                            &res.file, a_last, &ids, &[det_val], &mut rng,
                        );
                        let got = bloch(got_st);
                        assert!(
                            (got.0 - want_bloch.0).abs() < 1e-12
                                && (got.1 - want_bloch.1).abs() < 1e-12
                                && (got.2 - want_bloch.2).abs() < 1e-12,
                            "b=1 oracle mismatch (tpp_first={tpp_first}, {t1}+{t2}, det={det_val}): got={got:?}, want={want_bloch:?}, fid={fid}"
                        );
                    }
                }
            }
        }
        assert!(saw_b_other_one && saw_b_last_one, "expected both b_other=1 ({saw_b_other_one}) and b_last=1 ({saw_b_last_one})");
    }

    // 2) Cross-check `extract_tdag_sectors_from_xdem` on the real 102-qubit `d1=3 -> d2=7` GJS
    //    cultivation+grafting circuit (`lxl`, `lzl`, `lxl+lzl`, AND BOTH `<T_DAG|rho|T_DAG>` and
    //    `<T_DAG|X_L rho X_L|T_DAG> = <T|rho|T>` via `score_lines` on 200+ real noisy shots —
    //    directly certifying BOTH `<X>` and `<Y>` coherent equatorial phases on the real 102q circuit!).
    let built_s = build_gjs_cultivation_grafting(7, 2, 2, 2e-3, false);
    let res_s = compile_stim_to_xdem(&built_s.stim, CompileOptions::default()).unwrap();
    let dec = DesaturationGapDecoder::from_clifford_dem(&res_s.file, &built_s.det_roles);
    let built_t = build_gjs_cultivation_grafting(7, 2, 2, 2e-3, true);
    let mut res_t = compile_stim_to_xdem(&built_t.stim, CompileOptions::default()).unwrap();
    let (lxl, lzl) = strip_corr_tag_lines(&mut res_t.file);
    let a_last = res_t.file.late[res_t.file.late_off[lxl as usize] as usize].axis as usize;
    let det_zero = vec![0u8; res_t.file.d.div_ceil(8)];

    let (st_i, f_i) = extract_tdag_state_from_xdem(&res_t.file, a_last, &[], &det_zero, &mut rng);
    let (st_x, f_x) = extract_tdag_state_from_xdem(&res_t.file, a_last, &[lxl], &det_zero, &mut rng);
    let (st_z, f_z) = extract_tdag_state_from_xdem(&res_t.file, a_last, &[lzl], &det_zero, &mut rng);
    let (st_y, f_y) = extract_tdag_state_from_xdem(&res_t.file, a_last, &[lxl, lzl], &det_zero, &mut rng);
    assert!((f_i - 1.0).abs() < 1e-12 && (bloch(st_i).0 - inv_s2).abs() < 1e-12 && (bloch(st_i).1 + inv_s2).abs() < 1e-12);
    assert!((f_z - 0.0).abs() < 1e-12 && (bloch(st_z).0 + inv_s2).abs() < 1e-12 && (bloch(st_z).1 - inv_s2).abs() < 1e-12);
    assert!((f_x - 0.5).abs() < 1e-12 && (bloch(st_x).0 - inv_s2).abs() < 1e-12 && (bloch(st_x).1 - inv_s2).abs() < 1e-12);
    assert!((f_y - 0.5).abs() < 1e-12 && (bloch(st_y).0 + inv_s2).abs() < 1e-12 && (bloch(st_y).1 + inv_s2).abs() < 1e-12);

    // Cross-check real noisy cultivated+grafted shots against `XdemSampler::score_lines` on BOTH
    // `cids` (`<T_DAG|rho|T_DAG>`) AND `cids + [lxl]` (`<T|rho|T>`), certifying `<X>` AND `<Y>`!
    let mut sampler = XdemSampler::new(res_t.file.clone(), DEFAULT_CACHE_CAP).unwrap();
    let ps = sampler.sample_ps(600, 0xFACE, 2, &dec.postselect_mask, 0, true).unwrap();
    let kept = ps.counts.passed as usize;
    let fired = ps.fired.as_ref().unwrap();
    let mut sc = GapDecodeScratch::default();
    let mut comb_off = Vec::with_capacity(kept + 1);
    let mut comb_ids = Vec::new();
    let mut x_comb_off = Vec::with_capacity(kept + 1);
    let mut x_comb_ids = Vec::new();
    comb_off.push(0);
    x_comb_off.push(0);
    for i in 0..kept {
        let row = &ps.dets[i * ps.det_bytes..(i + 1) * ps.det_bytes];
        let (xf, zf, _, _) = dec.decode_packed_row(row, &mut sc);
        let s0 = fired.off[i] as usize;
        let s1 = fired.off[i + 1] as usize;
        comb_ids.extend_from_slice(&fired.ids[s0..s1]);
        if xf { comb_ids.push(lxl); }
        if zf { comb_ids.push(lzl); }
        comb_off.push(comb_ids.len() as i64);

        x_comb_ids.extend_from_slice(&fired.ids[s0..s1]);
        if !xf { x_comb_ids.push(lxl); }
        if zf { x_comb_ids.push(lzl); }
        x_comb_off.push(x_comb_ids.len() as i64);
    }
    let zero_off = vec![0i64; kept + 1];
    let mut scores_tdag = vec![0.0f64; kept];
    let mut scores_t = vec![0.0f64; kept];
    sampler
        .score_lines(kept, &ps.dets, &comb_off, &comb_ids, &zero_off, &[], Correction::None, &mut scores_tdag, None, None)
        .unwrap();
    sampler
        .score_lines(kept, &ps.dets, &x_comb_off, &x_comb_ids, &zero_off, &[], Correction::None, &mut scores_t, None, None)
        .unwrap();
    let mut n_nontrivial_phase = 0usize;
    let mut n_multi_sector = 0usize;
    for i in 0..kept {
        let row = &ps.dets[i * ps.det_bytes..(i + 1) * ps.det_bytes];
        let cids = &comb_ids[comb_off[i] as usize..comb_off[i + 1] as usize];
        let (sectors, fid_z4) = extract_tdag_sectors_from_xdem(&res_t.file, a_last, cids, row);
        if sectors.len() > 1 {
            n_multi_sector += 1;
        }
        let (mut ex, mut ey) = (0.0f64, 0.0f64);
        for &(w, st) in &sectors {
            let (bx, by, _bz) = bloch(st);
            ex += w * bx;
            ey += w * by;
        }
        let f_tdag_bloch = 0.5 * (1.0 + (ex - ey) * inv_s2);
        let f_t_bloch = 0.5 * (1.0 + (ex + ey) * inv_s2);
        if (scores_tdag[i] - 1.0).abs() > 1e-6 && scores_tdag[i].abs() > 1e-6 {
            n_nontrivial_phase += 1;
        }
        assert!(
            (fid_z4 - scores_tdag[i]).abs() < 1e-11 && (f_tdag_bloch - scores_tdag[i]).abs() < 1e-11,
            "shot {i}: <T_DAG> mismatch fid={fid_z4} bloch={f_tdag_bloch} score={}",
            scores_tdag[i]
        );
        assert!(
            (f_t_bloch - scores_t[i]).abs() < 1e-11,
            "shot {i}: coherent <T>=<T_DAG|X rho X|T_DAG> mismatch bloch={f_t_bloch} score_x={}",
            scores_t[i]
        );
    }
    assert!(
        n_nontrivial_phase > 0,
        "expected >=1 intermediate-fidelity real cultivated shot to exercise nontrivial <T_DAG>/<T> phase checks"
    );
    println!(
        "Z_4 coherent magic-state extractor certified to <1e-11 on 1q+2q off-equator/b=1/e=2+odd oracles, X/Y/Z logicals, and {kept} real d1=3->d2=7 shots ({n_nontrivial_phase} intermediate-fidelity shots, {n_multi_sector} multi-sector shots, BOTH <T_DAG> and <T> phase axes checked)!"
    );
}

// ============================================================================
// End-to-End Surface-Code T-Teleportation & Rotation Synthesis Fed by Real
// Cultivated + Grafted Magic States (`d1 = 3 -> d2 = 7`)
// ============================================================================

/// Pool of real, circuit-level cultivated + grafted `|T> = S |T_DAG>` coherent states filtered
/// from a shared [`CultivatedMagicBatch`] at `gap >= cut_db`.
struct CultivatedMagicPool {
    states: Vec<[Cx; 2]>,
    avg_attempts_per_t: f64,
    mean_magic_infid: f64,
    /// Number of accepted shots with intermediate fidelity `1e-12 <= F <= 1 - 1e-12` (covering both
    /// equatorial `X_L`/`Y_L` flips at `F = 0.5` and genuinely non-Pauli rotated states).
    n_intermediate_f: usize,
    /// Fraction of raw attempts passing Stage-1 `d1 = 3` cultivation (`cult_*` checks only,
    /// strictly before expanding to the grafted `d2` patch).
    stage1_pass_rate: f64,
    /// Total physical qubits in the Stage-2 grafted patch (`built.n_qubits`).
    stage2_qubits: usize,
    /// QEC-equivalent rounds in Stage-2 grafting (`1 + r_growing + r_end`).
    stage2_rounds: usize,
}

/// One shared compiled + sampled + decoded + scored batch of `d1 = 3 -> d2` GJS cultivation +
/// grafting shots, enabling nested paired filtering across gap cutoffs (`0, 15, 25, 30 dB`) and
/// paired Pauli-twirled vs coherent comparisons with zero redundant compiles.
struct CultivatedMagicBatch {
    raw_shots: usize,
    stage1_pass_rate: f64,
    stage2_qubits: usize,
    stage2_rounds: usize,
    /// `(state_|T>, gap_db, fidelity_F, is_intermediate_f)` for each kept (postselection-passing) shot.
    entries: Vec<([Cx; 2], f64, f64, bool)>,
}

impl CultivatedMagicBatch {
    fn sample(
        d2: i32,
        r_growing: usize,
        r_end: usize,
        p: f64,
        raw_shots: usize,
        seed: u64,
    ) -> Self {
        let built_s = build_gjs_cultivation_grafting(d2, r_growing, r_end, p, false);
        let res_s = compile_stim_to_xdem(&built_s.stim, CompileOptions::default()).unwrap();
        let dec = DesaturationGapDecoder::from_clifford_dem(&res_s.file, &built_s.det_roles);

        let built_t = build_gjs_cultivation_grafting(d2, r_growing, r_end, p, true);
        let mut res_t = compile_stim_to_xdem(&built_t.stim, CompileOptions::default()).unwrap();
        let (lxl, lzl) = strip_corr_tag_lines(&mut res_t.file);
        let a_last = res_t.file.late[res_t.file.late_off[lxl as usize] as usize].axis as usize;
        let mut sampler = XdemSampler::new(res_t.file.clone(), DEFAULT_CACHE_CAP).unwrap();

        // Measure Stage-1 cultivation pass rate (`cult_*` checks ONLY, excluding round-0 `r0_*`
        // grafting seam detectors so aborts after entering Stage 2 are charged full Stage-2 cost).
        let stage1_mask: Vec<u8> = built_s
            .det_info
            .iter()
            .map(|info| u8::from(info.starts_with("cult_")))
            .collect();
        let ps_s1 = sampler
            .sample_ps(raw_shots.min(20_000), seed ^ 0x1111, 4, &stage1_mask, 0, false)
            .unwrap();
        let stage1_pass_rate = ps_s1.counts.passed as f64 / raw_shots.min(20_000) as f64;
        let stage2_qubits = built_s.n_qubits;
        let stage2_rounds = 1 + r_growing + r_end;

        let ps = sampler
            .sample_ps(raw_shots, seed, 4, &dec.postselect_mask, 0, true)
            .unwrap();
        let kept = ps.counts.passed as usize;
        let fired = ps.fired.as_ref().unwrap();
        let mut sc = GapDecodeScratch::default();
        let mut rng = ShotRng::new(seed ^ 0x5A5A);

        let mut comb_off = Vec::with_capacity(kept + 1);
        let mut comb_ids = Vec::with_capacity(fired.ids.len() + kept);
        let mut gaps_db = Vec::with_capacity(kept);
        comb_off.push(0);
        for i in 0..kept {
            let row = &ps.dets[i * ps.det_bytes..(i + 1) * ps.det_bytes];
            let (xf, zf, gx, gz) = dec.decode_packed_row(row, &mut sc);
            let s0 = fired.off[i] as usize;
            let s1 = fired.off[i + 1] as usize;
            comb_ids.extend_from_slice(&fired.ids[s0..s1]);
            if xf {
                comb_ids.push(lxl);
            }
            if zf {
                comb_ids.push(lzl);
            }
            comb_off.push(comb_ids.len() as i64);
            gaps_db.push(gx.min(gz));
        }
        let zero_off = vec![0i64; kept + 1];
        let mut scores = vec![0.0f64; kept];
        sampler
            .score_lines(
                kept,
                &ps.dets,
                &comb_off,
                &comb_ids,
                &zero_off,
                &[],
                Correction::None,
                &mut scores,
                None,
                None,
            )
            .unwrap();

        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let ideal_t = [Cx::real(inv_s2), Cx::new(0.5, 0.5)];
        let z_t = [Cx::real(inv_s2), Cx::new(-0.5, -0.5)];
        let mut entries = Vec::with_capacity(kept);
        for i in 0..kept {
            let f = scores[i];
            let (st, is_inter) = if f > 1.0 - 1e-12 {
                (ideal_t, false)
            } else if f < 1e-12 {
                (z_t, false)
            } else {
                // Exact coherent state extraction via Z_4 Gauss sum, then apply `S` (`|T_DAG> -> |T>`).
                let row = &ps.dets[i * ps.det_bytes..(i + 1) * ps.det_bytes];
                let cids = &comb_ids[comb_off[i] as usize..comb_off[i + 1] as usize];
                let ([a, b], _) = extract_tdag_state_from_xdem(&res_t.file, a_last, cids, row, &mut rng);
                // S |psi> = (a, i * b)
                ([a, Cx::new(-b.im, b.re)], true)
            };
            entries.push((st, gaps_db[i], f, is_inter));
        }
        Self {
            raw_shots,
            stage1_pass_rate,
            stage2_qubits,
            stage2_rounds,
            entries,
        }
    }

    fn filter_pool(&self, gap_cut_db: f64) -> CultivatedMagicPool {
        let mut states = Vec::new();
        let mut sum_inf = 0.0;
        let mut n_intermediate_f = 0usize;
        for &(st, gap, f, is_inter) in &self.entries {
            if gap >= gap_cut_db {
                states.push(st);
                sum_inf += (1.0 - f).max(0.0);
                if is_inter {
                    n_intermediate_f += 1;
                }
            }
        }
        let n_acc = states.len();
        assert!(n_acc > 0, "empty cultivated magic pool at gap >= {gap_cut_db} dB");
        CultivatedMagicPool {
            states,
            avg_attempts_per_t: self.raw_shots as f64 / n_acc as f64,
            mean_magic_infid: sum_inf / n_acc as f64,
            n_intermediate_f,
            stage1_pass_rate: self.stage1_pass_rate,
            stage2_qubits: self.stage2_qubits,
            stage2_rounds: self.stage2_rounds,
        }
    }

    /// Paired Pauli-twirled `|T>` surrogate matching the exact per-shot fidelity `F_i` of
    /// `filter_pool(gap_cut_db)` (`|T>` with prob `F_i`, `Z|T>` with prob `1 - F_i`), destroying
    /// all coherent off-diagonal `X`/`Y`/non-Pauli phases for direct comparison.
    fn filter_pauli_twirled_pool(&self, gap_cut_db: f64, seed: u64) -> CultivatedMagicPool {
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let ideal_t = [Cx::real(inv_s2), Cx::new(0.5, 0.5)];
        let z_t = [Cx::real(inv_s2), Cx::new(-0.5, -0.5)];
        let mut rng = ShotRng::new(seed);
        let mut states = Vec::new();
        let mut sum_inf = 0.0;
        for &(_st, gap, f, _is_inter) in &self.entries {
            if gap >= gap_cut_db {
                let st = if rng.next_f64() < f { ideal_t } else { z_t };
                states.push(st);
                sum_inf += (1.0 - f).max(0.0);
            }
        }
        let n_acc = states.len();
        assert!(n_acc > 0, "empty twirled magic pool at gap >= {gap_cut_db} dB");
        CultivatedMagicPool {
            states,
            avg_attempts_per_t: self.raw_shots as f64 / n_acc as f64,
            mean_magic_infid: sum_inf / n_acc as f64,
            n_intermediate_f: 0,
            stage1_pass_rate: self.stage1_pass_rate,
            stage2_qubits: self.stage2_qubits,
            stage2_rounds: self.stage2_rounds,
        }
    }
}

/// Minimal `d × d` rotated surface-code builder (both `L0` and `L1` layouts for transversal `H`)
/// for end-to-end logical `R_z(pi/5)` synthesis consuming real cultivated+grafted magic states.
struct RotSurf {
    d: usize,
    xs: Vec<Vec<usize>>,
    zs: Vec<Vec<usize>>,
    lx: Vec<usize>,
    lz: Vec<usize>,
    plaquettes: Vec<(bool, [Option<usize>; 4])>,
}

impl RotSurf {
    fn new(d: usize, layout: usize) -> Self {
        let q = |r: isize, c: isize| -> Option<usize> {
            (r >= 0 && r < d as isize && c >= 0 && c < d as isize)
                .then_some((r as usize) * d + (c as usize))
        };
        let (mut x_p, mut z_p) = (Vec::new(), Vec::new());
        for pr in 0..(d as isize - 1) {
            for pc in 0..(d as isize - 1) {
                let (nw, ne, sw, se) = (q(pr, pc), q(pr, pc + 1), q(pr + 1, pc), q(pr + 1, pc + 1));
                let is_x = ((pr + pc) & 1 == 0) ^ (layout == 1);
                if is_x {
                    x_p.push(if layout == 0 { [nw, ne, sw, se] } else { [nw, sw, ne, se] });
                } else {
                    z_p.push(if layout == 0 { [nw, sw, ne, se] } else { [nw, ne, sw, se] });
                }
            }
        }
        for pc in 0..(d as isize - 1) {
            let top = [None, None, q(0, pc), q(0, pc + 1)];
            let bot = [q(d as isize - 1, pc), q(d as isize - 1, pc + 1), None, None];
            if layout == 0 {
                if pc & 1 == 1 { x_p.push(top); }
                if pc & 1 == 0 { x_p.push(bot); }
            } else {
                if pc & 1 == 1 { z_p.push(top); }
                if pc & 1 == 0 { z_p.push(bot); }
            }
        }
        for pr in 0..(d as isize - 1) {
            let left = [None, None, q(pr, 0), q(pr + 1, 0)];
            let right = [q(pr, d as isize - 1), q(pr + 1, d as isize - 1), None, None];
            if layout == 0 {
                if pr & 1 == 0 { z_p.push(left); }
                if pr & 1 == 1 { z_p.push(right); }
            } else {
                if pr & 1 == 0 { x_p.push(left); }
                if pr & 1 == 1 { x_p.push(right); }
            }
        }
        let to_v = |ord: &[Option<usize>; 4]| -> Vec<usize> { ord.iter().flatten().copied().collect() };
        let xs: Vec<Vec<usize>> = x_p.iter().map(to_v).collect();
        let zs: Vec<Vec<usize>> = z_p.iter().map(to_v).collect();
        let col0: Vec<usize> = (0..d).map(|r| r * d).collect();
        let row0: Vec<usize> = (0..d).collect();
        let (lx, lz) = if layout == 0 { (col0, row0) } else { (row0, col0) };
        let mut plaquettes = Vec::with_capacity(d * d - 1);
        for ord in x_p { plaquettes.push((true, ord)); }
        for ord in z_p { plaquettes.push((false, ord)); }
        Self { d, xs, zs, lx, lz, plaquettes }
    }

    fn n(&self) -> usize { self.d * self.d }
    fn ns(&self) -> usize { self.d * self.d - 1 }
    fn nx(&self) -> usize { self.ns() / 2 }

    fn to_code_block(&self, qubits: &[usize], with_destabs: bool) -> (CodeBlock, usize, String) {
        let n = self.n();
        let mk_mask = |v: &[usize]| -> Vec<u64> {
            let mut w = vec![0u64; n.div_ceil(64)];
            for &i in v { w[i >> 6] |= 1u64 << (i & 63); }
            w
        };
        let pstr = |ty: char, v: &[usize]| -> String {
            v.iter().map(|&i| format!("{ty}{}", qubits[i])).collect::<Vec<_>>().join("*")
        };
        let mask_to_vec = |w: &[u64]| -> Vec<usize> {
            let mut out = Vec::new();
            for (wi, &word) in w.iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    out.push(wi * 64 + x.trailing_zeros() as usize);
                    x &= x - 1;
                }
            }
            out
        };
        let rref = |rows: &[Vec<u64>]| -> (Vec<usize>, Vec<Vec<u64>>, Vec<Vec<u64>>) {
            let nw = n.div_ceil(64);
            let mw = rows.len().div_ceil(64);
            let (mut pivs, mut rr, mut tr): (Vec<usize>, Vec<Vec<u64>>, Vec<Vec<u64>>) =
                (Vec::new(), Vec::new(), Vec::new());
            for (idx, row) in rows.iter().enumerate() {
                let mut v = row.clone();
                let mut u = vec![0u64; mw];
                u[idx >> 6] |= 1u64 << (idx & 63);
                for ((&p, pr), pu) in pivs.iter().zip(&rr).zip(&tr) {
                    if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                        for i in 0..nw { v[i] ^= pr[i]; }
                        for i in 0..mw { u[i] ^= pu[i]; }
                    }
                }
                if let Some(p) = first_one(&v) {
                    for (pr, pu) in rr.iter_mut().zip(&mut tr) {
                        if (pr[p >> 6] >> (p & 63)) & 1 != 0 {
                            for i in 0..nw { pr[i] ^= v[i]; }
                            for i in 0..mw { pu[i] ^= u[i]; }
                        }
                    }
                    pivs.push(p);
                    rr.push(v);
                    tr.push(u);
                }
            }
            (pivs, rr, tr)
        };
        let x_masks: Vec<Vec<u64>> = self.xs.iter().map(|v| mk_mask(v)).collect();
        let z_masks: Vec<Vec<u64>> = self.zs.iter().map(|v| mk_mask(v)).collect();
        let lx_m = mk_mask(&self.lx);
        let lz_m = mk_mask(&self.lz);

        // Encoder from single input qubit.
        let (xp, xr, _) = rref(&x_masks);
        let mut lred = lx_m.clone();
        for (&p, r) in xp.iter().zip(&xr) {
            if (lred[p >> 6] >> (p & 63)) & 1 != 0 {
                for i in 0..lred.len() { lred[i] ^= r[i]; }
            }
        }
        let inp_local = first_one(&lred).unwrap();
        let mut enc = String::new();
        for q in mask_to_vec(&lred) {
            if q != inp_local {
                enc.push_str(&format!("CX {} {}\n", qubits[inp_local], qubits[q]));
            }
        }
        enc.push('H');
        for &p in &xp { enc.push_str(&format!(" {}", qubits[p])); }
        enc.push('\n');
        for (&p, r) in xp.iter().zip(&xr) {
            for q in mask_to_vec(r) {
                if q != p { enc.push_str(&format!("CX {} {}\n", qubits[p], qubits[q])); }
            }
        }

        let mut stabs: Vec<String> = self.xs.iter().map(|v| pstr('X', v)).collect();
        stabs.extend(self.zs.iter().map(|v| pstr('Z', v)));
        let destabs = if with_destabs {
            let solve_d = |st: &[Vec<u64>], lg: &Vec<u64>, ty: char| -> Vec<String> {
                let mut mat = st.to_vec();
                mat.push(lg.clone());
                let (pivs, _, tr) = rref(&mat);
                (0..st.len())
                    .map(|i| {
                        let qs: Vec<usize> = pivs
                            .iter()
                            .enumerate()
                            .filter(|&(r, _)| (tr[r][i >> 6] >> (i & 63)) & 1 != 0)
                            .map(|(_, &p)| p)
                            .collect();
                        pstr(ty, &qs)
                    })
                    .collect()
            };
            let mut dvec = solve_d(&x_masks, &lx_m, 'Z');
            dvec.extend(solve_d(&z_masks, &lz_m, 'X'));
            dvec
        } else {
            Vec::new()
        };
        (
            CodeBlock {
                logical_x: vec![pstr('X', &self.lx)],
                logical_z: vec![pstr('Z', &self.lz)],
                stabilizers: stabs,
                destabilizers: destabs,
            },
            qubits[inp_local],
            enc,
        )
    }

    fn append_qec(
        &self,
        stim: &mut String,
        data: &[usize],
        anc: &[usize],
        rounds: usize,
        p: f64,
        uniform_idle: bool,
    ) {
        let (ns, nx) = (self.ns(), self.nx());
        let anc_all = fmt_qs(anc);
        let anc_x = fmt_qs(&anc[..nx]);
        let data_all = fmt_qs(data);
        for r in 0..rounds {
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {data_all}\n"));
            }
            stim.push_str(&format!("R {anc_all}\n"));
            if p > 0.0 {
                stim.push_str(&format!("X_ERROR({p}) {anc_all}\n"));
            }
            stim.push_str(&format!("H {anc_x}\n"));
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {anc_x}\n"));
            }
            for step in 0..4 {
                let mut pairs = Vec::new();
                let mut touched_data = vec![false; data.len()];
                for (i, &(is_x, ord)) in self.plaquettes.iter().enumerate() {
                    if let Some(lq) = ord[step] {
                        touched_data[lq] = true;
                        pairs.push(if is_x { (anc[i], data[lq]) } else { (data[lq], anc[i]) });
                    }
                }
                if !pairs.is_empty() {
                    let j = fmt_pairs(&pairs);
                    stim.push_str(&format!("CX {j}\n"));
                    if p > 0.0 {
                        stim.push_str(&format!("DEPOLARIZE2({p}) {j}\n"));
                        if uniform_idle {
                            let idle_d: Vec<usize> = data
                                .iter()
                                .enumerate()
                                .filter_map(|(idx, &q)| (!touched_data[idx]).then_some(q))
                                .collect();
                            if !idle_d.is_empty() {
                                stim.push_str(&format!("DEPOLARIZE1({p}) {}\n", fmt_qs(&idle_d)));
                            }
                        }
                    }
                }
            }
            stim.push_str(&format!("H {anc_x}\n"));
            if p > 0.0 {
                stim.push_str(&format!("DEPOLARIZE1({p}) {anc_x}\nM({p}) {anc_all}\n"));
            } else {
                stim.push_str(&format!("M {anc_all}\n"));
            }
            for i in 0..ns {
                let cur = ns - i;
                if r == 0 {
                    stim.push_str(&format!("DETECTOR rec[-{cur}]\n"));
                } else {
                    stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{}]\n", cur + ns));
                }
            }
        }
    }

    fn append_z_close(&self, stim: &mut String, data: &[usize], anc: &[usize], p: f64) {
        let nx = self.nx();
        let data_all = fmt_qs(data);
        let anc_z = fmt_qs(&anc[nx..]);
        if p > 0.0 { stim.push_str(&format!("X_ERROR({p}) {data_all}\n")); }
        stim.push_str(&format!("R {anc_z}\n"));
        for step in 0..4 {
            let mut pairs = Vec::new();
            for (i, &(is_x, ord)) in self.plaquettes.iter().enumerate() {
                if !is_x {
                    if let Some(lq) = ord[step] {
                        pairs.push((data[lq], anc[i]));
                    }
                }
            }
            if !pairs.is_empty() { stim.push_str(&format!("CX {}\n", fmt_pairs(&pairs))); }
        }
        stim.push_str(&format!("M {anc_z}\n"));
        for j in 0..nx {
            let cur = nx - j;
            stim.push_str(&format!("DETECTOR rec[-{cur}] rec[-{}]\n", cur + nx));
        }
    }
}

/// Exact Ross-Selinger Clifford+T synthesis sequences for `R_z(pi/5)` in chronological gate order.
const RS_PI5_WORDS: &[(&str, usize, &str)] = &[
    ("T= 5", 5, "ZSHZSTHTHTHSTHST"),
    ("T=10", 10, "THZSTHTHSTHSTHTHSTHSTHSTHST"),
    ("T=14", 14, "THZTHSTHTHSTHSTHTHSTHSTHTHTHSTHTHST"),
    ("T=18", 18, "ZSHTHTHSTHSTHTHTHSTHSTHSTHSTHSTHTHTHSTHTHTHSTHTHS"),
    ("T=28", 28, "ZTHTHTHSTHSTHSTHSTHSTHTHTHTHSTHTHTHTHTHTHSTHTHSTHSTHTHTHTHTHTHTHT"),
    (
        "T=44",
        44,
        "ZSTHTHTHSTHSTHSTHSTHSTHTHTHTHTHSTHTHSTHSTHTHTHTHTHSTHTHTHTHSTHSTHTHTHTHTHTHTHSTHTHTHTHSTHTHTHTHSTHTHSTHT",
    ),
];

fn eval_word_choi(word: &str) -> [Cx; 8] {
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let h = [[Cx::real(inv_s2), Cx::real(inv_s2)], [Cx::real(inv_s2), Cx::real(-inv_s2)]];
    let s = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::I]];
    let z = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::real(-1.0)]];
    let t = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::new(inv_s2, inv_s2)]];
    let mm = |a: [[Cx; 2]; 2], b: [[Cx; 2]; 2]| {
        [
            [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
        ]
    };
    let mut u = [[Cx::ONE, Cx::ZERO], [Cx::ZERO, Cx::ONE]];
    for ch in word.chars() {
        let g = match ch {
            'H' => h,
            'S' => s,
            'Z' => z,
            'T' => t,
            other => panic!("unexpected gate '{other}'"),
        };
        u = mm(g, u);
    }
    // 3-qubit state: q0 = data, q1 = resource (|0>), q2 = Choi reference.
    // (U_0 ⊗ I_2) |Phi+>_{0,2} ⊗ |0>_1: idx 0=|000>, 1=|100>, 4=|001>, 5=|101>.
    let mut amps = [Cx::ZERO; 8];
    amps[0] = u[0][0].scale(inv_s2);
    amps[1] = u[1][0].scale(inv_s2);
    amps[4] = u[0][1].scale(inv_s2);
    amps[5] = u[1][1].scale(inv_s2);
    amps
}

fn ideal_rz_pi5_choi() -> [Cx; 8] {
    let th = (std::f64::consts::PI / 5.0) * 0.5;
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut amps = [Cx::ZERO; 8];
    amps[0] = Cx::new(th.cos() * s, -th.sin() * s);
    amps[5] = Cx::new(th.cos() * s, th.sin() * s);
    amps
}

fn swap_xz_mask(m: &BitMask, nx: usize) -> BitMask {
    if m.is_zero() {
        return BitMask::ZERO;
    }
    let mut out = BitMask::ZERO;
    for (wi, &word) in m.as_words().iter().enumerate() {
        let mut x = word;
        while x != 0 {
            let bit = wi * 64 + x.trailing_zeros() as usize;
            x &= x - 1;
            if bit < nx {
                out.set(nx + bit);
            } else if bit < 2 * nx {
                out.set(bit - nx);
            }
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CKind {
    Qec,
    QecClose,
    Tele,
}

#[derive(Clone, Copy, Debug)]
struct RotSynthStats {
    mean_inf_word: f64,
    mean_inf_rz: f64,
    err_shots: usize,
    avg_tele_steps: f64,
    avg_qec_steps: f64,
}

/// Reusable `d × d` rotated surface-code execution engine (`OpenPortGadget`s + cached sliding
/// `WindowMwpmSet`s) for arbitrary `{H, S, Z, T}` rotation synthesis words consuming live
/// 1-qubit magic states `|psi_M> = a|0> + b|1>`.
///
/// Noise & handoff assumptions (documented explicitly for transparency):
/// - `uniform_idle = true` applies standard circuit-level depolarizing noise (`DEPOLARIZE1(p)` on
///   data once per round, `X_ERROR(p)` on ancilla reset, `DEPOLARIZE1(p)` on `H(anc_x)`,
///   `DEPOLARIZE2(p)` on `CX`, `M(p)` on ancilla readout) PLUS `DEPOLARIZE1(p)` on idle data
///   qubits during each `CX` sub-layer. Note that GJS cultivation+grafting (`CircuitEmitter`)
///   uses an even stricter tick-by-tick uniform depolarizing model including idle ancillas during
///   `H`/`CX` ticks and per-tick `R`/`H`/`M` idling.
/// - Cultivated+grafted magic states are extracted after `code3`'s closing `MPP` projection and
///   enter `tele_cx`'s block 1 (`data1`) with one full `DEPOLARIZE1(p)` layer before transversal
///   `CX(data0, data1)`, followed by `d` noisy QEC rounds on both blocks and noisy `M_Z(p)` closing.
/// - Logical `S` gates (and adaptive `S` fixups after `T`) use ideal `|+i>` resources encoded into
///   `data1` with the same circuit-level `DEPOLARIZE1(p) + CX + d-round QEC + M_Z(p)` noise.
struct RotSynthEngine {
    d: usize,
    ns: usize,
    nx: usize,
    qec: [OpenPortGadget; 2],
    qec_close: [OpenPortGadget; 2],
    h_gad: [OpenPortGadget; 2],
    tele_cx: [OpenPortGadget; 2],
    wins: HashMap<(bool, usize, bool, CKind), WindowMwpmSet>,
    mwpm_sc: WindowMwpmScratch,
    carried: Vec<usize>,
    comp: Vec<usize>,
    dummy: Vec<usize>,
}

impl RotSynthEngine {
    fn new(d: usize, p: f64, uniform_idle: bool) -> Self {
        let sc0 = RotSurf::new(d, 0);
        let sc1 = RotSurf::new(d, 1);
        let (n, ns, nx) = (sc0.n(), sc0.ns(), sc0.nx());
        let data0: Vec<usize> = (0..n).collect();
        let data1: Vec<usize> = (n..2 * n).collect();
        let anc0: Vec<usize> = (2 * n..2 * n + ns).collect();
        let anc1: Vec<usize> = (2 * n + ns..2 * n + 2 * ns).collect();

        let mk_qec = |sc: &RotSurf, rounds: usize, noise: f64, tag: u64| -> OpenPortGadget {
            let mut body = String::new();
            sc.append_qec(&mut body, &data0, &anc0, rounds, noise, uniform_idle);
            let (cb_in, inp, enc) = sc.to_code_block(&data0, true);
            let (cb_out, _, _) = sc.to_code_block(&data0, false);
            OpenPortGadget::new(
                compile_open_port(&OpenPortSpec {
                    k: 1,
                    body,
                    ideal: LogicalCircuit::parse("I", 1).unwrap(),
                    input_qubits: vec![inp],
                    input_encoder: enc,
                    input_code: Some(cb_in),
                    input_frame: true,
                    output_code: cb_out,
                    contract: Contract::PauliFrame,
                })
                .unwrap(),
                0x7000 ^ tag,
            )
            .unwrap()
        };

        let mk_h = |src: &RotSurf, dst: &RotSurf, tag: u64| -> OpenPortGadget {
            let mut body = format!("H {}\n", fmt_qs(&data0));
            if p > 0.0 {
                body.push_str(&format!("DEPOLARIZE1({p}) {}\n", fmt_qs(&data0)));
            }
            let (cb_in, inp, enc) = src.to_code_block(&data0, true);
            let (cb_out, _, _) = dst.to_code_block(&data0, false);
            OpenPortGadget::new(
                compile_open_port(&OpenPortSpec {
                    k: 1,
                    body,
                    ideal: LogicalCircuit::parse("H 0", 1).unwrap(),
                    input_qubits: vec![inp],
                    input_encoder: enc,
                    input_code: Some(cb_in),
                    input_frame: true,
                    output_code: cb_out,
                    contract: Contract::PauliFrame,
                })
                .unwrap(),
                0x7100 ^ tag,
            )
            .unwrap()
        };

        let mk_tele_cx = |sc: &RotSurf, tag: u64| -> OpenPortGadget {
            let (cb0_in, inp0, enc0) = sc.to_code_block(&data0, true);
            let (cb0_out, _, _) = sc.to_code_block(&data0, false);
            let (cb1_out, inp1, enc1) = sc.to_code_block(&data1, false);
            let cx_pairs: Vec<(usize, usize)> = (0..n).map(|i| (data0[i], data1[i])).collect();
            let mut body = enc1;
            if p > 0.0 {
                body.push_str(&format!("DEPOLARIZE1({p}) {}\n", fmt_qs(&data1)));
            }
            body.push_str(&format!("CX {}\n", fmt_pairs(&cx_pairs)));
            if p > 0.0 {
                body.push_str(&format!("DEPOLARIZE2({p}) {}\n", fmt_pairs(&cx_pairs)));
            }
            sc.append_qec(&mut body, &data0, &anc0, d, p, uniform_idle);
            sc.append_qec(&mut body, &data1, &anc1, d, p, uniform_idle);
            sc.append_z_close(&mut body, &data1, &anc1, p);
            let mut out_cb = cb0_out;
            out_cb.logical_x.extend(cb1_out.logical_x);
            out_cb.logical_z.extend(cb1_out.logical_z);
            out_cb.stabilizers.extend(cb1_out.stabilizers);
            OpenPortGadget::new(
                compile_open_port(&OpenPortSpec {
                    k: 2,
                    body,
                    ideal: LogicalCircuit::parse("CX 0 1", 2).unwrap(),
                    input_qubits: vec![inp0, inp1],
                    input_encoder: enc0,
                    input_code: Some(CodeBlock {
                        logical_x: vec![cb0_in.logical_x[0].clone(), format!("X{inp1}")],
                        logical_z: vec![cb0_in.logical_z[0].clone(), format!("Z{inp1}")],
                        stabilizers: cb0_in.stabilizers,
                        destabilizers: cb0_in.destabilizers,
                    }),
                    input_frame: true,
                    output_code: out_cb,
                    contract: Contract::PauliFrame,
                })
                .unwrap(),
                0x7200 ^ tag,
            )
            .unwrap()
        };

        Self {
            d,
            ns,
            nx,
            qec: [mk_qec(&sc0, d, p, 0), mk_qec(&sc1, d, p, 1)],
            qec_close: [mk_qec(&sc0, 1, 0.0, 2), mk_qec(&sc1, 1, 0.0, 3)],
            h_gad: [mk_h(&sc0, &sc1, 0), mk_h(&sc1, &sc0, 1)],
            tele_cx: [mk_tele_cx(&sc0, 0), mk_tele_cx(&sc1, 1)],
            wins: HashMap::new(),
            mwpm_sc: WindowMwpmScratch::new(),
            carried: Vec::new(),
            comp: Vec::new(),
            dummy: Vec::new(),
        }
    }

    fn ensure_win(&mut self, prev_tele: bool, prev_lay: usize, has_h: bool, cur: CKind) {
        let key = (prev_tele, prev_lay, has_h, cur);
        if self.wins.contains_key(&key) {
            return;
        }
        let (d, ns, nx) = (self.d, self.ns, self.nx);
        let cur_lay = if has_h { 1 - prev_lay } else { prev_lay };
        let prev_mod: &OpenPortModel = if prev_tele {
            &self.tele_cx[prev_lay].model
        } else {
            &self.qec[prev_lay].model
        };
        let cur_mod: &OpenPortModel = match cur {
            CKind::Qec => &self.qec[cur_lay].model,
            CKind::QecClose => &self.qec_close[cur_lay].model,
            CKind::Tele => &self.tele_cx[cur_lay].model,
        };
        let cur_off = prev_mod.d;
        let tot = cur_off + cur_mod.d;
        let mut com = vec![false; tot];
        let mut blk0_z_com = vec![false; tot];
        let (mut x_dets, mut z_dets) = (Vec::new(), Vec::new());
        for r in 0..d {
            for i in 0..nx {
                let gx = r * ns + i;
                let gz = r * ns + nx + i;
                com[gx] = true;
                com[gz] = true;
                if has_h {
                    z_dets.push(gx);
                    blk0_z_com[gx] = true;
                    x_dets.push(gz);
                } else {
                    x_dets.push(gx);
                    z_dets.push(gz);
                    blk0_z_com[gz] = true;
                }
            }
        }
        let cur_rounds = if cur == CKind::QecClose { 1 } else { d };
        for r in 0..cur_rounds {
            for i in 0..nx {
                x_dets.push(cur_off + r * ns + i);
                z_dets.push(cur_off + r * ns + nx + i);
            }
        }
        let is_tele = cur == CKind::Tele;
        let mut comp_mask = vec![false; tot];
        let mut b1_dets = Vec::new();
        if is_tele {
            let b1 = cur_off + d * ns;
            for r in 0..d {
                for j in 0..nx {
                    let g = b1 + r * ns + nx + j;
                    b1_dets.push(g);
                    comp_mask[g] = true;
                }
            }
            for j in 0..nx {
                let g = b1 + d * ns + j;
                b1_dets.push(g);
                comp_mask[g] = true;
            }
        }
        let commit_all = cur == CKind::QecClose;
        let all_true = if is_tele { vec![true; tot] } else { Vec::new() };
        let mut specs = vec![
            SubgraphSpec::new(x_dets, &com, cur_off).commit_all(commit_all).bell(1, 0),
            {
                let s = SubgraphSpec::new(z_dets, &com, cur_off)
                    .commit_all(commit_all)
                    .commit_bell(0, if is_tele { 0b11 } else { 0b01 })
                    .buf_bell(0, 0b01);
                if is_tele {
                    s.companions(&comp_mask)
                } else {
                    s
                }
            },
        ];
        if is_tele {
            specs.push(
                SubgraphSpec::new(b1_dets, &all_true, cur_off + d * ns)
                    .commit_all(true)
                    .exclude(&blk0_z_com)
                    .bell(0, 0b10),
            );
        }
        let seam_prev = if prev_tele {
            let mut f = (0..ns).map(Some).collect::<Vec<_>>();
            f.resize(2 * ns, None);
            let mut last = SeamSpec::uniform_rounds(ns, d).last_round_detectors;
            last.resize(2 * ns, BitMask::ZERO);
            SeamSpec::custom(f, last)
        } else {
            SeamSpec::uniform_rounds(ns, d)
        };
        let mut steps = vec![WindowStep {
            model: prev_mod,
            qubits: if prev_tele { vec![0, 2] } else { vec![0] },
            seam: Some(seam_prev),
        }];
        if has_h {
            steps.push(WindowStep {
                model: &self.h_gad[prev_lay].model,
                qubits: vec![0],
                seam: Some(SeamSpec::custom((0..ns).map(Some).collect(), Vec::new())),
            });
        }
        steps.push(WindowStep {
            model: cur_mod,
            qubits: if is_tele { vec![0, 1] } else { vec![0] },
            seam: None,
        });
        let win = WindowMwpmSet::build(&steps, specs).unwrap();
        self.wins.insert(key, win);
    }

    #[allow(clippy::too_many_arguments)]
    fn do_step(
        &mut self,
        cur: CKind,
        magic: Option<[Cx; 2]>,
        state: &mut LogicalState,
        frames: &mut FrameRegister,
        lay: usize,
        prev_tele: &mut bool,
        prev_lay: &mut usize,
        prev_raw: &mut BitMask,
        prev_prior: &mut BitMask,
        prev_carried: &mut Vec<usize>,
        pending_h: &mut bool,
        rng: &mut ShotRng,
    ) -> Option<bool> {
        let had_h = *pending_h;
        let cur_lay = lay;
        if let Some(m) = magic {
            for base in [0usize, 1, 4, 5] {
                let v = state.amps[base];
                state.amps[base] = v * m[0];
                state.amps[base | 2] = v * m[1];
            }
        }
        let f_in = frames.gather(&[0]).unwrap();
        let key = match cur {
            CKind::Qec => self.qec[cur_lay].apply_fast(state, &[0], &f_in, rng).unwrap().0,
            CKind::QecClose => self.qec_close[cur_lay].apply_fast(state, &[0], &f_in, rng).unwrap().0,
            CKind::Tele => self.tele_cx[cur_lay].apply_fast(state, &[0, 1], &f_in, rng).unwrap().0,
        };
        frames.scatter(&[0], &key.syndrome.slice_bits(0, self.ns)).unwrap();

        self.ensure_win(*prev_tele, *prev_lay, had_h, cur);
        let win = &self.wins[&(*prev_tele, *prev_lay, had_h, cur)];
        if had_h {
            win.extract_defects_into(
                &[prev_raw, &BitMask::ZERO, &key.detectors],
                prev_prior,
                prev_carried,
                0,
                &mut self.mwpm_sc,
            )
            .unwrap();
        } else {
            win.extract_defects_into(
                &[prev_raw, &key.detectors],
                prev_prior,
                prev_carried,
                0,
                &mut self.mwpm_sc,
            )
            .unwrap();
        }
        self.carried.clear();
        self.comp.clear();
        let (ox_lx, _) = win
            .decode_subgraph(0, &mut self.mwpm_sc, &mut self.carried, &mut self.comp)
            .unwrap();
        self.comp.clear();
        let (_, oz_lz) = win
            .decode_subgraph(1, &mut self.mwpm_sc, &mut self.carried, &mut self.comp)
            .unwrap();
        xor_reduce_usize(&mut self.carried);
        if ((ox_lx & 1) | (oz_lz & 1)) != 0 {
            LPauli::from_bell_flips(ox_lx & 1, oz_lz & 1).apply(&mut state.amps, &[0]);
        }
        let meas = if cur == CKind::Tele {
            win.feed_forward_companions(&mut self.comp, &mut self.mwpm_sc);
            self.dummy.clear();
            self.comp.clear();
            let (_, ob1_lz) = win
                .decode_subgraph(2, &mut self.mwpm_sc, &mut self.dummy, &mut self.comp)
                .unwrap();
            if (((oz_lz ^ ob1_lz) >> 1) & 1) != 0 {
                LPauli::hermitian(1, 0).apply(&mut state.amps, &[1]);
            }
            let bit = state.measure(1, OpBasis::Z, rng);
            if bit {
                LPauli::hermitian(1, 0).apply(&mut state.amps, &[1]);
            }
            Some(bit)
        } else {
            None
        };
        let m_last = SeamSpec::uniform_round_parity(prev_raw, 0, self.ns, self.d);
        *prev_prior = if had_h {
            swap_xz_mask(&m_last, self.nx)
        } else {
            m_last
        };
        *prev_tele = cur == CKind::Tele;
        *prev_lay = cur_lay;
        *prev_raw = key.detectors;
        std::mem::swap(prev_carried, &mut self.carried);
        *pending_h = false;
        meas
    }

    fn run_word(
        &mut self,
        word: &str,
        shots: usize,
        pool_opt: Option<&CultivatedMagicPool>,
        seed: u64,
    ) -> RotSynthStats {
        let t_cnt = word.chars().filter(|&c| c == 'T').count();
        if let Some(pool) = pool_opt {
            assert!(
                pool.states.len() >= shots * t_cnt,
                "magic pool has {} states, need at least {} ({shots} shots * {t_cnt} T) without reuse",
                pool.states.len(),
                shots * t_cnt
            );
        }
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let ideal_t = [Cx::real(inv_s2), Cx::new(0.5, 0.5)];
        let ideal_s = [Cx::real(inv_s2), Cx::new(0.0, inv_s2)];
        let ideal_word = eval_word_choi(word);
        let ideal_rz = ideal_rz_pi5_choi();

        let mut rng = ShotRng::new(seed);
        let mut pool_pos = 0usize;
        let mut sum_inf_word = 0.0f64;
        let mut sum_inf_rz = 0.0f64;
        let mut err_shots = 0usize;
        let mut tot_tele = 0usize;
        let mut tot_qec = 0usize;

        for _ in 0..shots {
            let mut amps = vec![Cx::ZERO; 8];
            amps[0] = Cx::real(inv_s2);
            amps[5] = Cx::real(inv_s2);
            let mut state = LogicalState::from_amps(amps).unwrap();
            let mut frames = FrameRegister::uniform(1, self.ns).unwrap();

            let mut lay = 0usize;
            let k_init = self.qec[lay]
                .apply_fast(&mut state, &[0], &BitMask::ZERO, &mut rng)
                .unwrap()
                .0;
            frames.scatter(&[0], &k_init.syndrome).unwrap();
            tot_qec += 1;
            let mut prev_tele = false;
            let mut prev_lay = lay;
            let mut prev_raw = k_init.detectors;
            let mut prev_prior = BitMask::ZERO;
            let mut prev_carried: Vec<usize> = Vec::new();
            let mut pending_h = false;

            for ch in word.chars() {
                match ch {
                    'H' => {
                        if pending_h {
                            self.do_step(
                                CKind::Qec, None, &mut state, &mut frames, lay,
                                &mut prev_tele, &mut prev_lay, &mut prev_raw, &mut prev_prior,
                                &mut prev_carried, &mut pending_h, &mut rng,
                            );
                            tot_qec += 1;
                        }
                        let f_in = frames.gather(&[0]).unwrap();
                        let kh = self.h_gad[lay]
                            .apply_fast(&mut state, &[0], &f_in, &mut rng)
                            .unwrap()
                            .0;
                        frames.scatter(&[0], &kh.syndrome).unwrap();
                        lay = 1 - lay;
                        pending_h = true;
                    }
                    'Z' => {
                        LPauli::hermitian(0, 1).apply(&mut state.amps, &[0]);
                    }
                    'S' => {
                        tot_tele += 1;
                        let m = self
                            .do_step(
                                CKind::Tele, Some(ideal_s), &mut state, &mut frames, lay,
                                &mut prev_tele, &mut prev_lay, &mut prev_raw, &mut prev_prior,
                                &mut prev_carried, &mut pending_h, &mut rng,
                            )
                            .unwrap();
                        if m {
                            LPauli::hermitian(0, 1).apply(&mut state.amps, &[0]);
                        }
                    }
                    'T' => {
                        let magic_state = if let Some(pool) = pool_opt {
                            let s = pool.states[pool_pos];
                            pool_pos += 1;
                            s
                        } else {
                            ideal_t
                        };
                        tot_tele += 1;
                        let m = self
                            .do_step(
                                CKind::Tele, Some(magic_state), &mut state, &mut frames, lay,
                                &mut prev_tele, &mut prev_lay, &mut prev_raw, &mut prev_prior,
                                &mut prev_carried, &mut pending_h, &mut rng,
                            )
                            .unwrap();
                        if m {
                            tot_tele += 1;
                            let ms = self
                                .do_step(
                                    CKind::Tele, Some(ideal_s), &mut state, &mut frames, lay,
                                    &mut prev_tele, &mut prev_lay, &mut prev_raw, &mut prev_prior,
                                    &mut prev_carried, &mut pending_h, &mut rng,
                                )
                                .unwrap();
                            if ms {
                                LPauli::hermitian(0, 1).apply(&mut state.amps, &[0]);
                            }
                        }
                    }
                    other => panic!("unexpected gate '{other}'"),
                }
            }
            self.do_step(
                CKind::Qec, None, &mut state, &mut frames, lay,
                &mut prev_tele, &mut prev_lay, &mut prev_raw, &mut prev_prior,
                &mut prev_carried, &mut pending_h, &mut rng,
            );
            tot_qec += 1;
            self.do_step(
                CKind::QecClose, None, &mut state, &mut frames, lay,
                &mut prev_tele, &mut prev_lay, &mut prev_raw, &mut prev_prior,
                &mut prev_carried, &mut pending_h, &mut rng,
            );

            let inf_w = (1.0 - state.fidelity(&ideal_word)).max(0.0);
            let inf_rz = (1.0 - state.fidelity(&ideal_rz)).max(0.0);
            sum_inf_word += inf_w;
            sum_inf_rz += inf_rz;
            if inf_w > 1e-6 {
                err_shots += 1;
            }
        }
        RotSynthStats {
            mean_inf_word: sum_inf_word / shots as f64,
            mean_inf_rz: sum_inf_rz / shots as f64,
            err_shots,
            avg_tele_steps: tot_tele as f64 / shots as f64,
            avg_qec_steps: tot_qec as f64 / shots as f64,
        }
    }
    /// Exhaustive single-fault verification on `d = 3` (`uniform_idle = true`) across `"HTHT"`
    /// under BOTH adaptive `T`/`S` measurement branches (`m = false` and `m = true`).
    fn assert_exhaustive_weight1_ft_d3() {
        let mut eng = Self::new(3, 1e-3, true);
        let word = "HTHT";
        let ideal_w = eval_word_choi(word);
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let ideal_t = [Cx::real(inv_s2), Cx::new(0.5, 0.5)];
        let ideal_s = [Cx::real(inv_s2), Cx::new(0.0, inv_s2)];
        let mut checked = 0usize;

        let run_one = |eng: &mut Self, force_m: bool, inj: (usize, usize)| -> f64 {
            let mut rng = ShotRng::new(0x1234);
            let mut amps = vec![Cx::ZERO; 8];
            amps[0] = Cx::real(inv_s2);
            amps[5] = Cx::real(inv_s2);
            let mut state = LogicalState::from_amps(amps).unwrap();
            let mut frames = FrameRegister::uniform(1, eng.ns).unwrap();
            let mut sidx = 0usize;
            let apply_g = |gad: &mut OpenPortGadget,
                           st: &mut LogicalState,
                           qs: &[usize],
                           f_in: &BitMask,
                           rng: &mut ShotRng,
                           sidx: &mut usize| {
                let cur = *sidx;
                *sidx += 1;
                let mut ids = Vec::new();
                if !f_in.is_zero() {
                    gad.model.input_ids_into(f_in, &mut ids).unwrap();
                }
                if inj.0 == cur {
                    ids.push(inj.1);
                }
                ids.sort_unstable();
                let mut sc = xtim_rs::open_port::ShotScratch::for_model(&gad.model);
                gad.apply_lines_with_scratch(st, qs, &ids, rng, &mut sc).unwrap().0
            };
            let mut lay = 0usize;
            let k0 = apply_g(&mut eng.qec[lay], &mut state, &[0], &BitMask::ZERO, &mut rng, &mut sidx);
            frames.scatter(&[0], &k0.syndrome).unwrap();
            let (mut pt, mut pl, mut pr, mut pp, mut pc, mut ph) =
                (false, lay, k0.detectors, BitMask::ZERO, Vec::new(), false);

            let do_s = |eng: &mut Self,
                        cur: CKind,
                        magic: Option<[Cx; 2]>,
                        state: &mut LogicalState,
                        frames: &mut FrameRegister,
                        lay: usize,
                        pt: &mut bool,
                        pl: &mut usize,
                        pr: &mut BitMask,
                        pp: &mut BitMask,
                        pc: &mut Vec<usize>,
                        ph: &mut bool,
                        rng: &mut ShotRng,
                        sidx: &mut usize|
             -> Option<bool> {
                let had_h = *ph;
                if let Some(m) = magic {
                    for base in [0usize, 1, 4, 5] {
                        let v = state.amps[base];
                        state.amps[base] = v * m[0];
                        state.amps[base | 2] = v * m[1];
                    }
                }
                let f_in = frames.gather(&[0]).unwrap();
                let key = match cur {
                    CKind::Qec => apply_g(&mut eng.qec[lay], state, &[0], &f_in, rng, sidx),
                    CKind::QecClose => apply_g(&mut eng.qec_close[lay], state, &[0], &f_in, rng, sidx),
                    CKind::Tele => apply_g(&mut eng.tele_cx[lay], state, &[0, 1], &f_in, rng, sidx),
                };
                frames.scatter(&[0], &key.syndrome.slice_bits(0, eng.ns)).unwrap();
                eng.ensure_win(*pt, *pl, had_h, cur);
                let win = &eng.wins[&(*pt, *pl, had_h, cur)];
                if had_h {
                    win.extract_defects_into(&[pr, &BitMask::ZERO, &key.detectors], pp, pc, 0, &mut eng.mwpm_sc)
                        .unwrap();
                } else {
                    win.extract_defects_into(&[pr, &key.detectors], pp, pc, 0, &mut eng.mwpm_sc)
                        .unwrap();
                }
                eng.carried.clear();
                eng.comp.clear();
                let (ox, _) = win
                    .decode_subgraph(0, &mut eng.mwpm_sc, &mut eng.carried, &mut eng.comp)
                    .unwrap();
                eng.comp.clear();
                let (_, oz) = win
                    .decode_subgraph(1, &mut eng.mwpm_sc, &mut eng.carried, &mut eng.comp)
                    .unwrap();
                xor_reduce_usize(&mut eng.carried);
                if ((ox & 1) | (oz & 1)) != 0 {
                    LPauli::from_bell_flips(ox & 1, oz & 1).apply(&mut state.amps, &[0]);
                }
                let meas = if cur == CKind::Tele {
                    win.feed_forward_companions(&mut eng.comp, &mut eng.mwpm_sc);
                    eng.dummy.clear();
                    eng.comp.clear();
                    let (_, ob1) = win
                        .decode_subgraph(2, &mut eng.mwpm_sc, &mut eng.dummy, &mut eng.comp)
                        .unwrap();
                    if (((oz ^ ob1) >> 1) & 1) != 0 {
                        LPauli::hermitian(1, 0).apply(&mut state.amps, &[1]);
                    }
                    assert!(state.project(1, OpBasis::Z, force_m) > 1e-12);
                    if force_m {
                        LPauli::hermitian(1, 0).apply(&mut state.amps, &[1]);
                    }
                    Some(force_m)
                } else {
                    None
                };
                let ml = SeamSpec::uniform_round_parity(pr, 0, eng.ns, eng.d);
                *pp = if had_h { swap_xz_mask(&ml, eng.nx) } else { ml };
                *pt = cur == CKind::Tele;
                *pl = lay;
                *pr = key.detectors;
                std::mem::swap(pc, &mut eng.carried);
                *ph = false;
                meas
            };

            for ch in word.chars() {
                match ch {
                    'H' => {
                        let f_in = frames.gather(&[0]).unwrap();
                        let kh = apply_g(&mut eng.h_gad[lay], &mut state, &[0], &f_in, &mut rng, &mut sidx);
                        frames.scatter(&[0], &kh.syndrome).unwrap();
                        lay = 1 - lay;
                        ph = true;
                    }
                    'T' => {
                        let m = do_s(
                            eng, CKind::Tele, Some(ideal_t), &mut state, &mut frames, lay,
                            &mut pt, &mut pl, &mut pr, &mut pp, &mut pc, &mut ph, &mut rng, &mut sidx,
                        )
                        .unwrap();
                        if m {
                            let ms = do_s(
                                eng, CKind::Tele, Some(ideal_s), &mut state, &mut frames, lay,
                                &mut pt, &mut pl, &mut pr, &mut pp, &mut pc, &mut ph, &mut rng, &mut sidx,
                            )
                            .unwrap();
                            if ms {
                                LPauli::hermitian(0, 1).apply(&mut state.amps, &[0]);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            do_s(
                eng, CKind::Qec, None, &mut state, &mut frames, lay,
                &mut pt, &mut pl, &mut pr, &mut pp, &mut pc, &mut ph, &mut rng, &mut sidx,
            );
            do_s(
                eng, CKind::QecClose, None, &mut state, &mut frames, lay,
                &mut pt, &mut pl, &mut pr, &mut pp, &mut pc, &mut ph, &mut rng, &mut sidx,
            );
            (1.0 - state.fidelity(&ideal_w)).max(0.0)
        };

        for force_m in [false, true] {
            let mut ranges = vec![(eng.qec[0].model.file.n_in, eng.qec[0].model.file.core.num_lines())];
            let mut lay = 0usize;
            for ch in word.chars() {
                match ch {
                    'H' => {
                        ranges.push((eng.h_gad[lay].model.file.n_in, eng.h_gad[lay].model.file.core.num_lines()));
                        lay = 1 - lay;
                    }
                    'T' => {
                        ranges.push((eng.tele_cx[lay].model.file.n_in, eng.tele_cx[lay].model.file.core.num_lines()));
                        if force_m {
                            ranges.push((eng.tele_cx[lay].model.file.n_in, eng.tele_cx[lay].model.file.core.num_lines()));
                        }
                    }
                    _ => {}
                }
            }
            ranges.push((eng.qec[lay].model.file.n_in, eng.qec[lay].model.file.core.num_lines()));
            ranges.push((eng.qec_close[lay].model.file.n_in, eng.qec_close[lay].model.file.core.num_lines()));
            for (sidx, &(n_in, nl)) in ranges.iter().enumerate() {
                for line in n_in..nl {
                    checked += 1;
                    let inf = run_one(&mut eng, force_m, (sidx, line));
                    assert!(
                        inf < 1e-10,
                        "RotSynthEngine d=3 weight-1 FT failure: force_m={force_m} step={sidx} line={line} inf={inf:.3e}"
                    );
                }
            }
        }
        assert!(checked > 6_000, "unexpected d=3 weight-1 line count {checked}");
    }
}

/// Compute average qubit-rounds per logical `R_z(pi/5)` synthesis combining:
/// - Staged-abort GJS `d1 = 3 -> d2` cultivation+grafting volume:
///   Stage 1 uses `15` qubits for `39` ticks (`~5` QEC-equivalent rounds; `cult_*` detectors only),
///   and attempts passing Stage 1 enter Stage 2 (`stage2_qubits` qubits × `stage2_rounds` = `1 + r_growing + r_end`
///   rounds): `(15 * 5 + stage1_pass_rate * stage2_qubits * stage2_rounds) * att_per_t * t_cnt`.
/// - `d × d` rotated surface-code execution volume:
///   `(2 d^2 - 1) * d * avg_qec_steps + 2 * (2 d^2 - 1) * d * avg_tele_steps`.
fn spacetime_qubit_rounds(d: usize, t_cnt: usize, pool_opt: Option<&CultivatedMagicPool>, st: RotSynthStats) -> (f64, f64) {
    let q_block = (2 * d * d - 1) as f64;
    let synth_qr = q_block * (d as f64) * st.avg_qec_steps
        + (2.0 * q_block) * (d as f64) * st.avg_tele_steps;
    let cult_qr = match pool_opt {
        None => 0.0,
        Some(pool) => {
            let per_attempt_qr = 15.0 * 5.0
                + pool.stage1_pass_rate * (pool.stage2_qubits as f64) * (pool.stage2_rounds as f64);
            per_attempt_qr * pool.avg_attempts_per_t * (t_cnt as f64)
        }
    };
    (cult_qr, synth_qr)
}

#[test]
fn end_to_end_d7_rotation_synthesis_with_cultivated_grafted_magic_states() {
    // 0) Exact noiseless check on `d = 3`: verifies `RS_PI5_WORDS[3]` (`T = 18`) hits the exact
    //    Ross-Selinger synthesis infidelity `1 - F_e(R_z(pi/5)) = 5.8907e-4` and `1 - F_e(word) = 0`,
    //    plus exhaustive `d = 3` weight-1 FT verification under `uniform_idle = true` in release.
    let (_, t18, word18) = RS_PI5_WORDS[3];
    {
        let mut clean_eng = RotSynthEngine::new(3, 0.0, true);
        let clean = clean_eng.run_word(word18, 4, None, 0x1000);
        assert!(clean.mean_inf_word < 1e-12, "noiseless word infid {}", clean.mean_inf_word);
        assert!(
            (clean.mean_inf_rz - 5.8907e-4).abs() < 2e-6,
            "noiseless R_z(pi/5) T=18 synthesis infidelity mismatch: got {:.6e}",
            clean.mean_inf_rz
        );
    }
    if is_release() {
        RotSynthEngine::assert_exhaustive_weight1_ft_d3();
    }

    let d = 7usize;
    let p = if is_release() { 1e-3 } else { 2e-3 };
    let shots = if is_release() { 1_000usize } else { 25usize };
    let pool_raw = if is_release() { 50_000usize } else { 4_000usize };

    // Sample ONE shared `d1=3 -> d2=7` cultivation+grafting batch and filter nested paired pools!
    let t_cult = Instant::now();
    let batch = CultivatedMagicBatch::sample(7, 2, 2, p, pool_raw, 0xA001);
    let cult_ms = t_cult.elapsed().as_secs_f64() * 1e3;
    let pool_0 = batch.filter_pool(0.0);
    let pool_0_twirl = batch.filter_pauli_twirled_pool(0.0, 0xB001);
    let pool_15 = batch.filter_pool(15.0);
    let pool_15_twirl = batch.filter_pauli_twirled_pool(15.0, 0xB002);
    let pool_25 = batch.filter_pool(25.0);
    let pool_30 = batch.filter_pool(30.0);

    // Build ONE `d = 7` circuit-level rotated surface-code engine (with CX-layer data idle noise)
    // and reuse across regimes: each regime draws fresh independent surface-code faults from the
    // compiled gadget samplers, and each `run_word` consumes distinct cultivated magic states with
    // zero reuse within the call (nested cutoff pools deliberately share surviving states across regimes).
    let t_eng = Instant::now();
    let mut eng = RotSynthEngine::new(d, p, true);
    let eng_build_ms = t_eng.elapsed().as_secs_f64() * 1e3;
    let regimes: &[(&str, Option<&CultivatedMagicPool>)] = &[
        ("ideal |T> (p_magic = 0)", None),
        ("cult+graft coherent (gap>= 0dB)", Some(&pool_0)),
        ("cult+graft twirled  (gap>= 0dB)", Some(&pool_0_twirl)),
        ("cult+graft coherent (gap>=15dB)", Some(&pool_15)),
        ("cult+graft twirled  (gap>=15dB)", Some(&pool_15_twirl)),
        ("cult+graft coherent (gap>=25dB)", Some(&pool_25)),
        ("cult+graft coherent (gap>=30dB)", Some(&pool_30)),
    ];

    println!(
        "\n=== End-to-End d=7 Circuit-Level R_z(pi/5) (T={t18}) Fed by Nested Real Cultivated+Grafted |T> (p={p:.1e}, {shots} shots) ==="
    );
    println!(
        "Timing: cult+graft batch ({pool_raw} raw shots -> {} kept at 0dB, {} at 30dB) = {cult_ms:.1} ms | d=7 engine compile = {eng_build_ms:.1} ms",
        pool_0.states.len(),
        pool_30.states.len(),
    );
    println!(
        "{:>33} | {:>5} | {:>10} | {:>10} | {:>10} | {:>10} | {:>11} | {:>6}",
        "magic source", "att/T", "1-F(magic)", "1-F_e(word)", "1-F_e(Rz)", "err_shots", "k-qrounds", "ms/sh"
    );

    let mut stats_out = Vec::new();
    for &(label, pool_opt) in regimes {
        let t_run = Instant::now();
        let st = eng.run_word(word18, shots, pool_opt, 0x9000);
        let ms_per_shot = t_run.elapsed().as_secs_f64() * 1e3 / shots as f64;
        let (att, minf) = match pool_opt {
            None => (1.0, 0.0),
            Some(pool) => (pool.avg_attempts_per_t, pool.mean_magic_infid),
        };
        let (cult_qr, synth_qr) = spacetime_qubit_rounds(d, t18, pool_opt, st);
        println!(
            "{label:>33} | {att:5.2} | {minf:10.2e} | {:10.3e} | {:10.3e} | {:4}/{shots:<5} | {:5.1}+{:4.1}k | {ms_per_shot:6.3}",
            st.mean_inf_word,
            st.mean_inf_rz,
            st.err_shots,
            cult_qr * 1e-3,
            synth_qr * 1e-3,
        );
        stats_out.push(st);
    }

    if is_release() {
        // Catch any sliding-window decoder regression on ideal |T> (true d=7 p=1e-3 rate ~3-5e-3).
        assert!(
            stats_out[0].mean_inf_rz < 1.5e-2,
            "ideal |T> d=7 p=1e-3 R_z(pi/5) too noisy: {:.3e}",
            stats_out[0].mean_inf_rz
        );
        // Nested gap>=25dB improvement over gap>=0dB when 0dB has enough magic errors above the surface-code floor.
        if stats_out[1].err_shots >= stats_out[0].err_shots + 10 {
            assert!(
                stats_out[5].mean_inf_rz * 2.0 < stats_out[1].mean_inf_rz,
                "expected >=2x improvement from gap>=25dB ({:.3e}) vs gap>=0dB ({:.3e})",
                stats_out[5].mean_inf_rz,
                stats_out[1].mean_inf_rz
            );
        }
    }
}

/// Comprehensive overnight study:
/// 1. Full Ross-Selinger accuracy-vs-T-count sweep (`T = 5, 10, 14, 18, 28, 44`) on `d = 7`
///    uniform-depolarizing rotated surface code fed by real `d1=3 -> d2=7` cultivated+grafted
///    magic states (`p = 1e-3` across `gap >= 0, 15, 25, 30 dB` + ideal `|T>`, and `p = 5e-4`
///    high-precision regime reaching `< 1e-3` with zero distillation!).
/// 2. Grafting `r_end = 2` vs `r_end = 4` sensitivity check on `d1 = 3 -> d2 = 7`.
#[test]
fn end_to_end_d7_ross_selinger_accuracy_vs_tcount_cultivated_grafted() {
    if !is_release() {
        // Fast debug smoke check covering T=10 word compilation & execution.
        let mut eng = RotSynthEngine::new(3, 0.0, true);
        let st = eng.run_word(RS_PI5_WORDS[1].2, 2, None, 0x2222);
        assert!(st.mean_inf_word < 1e-12);
        return;
    }

    // Part A: p = 1e-3 full Ross-Selinger T = 5..44 sweep on d = 7 with real cultivated+grafted |T>.
    {
        let d = 7usize;
        let p = 1e-3;
        let shots = 500usize;
        // 500 shots * 44 T = 22,000 states needed at gap >= 30 dB (~50% keep -> 55,000 raw shots).
        let batch = CultivatedMagicBatch::sample(7, 2, 2, p, 55_000, 0xC100);
        let pool_0 = batch.filter_pool(0.0);
        let pool_15 = batch.filter_pool(15.0);
        let pool_25 = batch.filter_pool(25.0);
        let pool_30 = batch.filter_pool(30.0);
        let mut eng = RotSynthEngine::new(d, p, true);

        println!(
            "\n=== Ross-Selinger R_z(pi/5) Accuracy vs T-Count on d=7 Surface Code Fed by Real d1=3->d2=7 Cultivated+Grafted |T> (p=1e-3, {shots} shots) ==="
        );
        println!(
            "Pool summary: 0dB(att={:.2}, F_err={:.2e}, interF={}) | 15dB(att={:.2}, F_err={:.2e}, interF={}) | 25dB(att={:.2}, F_err={:.2e}, interF={}) | 30dB(att={:.2}, F_err={:.2e}, interF={})",
            pool_0.avg_attempts_per_t, pool_0.mean_magic_infid, pool_0.n_intermediate_f,
            pool_15.avg_attempts_per_t, pool_15.mean_magic_infid, pool_15.n_intermediate_f,
            pool_25.avg_attempts_per_t, pool_25.mean_magic_infid, pool_25.n_intermediate_f,
            pool_30.avg_attempts_per_t, pool_30.mean_magic_infid, pool_30.n_intermediate_f,
        );
        println!(
            "{:>4} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>13}",
            "word", "synth_only", "ideal_|T>", "gap>=0dB", "gap>=15dB", "gap>=25dB", "gap>=30dB", "k-qrounds@30"
        );
        let ideal_rz = ideal_rz_pi5_choi();
        for &(label, t_cnt, word) in RS_PI5_WORDS {
            let w_choi = eval_word_choi(word);
            let mut ov = Cx::ZERO;
            for i in 0..8 {
                ov += w_choi[i].conj() * ideal_rz[i];
            }
            let synth_inf = (1.0 - ov.norm_sqr()).max(0.0);
            let s_id = eng.run_word(word, shots, None, 0xD000 + t_cnt as u64);
            let s_0 = eng.run_word(word, shots, Some(&pool_0), 0xD000 + t_cnt as u64);
            let s_15 = eng.run_word(word, shots, Some(&pool_15), 0xD000 + t_cnt as u64);
            let s_25 = eng.run_word(word, shots, Some(&pool_25), 0xD000 + t_cnt as u64);
            let s_30 = eng.run_word(word, shots, Some(&pool_30), 0xD000 + t_cnt as u64);
            let (cqr, sqr) = spacetime_qubit_rounds(d, t_cnt, Some(&pool_30), s_30);
            println!(
                "{label:>4} | {synth_inf:10.3e} | {:10.3e} | {:10.3e} | {:10.3e} | {:10.3e} | {:10.3e} | {:5.1}+{:5.1}k",
                s_id.mean_inf_rz,
                s_0.mean_inf_rz,
                s_15.mean_inf_rz,
                s_25.mean_inf_rz,
                s_30.mean_inf_rz,
                cqr * 1e-3,
                sqr * 1e-3,
            );
        }
    }

    // Part B: High-precision p = 5e-4 regime on d = 7 (`T = 14, 18, 28, 44`) pushing R_z(pi/5)
    //         below 1e-3 using ONLY d1=3 -> d2=7 cultivation + grafting (ZERO magic-state distillation!).
    {
        let d = 7usize;
        let p = 5e-4;
        let shots = 1_000usize;
        // 1,000 shots * 44 T = 44,000 states needed at gap >= 30 dB (~73% keep -> 70,000 raw shots).
        let batch = CultivatedMagicBatch::sample(7, 2, 2, p, 70_000, 0xC200);
        let pool_0 = batch.filter_pool(0.0);
        let pool_20 = batch.filter_pool(20.0);
        let pool_30 = batch.filter_pool(30.0);
        let mut eng = RotSynthEngine::new(d, p, true);
        println!(
            "\n=== High-Precision p=5e-4 d=7 Surface-Code R_z(pi/5) Fed by Real d1=3->d2=7 Cultivated+Grafted |T> ({shots} shots) ==="
        );
        println!(
            "Pool summary: 0dB(att={:.2}, F_err={:.2e}, interF={}) | 20dB(att={:.2}, F_err={:.2e}, interF={}) | 30dB(att={:.2}, F_err={:.2e}, interF={})",
            pool_0.avg_attempts_per_t, pool_0.mean_magic_infid, pool_0.n_intermediate_f,
            pool_20.avg_attempts_per_t, pool_20.mean_magic_infid, pool_20.n_intermediate_f,
            pool_30.avg_attempts_per_t, pool_30.mean_magic_infid, pool_30.n_intermediate_f,
        );
        println!(
            "{:>4} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>13}",
            "word", "synth_only", "ideal_|T>", "gap>=0dB", "gap>=20dB", "gap>=30dB", "k-qrounds@30"
        );
        let ideal_rz = ideal_rz_pi5_choi();
        for &(label, t_cnt, word) in &RS_PI5_WORDS[2..] {
            let w_choi = eval_word_choi(word);
            let mut ov = Cx::ZERO;
            for i in 0..8 {
                ov += w_choi[i].conj() * ideal_rz[i];
            }
            let synth_inf = (1.0 - ov.norm_sqr()).max(0.0);
            let s_id = eng.run_word(word, shots, None, 0xE000 + t_cnt as u64);
            let s_0 = eng.run_word(word, shots, Some(&pool_0), 0xE000 + t_cnt as u64);
            let s_20 = eng.run_word(word, shots, Some(&pool_20), 0xE000 + t_cnt as u64);
            let s_30 = eng.run_word(word, shots, Some(&pool_30), 0xE000 + t_cnt as u64);
            let (cqr, sqr) = spacetime_qubit_rounds(d, t_cnt, Some(&pool_30), s_30);
            println!(
                "{label:>4} | {synth_inf:10.3e} | {:10.3e} | {:10.3e} | {:10.3e} | {:10.3e} | {:5.1}+{:5.1}k",
                s_id.mean_inf_rz,
                s_0.mean_inf_rz,
                s_20.mean_inf_rz,
                s_30.mean_inf_rz,
                cqr * 1e-3,
                sqr * 1e-3,
            );
        }
    }

    // Part C: Grafting `r_end = 2` vs `r_end = 4` stability check at d1=3 -> d2=7, p=1e-3.
    {
        println!("\n=== Grafting Stabilizer-Depth Sensitivity (d1=3 -> d2=7, p=1e-3, 50k shots) ===");
        for r_end in [2usize, 4] {
            let b = CultivatedMagicBatch::sample(7, 2, r_end, 1e-3, 50_000, 0xF000 + r_end as u64);
            let p0 = b.filter_pool(0.0);
            let p20 = b.filter_pool(20.0);
            let p30 = b.filter_pool(30.0);
            println!(
                "r_end={r_end}: 0dB(att={:.2}, F_err={:.2e}) | 20dB(att={:.2}, F_err={:.2e}) | 30dB(att={:.2}, F_err={:.2e})",
                p0.avg_attempts_per_t, p0.mean_magic_infid,
                p20.avg_attempts_per_t, p20.mean_magic_infid,
                p30.avg_attempts_per_t, p30.mean_magic_infid,
            );
        }
    }
}
