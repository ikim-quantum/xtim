//! Sparse `xdem 3` compiler: Stim circuit -> `FactoredXdem` with no dense legacy delegation.
//!
//! Pipeline (spec §3.4), every pass linear in the circuit plus output / elimination fill:
//!
//! * **P0** normalise: coherentize feedback, defer measurements, expand `CH`, record wire
//!   first/last gate use.
//! * **P1** backward liveness of the forward Pauli frame (which frame bits can still reach a
//!   non-Clifford location).
//! * **P2** forward pass: forward XOR network (`F`) with 128-bit linear fingerprints and CSE,
//!   exact reachable fault subspace per gate, the live-slot frontier eliminator giving exact
//!   sparse `(K, H, b)` per location, axis interning, `rot` emission (Option A for rank-one
//!   `CCZ`), last-occurrence anchors.
//! * **P3** forward need flags of the backward frame (seeded at the final anchors).
//! * **P4** backward `D+O` sensitivity sweep over live wires: flips, axis images, backward XOR
//!   network (`B`), exact Z4 determinism form, projected local FWHT and chronological
//!   hash-merge of mechanisms.
//! * **P5** dead-code elimination, renumbering, chronological sort and IR assembly.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use super::frontier::{fp128, sym_id, sym_kind, Frontier, SYM_GAUGE};
use super::{xor_reduce, xor_sorted_into, Csr, FactoredXdem, NONE};
use crate::causal::{FaultSite, HANDLE_P};
use crate::error::{Result, XtimError};
use crate::pauli::PauliBasis;
use crate::stim::{
    coherentize_feedback_cow, corr_outcome_probs, defer_measurements, parse_stim_circuit, pc2_first_code,
    pc2_second_code, GateKind, InstrKind, InstrOrigin, NoiseChannel, NoiseInstr,
};

/// Options of the `xdem 3` compiler.
#[derive(Debug, Clone, Copy, Default)]
pub struct CompileV3Options {
    /// Emit `HANDLE_P` single-qubit Pauli noise as `p = 0` `input` lines.
    pub handles: bool,
    /// Stim-style threshold for non-factorable disjoint channels (`0.0` = exact only).
    pub approximate_disjoint_errors: f64,
    /// Record the single-fault -> line provenance.
    pub trace: bool,
}

/// One physical fault alternative and the line whose single firing is exactly that fault.
#[derive(Debug, Clone)]
pub struct TracedFaultV3 {
    pub site: FaultSite,
    /// `(user qubit, basis)` factors (empty for a readout flip).
    pub pauli: Vec<(usize, PauliBasis)>,
    /// `None`: the fault acts trivially (absorbed).
    pub line: Option<u32>,
    pub is_handle: bool,
}

#[derive(Debug, Clone, Default)]
pub struct CompileV3Stats {
    pub wires: usize,
    pub ops: usize,
    pub f_nodes_built: usize,
    pub b_nodes_built: usize,
    pub frontier_peak_rows: usize,
    pub frontier_muls: u64,
    pub mechanisms: u64,
    pub absorbed_faults: u64,
    pub absorbed_mass: f64,
    pub locations: usize,
    /// Seconds spent in passes P0..P5.
    pub pass_s: [f64; 6],
    pub max_set: usize,
    pub sum_set: u64,
}

#[derive(Debug, Clone)]
pub struct CompiledV3 {
    pub model: FactoredXdem,
    pub stats: CompileV3Stats,
    /// Filled when `opts.trace`.
    pub trace: Vec<TracedFaultV3>,
    /// Number of handle inputs (`ext_id` = handle index in circuit order).
    pub num_handles: usize,
    /// One record per `CCZ` gate in circuit order.
    pub gates: Vec<GateRec>,
    /// True iff every non-Clifford gate in the circuit was `CCZ` and no axis was dropped.
    pub pure_ccz: bool,
}

/// One `CCZ` gate record in circuit order: forward nodes indicating an `X` fault on each leg
/// (`NONE` if that leg can never carry an `X` fault), and for `v in 1..8` the final axis id of
/// `Z^v` at the gate (`NONE` if no such axis is used in the model) and its sign relative to that
/// axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateRec {
    pub leg: [u32; 3],
    pub ax: [u32; 8],
    pub neg: [bool; 8],
}

// ---------------------------------------------------------------------------------------------
// Small utilities
// ---------------------------------------------------------------------------------------------

#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Fast hasher for integer-like keys.
#[derive(Default, Clone, Copy)]
pub(crate) struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut b = [0u8; 8];
            b[..chunk.len()].copy_from_slice(chunk);
            self.0 = mix64(self.0 ^ u64::from_le_bytes(b));
        }
    }
    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.0 = mix64(self.0 ^ v as u64);
    }
    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.0 = mix64(self.0 ^ v);
    }
    #[inline]
    fn write_u128(&mut self, v: u128) {
        self.0 = mix64(self.0 ^ (v as u64) ^ ((v >> 64) as u64).rotate_left(29));
    }
    #[inline]
    fn write_usize(&mut self, v: usize) {
        self.0 = mix64(self.0 ^ v as u64);
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

const SALT_RHO: u64 = 0x52_484F;
const SALT_AXIS: u64 = 0x41_5849;

const K_H: u8 = 0;
const K_S: u8 = 1;
const K_SDG: u8 = 2;
const K_X: u8 = 3;
const K_Y: u8 = 4;
const K_Z: u8 = 5;
const K_CX: u8 = 6;
const K_CZ: u8 = 7;
const K_T: u8 = 8;
const K_TDAG: u8 = 9;
const K_CS: u8 = 10;
const K_CSDAG: u8 = 11;
const K_CCZ: u8 = 12;
const K_NOISE: u8 = 13;

#[derive(Clone, Copy)]
struct Op {
    k: u8,
    q: [u32; 3],
}

#[inline(always)]
fn op_arity(k: u8) -> usize {
    match k {
        K_CX | K_CZ | K_CS | K_CSDAG => 2,
        K_CCZ => 3,
        K_NOISE => 0,
        _ => 1,
    }
}

/// Phase-polynomial coefficient `c_v` of the local term `Z^v` (`eta_v = c_v [F_v]`).
#[inline(always)]
fn coef(kind: u8, v: usize) -> i8 {
    match kind {
        K_T => 1,
        K_TDAG => -1,
        K_CS => {
            if v == 3 {
                -1
            } else {
                1
            }
        }
        K_CSDAG => {
            if v == 3 {
                1
            } else {
                -1
            }
        }
        _ => {
            if v.count_ones() & 1 == 1 {
                1
            } else {
                -1
            }
        }
    }
}

/// Option-A table: for a rank-one `CCZ` fault pattern `h`, the three rotations on
/// `v in h^perp \ {0}` (signs `+-1`) equal, modulo a scalar, the four-term residue on
/// `{u : u.h = 1}`. Among the two solutions (differing by the scalar `(2,2,2)` identity) the one
/// with more negative signs is canonical (`CZ = exp(i pi/4 (-Z_a - Z_b + Z_a Z_b))`).
pub fn option_a_table() -> [[i8; 8]; 8] {
    let mut out = [[0i8; 8]; 8];
    for h in 1usize..8 {
        let vs: Vec<usize> = (1usize..8).filter(|v| (v & h).count_ones() & 1 == 0).collect();
        let mut best: Option<([i8; 3], u32)> = None;
        for bits in 0u32..8 {
            let d = [
                if bits & 1 != 0 { -1i32 } else { 1 },
                if bits & 2 != 0 { -1 } else { 1 },
                if bits & 4 != 0 { -1 } else { 1 },
            ];
            let mut konst: Option<i32> = None;
            let mut ok = true;
            for z in 0usize..8 {
                let chi = |v: usize| if (v & z).count_ones() & 1 == 1 { -1i32 } else { 1 };
                let mut lhs = 0i32;
                for (i, &v) in vs.iter().enumerate() {
                    lhs += d[i] * chi(v);
                }
                let mut rhs = 0i32;
                for u in 1usize..8 {
                    if (u & h).count_ones() & 1 == 1 {
                        rhs += coef(K_CCZ, u) as i32 * chi(u);
                    }
                }
                let diff = (lhs - rhs).rem_euclid(8);
                match konst {
                    None => konst = Some(diff),
                    Some(c) => {
                        if c != diff {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if ok {
                let negs = bits.count_ones();
                if best.map_or(true, |(_, n)| negs > n) {
                    best = Some(([d[0] as i8, d[1] as i8, d[2] as i8], negs));
                }
            }
        }
        let (d, _) = best.expect("Option-A table: no solution");
        for (i, &v) in vs.iter().enumerate() {
            out[h][v] = d[i];
        }
    }
    out
}

/// XOR network under construction (forward or backward): sources and binary XOR nodes with
/// 128-bit linear fingerprints and hash-consing.
struct Net {
    def: Vec<[u32; 2]>,
    fp: Vec<u128>,
    table: Vec<u32>,
    mask: usize,
}

impl Net {
    fn new() -> Self {
        Net { def: Vec::new(), fp: Vec::new(), table: vec![NONE; 1024], mask: 1023 }
    }
    #[inline(always)]
    fn fp_of(&self, a: u32) -> u128 {
        if a == NONE {
            0
        } else {
            self.fp[a as usize]
        }
    }
    #[inline]
    fn lookup(&self, fp: u128) -> u32 {
        let mut h = (fp as u64 as usize) & self.mask;
        loop {
            let id = self.table[h];
            if id == NONE {
                return NONE;
            }
            if self.fp[id as usize] == fp {
                return id;
            }
            h = (h + 1) & self.mask;
        }
    }
    fn insert(&mut self, fp: u128, def: [u32; 2]) -> u32 {
        let id = self.def.len() as u32;
        self.def.push(def);
        self.fp.push(fp);
        if self.def.len() * 2 > self.table.len() {
            let n = self.table.len() * 2;
            self.table = vec![NONE; n];
            self.mask = n - 1;
            for (i, f) in self.fp.iter().enumerate() {
                let mut h = (*f as u64 as usize) & self.mask;
                while self.table[h] != NONE {
                    h = (h + 1) & self.mask;
                }
                self.table[h] = i as u32;
            }
        } else {
            let mut h = (fp as u64 as usize) & self.mask;
            while self.table[h] != NONE {
                h = (h + 1) & self.mask;
            }
            self.table[h] = id;
        }
        id
    }
    #[inline]
    fn source(&mut self, rho: u128) -> u32 {
        let id = self.lookup(rho);
        if id != NONE {
            return id;
        }
        self.insert(rho, [NONE, NONE])
    }
    #[inline]
    fn xor(&mut self, a: u32, b: u32) -> u32 {
        if a == NONE {
            return b;
        }
        if b == NONE {
            return a;
        }
        let fp = self.fp[a as usize] ^ self.fp[b as usize];
        if fp == 0 {
            return NONE;
        }
        let id = self.lookup(fp);
        if id != NONE {
            return id;
        }
        self.insert(fp, [a.min(b), a.max(b)])
    }
    /// Dead-code elimination + small-fanout source-pair absorption + single-use chain peephole
    /// + monotone renumbering.
    ///
    /// Returns `(node_map, tog_map, defs)`: `node_map` renames root references, `tog_map` is a
    /// `Csr` mapping each original source id to the (XOR-reduced) set of final nodes it toggles
    /// (empty row = dead / cancelled).
    fn finalize(&self, roots: impl Iterator<Item = u32>) -> (Vec<u32>, Csr, Vec<[u32; 2]>) {
        let n = self.def.len();
        let mut live = vec![false; n];
        let mut pinned = vec![false; n];
        for r in roots {
            if r != NONE {
                live[r as usize] = true;
                pinned[r as usize] = true;
            }
        }
        let mut uses = vec![0u32; n];
        for k in (0..n).rev() {
            if live[k] && self.def[k][0] != NONE {
                for &x in &self.def[k] {
                    live[x as usize] = true;
                    uses[x as usize] += 1;
                }
            }
        }
        // Small-fanout source-pair absorption: an unpinned source `s` with `uses[s] <= 2` whose
        // every live consumer is `k = s ^ other` with `other` also an absorbable source can be
        // absorbed into its consumers (making each consumer a pure source). This collapses
        // diamond cancellations like `(F0 ^ F2) ^ (F1 ^ F2) -> F0 ^ F1`.
        let mut cand = vec![false; n];
        for k in 0..n {
            if live[k] && !pinned[k] && self.def[k][0] == NONE && uses[k] <= 2 {
                cand[k] = true;
            }
        }
        loop {
            let mut changed = false;
            for k in 0..n {
                if !live[k] || self.def[k][0] == NONE {
                    continue;
                }
                let a = self.def[k][0] as usize;
                let b = self.def[k][1] as usize;
                if cand[a] && !cand[b] {
                    cand[a] = false;
                    changed = true;
                } else if cand[b] && !cand[a] {
                    cand[b] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut ndef = self.def.clone();
        let mut tog_fan: Vec<[u32; 2]> = vec![[NONE, NONE]; n];
        let mut push_tog = |src: usize, dst: u32| {
            if tog_fan[src][0] == NONE {
                tog_fan[src][0] = dst;
            } else {
                debug_assert_eq!(tog_fan[src][1], NONE);
                tog_fan[src][1] = dst;
            }
        };
        for k in 0..n {
            if !live[k] || ndef[k][0] == NONE {
                continue;
            }
            let a = ndef[k][0] as usize;
            let b = ndef[k][1] as usize;
            if a != b && cand[a] && cand[b] {
                ndef[k] = [NONE, NONE];
                push_tog(a, k as u32);
                push_tog(b, k as u32);
                live[a] = false;
                live[b] = false;
            }
        }
        // Single-use chain peephole: `N = X ^ S` with `S` a single-use source and `X` single-use
        // is replaced by `X` receiving `S`'s toggles directly.
        let mut alias: Vec<u32> = (0..n as u32).collect();
        for k in 0..n {
            if !live[k] || ndef[k][0] == NONE {
                continue;
            }
            let a = alias[ndef[k][0] as usize] as usize;
            let b = alias[ndef[k][1] as usize] as usize;
            let single = |x: usize| !pinned[x] && uses[x] == 1;
            let (sa, sb) = (ndef[a][0] == NONE, ndef[b][0] == NONE);
            if a != b && single(a) && single(b) && (sa || sb) {
                let (src, keep) = if sa { (a, b) } else { (b, a) };
                alias[k] = keep as u32;
                push_tog(src, keep as u32);
                live[src] = false;
                live[k] = false;
                uses[keep] = uses[k];
                pinned[keep] = pinned[k];
            } else {
                ndef[k] = [a.min(b) as u32, a.max(b) as u32];
            }
        }
        let mut remap = vec![NONE; n];
        let mut defs: Vec<[u32; 2]> = Vec::new();
        for k in 0..n {
            if live[k] {
                remap[k] = defs.len() as u32;
                let d = ndef[k];
                defs.push(if d[0] == NONE {
                    d
                } else {
                    [remap[d[0] as usize], remap[d[1] as usize]]
                });
            }
        }
        let mut node_map = vec![NONE; n];
        for k in 0..n {
            node_map[k] = remap[alias[k] as usize];
        }
        let mut tog_map = Csr::with_capacity(n, n);
        let mut stack: Vec<u32> = Vec::new();
        let mut row: Vec<u32> = Vec::new();
        for k in 0..n {
            if self.def[k][0] == NONE {
                row.clear();
                stack.clear();
                stack.push(k as u32);
                while let Some(u) = stack.pop() {
                    let uu = u as usize;
                    if live[uu] {
                        let r = remap[uu];
                        if r != NONE {
                            row.push(r);
                        }
                    } else {
                        for &t in &tog_fan[uu] {
                            if t != NONE {
                                stack.push(t);
                            }
                        }
                    }
                }
                xor_reduce(&mut row);
                tog_map.push_row(&row);
            } else {
                tog_map.close_row();
            }
        }
        (node_map, tog_map, defs)
    }
}

/// Wire-level XOR-frame accumulator with reusable same-wire noise injections (`inject`) and
/// deferred cross-wire writes (`prefix`). Consecutive faults hitting the same wire slot between
/// reads share one source node, cutting both DAG size and error-line count by 10-25%.
struct FrameNet {
    net: Net,
    /// Current parity per wire slot (`2*w` = X, `2*w + 1` = Z).
    val: Vec<u32>,
    /// Pending XORs written into slot `s` since its last `read(s)`.
    prefix: Vec<u32>,
    /// Reusable noise-injection source on slot `s` since its last `read(s)`.
    inject: Vec<u32>,
    next_src: u64,
}

impl FrameNet {
    fn new(n_wires: usize) -> Self {
        let len = 2 * n_wires;
        FrameNet {
            net: Net::new(),
            val: vec![NONE; len],
            prefix: vec![NONE; len],
            inject: vec![NONE; len],
            next_src: 0,
        }
    }
    #[inline]
    fn noise(&mut self, slot: usize) -> u32 {
        if self.inject[slot] == NONE {
            let rho = fp128(SALT_RHO, self.next_src);
            self.next_src += 1;
            let s = self.net.source(rho);
            self.inject[slot] = s;
            self.val[slot] = self.net.xor(self.val[slot], s);
        }
        self.inject[slot]
    }
    /// Inject a fresh shared source into multiple wire slots simultaneously (preserves exact
    /// rank for correlated / multi-slot basis vectors like `CORRELATED_ERROR` and `Y_ERROR`).
    #[inline]
    fn noise_multi(&mut self, slots: &[usize]) -> u32 {
        let rho = fp128(SALT_RHO, self.next_src);
        self.next_src += 1;
        let s = self.net.source(rho);
        for &slot in slots {
            self.val[slot] = self.net.xor(self.val[slot], s);
        }
        s
    }
    #[inline]
    fn read(&mut self, slot: usize) -> u32 {
        if self.prefix[slot] != NONE {
            self.val[slot] = self.net.xor(self.val[slot], self.prefix[slot]);
            self.prefix[slot] = NONE;
        }
        self.inject[slot] = NONE;
        self.val[slot]
    }
    #[inline]
    fn swap_h(&mut self, w: usize) {
        let (x, z) = (2 * w, 2 * w + 1);
        self.val.swap(x, z);
        self.prefix.swap(x, z);
        self.inject.swap(x, z);
    }
    #[inline]
    fn add(&mut self, dst: usize, src: usize) {
        let v = self.read(src);
        if v != NONE {
            self.prefix[dst] = self.net.xor(self.prefix[dst], v);
        }
    }
}

/// Channel description of one noise instruction: instances (one per target slot / term), their
/// span basis vectors and their `p > 0` alternatives.
#[derive(Default)]
struct Chan {
    /// `(position in instruction, xz bits)` components of all basis vectors.
    comp: Vec<(u32, u8)>,
    bv_off: Vec<u32>,
    inst_bv: Vec<[u32; 2]>,
    inst_alt: Vec<[u32; 2]>,
    /// `(mask over the instance basis, probability, 4-bit Pauli of the alternative)`.
    alt: Vec<(u8, f64, u8)>,
    inst_slot: Vec<u32>,
    inst_handle: Vec<bool>,
    /// For `CORRELATED_ERROR` instances: the term index.
    inst_term: Vec<u32>,
}

impl Chan {
    fn clear(&mut self) {
        self.comp.clear();
        self.bv_off.clear();
        self.bv_off.push(0);
        self.inst_bv.clear();
        self.inst_alt.clear();
        self.alt.clear();
        self.inst_slot.clear();
        self.inst_handle.clear();
        self.inst_term.clear();
    }
    #[inline]
    fn nbv(&self) -> usize {
        self.bv_off.len() - 1
    }
    fn push_bv4(&mut self, qpos: [u32; 2], m: u8) {
        if m & 3 != 0 {
            self.comp.push((qpos[0], m & 3));
        }
        if m >> 2 != 0 {
            self.comp.push((qpos[1], m >> 2));
        }
        self.bv_off.push(self.comp.len() as u32);
    }
    /// One- or two-qubit channel instance from its `p > 0` alternatives (4-bit Pauli masks).
    fn push_instance(&mut self, qpos: [u32; 2], nq: usize, alts: &[(u8, f64)], slot: u32, handle: bool) {
        if alts.is_empty() {
            return;
        }
        // Greedy GF(2) span basis of the alternatives.
        let mut basis: [u8; 4] = [0; 4];
        let mut nb = 0usize;
        let mut span: u16 = 1; // bitset of reachable 4-bit masks
        for &(m, _) in alts {
            if span & (1 << m) == 0 {
                basis[nb] = m;
                nb += 1;
                let mut ns = span;
                for x in 0..16u8 {
                    if span & (1 << x) != 0 {
                        ns |= 1 << (x ^ m);
                    }
                }
                span = ns;
            }
        }
        if nb == 2 * nq {
            // Full span: use the natural single-component basis.
            for (i, b) in basis.iter_mut().enumerate().take(nb) {
                *b = 1 << i;
            }
        }
        let bv0 = self.nbv() as u32;
        for &b in basis.iter().take(nb) {
            self.push_bv4(qpos, b);
        }
        self.inst_bv.push([bv0, bv0 + nb as u32]);
        let a0 = self.alt.len() as u32;
        for &(m, p) in alts {
            let mut mask = 0u8;
            for c in 0..(1u8 << nb) {
                let mut x = 0u8;
                for (i, &b) in basis.iter().enumerate().take(nb) {
                    if c & (1 << i) != 0 {
                        x ^= b;
                    }
                }
                if x == m {
                    mask = c;
                    break;
                }
            }
            self.alt.push((mask, p, m));
        }
        self.inst_alt.push([a0, self.alt.len() as u32]);
        self.inst_slot.push(slot);
        self.inst_handle.push(handle);
        self.inst_term.push(0);
    }

    fn describe(&mut self, nd: &NoiseInstr, handles: bool, approx: f64, k: usize) -> Result<()> {
        self.clear();
        let nq = nd.qubits.len();
        match nd.channel {
            NoiseChannel::XError | NoiseChannel::YError | NoiseChannel::ZError => {
                let p = nd.probs[0];
                if !(p > 0.0) {
                    return Ok(());
                }
                let xz = match nd.channel {
                    NoiseChannel::XError => 1u8,
                    NoiseChannel::YError => 3,
                    _ => 2,
                };
                let handle = handles && p == HANDLE_P;
                for qi in 0..nq {
                    self.push_instance([qi as u32, 0], 1, &[(xz, p)], qi as u32, handle);
                }
            }
            NoiseChannel::Depolarize1 | NoiseChannel::PauliChannel1 => {
                let dep = nd.channel == NoiseChannel::Depolarize1;
                if dep && !(nd.probs[0] > 0.0) {
                    return Ok(());
                }
                let pr = if dep {
                    [nd.probs[0] / 3.0; 3]
                } else {
                    [nd.probs[0], nd.probs[1], nd.probs[2]]
                };
                let mut alts: Vec<(u8, f64)> = Vec::with_capacity(3);
                for (i, &m) in [1u8, 3, 2].iter().enumerate() {
                    if pr[i] > 0.0 {
                        alts.push((m, pr[i]));
                    }
                }
                for qi in 0..nq {
                    self.push_instance([qi as u32, 0], 1, &alts, qi as u32, false);
                }
            }
            NoiseChannel::Depolarize2 | NoiseChannel::PauliChannel2 => {
                let dep = nd.channel == NoiseChannel::Depolarize2;
                if dep && !(nd.probs[0] > 0.0) {
                    return Ok(());
                }
                let mut alts: Vec<(u8, f64)> = Vec::with_capacity(15);
                for idx in 0..15usize {
                    let pr = if dep { nd.probs[0] / 15.0 } else { nd.probs[idx] };
                    if pr > 0.0 {
                        let c1 = code_xz(pc2_first_code(idx));
                        let c2 = code_xz(pc2_second_code(idx));
                        alts.push((c1 | (c2 << 2), pr));
                    }
                }
                let mut qi = 0usize;
                let mut slot = 0u32;
                while qi + 1 < nq {
                    self.push_instance([qi as u32, qi as u32 + 1], 2, &alts, slot, false);
                    qi += 2;
                    slot += 1;
                }
            }
            NoiseChannel::Correlated => {
                let q = corr_outcome_probs(&nd.probs);
                if nd.probs.len() > 1 {
                    if !(approx > 0.0) {
                        return Err(XtimError::compile(format!(
                            "Encountered ELSE_CORRELATED_ERROR at deferred stream index {k}; \
                             requires `approximate_disjoint_errors`"
                        )));
                    }
                    for &a in &q {
                        if a > approx {
                            return Err(XtimError::compile(format!(
                                "CORRELATED_ERROR at deferred stream index {k}: component probability ({a}) \
                                 exceeds approximate_disjoint_errors ({approx})"
                            )));
                        }
                    }
                }
                for (t, &qt) in q.iter().enumerate() {
                    if !(qt > 0.0) {
                        continue;
                    }
                    let c0 = self.comp.len();
                    for qi in 0..nq {
                        let c = nd.corr[t * nq + qi];
                        if c != 0 {
                            self.comp.push((qi as u32, code_xz(c)));
                        }
                    }
                    if self.comp.len() == c0 {
                        continue;
                    }
                    let bv0 = self.nbv() as u32;
                    self.bv_off.push(self.comp.len() as u32);
                    self.inst_bv.push([bv0, bv0 + 1]);
                    let a0 = self.alt.len() as u32;
                    self.alt.push((1, qt, 0));
                    self.inst_alt.push([a0, a0 + 1]);
                    self.inst_slot.push(0);
                    self.inst_handle.push(false);
                    self.inst_term.push(t as u32);
                }
            }
        }
        Ok(())
    }
}

/// Stim Pauli code (`1=X, 2=Y, 3=Z`) -> xz bits (`bit0 = x`, `bit1 = z`).
#[inline(always)]
fn code_xz(c: u8) -> u8 {
    match c {
        1 => 1,
        2 => 3,
        3 => 2,
        _ => 0,
    }
}

#[inline(always)]
fn xz_basis(xz: u8) -> PauliBasis {
    match xz {
        1 => PauliBasis::X,
        3 => PauliBasis::Y,
        _ => PauliBasis::Z,
    }
}

type TimeKey = (i32, i32, i32);

/// Chronological hash-merge accumulator of mechanisms and inputs.
struct LineAcc {
    table: Vec<u32>,
    mask: usize,
    hash: Vec<u64>,
    side: Vec<u8>,
    p: Vec<f64>,
    tk: Vec<TimeKey>,
    ext: Vec<u32>,
    flip: Csr,
    lf: Csr,
    lb: Csr,
    merged: usize,
}

impl LineAcc {
    fn new() -> Self {
        LineAcc {
            table: vec![NONE; 1024],
            mask: 1023,
            hash: Vec::new(),
            side: Vec::new(),
            p: Vec::new(),
            tk: Vec::new(),
            ext: Vec::new(),
            flip: Csr::new(),
            lf: Csr::new(),
            lb: Csr::new(),
            merged: 0,
        }
    }
    #[inline]
    fn key_hash(side: u8, flips: &[u32], f: &[u32], b: &[u32]) -> u64 {
        let mut h = mix64(side as u64 ^ 0x5bd1_e995);
        for &x in flips {
            h = mix64(h ^ x as u64);
        }
        h = mix64(h ^ 0xF00F_0000_0000);
        for &x in f {
            h = mix64(h ^ x as u64);
        }
        h = mix64(h ^ 0xB00B_0000_0000);
        for &x in b {
            h = mix64(h ^ x as u64);
        }
        h
    }
    fn push(&mut self, side: u8, flips: &[u32], f: &[u32], b: &[u32], p: f64, tk: TimeKey, ext: u32, h: u64) -> u32 {
        let id = self.p.len() as u32;
        self.hash.push(h);
        self.side.push(side);
        self.p.push(p);
        self.tk.push(tk);
        self.ext.push(ext);
        self.flip.push_row(flips);
        self.lf.push_row(f);
        self.lb.push_row(b);
        id
    }
    /// Merge an independent mechanism; returns its line slot.
    fn add(&mut self, side: u8, flips: &[u32], f: &[u32], b: &[u32], p: f64, tk: TimeKey) -> u32 {
        let h = Self::key_hash(side, flips, f, b);
        let mut pos = (h as usize) & self.mask;
        loop {
            let id = self.table[pos];
            if id == NONE {
                break;
            }
            let i = id as usize;
            if self.hash[i] == h
                && self.side[i] == side
                && self.flip.row(i) == flips
                && self.lf.row(i) == f
                && self.lb.row(i) == b
            {
                let q = self.p[i];
                self.p[i] = q * (1.0 - p) + p * (1.0 - q);
                if tk < self.tk[i] {
                    self.tk[i] = tk;
                }
                self.merged += 1;
                return id;
            }
            pos = (pos + 1) & self.mask;
        }
        let id = self.push(side, flips, f, b, p, tk, NONE, h);
        self.table[pos] = id;
        if self.p.len() * 2 > self.table.len() {
            let n = self.table.len() * 2;
            self.table = vec![NONE; n];
            self.mask = n - 1;
            for i in 0..self.p.len() {
                if self.ext[i] != NONE {
                    continue;
                }
                let mut q = (self.hash[i] as usize) & self.mask;
                while self.table[q] != NONE {
                    q = (q + 1) & self.mask;
                }
                self.table[q] = i as u32;
            }
        }
        id
    }
    /// Inputs never merge.
    fn add_input(&mut self, side: u8, flips: &[u32], f: &[u32], b: &[u32], tk: TimeKey, ext: u32) -> u32 {
        self.push(side, flips, f, b, 0.0, tk, ext, 0)
    }
}

#[inline]
fn xor_set(dst: &mut Vec<u32>, src: &[u32], scratch: &mut Vec<u32>) {
    if src.is_empty() {
        return;
    }
    if dst.is_empty() {
        dst.extend_from_slice(src);
        return;
    }
    scratch.clear();
    xor_sorted_into(dst, src, scratch);
    std::mem::swap(dst, scratch);
}

/// `v[a] ^= v[b]` for two distinct wires.
#[inline]
fn xor_wire(v: &mut [Vec<u32>], a: usize, b: usize, scratch: &mut Vec<u32>) {
    if v[b].is_empty() {
        return;
    }
    let src = std::mem::take(&mut v[b]);
    xor_set(&mut v[a], &src, scratch);
    v[b] = src;
}

#[inline]
fn xor_cross(dst: &mut [Vec<u32>], a: usize, src: &[Vec<u32>], b: usize, scratch: &mut Vec<u32>) {
    xor_set(&mut dst[a], &src[b], scratch);
}

fn target_label(t: u32, d: usize) -> String {
    if (t as usize) < d {
        format!("D{t}")
    } else {
        format!("L{}", t as usize - d)
    }
}

struct RotRec {
    ctrl: u32,
    axis: u32,
    neg: bool,
    late: bool,
}

/// Sparse signed Pauli operator `i^phase * prod_{q in x} X_q * prod_{q in z} Z_q`
/// (same sign convention as [`crate::pauli::Pauli`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SparseSignedPauli {
    pub x: Vec<u32>,
    pub z: Vec<u32>,
    pub phase: u8,
}

impl SparseSignedPauli {
    #[inline]
    pub fn identity() -> Self {
        Self::default()
    }

    #[inline]
    pub fn single_x(q: u32) -> Self {
        Self { x: vec![q], z: Vec::new(), phase: 0 }
    }

    #[inline]
    pub fn single_z(q: u32) -> Self {
        Self { x: Vec::new(), z: vec![q], phase: 0 }
    }

    /// `self <- self * other`.
    pub fn mul_assign(&mut self, other: &Self) {
        let (mut i, mut j) = (0usize, 0usize);
        let mut ov = 0u32;
        while i < self.z.len() && j < other.x.len() {
            match self.z[i].cmp(&other.x[j]) {
                std::cmp::Ordering::Less => i += 1,
                std::cmp::Ordering::Greater => j += 1,
                std::cmp::Ordering::Equal => {
                    ov ^= 1;
                    i += 1;
                    j += 1;
                }
            }
        }
        self.phase = (self.phase + other.phase + (ov as u8) * 2) & 3;
        let mut tmp = Vec::with_capacity(self.x.len() + other.x.len());
        xor_sorted_into(&self.x, &other.x, &mut tmp);
        self.x = tmp;
        let mut tmpz = Vec::with_capacity(self.z.len() + other.z.len());
        xor_sorted_into(&self.z, &other.z, &mut tmpz);
        self.z = tmpz;
    }

    #[inline]
    pub fn has_x(&self, q: u32) -> bool {
        self.x.binary_search(&q).is_ok()
    }

    #[inline]
    pub fn has_z(&self, q: u32) -> bool {
        self.z.binary_search(&q).is_ok()
    }

    #[inline]
    pub fn flip_x(&mut self, q: u32) {
        match self.x.binary_search(&q) {
            Ok(i) => {
                self.x.remove(i);
            }
            Err(i) => self.x.insert(i, q),
        }
    }

    #[inline]
    pub fn flip_z(&mut self, q: u32) {
        match self.z.binary_search(&q) {
            Ok(i) => {
                self.z.remove(i);
            }
            Err(i) => self.z.insert(i, q),
        }
    }

    /// Forward `H(q) self H(q)` conjugation.
    pub fn conj_h(&mut self, q: u32) {
        let x = self.has_x(q);
        let z = self.has_z(q);
        if x && z {
            self.phase ^= 2;
        }
        if x != z {
            self.flip_x(q);
            self.flip_z(q);
        }
    }

    /// Forward `CX(c, t) self CX(c, t)` conjugation.
    pub fn conj_cx(&mut self, c: u32, t: u32) {
        if self.has_x(c) {
            self.flip_x(t);
        }
        if self.has_z(t) {
            self.flip_z(c);
        }
    }
}

/// Optional open-port metadata computed by [`compile_stim_to_xdem3_with_pullbacks`].
#[derive(Clone, Debug, Default)]
pub(crate) struct PullbacksV3 {
    /// Exact signed Pauli pullback `U^dag Q_a U` for every model axis `a in 0..model.num_axes()`.
    pub axis_pullbacks: Vec<SparseSignedPauli>,
    /// Exact noiseless expectation value (`+1.0` or `-1.0`) of each observable `L0..L_{o-1}`.
    pub obs_expectations: Vec<f64>,
}

/// Compile Stim text into a `FactoredXdem`.
pub fn compile_stim_to_xdem3(stim_text: &str, opts: CompileV3Options) -> Result<CompiledV3> {
    Ok(compile_stim_to_xdem3_impl(stim_text, opts, false)?.0)
}

/// Compile Stim text into a `FactoredXdem` plus exact per-axis signed Pauli pullbacks and
/// noiseless observable expectations (used by the `open_port` Choi compiler).
pub(crate) fn compile_stim_to_xdem3_with_pullbacks(
    stim_text: &str,
    opts: CompileV3Options,
) -> Result<(CompiledV3, PullbacksV3)> {
    let (c, pb) = compile_stim_to_xdem3_impl(stim_text, opts, true)?;
    Ok((c, pb.unwrap_or_default()))
}

fn compile_stim_to_xdem3_impl(
    stim_text: &str,
    opts: CompileV3Options,
    want_pullbacks: bool,
) -> Result<(CompiledV3, Option<PullbacksV3>)> {
    let t_start = std::time::Instant::now();
    let mut pass_s = [0f64; 6];
    let mut t_last = t_start;
    let mut lap = |slot: usize, pass_s: &mut [f64; 6]| {
        let now = std::time::Instant::now();
        pass_s[slot] += (now - t_last).as_secs_f64();
        t_last = now;
    };
    let mut parsed = parse_stim_circuit(stim_text)?;
    if parsed.circuit.stream.iter().any(|ins| matches!(ins, InstrKind::Observable(_))) {
        return Err(XtimError::compile(
            "PAULI_EXPECTATION columns are outside the xdem format (refusing)",
        ));
    }
    if !parsed.decisions.is_empty() {
        return Err(XtimError::compile(
            "DECISION columns are outside the xdem 3 format (refusing)",
        ));
    }
    if parsed.circuit.inputs.iter().any(|p| !p.is_bits) {
        return Err(XtimError::compile(
            "INPUT_QUBITS ports are outside the standalone xdem 3 compiler (use the open_port pipeline)",
        ));
    }
    let d = parsed.detectors.len();
    let o = parsed.observables.keys().next_back().map_or(0, |&k| k + 1);

    // ---- provenance, cut point ---------------------------------------------------------------
    let mut site_step: Vec<i32> = Vec::new();
    let mut rec_step: Vec<i32> = Vec::new();
    let mut site_qubits: Vec<Vec<usize>> = Vec::new();
    for (i, ins) in parsed.circuit.stream.iter_mut().enumerate() {
        match ins {
            InstrKind::Noise(nd) => {
                nd.origin = InstrOrigin::UserSite;
                nd.origin_index = site_step.len() as i32;
                site_step.push(parsed.stream_step[i]);
                if opts.trace {
                    site_qubits.push(nd.qubits.clone());
                }
                if opts.handles
                    && nd.probs.len() == 1
                    && nd.probs[0] == HANDLE_P
                    && !matches!(
                        nd.channel,
                        NoiseChannel::XError | NoiseChannel::YError | NoiseChannel::ZError
                    )
                {
                    return Err(XtimError::InvalidArg(format!(
                        "causal: probability {HANDLE_P} is reserved for X/Y/Z_ERROR handles; found it on {}",
                        nd.channel.name()
                    )));
                }
            }
            InstrKind::Measure { .. } => rec_step.push(parsed.stream_step[i]),
            _ => {}
        }
    }
    let n_rec = rec_step.len();
    // Record -> targets (parity reduced).
    let mut rec_pairs: Vec<(u32, u32)> = Vec::new();
    let mut max_det_rec: i64 = -1;
    let mut tmp: Vec<u32> = Vec::new();
    let mut add_target = |t: usize, recs: &[i32], is_det: bool, max_det_rec: &mut i64| -> Result<()> {
        tmp.clear();
        for &r in recs {
            if r < 0 || r as usize >= n_rec {
                return Err(XtimError::compile(
                    "detector references an out-of-range measurement",
                ));
            }
            tmp.push(r as u32);
        }
        xor_reduce(&mut tmp);
        for &r in tmp.iter() {
            rec_pairs.push((r, t as u32));
            if is_det && r as i64 > *max_det_rec {
                *max_det_rec = r as i64;
            }
        }
        Ok(())
    };
    for (t, recs) in parsed.detectors.iter().enumerate() {
        add_target(t, recs, true, &mut max_det_rec)?;
    }
    for (&k, recs) in parsed.observables.iter() {
        add_target(d + k, recs, false, &mut max_det_rec)?;
    }
    rec_pairs.sort_unstable();
    let mut rec_targets = Csr::with_capacity(n_rec, rec_pairs.len());
    {
        let mut p = 0usize;
        for j in 0..n_rec {
            while p < rec_pairs.len() && rec_pairs[p].0 as usize == j {
                rec_targets.idx.push(rec_pairs[p].1);
                p += 1;
            }
            rec_targets.close_row();
        }
    }
    drop(rec_pairs);
    let tc_step: i32 = if max_det_rec < 0 { -1 } else { rec_step[max_det_rec as usize] };
    let mut gl = 0usize;
    for (i, ins) in parsed.circuit.stream.iter().enumerate() {
        if let InstrKind::Gate { gate, .. } = ins {
            if gate.is_nonclifford() && parsed.stream_step[i] < tc_step {
                gl += if *gate == GateKind::CH { 2 } else { 1 };
            }
        }
    }

    // ---- P0: normalise ----------------------------------------------------------------------
    let (deferred, readout_flips) = {
        let coherent = coherentize_feedback_cow(&parsed.circuit)?;
        let deferred = defer_measurements(&coherent)?;
        let mut rf: Vec<f64> = Vec::with_capacity(n_rec);
        for ins in &coherent.stream {
            if let InstrKind::Measure { readout_flip_p, .. } = ins {
                rf.push(*readout_flip_p);
            }
        }
        (deferred, rf)
    };
    parsed.circuit = Default::default();
    parsed.stream_line = Vec::new();
    parsed.stream_step = Vec::new();
    let n = deferred.n;
    let mut ops: Vec<Op> = Vec::with_capacity(deferred.stream.len() + 16);
    let mut noises: Vec<&NoiseInstr> = Vec::new();
    let mut reads: Vec<(PauliBasis, u32)> = Vec::with_capacity(n_rec);
    for ins in &deferred.stream {
        match ins {
            InstrKind::Gate { gate, targets, arity } => {
                let t = *targets;
                let k = match gate {
                    GateKind::H => K_H,
                    GateKind::S => K_S,
                    GateKind::Sdg => K_SDG,
                    GateKind::X => K_X,
                    GateKind::Y => K_Y,
                    GateKind::Z => K_Z,
                    GateKind::CX => K_CX,
                    GateKind::CZ => K_CZ,
                    GateKind::T => K_T,
                    GateKind::TDag => K_TDAG,
                    GateKind::CS => K_CS,
                    GateKind::CSDag => K_CSDAG,
                    GateKind::CCZ => K_CCZ,
                    GateKind::CH => {
                        // CH(c, t): S_DAG H T_DAG H S ; CZ ; S_DAG H T H S on the target.
                        let (c, q) = (t[0], t[1]);
                        for r in 0..2 {
                            ops.push(Op { k: K_SDG, q: [q, 0, 0] });
                            ops.push(Op { k: K_H, q: [q, 0, 0] });
                            ops.push(Op { k: if r == 0 { K_TDAG } else { K_T }, q: [q, 0, 0] });
                            ops.push(Op { k: K_H, q: [q, 0, 0] });
                            ops.push(Op { k: K_S, q: [q, 0, 0] });
                            if r == 0 {
                                ops.push(Op { k: K_CZ, q: [c, q, 0] });
                            }
                        }
                        continue;
                    }
                };
                let ar = op_arity(k);
                if ar != *arity as usize {
                    return Err(XtimError::Internal("xdem3: gate arity mismatch".into()));
                }
                for i in 0..ar {
                    for j in 0..i {
                        if t[i] == t[j] {
                            return Err(XtimError::compile("gate repeats a target qubit"));
                        }
                    }
                }
                ops.push(Op { k, q: t });
            }
            InstrKind::Noise(nd) => {
                ops.push(Op { k: K_NOISE, q: [noises.len() as u32, 0, 0] });
                noises.push(nd);
            }
            InstrKind::Measure { basis, qubit, .. } => reads.push((*basis, *qubit)),
            InstrKind::Reset { .. } => {}
            _ => {
                return Err(XtimError::Internal(
                    "xdem3: unexpected instruction in the deferred stream".into(),
                ))
            }
        }
    }
    if reads.len() != n_rec {
        return Err(XtimError::Internal(
            "xdem3: measurement count changed across deferral".into(),
        ));
    }
    let n_ops = ops.len();
    let n_noise = noises.len();
    // Noise metadata: step, flag offsets, handle prefix counts.
    let mut li_step: Vec<i32> = Vec::with_capacity(n_noise);
    let mut nq_off: Vec<u32> = Vec::with_capacity(n_noise + 1);
    let mut handle0: Vec<u32> = Vec::with_capacity(n_noise + 1);
    nq_off.push(0);
    handle0.push(0);
    for nd in &noises {
        let st = match nd.origin {
            InstrOrigin::UserSite => site_step[nd.origin_index as usize],
            InstrOrigin::ReadoutFold => rec_step[nd.origin_index as usize],
            InstrOrigin::None => {
                return Err(XtimError::Internal(
                    "deferred noise instruction missing provenance".into(),
                ))
            }
        };
        li_step.push(st);
        nq_off.push(nq_off.last().unwrap() + nd.qubits.len() as u32);
        let is_handle = opts.handles
            && matches!(nd.channel, NoiseChannel::XError | NoiseChannel::YError | NoiseChannel::ZError)
            && nd.probs[0] == HANDLE_P;
        handle0.push(handle0.last().unwrap() + if is_handle { nd.qubits.len() as u32 } else { 0 });
    }
    let num_handles = *handle0.last().unwrap() as usize;
    // Wire first / last gate.
    let mut first_gate = vec![NONE; n];
    let mut last_gate = vec![NONE; n];
    for (i, op) in ops.iter().enumerate() {
        for &q in &op.q[..op_arity(op.k)] {
            if first_gate[q as usize] == NONE {
                first_gate[q as usize] = i as u32;
            }
            last_gate[q as usize] = i as u32;
        }
    }

    lap(0, &mut pass_s);
    // ---- P1: backward liveness of the forward frame ------------------------------------------
    let mut oflag = vec![0u8; n_ops];
    let mut nflag = vec![0u8; *nq_off.last().unwrap() as usize];
    {
        let mut lx = vec![false; n];
        let mut lz = vec![false; n];
        for i in (0..n_ops).rev() {
            let op = ops[i];
            let (a, b) = (op.q[0] as usize, op.q[1] as usize);
            match op.k {
                K_H => {
                    let t = lx[a];
                    lx[a] = lz[a];
                    lz[a] = t;
                }
                K_S | K_SDG => {
                    oflag[i] = lz[a] as u8;
                    lx[a] |= lz[a];
                }
                K_CX => {
                    oflag[i] = lx[b] as u8 | ((lz[a] as u8) << 1);
                    lx[a] |= lx[b];
                    lz[b] |= lz[a];
                }
                K_CZ => {
                    oflag[i] = lz[a] as u8 | ((lz[b] as u8) << 1);
                    lx[b] |= lz[a];
                    lx[a] |= lz[b];
                }
                K_T | K_TDAG | K_CS | K_CSDAG | K_CCZ => {
                    for &q in &op.q[..op_arity(op.k)] {
                        lx[q as usize] = true;
                    }
                }
                K_NOISE => {
                    let li = a;
                    let base = nq_off[li] as usize;
                    for (qi, &w) in noises[li].qubits.iter().enumerate() {
                        nflag[base + qi] = lx[w] as u8 | ((lz[w] as u8) << 1);
                    }
                }
                _ => {}
            }
        }
    }

    lap(1, &mut pass_s);
    // ---- P2: forward pass ---------------------------------------------------------------------
    let opt_a = option_a_table();
    let mut fframe = FrameNet::new(n);
    let mut axx = vec![0u128; n];
    let mut axz = vec![0u128; n];
    let mut fr = Frontier::new(n);
    let mut chan = Chan::default();
    let mut bv0: Vec<u32> = Vec::with_capacity(n_noise + 1);
    let mut bv_fsrc = Csr::new();
    // Location records (per wire of each non-Clifford gate).
    let mut loc_k = Csr::new();
    let mut loc_b: Vec<u8> = Vec::new();
    // Gauge dimension opened at this location (`NONE` if none).
    let mut loc_newg: Vec<u32> = Vec::new();
    let mut gauge_open: Vec<(u32, u32)> = Vec::new();
    // Axis table.
    let mut ax_map: FastMap<u128, u32> = FastMap::default();
    let mut ax_par: Vec<[u32; 3]> = Vec::new();
    let mut ax_b: Vec<u8> = Vec::new();
    let mut ax_tag = Csr::new();
    let mut anchor_op: Vec<u32> = Vec::new();
    let mut anchor_w: Vec<[u32; 3]> = Vec::new();
    let mut anchor_n: Vec<[u32; 3]> = Vec::new();
    let mut rots: Vec<RotRec> = Vec::new();
    let mut gates: Vec<GateRec> = Vec::new();
    let mut gate_tags: Vec<[u128; 8]> = Vec::new();
    let mut has_non_ccz = false;
    let mut group = 0usize;
    let mut axis_rho = 0u64;
    {
        let mut tags: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut t0: Vec<u32> = Vec::new();
        let mut t1: Vec<u32> = Vec::new();
        for i in 0..n_ops {
            let op = ops[i];
            let ar = op_arity(op.k);
            for &q in &op.q[..ar] {
                if first_gate[q as usize] == i as u32 {
                    fr.birth(q);
                }
            }
            let (a, b) = (op.q[0] as usize, op.q[1] as usize);
            match op.k {
                K_H => {
                    fframe.swap_h(a);
                    let t = axx[a];
                    axx[a] = axz[a];
                    axz[a] = t;
                    fr.gate1(0, op.q[0])?;
                }
                K_S | K_SDG => {
                    if oflag[i] & 1 != 0 {
                        fframe.add(2 * a + 1, 2 * a);
                    }
                    axz[a] ^= axx[a];
                    fr.gate1(if op.k == K_S { 1 } else { 2 }, op.q[0])?;
                }
                K_X | K_Y | K_Z => {
                    fr.gate1(op.k, op.q[0])?;
                }
                K_CX => {
                    if oflag[i] & 1 != 0 {
                        fframe.add(2 * b, 2 * a);
                    }
                    if oflag[i] & 2 != 0 {
                        fframe.add(2 * a + 1, 2 * b + 1);
                    }
                    axx[b] ^= axx[a];
                    axz[a] ^= axz[b];
                    fr.cx(op.q[0], op.q[1])?;
                }
                K_CZ => {
                    if oflag[i] & 1 != 0 {
                        fframe.add(2 * a + 1, 2 * b);
                    }
                    if oflag[i] & 2 != 0 {
                        fframe.add(2 * b + 1, 2 * a);
                    }
                    axz[a] ^= axx[b];
                    axz[b] ^= axx[a];
                    fr.cz(op.q[0], op.q[1])?;
                }
                K_NOISE => {
                    let li = a;
                    let nd = noises[li];
                    chan.describe(nd, opts.handles, opts.approximate_disjoint_errors, i)?;
                    bv0.push(bv_fsrc.len() as u32);
                    let base = nq_off[li] as usize;
                    let mut live_slots: Vec<usize> = Vec::new();
                    for j in 0..chan.nbv() {
                        live_slots.clear();
                        for &(qpos, xz) in &chan.comp[chan.bv_off[j] as usize..chan.bv_off[j + 1] as usize] {
                            let w = nd.qubits[qpos as usize];
                            let fl = nflag[base + qpos as usize] & xz;
                            if fl & 1 != 0 {
                                live_slots.push(2 * w);
                            }
                            if fl & 2 != 0 {
                                live_slots.push(2 * w + 1);
                            }
                        }
                        if live_slots.len() == 1 {
                            bv_fsrc.idx.push(fframe.noise(live_slots[0]));
                        } else if live_slots.len() > 1 {
                            bv_fsrc.idx.push(fframe.noise_multi(&live_slots));
                        }
                        bv_fsrc.close_row();
                    }
                }
                _ => {
                    // Non-Clifford diagonal gate.
                    let late = group >= gl;
                    group += 1;
                    let q = &op.q[..ar];
                    for &w in q {
                        if axx[w as usize] != 0 {
                            return Err(XtimError::compile(
                                "xdem writer: a non-Clifford gate's residue does not stay diagonal; \
                                 the format covers circuits whose location Z's never reach a later \
                                 location as X/Y (refusing)",
                            ));
                        }
                    }
                    let mut tfp = [0u128; 3];
                    let mut bb = [false; 3];
                    for (j, &w) in q.iter().enumerate() {
                        let g_before = fr.n_gauge;
                        let (t, f, bsg) = fr.locate(w)?;
                        tags[j].clear();
                        tags[j].extend_from_slice(t);
                        tfp[j] = f;
                        bb[j] = bsg;
                        for &s in t {
                            if sym_kind(s) == SYM_GAUGE {
                                loc_k.idx.push(sym_id(s));
                            }
                        }
                        loc_k.close_row();
                        loc_b.push(bsg as u8);
                        if fr.n_gauge > g_before {
                            loc_newg.push(g_before);
                            if want_pullbacks {
                                gauge_open.push((i as u32, w));
                            }
                        } else {
                            loc_newg.push(NONE);
                        }
                    }
                    for &w in q {
                        axz[w as usize] ^= fp128(SALT_AXIS, axis_rho);
                        axis_rho += 1;
                    }
                    let mut leg_f = [NONE; 3];
                    for j in 0..ar {
                        leg_f[j] = fframe.read(2 * q[j] as usize);
                    }
                    let nv = 1usize << ar;
                    let mut cf = [0u128; 8];
                    let mut vt = [0u128; 8];
                    let mut vb = [false; 8];
                    for v in 1..nv {
                        let j = v.trailing_zeros() as usize;
                        let rest = v & (v - 1);
                        cf[v] = cf[rest] ^ fframe.net.fp_of(leg_f[j]);
                        vt[v] = vt[rest] ^ tfp[j];
                        vb[v] = vb[rest] ^ bb[j];
                    }
                    let zero_cnt = (1..nv).filter(|&v| cf[v] == 0).count();
                    // Emitted terms: (v, coefficient, control node).
                    let mut em: [(usize, i8, u32); 7] = [(0, 0, NONE); 7];
                    let mut ne = 0usize;
                    if zero_cnt == nv - 1 {
                        // Unreachable: no rotation.
                    } else if op.k == K_CCZ && zero_cnt == 3 {
                        // Option A: X_g = {0, h}.
                        let mut h = 0usize;
                        for cand in 1..8usize {
                            if (1..8).all(|v| cf[v] != 0 || (v & cand).count_ones() & 1 == 0) {
                                h = cand;
                                break;
                            }
                        }
                        if h == 0 {
                            return Err(XtimError::Internal("xdem3: Option-A pattern not found".into()));
                        }
                        let ctrl = leg_f[h.trailing_zeros() as usize];
                        for v in 1..8usize {
                            if cf[v] == 0 {
                                em[ne] = (v, opt_a[h][v], ctrl);
                                ne += 1;
                            }
                        }
                    } else {
                        for v in 1..nv {
                            if cf[v] == 0 {
                                continue;
                            }
                            let mut node = fframe.net.lookup(cf[v]);
                            if node == NONE {
                                let mut vv = v;
                                while vv != 0 {
                                    let j = vv.trailing_zeros() as usize;
                                    vv &= vv - 1;
                                    node = fframe.net.xor(node, leg_f[j]);
                                }
                            }
                            em[ne] = (v, coef(op.k, v), node);
                            ne += 1;
                        }
                    }
                    em[..ne].sort_unstable_by_key(|e| (e.0.count_ones(), e.0));
                    let mut prims: [(usize, u32); 7] = [(0, NONE); 7];
                    let mut np = 0usize;
                    for &(v, c, ctrl) in &em[..ne] {
                        let axis = match ax_map.get(&vt[v]) {
                            Some(&a) => a,
                            None => {
                                // Try a derived decomposition over the local primitives.
                                let mut par = [NONE; 3];
                                'search: {
                                    for x in 0..np {
                                        for y in x + 1..np {
                                            if prims[x].0 ^ prims[y].0 == v {
                                                par = [prims[x].1, prims[y].1, NONE];
                                                break 'search;
                                            }
                                        }
                                    }
                                    for x in 0..np {
                                        for y in x + 1..np {
                                            for z in y + 1..np {
                                                if prims[x].0 ^ prims[y].0 ^ prims[z].0 == v {
                                                    par = [prims[x].1, prims[y].1, prims[z].1];
                                                    break 'search;
                                                }
                                            }
                                        }
                                    }
                                }
                                let id = ax_par.len() as u32;
                                if par[0] != NONE {
                                    let np3 = if par[2] == NONE { 2 } else { 3 };
                                    par[..np3].sort_unstable();
                                    let mut sb = 0u8;
                                    for &p in &par[..np3] {
                                        sb ^= ax_b[p as usize];
                                    }
                                    ax_par.push(par);
                                    ax_b.push(sb);
                                    ax_tag.close_row();
                                } else {
                                    t0.clear();
                                    let mut vv = v;
                                    while vv != 0 {
                                        let j = vv.trailing_zeros() as usize;
                                        vv &= vv - 1;
                                        t1.clear();
                                        xor_sorted_into(&t0, &tags[j], &mut t1);
                                        std::mem::swap(&mut t0, &mut t1);
                                    }
                                    if t0.is_empty() {
                                        return Err(XtimError::Internal(
                                            "xdem3: location axis with trivial coordinates".into(),
                                        ));
                                    }
                                    ax_par.push([NONE; 3]);
                                    ax_b.push(vb[v] as u8);
                                    ax_tag.push_row(&t0);
                                }
                                anchor_op.push(NONE);
                                anchor_w.push([NONE; 3]);
                                anchor_n.push([NONE; 3]);
                                ax_map.insert(vt[v], id);
                                id
                            }
                        };
                        if ax_par[axis as usize][0] == NONE {
                            prims[np] = (v, axis);
                            np += 1;
                        }
                        let s = vb[v] ^ (ax_b[axis as usize] != 0);
                        rots.push(RotRec { ctrl, axis, neg: (c < 0) ^ s, late });
                    }
                    if op.k == K_CCZ {
                        let mut g = GateRec { leg: leg_f, ax: [NONE; 8], neg: vb };
                        for j in 0..3 {
                            if cf[1 << j] == 0 {
                                g.leg[j] = NONE;
                            }
                        }
                        gates.push(g);
                        gate_tags.push(vt);
                    } else {
                        has_non_ccz = true;
                    }
                    // Last-occurrence anchors of every primitive axis present at this gate.
                    for v in 1..nv {
                        if let Some(&ax) = ax_map.get(&vt[v]) {
                            let au = ax as usize;
                            if ax_par[au][0] == NONE {
                                anchor_op[au] = i as u32;
                                let mut ws = [NONE; 3];
                                let mut ns = [NONE; 3];
                                let mut c = 0usize;
                                let mut vv = v;
                                while vv != 0 {
                                    let j = vv.trailing_zeros() as usize;
                                    vv &= vv - 1;
                                    ws[c] = q[j];
                                    ns[c] = leg_f[j];
                                    c += 1;
                                }
                                anchor_w[au] = ws;
                                anchor_n[au] = ns;
                            }
                        }
                    }
                }
            }
            for &q in &op.q[..ar] {
                if last_gate[q as usize] == i as u32 {
                    fr.death(q)?;
                }
            }
        }
        bv0.push(bv_fsrc.len() as u32);
    }
    // Resolve CCZ gate axes after the entire forward pass: a later gate may have introduced an axis.
    for (g, t) in gates.iter_mut().zip(&gate_tags) {
        for v in 1..8 {
            if let Some(&a) = ax_map.get(&t[v]) {
                g.ax[v] = a;
                g.neg[v] ^= ax_b[a as usize] != 0;
            } else {
                g.neg[v] = false;
            }
        }
    }
    drop(gate_tags);
    let mut fnet = fframe.net;
    drop(axx);
    drop(axz);
    let mut stats = CompileV3Stats {
        wires: n,
        ops: n_ops,
        frontier_peak_rows: fr.peak_rows,
        frontier_muls: fr.muls,
        locations: loc_b.len(),
        ..Default::default()
    };
    drop(fr);

    // ---- rot canonicalisation (per side of rtc, mod 4 per (F, Q)) -----------------------------
    rots.sort_unstable_by_key(|r| (r.late, r.ctrl, r.axis));
    let mut crot: Vec<(u32, u32, bool, bool)> = Vec::with_capacity(rots.len());
    {
        let mut i = 0usize;
        while i < rots.len() {
            let mut j = i;
            let mut s = 0u32;
            while j < rots.len()
                && rots[j].late == rots[i].late
                && rots[j].ctrl == rots[i].ctrl
                && rots[j].axis == rots[i].axis
            {
                s += if rots[j].neg { 3 } else { 1 };
                j += 1;
            }
            let r = &rots[i];
            match s & 3 {
                1 => crot.push((r.ctrl, r.axis, false, r.late)),
                2 => {
                    crot.push((r.ctrl, r.axis, false, r.late));
                    crot.push((r.ctrl, r.axis, false, r.late));
                }
                3 => crot.push((r.ctrl, r.axis, true, r.late)),
                _ => {}
            }
            i = j;
        }
    }
    drop(rots);
    let rtc = crot.iter().filter(|r| !r.3).count();
    // Used axes (rot targets + parents of used derived axes).
    let a_all = ax_par.len();
    let mut used = vec![false; a_all];
    for r in &crot {
        used[r.1 as usize] = true;
    }
    for a in 0..a_all {
        if used[a] && ax_par[a][0] != NONE {
            for &p in &ax_par[a] {
                if p != NONE {
                    used[p as usize] = true;
                }
            }
        }
    }
    // Final forward anchors.
    let mut ax_xf = vec![NONE; a_all];
    for a in 0..a_all {
        if used[a] && ax_par[a][0] == NONE {
            let mut node = NONE;
            for &x in &anchor_n[a] {
                node = fnet.xor(node, x);
            }
            ax_xf[a] = node;
        }
    }
    drop(anchor_n);
    stats.f_nodes_built = fnet.def.len();
    let (f_node, f_tog, f_def) = fnet.finalize(
        crot.iter()
            .map(|r| r.0)
            .chain(ax_xf.iter().copied())
            .chain(gates.iter().flat_map(|g| g.leg)),
    );
    drop(fnet);
    let bv_fsrc = {
        let mut remapped = Csr::with_capacity(bv_fsrc.len(), bv_fsrc.nnz());
        let mut tmp: Vec<u32> = Vec::new();
        for i in 0..bv_fsrc.len() {
            tmp.clear();
            for &s in bv_fsrc.row(i) {
                tmp.extend_from_slice(f_tog.row(s as usize));
            }
            xor_reduce(&mut tmp);
            remapped.push_row(&tmp);
        }
        remapped
    };
    for x in ax_xf.iter_mut() {
        if *x != NONE {
            *x = f_node[*x as usize];
        }
    }
    for r in crot.iter_mut() {
        r.0 = f_node[r.0 as usize];
    }
    for x in gates.iter_mut().flat_map(|g| g.leg.iter_mut()) {
        if *x != NONE {
            *x = f_node[*x as usize];
            debug_assert_ne!(*x, NONE);
        }
    }
    drop(f_node);
    drop(f_tog);

    // Anchors of used primitive axes, by op.
    let mut anchors: Vec<(u32, u32)> = Vec::new();
    for a in 0..a_all {
        if used[a] && ax_par[a][0] == NONE {
            anchors.push((anchor_op[a], a as u32));
        }
    }
    anchors.sort_unstable();
    let saved_anchor_op = if want_pullbacks { std::mem::take(&mut anchor_op) } else { Vec::new() };
    drop(anchor_op);

    lap(2, &mut pass_s);
    // ---- P3: forward need flags of the backward frame -----------------------------------------
    {
        let mut nx = vec![false; n];
        let mut nz = vec![false; n];
        let mut ap = 0usize;
        for i in 0..n_ops {
            let op = ops[i];
            let (a, b) = (op.q[0] as usize, op.q[1] as usize);
            match op.k {
                K_H => {
                    let t = nx[a];
                    nx[a] = nz[a];
                    nz[a] = t;
                }
                K_S | K_SDG => {
                    oflag[i] = nz[a] as u8;
                    nx[a] |= nz[a];
                }
                K_CX => {
                    oflag[i] = nx[b] as u8 | ((nz[a] as u8) << 1);
                    nx[a] |= nx[b];
                    nz[b] |= nz[a];
                }
                K_CZ => {
                    oflag[i] = nz[a] as u8 | ((nz[b] as u8) << 1);
                    nx[b] |= nz[a];
                    nx[a] |= nz[b];
                }
                K_NOISE => {
                    let li = a;
                    let base = nq_off[li] as usize;
                    for (qi, &w) in noises[li].qubits.iter().enumerate() {
                        nflag[base + qi] = nx[w] as u8 | ((nz[w] as u8) << 1);
                    }
                }
                K_X | K_Y | K_Z => {}
                _ => {
                    while ap < anchors.len() && anchors[ap].0 == i as u32 {
                        for &w in &anchor_w[anchors[ap].1 as usize] {
                            if w != NONE {
                                nx[w as usize] = true;
                            }
                        }
                        ap += 1;
                    }
                }
            }
        }
    }

    lap(3, &mut pass_s);
    // ---- P4: backward D+O sweep ---------------------------------------------------------------
    let mut bframe = FrameNet::new(n);
    let mut xs: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();
    let mut zs: Vec<Vec<u32>> = (0..n).map(|_| Vec::new()).collect();
    let mut scratch: Vec<u32> = Vec::new();
    for (j, &(basis, w)) in reads.iter().enumerate() {
        let t = rec_targets.row(j);
        if t.is_empty() {
            continue;
        }
        let w = w as usize;
        if basis != PauliBasis::X {
            xor_set(&mut zs[w], t, &mut scratch);
        }
        if basis != PauliBasis::Z {
            xor_set(&mut xs[w], t, &mut scratch);
        }
    }
    let mut acc = LineAcc::new();
    let mut ax_xb = vec![NONE; a_all];
    let mut img_arena: Vec<u32> = Vec::new();
    let mut img_range: Vec<(u32, u32)> = vec![(0, 0); a_all];
    // Exact Z4 determinism form: per gauge bit g the targets t with nonzero linear coefficient
    // `l_g(t) mod 4`, and the set of nonzero pair coefficients `q_{g g'}(t) mod 2`.
    // The linear part is exact (`lin[(g, t)]`, candidates per gauge bit for enumeration); the
    // pair part is verified by 256 random quadratic-form evaluations per target
    // (`sum_terms C(|K_v cap x|, 2)`), failing to detect a nonzero form with prob <= (3/4)^256.
    let n_gauge_all = loc_newg.iter().filter(|&&g| g != NONE).count();
    let mut lin: FastMap<u64, u8> = FastMap::default();
    let mut lin_cand: Vec<Vec<u32>> = (0..n_gauge_all).map(|_| Vec::new()).collect();
    let mut qacc: Vec<[u64; 4]> = vec![[0u64; 4]; d + o];
    let mut obs_phase_nc: Vec<i32> = if want_pullbacks { vec![0i32; o] } else { Vec::new() };
    // Virtual targets: gauge generators G_g whose Pauli part `G^z` must combine with a
    // skeleton-random target into a skeleton stabilizer (ids `d + o + index`).
    let real_n = (d + o) as u32;
    let mut virt_targets: Vec<Vec<u32>> = Vec::new();
    // Trace: (noise index, instance, alternative index within instance, line slot).
    const TR_TRIVIAL: u32 = NONE;
    let mut trace_raw: Vec<(u32, u32, u32, u32)> = Vec::new();
    {
        let mut ap = anchors.len();
        let mut loc_ptr = loc_b.len();
        let mut kv: Vec<u32> = Vec::new();
        let mut kt: Vec<u32> = Vec::new();
        let mut iv: Vec<u32> = Vec::new();
        // Per-instance scratch.
        let mut bflips: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut mflips: Vec<u32> = Vec::new();
        let mut mf: Vec<u32> = Vec::new();
        let mut mb: Vec<u32> = Vec::new();
        let salt_t = 0x54u64;
        let salt_f = 0x46u64;
        let salt_b = 0x42u64;
        for i in (0..n_ops).rev() {
            let op = ops[i];
            let (a, b) = (op.q[0] as usize, op.q[1] as usize);
            match op.k {
                K_H => {
                    std::mem::swap(&mut xs[a], &mut zs[a]);
                    bframe.swap_h(a);
                }
                K_S | K_SDG => {
                    xor_cross(&mut zs, a, &xs, a, &mut scratch);
                    if oflag[i] & 1 != 0 {
                        bframe.add(2 * a + 1, 2 * a);
                    }
                }
                K_CX => {
                    // X_c -> X_c X_t ; Z_t -> Z_c Z_t.
                    xor_wire(&mut zs, a, b, &mut scratch);
                    xor_wire(&mut xs, b, a, &mut scratch);
                    stats.sum_set += (zs[a].len() + xs[b].len()) as u64;
                    stats.max_set = stats.max_set.max(zs[a].len()).max(xs[b].len());
                    if oflag[i] & 1 != 0 {
                        bframe.add(2 * b, 2 * a);
                    }
                    if oflag[i] & 2 != 0 {
                        bframe.add(2 * a + 1, 2 * b + 1);
                    }
                }
                K_CZ => {
                    xor_cross(&mut zs, a, &xs, b, &mut scratch);
                    xor_cross(&mut zs, b, &xs, a, &mut scratch);
                    if oflag[i] & 1 != 0 {
                        bframe.add(2 * a + 1, 2 * b);
                    }
                    if oflag[i] & 2 != 0 {
                        bframe.add(2 * b + 1, 2 * a);
                    }
                }
                K_X | K_Y | K_Z => {}
                K_NOISE => {
                    let li = a;
                    let nd = noises[li];
                    chan.describe(nd, opts.handles, opts.approximate_disjoint_errors, i)?;
                    let base = nq_off[li] as usize;
                    let step = li_step[li];
                    let side = (step > tc_step) as u8;
                    let mut seq = 0i32;
                    let mut bsrc_v: [Vec<u32>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
                    let mut live_slots: Vec<usize> = Vec::new();
                    for inst in 0..chan.inst_bv.len() {
                        let [b_lo, b_hi] = chan.inst_bv[inst];
                        let nb = (b_hi - b_lo) as usize;
                        let mut gbv_of = [0usize; 4];
                        let mut sfp = [0u128; 4];
                        for j in 0..nb {
                            let gbv = bv0[li] as usize + b_lo as usize + j;
                            gbv_of[j] = gbv;
                            let bvj = b_lo as usize + j;
                            let fl = &mut bflips[j];
                            fl.clear();
                            bsrc_v[j].clear();
                            live_slots.clear();
                            for &(qpos, xz) in &chan.comp[chan.bv_off[bvj] as usize..chan.bv_off[bvj + 1] as usize] {
                                let w = nd.qubits[qpos as usize];
                                if xz & 1 != 0 {
                                    xor_set(fl, &zs[w], &mut scratch);
                                }
                                if xz & 2 != 0 {
                                    xor_set(fl, &xs[w], &mut scratch);
                                }
                                let need = nflag[base + qpos as usize] & xz;
                                if need & 1 != 0 {
                                    live_slots.push(2 * w);
                                }
                                if need & 2 != 0 {
                                    live_slots.push(2 * w + 1);
                                }
                            }
                            if live_slots.len() == 1 {
                                bsrc_v[j].push(bframe.noise(live_slots[0]));
                            } else if live_slots.len() > 1 {
                                bsrc_v[j].push(bframe.noise_multi(&live_slots));
                            }
                            if !virt_targets.is_empty() {
                                let cut = fl.partition_point(|&t| t < real_n);
                                fl.truncate(cut);
                            }
                            let mut s = 0u128;
                            for &t in fl.iter() {
                                s ^= fp128(salt_t, t as u64);
                            }
                            for &fn_id in bv_fsrc.row(gbv) {
                                s ^= fp128(salt_f, fn_id as u64);
                            }
                            for &bn_id in &bsrc_v[j] {
                                s ^= fp128(salt_b, bn_id as u64);
                            }
                            sfp[j] = s;
                        }
                        let tk0 = (step, li as i32);
                        let mut emit = |pm: usize,
                                        ind: &[usize],
                                        p: f64,
                                        acc: &mut LineAcc,
                                        seq: &mut i32,
                                        ext: u32,
                                        stats: &mut CompileV3Stats|
                         -> u32 {
                            mflips.clear();
                            mf.clear();
                            mb.clear();
                            for (c, &j) in ind.iter().enumerate() {
                                if pm & (1 << c) != 0 {
                                    xor_set(&mut mflips, &bflips[j], &mut scratch);
                                    mf.extend_from_slice(bv_fsrc.row(gbv_of[j]));
                                    mb.extend_from_slice(&bsrc_v[j]);
                                }
                            }
                            xor_reduce(&mut mf);
                            xor_reduce(&mut mb);
                            let tk = (tk0.0, tk0.1, *seq);
                            *seq += 1;
                            if ext != NONE {
                                return acc.add_input(side, &mflips, &mf, &mb, tk, ext);
                            }
                            stats.mechanisms += 1;
                            if mflips.is_empty() && mf.is_empty() && mb.is_empty() {
                                stats.absorbed_faults += 1;
                                stats.absorbed_mass += p;
                                return TR_TRIVIAL;
                            }
                            acc.add(side, &mflips, &mf, &mb, p, tk)
                        };
                        let [a_lo, a_hi] = chan.inst_alt[inst];
                        let alts = &chan.alt[a_lo as usize..a_hi as usize];
                        if chan.inst_handle[inst] {
                            let ext = handle0[li] + chan.inst_slot[inst];
                            let slot = emit(1, &[0], 0.0, &mut acc, &mut seq, ext, &mut stats);
                            if opts.trace {
                                trace_raw.push((li as u32, inst as u32, 0, slot));
                            }
                            continue;
                        }
                        // Projected signature group: independent basis vectors.
                        let mut ind = [0usize; 4];
                        let mut ni = 0usize;
                        let mut proj = [0usize; 4];
                        for j in 0..nb {
                            let mut found = None;
                            for c in 0..(1usize << ni) {
                                let mut x = 0u128;
                                for (t, &jj) in ind.iter().enumerate().take(ni) {
                                    if c & (1 << t) != 0 {
                                        x ^= sfp[jj];
                                    }
                                }
                                if x == sfp[j] {
                                    found = Some(c);
                                    break;
                                }
                            }
                            match found {
                                Some(c) => proj[j] = c,
                                None => {
                                    proj[j] = 1 << ni;
                                    ind[ni] = j;
                                    ni += 1;
                                }
                            }
                        }
                        let g = 1usize << ni;
                        let mut q = [0f64; 16];
                        let mut alt_pm = [0usize; 15];
                        let mut identity_mass = 0.0f64;
                        for (ai, &(mask, p, _)) in alts.iter().enumerate() {
                            let mut pm = 0usize;
                            for j in 0..nb {
                                if mask & (1 << j) != 0 {
                                    pm ^= proj[j];
                                }
                            }
                            alt_pm[ai] = pm;
                            if pm == 0 {
                                identity_mass += p;
                            } else {
                                q[pm] += p;
                            }
                        }
                        if identity_mass > 0.0 {
                            stats.absorbed_faults += 1;
                            stats.absorbed_mass += identity_mass;
                        }
                        let mut mech_slot = [TR_TRIVIAL; 16];
                        let mut mech_ok = [false; 16];
                        if alts.len() == 1 {
                            let pm = alt_pm[0];
                            if pm != 0 {
                                mech_slot[pm] = emit(pm, &ind[..ni], q[pm], &mut acc, &mut seq, NONE, &mut stats);
                                mech_ok[pm] = true;
                            }
                        } else if g > 1 {
                            // lambda_chi = sum_e P(e) chi(e); a_s = -(2/G) sum_chi chi(s) ln lambda_chi.
                            let mut lam = [0f64; 16];
                            let mut tot = 0.0;
                            for s in 1..g {
                                lam[s] = q[s];
                                tot += q[s];
                            }
                            lam[0] = 1.0 - tot;
                            wht(&mut lam[..g]);
                            let mut status = 0u8;
                            for l in lam.iter_mut().take(g) {
                                if !(*l > 0.0) {
                                    status = 1;
                                    break;
                                }
                                *l = l.ln();
                            }
                            let mut qm = [0f64; 16];
                            if status == 0 {
                                wht(&mut lam[..g]);
                                for s in 1..g {
                                    let a_s = -(2.0 / g as f64) * lam[s];
                                    if a_s > 1e-12 {
                                        status = 2;
                                        break;
                                    }
                                    qm[s] = if a_s > -1e-15 { 0.0 } else { 0.5 * (1.0 - a_s.exp()) };
                                }
                            }
                            if status != 0 {
                                let approx = opts.approximate_disjoint_errors;
                                if !(approx > 0.0) {
                                    let msg = if status == 1 {
                                        format!(
                                            "{} at deferred stream index {i}: over-mixing categorical channel; not exactly DEM-convertible",
                                            nd.channel.name()
                                        )
                                    } else {
                                        format!(
                                            "Encountered {} at deferred stream index {i}: channel is not a product of independent mechanisms; \
                                             requires `approximate_disjoint_errors`",
                                            nd.channel.name()
                                        )
                                    };
                                    return Err(XtimError::compile(msg));
                                }
                                for &(_, p, _) in alts {
                                    if p > approx {
                                        return Err(XtimError::compile(format!(
                                            "{} at deferred stream index {i}: probability argument ({p}) exceeds approximate_disjoint_errors ({approx})",
                                            nd.channel.name()
                                        )));
                                    }
                                }
                                qm[..g].copy_from_slice(&q[..g]);
                            }
                            for s in 1..g {
                                if qm[s] > 0.0 {
                                    mech_slot[s] = emit(s, &ind[..ni], qm[s], &mut acc, &mut seq, NONE, &mut stats);
                                    mech_ok[s] = true;
                                }
                            }
                        }
                        if opts.trace {
                            for (ai, &pm) in alt_pm.iter().enumerate().take(alts.len()) {
                                let slot = if pm == 0 {
                                    TR_TRIVIAL
                                } else if mech_ok[pm] {
                                    mech_slot[pm]
                                } else {
                                    return Err(XtimError::Internal(format!(
                                        "fault provenance: a {} fault at deferred stream index {i} is not a \
                                         single emitted mechanism",
                                        nd.channel.name()
                                    )));
                                };
                                trace_raw.push((li as u32, inst as u32, ai as u32, slot));
                            }
                        }
                    }
                }
                _ => {
                    // Non-Clifford gate: determinism form, axis images, backward anchors.
                    let ar = op_arity(op.k);
                    let q = &op.q[..ar];
                    loc_ptr -= ar;
                    let nv = 1usize << ar;
                    for v in 1..nv {
                        kv.clear();
                        iv.clear();
                        let mut bsg = 0u8;
                        let mut vv = v;
                        while vv != 0 {
                            let j = vv.trailing_zeros() as usize;
                            vv &= vv - 1;
                            kt.clear();
                            xor_sorted_into(&kv, loc_k.row(loc_ptr + j), &mut kt);
                            std::mem::swap(&mut kv, &mut kt);
                            xor_set(&mut iv, &xs[q[j] as usize], &mut scratch);
                            bsg ^= loc_b[loc_ptr + j];
                        }
                        if !virt_targets.is_empty() {
                            let cut = iv.partition_point(|&t| t < real_n);
                            iv.truncate(cut);
                        }
                        if want_pullbacks && !iv.is_empty() {
                            let delta = (coef(op.k, v) as i32) * if bsg != 0 { -1 } else { 1 };
                            for &t in &iv {
                                if t as usize >= d {
                                    obs_phase_nc[t as usize - d] -= delta;
                                }
                            }
                        }
                        if kv.is_empty() || iv.is_empty() {
                            continue;
                        }
                        let nn: u8 = if (coef(op.k, v) > 0) ^ (bsg != 0) { 3 } else { 1 };
                        let (mut lo, mut hi) = ([0u64; 4], [0u64; 4]);
                        for &g in kv.iter() {
                            for &t in &iv {
                                let key = ((g as u64) << 32) | t as u64;
                                match lin.entry(key) {
                                    std::collections::hash_map::Entry::Occupied(mut e) => {
                                        let nv2 = (*e.get() + nn) & 3;
                                        if nv2 == 0 {
                                            e.remove();
                                        } else {
                                            *e.get_mut() = nv2;
                                        }
                                    }
                                    std::collections::hash_map::Entry::Vacant(e) => {
                                        e.insert(nn);
                                        lin_cand[g as usize].push(t);
                                    }
                                }
                            }
                            let h0 = fp128(0x51, g as u64);
                            let h1 = fp128(0x52, g as u64);
                            let hw = [h0 as u64, (h0 >> 64) as u64, h1 as u64, (h1 >> 64) as u64];
                            for w in 0..4 {
                                let carry = lo[w] & hw[w];
                                lo[w] ^= hw[w];
                                hi[w] ^= carry;
                            }
                        }
                        for &t in &iv {
                            let qa = &mut qacc[t as usize];
                            for w in 0..4 {
                                qa[w] ^= hi[w];
                            }
                        }
                    }
                    // Gauge dimensions opened here are final now (this is their earliest use).
                    for j in 0..ar {
                        let g = loc_newg[loc_ptr + j];
                        if g == NONE {
                            continue;
                        }
                        let cand = std::mem::take(&mut lin_cand[g as usize]);
                        if cand.is_empty() {
                            continue;
                        }
                        let mut ts: Vec<u32> = Vec::new();
                        for &t in &cand {
                            if let Some(val) = lin.remove(&(((g as u64) << 32) | t as u64)) {
                                if val & 1 != 0 {
                                    let kind = if (t as usize) < d { "detector" } else { "observable" };
                                    return Err(XtimError::compile(format!(
                                        "non-deterministic {kind} {} (noiseless parity expectation is not +-1 \
                                         under the non-Clifford gates); not DEM-expressible",
                                        target_label(t, d)
                                    )));
                                }
                                ts.push(t);
                            }
                        }
                        if !ts.is_empty() {
                            ts.sort_unstable();
                            let vid = real_n + virt_targets.len() as u32;
                            virt_targets.push(ts);
                            zs[q[j] as usize].push(vid);
                        }
                    }
                    while ap > 0 && anchors[ap - 1].0 == i as u32 {
                        ap -= 1;
                        let ax = anchors[ap].1 as usize;
                        iv.clear();
                        let mut node = NONE;
                        for &w in &anchor_w[ax] {
                            if w != NONE {
                                xor_set(&mut iv, &xs[w as usize], &mut scratch);
                                let bn = bframe.read(2 * w as usize);
                                node = bframe.net.xor(node, bn);
                            }
                        }
                        if !virt_targets.is_empty() {
                            let cut = iv.partition_point(|&t| t < real_n);
                            iv.truncate(cut);
                        }
                        img_range[ax] = (img_arena.len() as u32, iv.len() as u32);
                        img_arena.extend_from_slice(&iv);
                        ax_xb[ax] = node;
                    }
                }
            }
            // Release the sensitivity sets of a wire once its first gate has been undone and no
            // earlier noise can touch it is not known here; sets are small, keep them.
        }
    }
    // Determinism at the |0> preparation: each target times its gauge Pauli part `G^z` must be
    // a skeleton stabilizer (no X support on any |0> wire).
    {
        let mut sres: Vec<u32> = Vec::new();
        for w in 0..n {
            if xs[w].is_empty() {
                continue;
            }
            let cut = xs[w].partition_point(|&t| t < real_n);
            sres.clear();
            sres.extend_from_slice(&xs[w][..cut]);
            for &vid in &xs[w][cut..] {
                xor_set(&mut sres, &virt_targets[(vid - real_n) as usize], &mut scratch);
            }
            if let Some(&t) = sres.first() {
                let kind = if (t as usize) < d { "detector" } else { "observable" };
                return Err(XtimError::compile(format!(
                    "non-deterministic {kind} {} (its parity anticommutes with the |0> preparation of a wire); \
                     not DEM-expressible",
                    target_label(t, d)
                )));
            }
        }
    }
    if let Some(t) = lin
        .keys()
        .map(|k| *k as u32)
        .chain((0..(d + o) as u32).filter(|&t| qacc[t as usize] != [0u64; 4]))
        .min()
    {
        let kind = if (t as usize) < d { "detector" } else { "observable" };
        return Err(XtimError::compile(format!(
            "non-deterministic {kind} {} (noiseless parity expectation is not +-1 under the \
             non-Clifford gates); not DEM-expressible",
            target_label(t, d)
        )));
    }
    drop(xs);
    drop(zs);
    drop(lin);
    drop(qacc);
    drop(lin_cand);
    drop(loc_k);
    drop(loc_b);
    drop(loc_newg);
    drop(virt_targets);
    let bnet = bframe.net;
    let saved_ops = if want_pullbacks { std::mem::take(&mut ops) } else { Vec::new() };
    drop(ops);
    drop(oflag);
    drop(nflag);

    lap(4, &mut pass_s);
    // Readout flips.
    let li_total = n_noise as i32;
    let mut readout_slot: Vec<(u32, u32)> = Vec::new();
    for (j, &p) in readout_flips.iter().enumerate() {
        if !(p > 0.0) {
            continue;
        }
        let t = rec_targets.row(j);
        stats.mechanisms += 1;
        let slot = if t.is_empty() {
            stats.absorbed_faults += 1;
            stats.absorbed_mass += p;
            TR_TRIVIAL
        } else {
            let side = (rec_step[j] > tc_step) as u8;
            acc.add(side, t, &[], &[], p, (rec_step[j], li_total + j as i32, 0))
        };
        if opts.trace {
            readout_slot.push((j as u32, slot));
        }
    }

    // ---- P5: assemble -------------------------------------------------------------------------
    stats.b_nodes_built = bnet.def.len();
    let (b_node, b_tog, b_def) = bnet.finalize(ax_xb.iter().copied());
    drop(bnet);
    // Rename backward toggles (dead sources vanish, peephole-merged ones may cancel) and re-merge.
    let slot_fwd: Vec<u32> = {
        let mut acc2 = LineAcc::new();
        let mut lb2: Vec<u32> = Vec::new();
        let mut fwd: Vec<u32> = Vec::with_capacity(acc.p.len());
        for s in 0..acc.p.len() {
            lb2.clear();
            for &x in acc.lb.row(s) {
                lb2.extend_from_slice(b_tog.row(x as usize));
            }
            xor_reduce(&mut lb2);
            let ns = if acc.ext[s] != NONE {
                acc2.add_input(acc.side[s], acc.flip.row(s), acc.lf.row(s), &lb2, acc.tk[s], acc.ext[s])
            } else if acc.flip.row(s).is_empty() && acc.lf.row(s).is_empty() && lb2.is_empty() {
                stats.absorbed_faults += 1;
                stats.absorbed_mass += acc.p[s];
                NONE
            } else {
                acc2.add(acc.side[s], acc.flip.row(s), acc.lf.row(s), &lb2, acc.p[s], acc.tk[s])
            };
            fwd.push(ns);
        }
        acc = acc2;
        fwd
    };
    drop(b_tog);
    // Lines in chronological order.
    let m_lines = acc.p.len();
    let mut order: Vec<u32> = (0..m_lines as u32).collect();
    order.sort_unstable_by_key(|&i| acc.tk[i as usize]);
    let mut line_of_slot = vec![NONE; m_lines];
    let mut model = FactoredXdem { d, o, rtc, nf: f_def.len(), nb: b_def.len(), ..Default::default() };
    model.f_def = f_def;
    model.b_def = b_def;
    model.line_p = Vec::with_capacity(m_lines);
    model.line_ext = Vec::with_capacity(m_lines);
    model.l_flip = Csr::with_capacity(m_lines, acc.flip.nnz());
    model.l_f = Csr::with_capacity(m_lines, acc.lf.nnz());
    model.l_b = Csr::with_capacity(m_lines, acc.lb.nnz());
    let mut tc = 0usize;
    let mut seen_post = false;
    for (new, &slot) in order.iter().enumerate() {
        let s = slot as usize;
        line_of_slot[s] = new as u32;
        if acc.side[s] == 0 {
            if seen_post {
                return Err(XtimError::Internal(
                    "xdem3: chronological order does not respect the line cut".into(),
                ));
            }
            tc += 1;
        } else {
            seen_post = true;
        }
        model.line_p.push(acc.p[s]);
        model.line_ext.push(acc.ext[s]);
        model.l_flip.push_row(acc.flip.row(s));
        model.l_f.push_row(acc.lf.row(s));
        model.l_b.push_row(acc.lb.row(s));
    }
    model.tc = tc;
    drop(acc);
    // Axes: keep used ones, compact gauge / hidden ids.
    let mut ax_new = vec![NONE; a_all];
    let mut g_used: Vec<u32> = Vec::new();
    let mut h_used: Vec<u32> = Vec::new();
    for a in 0..a_all {
        if used[a] && ax_par[a][0] == NONE {
            for &s in ax_tag.row(a) {
                if sym_kind(s) == SYM_GAUGE {
                    g_used.push(sym_id(s));
                } else {
                    h_used.push(sym_id(s));
                }
            }
        }
    }
    g_used.sort_unstable();
    g_used.dedup();
    h_used.sort_unstable();
    h_used.dedup();
    model.r = g_used.len();
    model.m = h_used.len();
    let mut next = 0u32;
    for a in 0..a_all {
        if used[a] {
            ax_new[a] = next;
            next += 1;
        }
    }
    for a in 0..a_all {
        if !used[a] {
            continue;
        }
        if ax_par[a][0] != NONE {
            let mut par = ax_par[a];
            for p in par.iter_mut() {
                if *p != NONE {
                    *p = ax_new[*p as usize];
                }
            }
            model.ax_par.push(par);
            model.ax_sign.push(0);
            model.ax_xf.push(NONE);
            model.ax_xb.push(NONE);
            model.ax_img.close_row();
            model.ax_g.close_row();
            model.ax_h.close_row();
        } else {
            model.ax_par.push([NONE; 3]);
            model.ax_sign.push(ax_b[a]);
            model.ax_xf.push(ax_xf[a]);
            model.ax_xb.push(if ax_xb[a] == NONE { NONE } else { b_node[ax_xb[a] as usize] });
            let (st, len) = img_range[a];
            model.ax_img.push_row(&img_arena[st as usize..(st + len) as usize]);
            for &s in ax_tag.row(a) {
                if sym_kind(s) == SYM_GAUGE {
                    model.ax_g.idx.push(g_used.binary_search(&sym_id(s)).unwrap() as u32);
                }
            }
            model.ax_g.close_row();
            for &s in ax_tag.row(a) {
                if sym_kind(s) != SYM_GAUGE {
                    model.ax_h.idx.push(h_used.binary_search(&sym_id(s)).unwrap() as u32);
                }
            }
            model.ax_h.close_row();
        }
    }
    for g in &mut gates {
        for v in 1..8 {
            let a = g.ax[v];
            if a != NONE {
                let na = ax_new[a as usize];
                g.ax[v] = na;
                if na == NONE {
                    g.neg[v] = false;
                }
            }
        }
    }
    // Rots: early then late, each sorted by (control, axis).
    crot.sort_by_key(|r| (r.3, r.0, ax_new[r.1 as usize]));
    for r in &crot {
        model.rot_ctrl.push(r.0);
        model.rot_axis.push(ax_new[r.1 as usize]);
        model.rot_neg.push(r.2 as u8);
    }

    // Trace.
    let mut trace: Vec<TracedFaultV3> = Vec::new();
    if opts.trace {
        let map_line = |slot: u32| -> Option<u32> {
            if slot == TR_TRIVIAL {
                return None;
            }
            let slot = slot_fwd[slot as usize];
            if slot == NONE {
                None
            } else {
                Some(line_of_slot[slot as usize])
            }
        };
        // Stream order: re-describe each noise instruction (trace_raw was filled backward).
        trace_raw.sort_unstable();
        let mut p = 0usize;
        for (li, nd) in noises.iter().enumerate() {
            chan.describe(nd, opts.handles, opts.approximate_disjoint_errors, 0)?;
            while p < trace_raw.len() && trace_raw[p].0 as usize == li {
                let (_, inst, ai, slot) = trace_raw[p];
                p += 1;
                let inst = inst as usize;
                let site = match nd.origin {
                    InstrOrigin::ReadoutFold => FaultSite::Readout { record: nd.origin_index as usize },
                    _ => FaultSite::Noise {
                        site: nd.origin_index as usize,
                        slot: chan.inst_slot[inst] as usize,
                    },
                };
                let mut pauli: Vec<(usize, PauliBasis)> = Vec::new();
                if nd.origin == InstrOrigin::UserSite {
                    let uq = &site_qubits[nd.origin_index as usize];
                    if nd.channel == NoiseChannel::Correlated {
                        let t = chan.inst_term[inst] as usize;
                        let nq = nd.qubits.len();
                        for qi in 0..nq {
                            let c = nd.corr[t * nq + qi];
                            if c != 0 {
                                pauli.push((uq[qi], xz_basis(code_xz(c))));
                            }
                        }
                    } else {
                        let (_, _, m4) = chan.alt[chan.inst_alt[inst][0] as usize + ai as usize];
                        let bvj = chan.inst_bv[inst][0] as usize;
                        // Positions of the instance's qubits.
                        let two = matches!(nd.channel, NoiseChannel::Depolarize2 | NoiseChannel::PauliChannel2);
                        let q0 = if two { 2 * chan.inst_slot[inst] as usize } else { chan.inst_slot[inst] as usize };
                        let _ = bvj;
                        if m4 & 3 != 0 {
                            pauli.push((uq[q0], xz_basis(m4 & 3)));
                        }
                        if m4 >> 2 != 0 {
                            pauli.push((uq[q0 + 1], xz_basis(m4 >> 2)));
                        }
                    }
                }
                trace.push(TracedFaultV3 {
                    site,
                    pauli,
                    line: map_line(slot),
                    is_handle: chan.inst_handle[inst],
                });
            }
        }
        for &(j, slot) in &readout_slot {
            trace.push(TracedFaultV3 {
                site: FaultSite::Readout { record: j as usize },
                pauli: Vec::new(),
                line: map_line(slot),
                is_handle: false,
            });
        }
    }
    let pullbacks = if want_pullbacks {
        // Forward sparse inverse Clifford frame `(bx[q] = U^dag X_q U, bz[q] = U^dag Z_q U)`.
        let mut bx: Vec<SparseSignedPauli> = (0..n).map(|q| SparseSignedPauli::single_x(q as u32)).collect();
        let mut bz: Vec<SparseSignedPauli> = (0..n).map(|q| SparseSignedPauli::single_z(q as u32)).collect();
        let mut prim_events: Vec<(u32, u32)> = Vec::new();
        for a in 0..a_all {
            if used[a] && ax_par[a][0] == NONE {
                prim_events.push((saved_anchor_op[a], a as u32));
            }
        }
        prim_events.sort_unstable();
        let mut gauge_p: Vec<SparseSignedPauli> = Vec::with_capacity(gauge_open.len());
        let mut prim_pull: Vec<SparseSignedPauli> = vec![SparseSignedPauli::identity(); a_all];
        let (mut gp, mut pp) = (0usize, 0usize);
        for i in 0..n_ops {
            let iu = i as u32;
            while gp < gauge_open.len() && gauge_open[gp].0 == iu {
                gauge_p.push(bz[gauge_open[gp].1 as usize].clone());
                gp += 1;
            }
            while pp < prim_events.len() && prim_events[pp].0 == iu {
                let a = prim_events[pp].1 as usize;
                let mut acc_p = SparseSignedPauli::identity();
                for &w in &anchor_w[a] {
                    if w != NONE {
                        acc_p.mul_assign(&bz[w as usize]);
                    }
                }
                prim_pull[a] = acc_p;
                pp += 1;
            }
            let op = saved_ops[i];
            let (a, b) = (op.q[0] as usize, op.q[1] as usize);
            match op.k {
                K_H => std::mem::swap(&mut bx[a], &mut bz[a]),
                K_S => {
                    let z = bz[a].clone();
                    bx[a].mul_assign(&z);
                    bx[a].phase = (bx[a].phase + 3) & 3;
                }
                K_SDG => {
                    let z = bz[a].clone();
                    bx[a].mul_assign(&z);
                    bx[a].phase = (bx[a].phase + 1) & 3;
                }
                K_X => bz[a].phase ^= 2,
                K_Z => bx[a].phase ^= 2,
                K_Y => {
                    bx[a].phase ^= 2;
                    bz[a].phase ^= 2;
                }
                K_CX => {
                    let xt = bx[b].clone();
                    bx[a].mul_assign(&xt);
                    let zc = bz[a].clone();
                    bz[b].mul_assign(&zc);
                }
                K_CZ => {
                    let zb = bz[b].clone();
                    let za = bz[a].clone();
                    bx[a].mul_assign(&zb);
                    bx[b].mul_assign(&za);
                }
                _ => {}
            }
        }
        let na = model.num_axes();
        let mut axis_pullbacks: Vec<SparseSignedPauli> = vec![SparseSignedPauli::identity(); na];
        for a in 0..a_all {
            if !used[a] {
                continue;
            }
            let an = ax_new[a] as usize;
            if ax_par[a][0] == NONE {
                axis_pullbacks[an] = std::mem::take(&mut prim_pull[a]);
            } else {
                let mut acc_p = SparseSignedPauli::identity();
                for &p in &model.ax_par[an] {
                    if p != NONE {
                        let par_p = axis_pullbacks[p as usize].clone();
                        acc_p.mul_assign(&par_p);
                    }
                }
                axis_pullbacks[an] = acc_p;
            }
        }
        let mut gech: std::collections::BTreeMap<u32, SparseSignedPauli> = std::collections::BTreeMap::new();
        for mut gp_i in gauge_p {
            while let Some(&piv) = gp_i.x.first() {
                if let Some(row) = gech.get(&piv) {
                    gp_i.mul_assign(row);
                } else {
                    gech.insert(piv, gp_i);
                    break;
                }
            }
        }
        let mut obs_recs: Vec<Vec<u32>> = vec![Vec::new(); o];
        for j in 0..n_rec {
            for &t in rec_targets.row(j) {
                if t as usize >= d {
                    obs_recs[t as usize - d].push(j as u32);
                }
            }
        }
        let mut obs_expectations = Vec::with_capacity(o);
        for oi in 0..o {
            let mut obs_p = SparseSignedPauli::identity();
            for &j in &obs_recs[oi] {
                let (basis, q) = reads[j as usize];
                let qu = q as usize;
                match basis {
                    PauliBasis::Z => obs_p.mul_assign(&bz[qu]),
                    PauliBasis::X => obs_p.mul_assign(&bx[qu]),
                    PauliBasis::Y => {
                        let mut y = bx[qu].clone();
                        y.mul_assign(&bz[qu]);
                        y.phase = (y.phase + 1) & 3;
                        obs_p.mul_assign(&y);
                    }
                }
            }
            while let Some(&piv) = obs_p.x.first() {
                if let Some(row) = gech.get(&piv) {
                    obs_p.mul_assign(row);
                } else {
                    break;
                }
            }
            let exp = if !obs_p.x.is_empty() {
                0.0
            } else {
                let ph8 = (2 * (obs_p.phase as i32 & 3) + obs_phase_nc[oi]).rem_euclid(8);
                if ph8 == 0 {
                    1.0
                } else if ph8 == 4 {
                    -1.0
                } else {
                    0.0
                }
            };
            obs_expectations.push(exp);
        }
        Some(PullbacksV3 { axis_pullbacks, obs_expectations })
    } else {
        None
    };

    lap(5, &mut pass_s);
    stats.pass_s = pass_s;
    let pure_ccz = !has_non_ccz && used.iter().all(|&u| u);
    Ok((CompiledV3 { model, stats, trace, num_handles, gates, pure_ccz }, pullbacks))
}

/// In-place Walsh-Hadamard transform (unnormalised).
fn wht(a: &mut [f64]) {
    let n = a.len();
    let mut h = 1;
    while h < n {
        let mut i = 0;
        while i < n {
            for j in i..i + h {
                let (x, y) = (a[j], a[j + h]);
                a[j] = x + y;
                a[j + h] = x - y;
            }
            i += 2 * h;
        }
        h *= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn option_a_matches_cz_residue() {
        let t = option_a_table();
        // h = wire 0: CZ on wires 1, 2 = exp(i pi/4 (-Z1 - Z2 + Z1 Z2)).
        assert_eq!((t[1][2], t[1][4], t[1][6]), (-1, -1, 1));
        assert_eq!((t[2][1], t[2][4], t[2][5]), (-1, -1, 1));
        // h = 111: all three pair terms negative.
        assert_eq!((t[7][3], t[7][5], t[7][6]), (-1, -1, -1));
    }
}
