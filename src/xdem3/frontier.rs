//! Live-slot frontier stabilizer tracker: the single signed sparse eliminator of the `xdem 3`
//! compiler (spec §3.4, steps 3-4).
//!
//! It maintains, in the *current* frame and over *live* wires only, a fully reduced basis of
//! `G_live = { g in W + T : g acts trivially on every dead wire }` where `W` is the group of
//! all non-Clifford location axes seen so far and `T` the skeleton stabilizers commuting with
//! all of `W`. Every row is a signed Hermitian Pauli together with a *tag*: the exact
//! factorisation of that Pauli as a product of named commuting symbols
//!
//! * gauge symbol `g`  : the location `+Z_q` that opened gauge dimension `g`,
//! * hidden symbol `h` : a `+1` stabilizer of the skeleton state inside `W`,
//! * free symbol `f`   : a not-yet-named birth stabilizer `+Z_w`.
//!
//! A location `Z_q` is in `W + Sk` iff it is in `G_live`; its tag then *is* its exact sparse
//! `(K, H)` coordinate and the row sign its `b`. Rows never mention dead wires, so the work is
//! proportional to the live frontier, never to `n * A` or `A * r`.
//!
//! Reduced form invariant: each row owns one pivot coordinate (`2*wire` = x-bit, `2*wire+1` =
//! z-bit) that no other row has set. Membership of a weight-one Pauli is then a single lookup.

use super::NONE;
use crate::error::{Result, XtimError};

pub const SYM_GAUGE: u32 = 0;
pub const SYM_HIDDEN: u32 = 1;
pub const SYM_FREE: u32 = 2;

#[inline(always)]
pub fn sym(kind: u32, id: u32) -> u32 {
    (id << 2) | kind
}
#[inline(always)]
pub fn sym_kind(s: u32) -> u32 {
    s & 3
}
#[inline(always)]
pub fn sym_id(s: u32) -> u32 {
    s >> 2
}

#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic 128-bit fingerprint of `(salt, x)`.
#[inline(always)]
pub fn fp128(salt: u64, x: u64) -> u128 {
    let a = mix64(x ^ salt.rotate_left(17) ^ 0xA076_1D64_78BD_642F);
    let b = mix64(a ^ x.wrapping_mul(0xE703_7ED1_A0B4_28DB) ^ salt);
    ((a as u128) << 64) | b as u128
}

const SALT_SYM: u64 = 0x53_594D;

#[inline(always)]
pub fn sym_fp(s: u32) -> u128 {
    fp128(SALT_SYM, s as u64)
}

#[derive(Default)]
struct Row {
    /// Sorted `(wire << 2) | letter`, letter bit0 = x, bit1 = z.
    ent: Vec<u32>,
    /// Sorted symbols.
    tag: Vec<u32>,
    tfp: u128,
    sgn: bool,
    piv: u32,
    alive: bool,
}

pub struct Frontier {
    rows: Vec<Row>,
    free_rows: Vec<u32>,
    /// wire -> rows touching it (unordered).
    col: Vec<Vec<u32>>,
    /// coordinate -> pivot row.
    piv_row: Vec<u32>,
    pub n_gauge: u32,
    pub n_hidden: u32,
    n_free: u32,
    scratch: Vec<u32>,
    scratch2: Vec<u32>,
    list: Vec<u32>,
    /// Statistics.
    pub muls: u64,
    pub peak_rows: usize,
    alive_rows: usize,
}

/// Phase exponent `k` of `sigma(a) * sigma(b) = i^k sigma(a ^ b)` for letters `bit0 = x`,
/// `bit1 = z` (`3 = Y` Hermitian).
#[inline(always)]
fn letter_phase(a: u32, b: u32) -> u32 {
    // index a*4+b; X=1, Z=2, Y=3. X*Y=iZ, Y*Z=iX, Z*X=iY.
    const T: [u8; 16] = [
        0, 0, 0, 0, // I*
        0, 0, 3, 1, // X*I, X*X, X*Z=-iY, X*Y=iZ
        0, 1, 0, 3, // Z*I, Z*X=iY, Z*Z, Z*Y=-iX
        0, 3, 1, 0, // Y*I, Y*X=-iZ, Y*Z=iX, Y*Y
    ];
    T[(a * 4 + b) as usize] as u32
}

impl Frontier {
    pub fn new(n_wires: usize) -> Self {
        Frontier {
            rows: Vec::new(),
            free_rows: Vec::new(),
            col: (0..n_wires).map(|_| Vec::new()).collect(),
            piv_row: vec![NONE; 2 * n_wires],
            n_gauge: 0,
            n_hidden: 0,
            n_free: 0,
            scratch: Vec::new(),
            scratch2: Vec::new(),
            list: Vec::new(),
            muls: 0,
            peak_rows: 0,
            alive_rows: 0,
        }
    }

    fn alloc_row(&mut self) -> u32 {
        self.alive_rows += 1;
        if self.alive_rows > self.peak_rows {
            self.peak_rows = self.alive_rows;
        }
        if let Some(i) = self.free_rows.pop() {
            let r = &mut self.rows[i as usize];
            r.ent.clear();
            r.tag.clear();
            r.tfp = 0;
            r.sgn = false;
            r.piv = NONE;
            r.alive = true;
            i
        } else {
            self.rows.push(Row { piv: NONE, alive: true, ..Default::default() });
            (self.rows.len() - 1) as u32
        }
    }

    #[inline]
    fn letter_at(&self, row: u32, wire: u32) -> u32 {
        let ent = &self.rows[row as usize].ent;
        // Rows are short; branch-light binary search on the packed key.
        match ent.binary_search_by(|e| (e >> 2).cmp(&wire)) {
            Ok(p) => ent[p] & 3,
            Err(_) => 0,
        }
    }

    #[inline]
    fn col_remove(&mut self, wire: u32, row: u32) {
        let c = &mut self.col[wire as usize];
        if let Some(p) = c.iter().position(|&x| x == row) {
            c.swap_remove(p);
        }
    }

    /// A wire is born in `|0>`: add the stabilizer `+Z_w` with a fresh free symbol.
    pub fn birth(&mut self, w: u32) {
        let i = self.alloc_row();
        let s = sym(SYM_FREE, self.n_free);
        self.n_free += 1;
        let r = &mut self.rows[i as usize];
        r.ent.push((w << 2) | 2);
        r.tag.push(s);
        r.tfp = sym_fp(s);
        r.piv = 2 * w + 1;
        self.col[w as usize].push(i);
        self.piv_row[(2 * w + 1) as usize] = i;
    }

    fn drop_row(&mut self, i: u32) {
        let ent = std::mem::take(&mut self.rows[i as usize].ent);
        for &e in &ent {
            self.col_remove(e >> 2, i);
        }
        let r = &mut self.rows[i as usize];
        r.ent = ent;
        if r.piv != NONE {
            self.piv_row[r.piv as usize] = NONE;
            r.piv = NONE;
        }
        r.alive = false;
        self.free_rows.push(i);
        self.alive_rows -= 1;
    }

    /// `rows[j] <- rows[j] * rows[i]` (the two commute).
    fn mul(&mut self, j: u32, i: u32) -> Result<()> {
        debug_assert!(i != j);
        self.muls += 1;
        let (ri, rj) = if i < j {
            let (a, b) = self.rows.split_at_mut(j as usize);
            (&a[i as usize], &mut b[0])
        } else {
            let (a, b) = self.rows.split_at_mut(i as usize);
            (&b[0], &mut a[j as usize])
        };
        let out = &mut self.scratch;
        out.clear();
        let (a, b) = (&rj.ent, &ri.ent);
        let (mut p, mut q) = (0usize, 0usize);
        let mut phase = 0u32;
        // Column updates are deferred (cannot borrow `self.col` here).
        let gained = &mut self.scratch2;
        gained.clear();
        let lost = &mut self.list;
        lost.clear();
        while p < a.len() && q < b.len() {
            let (ea, eb) = (a[p], b[q]);
            let (wa, wb) = (ea >> 2, eb >> 2);
            if wa < wb {
                out.push(ea);
                p += 1;
            } else if wb < wa {
                out.push(eb);
                gained.push(wb);
                q += 1;
            } else {
                let (la, lb) = (ea & 3, eb & 3);
                phase += letter_phase(la, lb);
                let l = la ^ lb;
                if l != 0 {
                    out.push((wa << 2) | l);
                } else {
                    lost.push(wa);
                }
                p += 1;
                q += 1;
            }
        }
        out.extend_from_slice(&a[p..]);
        for &eb in &b[q..] {
            out.push(eb);
            gained.push(eb >> 2);
        }
        if phase & 1 != 0 {
            return Err(XtimError::Internal(
                "xdem3 frontier: multiplied anticommuting rows".into(),
            ));
        }
        let flip = (phase & 2 != 0) ^ ri.sgn;
        // Tag symmetric difference.
        let ti = &ri.tag;
        let tfp_i = ri.tfp;
        let mut ntag: Vec<u32> = Vec::with_capacity(rj.tag.len() + ti.len());
        super::xor_sorted_into(&rj.tag, ti, &mut ntag);
        rj.tag = ntag;
        rj.tfp ^= tfp_i;
        rj.sgn ^= flip;
        std::mem::swap(&mut rj.ent, out);
        for k in 0..self.scratch2.len() {
            let w = self.scratch2[k];
            self.col[w as usize].push(j);
        }
        for k in 0..self.list.len() {
            let w = self.list[k];
            self.col_remove(w, j);
        }
        Ok(())
    }

    /// Give unpivoted, non-identity row `i` a pivot coordinate, clearing it from all other rows.
    fn repivot(&mut self, i: u32) -> Result<()> {
        if self.rows[i as usize].ent.is_empty() {
            return Err(XtimError::Internal(
                "xdem3 frontier: dependent generator (identity row)".into(),
            ));
        }
        let mut best = (usize::MAX, NONE);
        let n_ent = self.rows[i as usize].ent.len();
        'outer: for k in 0..n_ent {
            let e = self.rows[i as usize].ent[k];
            let (w, l) = (e >> 2, e & 3);
            for bit in 0..2u32 {
                if l & (1 << bit) == 0 {
                    continue;
                }
                let mut occ = 0usize;
                for &j in &self.col[w as usize] {
                    if j != i && self.letter_at(j, w) & (1 << bit) != 0 {
                        occ += 1;
                        if occ >= best.0 {
                            break;
                        }
                    }
                }
                if occ < best.0 {
                    best = (occ, 2 * w + bit);
                    if occ == 0 {
                        break 'outer;
                    }
                }
            }
        }
        let coord = best.1;
        let (w, bit) = (coord >> 1, coord & 1);
        if best.0 > 0 {
            let mut targets: Vec<u32> = Vec::with_capacity(best.0);
            for &j in &self.col[w as usize] {
                if j != i && self.letter_at(j, w) & (1 << bit) != 0 {
                    targets.push(j);
                }
            }
            for j in targets {
                self.mul(j, i)?;
            }
        }
        self.rows[i as usize].piv = coord;
        self.piv_row[coord as usize] = i;
        Ok(())
    }

    /// After a gate: unpivoted row `k` keeps coordinate `coord` if still valid, else re-pivots.
    fn fix(&mut self, coord: u32, k: u32) -> Result<()> {
        if k == NONE {
            return Ok(());
        }
        let (w, bit) = (coord >> 1, coord & 1);
        if self.piv_row[coord as usize] == NONE && self.letter_at(k, w) & (1 << bit) != 0 {
            let mut unique = true;
            for &j in &self.col[w as usize] {
                if j != k && self.letter_at(j, w) & (1 << bit) != 0 {
                    unique = false;
                    break;
                }
            }
            if unique {
                self.rows[k as usize].piv = coord;
                self.piv_row[coord as usize] = k;
                return Ok(());
            }
        }
        self.repivot(k)
    }

    #[inline]
    fn unpivot(&mut self, coord: u32) -> u32 {
        let k = self.piv_row[coord as usize];
        if k != NONE {
            self.piv_row[coord as usize] = NONE;
            self.rows[k as usize].piv = NONE;
        }
        k
    }

    /// Single-qubit Clifford / Pauli gate. `kind`: 0 H, 1 S, 2 S_DAG, 3 X, 4 Y, 5 Z.
    pub fn gate1(&mut self, kind: u8, q: u32) -> Result<()> {
        if self.col[q as usize].is_empty() {
            return Ok(());
        }
        let zc = 2 * q + 1;
        let kz = if kind == 1 || kind == 2 { self.unpivot(zc) } else { NONE };
        let n = self.col[q as usize].len();
        for idx in 0..n {
            let j = self.col[q as usize][idx];
            let r = &mut self.rows[j as usize];
            let p = r.ent.binary_search_by(|e| (e >> 2).cmp(&q)).expect("col/row mismatch");
            let l = r.ent[p] & 3;
            let (x, z) = (l & 1, l >> 1);
            let (nl, flip) = match kind {
                0 => ((z) | (x << 1), x & z),
                1 => (x | ((z ^ x) << 1), x & z),
                2 => (x | ((z ^ x) << 1), x & (z ^ x)),
                3 => (l, z),
                4 => (l, x ^ z),
                _ => (l, x),
            };
            r.ent[p] = (q << 2) | nl;
            r.sgn ^= flip != 0;
        }
        match kind {
            0 => {
                let (a, b) = (self.piv_row[(2 * q) as usize], self.piv_row[zc as usize]);
                self.piv_row[(2 * q) as usize] = b;
                self.piv_row[zc as usize] = a;
                if a != NONE {
                    self.rows[a as usize].piv = zc;
                }
                if b != NONE {
                    self.rows[b as usize].piv = 2 * q;
                }
            }
            1 | 2 => self.fix(zc, kz)?,
            _ => {}
        }
        Ok(())
    }

    /// Apply a two-qubit Clifford to the local letters of every row touching `a` or `b`.
    fn gate2(&mut self, a: u32, b: u32, is_cz: bool) -> Result<()> {
        let mut touched = std::mem::take(&mut self.list);
        touched.clear();
        touched.extend_from_slice(&self.col[a as usize]);
        for idx in 0..self.col[b as usize].len() {
            let j = self.col[b as usize][idx];
            if self.letter_at(j, a) == 0 {
                touched.push(j);
            }
        }
        for &j in &touched {
            let (la, lb) = (self.letter_at(j, a), self.letter_at(j, b));
            let (xa, za, xb, zb) = (la & 1, la >> 1, lb & 1, lb >> 1);
            let (nla, nlb, flip) = if is_cz {
                // CZ: z_a ^= x_b, z_b ^= x_a; sign ^= x_a x_b (z_a ^ z_b).
                (xa | ((za ^ xb) << 1), xb | ((zb ^ xa) << 1), xa & xb & (za ^ zb))
            } else {
                // CX(a -> b): x_b ^= x_a, z_a ^= z_b; sign ^= x_a z_b (x_b ^ z_a ^ 1).
                (xa | ((za ^ zb) << 1), (xb ^ xa) | (zb << 1), xa & zb & (xb ^ za ^ 1))
            };
            if nla == la && nlb == lb && flip == 0 {
                continue;
            }
            let r = &mut self.rows[j as usize];
            r.sgn ^= flip != 0;
            for (w, ol, nl) in [(a, la, nla), (b, lb, nlb)] {
                if ol == nl {
                    continue;
                }
                match r.ent.binary_search_by(|e| (e >> 2).cmp(&w)) {
                    Ok(p) => {
                        if nl == 0 {
                            r.ent.remove(p);
                        } else {
                            r.ent[p] = (w << 2) | nl;
                        }
                    }
                    Err(p) => r.ent.insert(p, (w << 2) | nl),
                }
            }
            if la == 0 && nla != 0 {
                self.col[a as usize].push(j);
            } else if la != 0 && nla == 0 {
                self.col_remove(a, j);
            }
            if lb == 0 && nlb != 0 {
                self.col[b as usize].push(j);
            } else if lb != 0 && nlb == 0 {
                self.col_remove(b, j);
            }
        }
        touched.clear();
        self.list = touched;
        Ok(())
    }

    pub fn cx(&mut self, c: u32, t: u32) -> Result<()> {
        if self.col[c as usize].is_empty() && self.col[t as usize].is_empty() {
            return Ok(());
        }
        // Changed columns: x_t (^= x_c) and z_c (^= z_t).
        let (c1, c2) = (2 * t, 2 * c + 1);
        let k1 = self.unpivot(c1);
        let k2 = self.unpivot(c2);
        self.gate2(c, t, false)?;
        self.fix(c1, k1)?;
        if k2 != NONE && self.rows[k2 as usize].piv == NONE {
            self.fix(c2, k2)?;
        }
        Ok(())
    }

    pub fn cz(&mut self, a: u32, b: u32) -> Result<()> {
        if self.col[a as usize].is_empty() && self.col[b as usize].is_empty() {
            return Ok(());
        }
        let (c1, c2) = (2 * a + 1, 2 * b + 1);
        let k1 = self.unpivot(c1);
        let k2 = self.unpivot(c2);
        self.gate2(a, b, true)?;
        self.fix(c1, k1)?;
        if k2 != NONE && self.rows[k2 as usize].piv == NONE {
            self.fix(c2, k2)?;
        }
        Ok(())
    }

    /// Wire `w` saw its last gate: restrict the basis to elements acting trivially on it.
    pub fn death(&mut self, w: u32) -> Result<()> {
        for bit in 0..2u32 {
            if self.col[w as usize].is_empty() {
                break;
            }
            let coord = 2 * w + bit;
            let pr = self.piv_row[coord as usize];
            if pr != NONE {
                self.drop_row(pr);
                continue;
            }
            let mut best = (usize::MAX, NONE);
            let mut others: Vec<u32> = Vec::new();
            for &j in &self.col[w as usize] {
                if self.letter_at(j, w) & (1 << bit) != 0 {
                    others.push(j);
                    let wt = self.rows[j as usize].ent.len();
                    if wt < best.0 {
                        best = (wt, j);
                    }
                }
            }
            if best.1 == NONE {
                continue;
            }
            let a = best.1;
            for j in others {
                if j != a {
                    self.mul(j, a)?;
                }
            }
            self.drop_row(a);
        }
        debug_assert!(self.col[w as usize].is_empty());
        Ok(())
    }

    /// Locate the location axis `Z_q`: make it a basis row (opening a gauge dimension when it is
    /// outside `W + Sk`), name any free stabilizer content as a hidden generator, and return
    /// `(tag, tag fingerprint, sign b)` with `Z_q = (-1)^b * prod(tag)`; the tag only contains
    /// gauge and hidden symbols.
    pub fn locate(&mut self, q: u32) -> Result<(&[u32], u128, bool)> {
        let zc = 2 * q + 1;
        let mut i = self.piv_row[zc as usize];
        let is_member = i != NONE && {
            let e = &self.rows[i as usize].ent;
            e.len() == 1 && e[0] == ((q << 2) | 2)
        };
        if !is_member {
            // 1. Remove stabilizers anticommuting with Z_q (those with an x-bit on q).
            let mut anti: Vec<u32> = Vec::new();
            let mut best = (usize::MAX, NONE);
            for &j in &self.col[q as usize] {
                if self.letter_at(j, q) & 1 != 0 {
                    anti.push(j);
                    let wt = self.rows[j as usize].ent.len();
                    if wt < best.0 {
                        best = (wt, j);
                    }
                }
            }
            if best.1 != NONE {
                let a = best.1;
                let pure_w = anti
                    .iter()
                    .any(|&j| !self.rows[j as usize].tag.iter().any(|&s| sym_kind(s) == SYM_FREE));
                if pure_w {
                    return Err(XtimError::compile(
                        "xdem writer: a non-Clifford gate's residue does not stay diagonal \
                         (two location axes anticommute); the format covers circuits whose \
                         location Z's never reach a later location as X/Y (refusing)",
                    ));
                }
                for j in anti {
                    if j != a {
                        self.mul(j, a)?;
                    }
                }
                self.drop_row(a);
            }
            // 2. Free the z-coordinate of q and clear Z_q from every other row.
            let k = self.unpivot(zc);
            let p = self.alloc_row();
            let s = sym(SYM_GAUGE, self.n_gauge);
            self.n_gauge += 1;
            {
                let r = &mut self.rows[p as usize];
                r.ent.push((q << 2) | 2);
                r.tag.push(s);
                r.tfp = sym_fp(s);
            }
            let holders: Vec<u32> = self.col[q as usize].clone();
            for j in holders {
                debug_assert!(self.letter_at(j, q) == 2);
                // Temporarily register p in no column: `mul` only touches j's columns.
                self.mul(j, p)?;
            }
            self.col[q as usize].push(p);
            self.rows[p as usize].piv = zc;
            self.piv_row[zc as usize] = p;
            if k != NONE {
                self.repivot(k)?;
            }
            i = p;
        }
        // 3. Name free stabilizer content.
        let has_free = self.rows[i as usize].tag.iter().any(|&s| sym_kind(s) == SYM_FREE);
        if has_free {
            let mut phi: Vec<u32> =
                self.rows[i as usize].tag.iter().copied().filter(|&s| sym_kind(s) == SYM_FREE).collect();
            let f0 = phi[0];
            let h = sym(SYM_HIDDEN, self.n_hidden);
            self.n_hidden += 1;
            phi.push(h);
            phi.sort_unstable();
            let mut dfp = 0u128;
            for &s in &phi {
                dfp ^= sym_fp(s);
            }
            let mut tmp: Vec<u32> = Vec::new();
            for r in self.rows.iter_mut() {
                if r.alive && r.tag.binary_search(&f0).is_ok() {
                    tmp.clear();
                    super::xor_sorted_into(&r.tag, &phi, &mut tmp);
                    std::mem::swap(&mut r.tag, &mut tmp);
                    r.tfp ^= dfp;
                }
            }
        }
        let r = &self.rows[i as usize];
        Ok((&r.tag, r.tfp, r.sgn))
    }

    pub fn live_rows(&self) -> usize {
        self.alive_rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bell_pair_axes() {
        // |00> -> H 0, CX 0 1: stabilizers XX, ZZ.
        let mut f = Frontier::new(2);
        f.birth(0);
        f.birth(1);
        f.gate1(0, 0).unwrap();
        f.cx(0, 1).unwrap();
        // Z_0 is not a stabilizer: opens a gauge dimension.
        let (t0, _, b0) = f.locate(0).unwrap();
        let t0 = t0.to_vec();
        assert_eq!(t0, vec![sym(SYM_GAUGE, 0)]);
        assert!(!b0);
        // Z_1 = Z_0 * (Z_0 Z_1): gauge 0 plus a hidden generator, sign +.
        let (t1, _, b1) = f.locate(1).unwrap();
        let t1 = t1.to_vec();
        assert_eq!(t1, vec![sym(SYM_GAUGE, 0), sym(SYM_HIDDEN, 0)]);
        assert!(!b1);
        assert_eq!(f.n_gauge, 1);
        assert_eq!(f.n_hidden, 1);
    }

    #[test]
    fn sign_tracks_x_gate() {
        let mut f = Frontier::new(1);
        f.birth(0);
        f.gate1(3, 0).unwrap(); // X: state |1>, Z = -1
        let (t, _, b) = f.locate(0).unwrap();
        assert_eq!(t.to_vec(), vec![sym(SYM_HIDDEN, 0)]);
        assert!(b);
    }
}
