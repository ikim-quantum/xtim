//! Outcome laws of `FactoredXdem` composites.
//!
//! * `law_ref`: dense reference oracle (delegates the law itself to `xdem::law_into` over
//!   materialised axes) for tests, validation and scoring of small models.
//! * `SparseElim`: sequential sparse column-reveal law engine with packed nonzero row windows,
//!   shared by the sparse sampler, `CausalShotV3` and `None`/`R2b` scoring.

use super::{Axes, ComposedV3, FactoredXdem};
use crate::bits::{words_for, Bits};
use crate::error::Result;
use crate::xdem::{law_into, Axis, AxisView, Composed, Law, LawScratch};

/// Materialise every (resolved) axis as a dense legacy `Axis`.
pub fn dense_axes(f: &FactoredXdem, ax: &Axes) -> Vec<Axis> {
    let n = f.d + f.o;
    let (nw, rw) = (words_for(n), words_for(f.r));
    let mut out = Vec::with_capacity(f.num_axes());
    for a in 0..f.num_axes() {
        let mut img = Bits { w: vec![0u64; nw] };
        for &c in ax.img.row(a) {
            img.w[(c >> 6) as usize] |= 1u64 << (c & 63);
        }
        let mut k = vec![0u64; rw];
        for &g in ax.g.row(a) {
            k[(g >> 6) as usize] |= 1u64 << (g & 63);
        }
        out.push(Axis {
            img,
            k,
            hidden: ax.h.row(a).iter().map(|&h| h as i32).collect(),
            b: ax.sign[a],
        });
    }
    out
}

/// Legacy-shaped composite `(flip, eta)` of a reference composite.
pub fn composed_dense(f: &FactoredXdem, c: &ComposedV3) -> Composed {
    let n = f.d + f.o;
    let mut flip = Bits { w: vec![0u64; words_for(n)] };
    for &x in &c.flips {
        flip.w[(x >> 6) as usize] ^= 1u64 << (x & 63);
    }
    let mut tau = vec![0u64; words_for(f.num_axes())];
    let mut eta = Vec::new();
    for a in 0..f.num_axes() {
        if c.eta[a] != 0 {
            eta.push((a, c.eta[a]));
        }
        if c.tau[a] != 0 {
            tau[a >> 6] |= 1u64 << (a & 63);
        }
    }
    Composed { flip, tau, eta }
}

/// Law of an explicit `(flip, eta)` composite over dense axes.
pub fn law_of(f: &FactoredXdem, axes: &[Axis], c: &Composed) -> Result<Law> {
    let mut s = LawScratch::default();
    let av = AxisView { base: axes, extra: &[] };
    law_into(f.d, f.o, f.r, &av, c, &mut s)?;
    let nw = words_for(f.d + f.o);
    let mut coins = Vec::with_capacity(s.rank);
    for i in 0..s.rank {
        coins.push(Bits { w: s.coins[i * nw..(i + 1) * nw].to_vec() });
    }
    Ok(Law { offset: Bits { w: s.off }, coins })
}

impl FactoredXdem {
    /// Reference outcome law (offset + RREF coin span) of a fired line multiset.
    pub fn law_ref(&self, ids: &[u32]) -> Result<Law> {
        let ax = self.resolve_axes();
        let axes = dense_axes(self, &ax);
        let c = self.compose_ref(ids)?;
        law_of(self, &axes, &composed_dense(self, &c))
    }
}
