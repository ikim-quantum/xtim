//! Standalone `xdem 3` validator (spec §5).
//!
//! * §5.1 [`validate_load`]: structure, unconditional causality, algebraic kernel inclusions.
//! * §5.2 [`validate_flat`]: partitioned flat-lowerability (fast grouped path + exact residual
//!   pair fallback, including sign-only witnesses).
//! * §5.3 [`validate_r2b`]: `R2b` predicates, §5.2 on both sides and cut-insertion equivalence.
//!
//! A standalone validator cannot certify faithfulness to an unseen circuit; it certifies internal
//! consistency and the advertised capabilities.

use super::compile::FastMap;
use super::frontier::fp128;
use super::lower::{LineLow, Lowerer, Norm, SparseGf2};
use super::{xor_reduce, Axes, Csr, FactoredXdem, Propagator, NONE};
use crate::error::{Result, XtimError};

fn bad(msg: String) -> XtimError {
    XtimError::XdemFile(format!("xdem3: {msg}"))
}

fn check_csr(name: &str, c: &Csr, rows: usize, bound: usize) -> Result<()> {
    if c.off.len() != rows + 1 || c.off[0] != 0 || *c.off.last().unwrap() as usize != c.idx.len() {
        return Err(bad(format!("{name}: malformed row offsets")));
    }
    for i in 0..rows {
        if c.off[i] > c.off[i + 1] {
            return Err(bad(format!("{name}: decreasing row offsets at row {i}")));
        }
    }
    for i in 0..rows {
        let row = c.row(i);
        for (j, &x) in row.iter().enumerate() {
            if x as usize >= bound {
                return Err(bad(format!("{name}: row {i} has index {x} out of range (< {bound})")));
            }
            if j > 0 && row[j - 1] >= x {
                return Err(bad(format!("{name}: row {i} has a duplicate or unsorted target {x}")));
            }
        }
    }
    Ok(())
}

/// §5.1 item 1 (structure): bounds, duplicates, definitions, derived axes, canonical rots.
pub fn validate_structure(f: &FactoredXdem) -> Result<()> {
    let a_cnt = f.ax_par.len();
    let n = f.d.checked_add(f.o).ok_or_else(|| bad("detectors + observables overflow".into()))?;
    if n >= NONE as usize || f.r >= i32::MAX as usize || f.m >= i32::MAX as usize {
        return Err(bad("header dimensions out of range".into()));
    }
    if f.ax_sign.len() != a_cnt || f.ax_xf.len() != a_cnt || f.ax_xb.len() != a_cnt {
        return Err(bad("axis tables have inconsistent lengths".into()));
    }
    check_csr("axis img", &f.ax_img, a_cnt, n)?;
    check_csr("axis gauge", &f.ax_g, a_cnt, f.r)?;
    check_csr("axis hidden", &f.ax_h, a_cnt, f.m)?;
    for a in 0..a_cnt {
        let p = f.ax_par[a];
        if p[0] == NONE {
            if p[1] != NONE || p[2] != NONE {
                return Err(bad(format!("axis Q{a}: malformed parent list")));
            }
            if f.ax_sign[a] > 1 {
                return Err(bad(format!("axis Q{a}: bad sign")));
            }
            if f.ax_xf[a] != NONE && f.ax_xf[a] as usize >= f.nf {
                return Err(bad(format!("axis Q{a}: x F{} out of range", f.ax_xf[a])));
            }
            if f.ax_xb[a] != NONE && f.ax_xb[a] as usize >= f.nb {
                return Err(bad(format!("axis Q{a}: x B{} out of range", f.ax_xb[a])));
            }
            if f.ax_g.row(a).is_empty() && f.ax_h.row(a).is_empty() {
                return Err(bad(format!("axis Q{a} is a trivial identity axis (empty gauge and hidden)")));
            }
        } else {
            let par = f.parents(a);
            if par.len() < 2 {
                return Err(bad(format!("axis Q{a}: derived axis needs 2 or 3 parents")));
            }
            for (j, &q) in par.iter().enumerate() {
                if q as usize >= a_cnt {
                    return Err(bad(format!("axis Q{a}: parent Q{q} out of range")));
                }
                if f.ax_par[q as usize][0] != NONE {
                    return Err(bad(format!("axis Q{a}: parent Q{q} is not a primitive axis")));
                }
                if j > 0 && par[j - 1] >= q {
                    return Err(bad(format!("axis Q{a}: parents must be distinct and ascending")));
                }
            }
            if f.ax_sign[a] != 0
                || f.ax_xf[a] != NONE
                || f.ax_xb[a] != NONE
                || !f.ax_img.row(a).is_empty()
                || !f.ax_g.row(a).is_empty()
                || !f.ax_h.row(a).is_empty()
            {
                return Err(bad(format!("axis Q{a}: derived axis carries explicit fields")));
            }
        }
    }
    if f.f_def.len() != f.nf || f.b_def.len() != f.nb {
        return Err(bad("fwd / bwd definition tables have inconsistent lengths".into()));
    }
    for (name, defs) in [("F", &f.f_def), ("B", &f.b_def)] {
        for (k, d) in defs.iter().enumerate() {
            if d[0] == NONE && d[1] == NONE {
                continue;
            }
            if d[0] == NONE || d[1] == NONE || d[0] >= d[1] || d[1] as usize >= k {
                return Err(bad(format!(
                    "{name}{k}: definition operands must satisfy a < b < {k}"
                )));
            }
        }
    }
    let r_cnt = f.rot_axis.len();
    if f.rot_ctrl.len() != r_cnt || f.rot_neg.len() != r_cnt {
        return Err(bad("rot tables have inconsistent lengths".into()));
    }
    if f.rtc > r_cnt {
        return Err(bad(format!("rtc {} exceeds the number of rots {r_cnt}", f.rtc)));
    }
    for r in 0..r_cnt {
        if f.rot_axis[r] as usize >= a_cnt {
            return Err(bad(format!("rot {r}: axis Q{} out of range", f.rot_axis[r])));
        }
        if f.rot_ctrl[r] as usize >= f.nf {
            return Err(bad(format!("rot {r}: control F{} out of range", f.rot_ctrl[r])));
        }
        if f.rot_neg[r] > 1 {
            return Err(bad(format!("rot {r}: bad sign")));
        }
    }
    // Canonical multiplicity per (F_k, Q_a) per side of rtc.
    let mut keys: Vec<(u64, u8)> = Vec::with_capacity(r_cnt);
    for (lo, hi) in [(0usize, f.rtc), (f.rtc, r_cnt)] {
        keys.clear();
        for r in lo..hi {
            keys.push((((f.rot_ctrl[r] as u64) << 32) | f.rot_axis[r] as u64, f.rot_neg[r]));
        }
        keys.sort_unstable();
        let mut i = 0usize;
        while i < keys.len() {
            let mut j = i;
            let (mut pos, mut neg) = (0u32, 0u32);
            while j < keys.len() && keys[j].0 == keys[i].0 {
                if keys[j].1 != 0 {
                    neg += 1;
                } else {
                    pos += 1;
                }
                j += 1;
            }
            let ok = (neg == 0 && pos <= 2) || (pos == 0 && neg == 1);
            if !ok {
                return Err(bad(format!(
                    "rots on (F{}, Q{}) {} rtc are not reduced mod 4 ({pos} '+', {neg} '-')",
                    keys[i].0 >> 32,
                    keys[i].0 & 0xFFFF_FFFF,
                    if lo == 0 && f.rtc > 0 { "before" } else { "after" }
                )));
            }
            i = j;
        }
    }
    let m = f.line_p.len();
    if f.line_ext.len() != m {
        return Err(bad("line tables have inconsistent lengths".into()));
    }
    if f.tc > m {
        return Err(bad(format!("tc {} exceeds the number of lines {m}", f.tc)));
    }
    check_csr("line flips", &f.l_flip, m, n)?;
    check_csr("line F targets", &f.l_f, m, f.nf)?;
    check_csr("line B targets", &f.l_b, m, f.nb)?;
    let mut seen: FastMap<u32, u32> = FastMap::default();
    for i in 0..m {
        let p = f.line_p[i];
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(bad(format!("line {i}: probability {p} is not a finite value in [0, 1]")));
        }
        let e = f.line_ext[i];
        if e != NONE {
            if p != 0.0 {
                return Err(bad(format!("line {i}: input record with nonzero probability")));
            }
            if let Some(prev) = seen.insert(e, i as u32) {
                return Err(bad(format!("input ext_id {e} used by lines {prev} and {i}")));
            }
        }
    }
    Ok(())
}

/// §5.1 unconditional causality: no line `i >= tc` activates a rot `r < rtc`.
pub fn validate_causality(f: &FactoredXdem) -> Result<()> {
    if f.rtc == 0 || f.tc >= f.num_lines() {
        return Ok(());
    }
    let mut early = vec![0u8; f.nf];
    for r in 0..f.rtc {
        early[f.rot_ctrl[r] as usize] = 1;
    }
    // Conservative ancestor closure of the early controls.
    let mut anc = early.clone();
    for k in (0..f.nf).rev() {
        if anc[k] != 0 {
            let d = f.f_def[k];
            if d[0] != NONE {
                anc[d[0] as usize] = 1;
                anc[d[1] as usize] = 1;
            }
        }
    }
    let mut graph = None;
    let mut prop = Propagator::new(f.nf);
    let mut reach: Vec<u32> = Vec::new();
    for i in f.tc..f.num_lines() {
        if !f.l_f.row(i).iter().any(|&k| anc[k as usize] != 0) {
            continue;
        }
        let g = graph.get_or_insert_with(|| f.graph());
        reach.clear();
        prop.reach(&g.f_fan, f.l_f.row(i), &mut reach);
        if let Some(&k) = reach.iter().find(|&&k| early[k as usize] != 0) {
            return Err(bad(format!(
                "causality: line {i} (index >= tc) activates an early rot through F{k}"
            )));
        }
    }
    Ok(())
}

/// Exact functional-zero test of a XOR of forward / backward nodes over all lines.
struct FuncZero<'a> {
    f: &'a FactoredXdem,
    lf_t: Csr,
    lb_t: Csr,
    vf: Vec<u64>,
    vb: Vec<u64>,
    par: Vec<u8>,
    touched: Vec<u32>,
}

impl<'a> FuncZero<'a> {
    fn new(f: &'a FactoredXdem) -> Self {
        FuncZero {
            f,
            lf_t: f.l_f.transpose(f.nf),
            lb_t: f.l_b.transpose(f.nb),
            vf: vec![0; f.nf / 64 + 1],
            vb: vec![0; f.nb / 64 + 1],
            par: vec![0; f.num_lines()],
            touched: Vec::new(),
        }
    }

    fn sweep(v: &mut [u64], defs: &[[u32; 2]], hi: usize, lines: &Csr, par: &mut [u8], touched: &mut Vec<u32>) {
        let mut w = hi as isize;
        while w >= 0 {
            let wu = w as usize;
            while v[wu] != 0 {
                let b = 63 - v[wu].leading_zeros();
                v[wu] &= !(1u64 << b);
                let k = wu * 64 + b as usize;
                let d = defs[k];
                if d[0] != NONE {
                    for s in d {
                        v[(s >> 6) as usize] ^= 1u64 << (s & 63);
                    }
                }
                for &l in lines.row(k) {
                    if par[l as usize] & 2 == 0 {
                        par[l as usize] |= 2;
                        touched.push(l);
                    }
                    par[l as usize] ^= 1;
                }
            }
            w -= 1;
        }
    }

    /// Returns a witness line on which `XOR fs ^ XOR bs` is 1, if any.
    fn witness(&mut self, fs: &[u32], bs: &[u32]) -> Option<u32> {
        let mut hi = 0usize;
        for &k in fs {
            self.vf[(k >> 6) as usize] ^= 1u64 << (k & 63);
            hi = hi.max((k >> 6) as usize);
        }
        if !fs.is_empty() {
            Self::sweep(&mut self.vf, &self.f.f_def, hi, &self.lf_t, &mut self.par, &mut self.touched);
        }
        hi = 0;
        for &k in bs {
            self.vb[(k >> 6) as usize] ^= 1u64 << (k & 63);
            hi = hi.max((k >> 6) as usize);
        }
        if !bs.is_empty() {
            Self::sweep(&mut self.vb, &self.f.b_def, hi, &self.lb_t, &mut self.par, &mut self.touched);
        }
        let mut wit = None;
        for &l in &self.touched {
            if self.par[l as usize] & 1 != 0 && wit.is_none() {
                wit = Some(l);
            }
            self.par[l as usize] = 0;
        }
        self.touched.clear();
        wit
    }
}

/// §5.1 item 2 (algebraic): `ker K^T ⊆ ker I^T` and `ker [K H]^T ⊆ ker T`.
/// Derived axes are literal XORs of their parents, so the inclusions are checked on primitives;
/// this also covers deduplication consistency (two axes with equal `(K, H)` must agree on
/// `(img, x)`).
pub fn validate_algebraic(f: &FactoredXdem) -> Result<()> {
    let a_cnt = f.num_axes();
    let r = f.r as u32;
    // (a) [K | img]
    let mut e = SparseGf2::new(f.r, f.r + f.d + f.o);
    let mut v: Vec<u32> = Vec::new();
    for a in 0..a_cnt {
        if f.is_derived(a) {
            continue;
        }
        v.clear();
        v.extend_from_slice(f.ax_g.row(a));
        v.extend(f.ax_img.row(a).iter().map(|&c| c + r));
        if !e.reduce_or_insert(&mut v) && !v.is_empty() {
            let c = v[0] - r;
            let col = if (c as usize) < f.d { format!("D{c}") } else { format!("L{}", c as usize - f.d) };
            return Err(bad(format!(
                "rank[img | gauge] != rank gauge: an axis combination ending at Q{a} has zero gauge sum but flips {col}"
            )));
        }
    }
    drop(e);
    // (b) [K H | x anchors]
    let km = (f.r + f.m) as u32;
    let nf = f.nf as u32;
    let mut e = SparseGf2::new(f.r + f.m, f.r + f.m + f.nf + f.nb);
    let mut fz: Option<FuncZero> = None;
    let mut fs: Vec<u32> = Vec::new();
    let mut bs: Vec<u32> = Vec::new();
    let mut memo: FastMap<u128, bool> = FastMap::default();
    for a in 0..a_cnt {
        if f.is_derived(a) {
            continue;
        }
        v.clear();
        v.extend_from_slice(f.ax_g.row(a));
        v.extend(f.ax_h.row(a).iter().map(|&h| h + r));
        if f.ax_xf[a] != NONE {
            v.push(km + f.ax_xf[a]);
        }
        if f.ax_xb[a] != NONE {
            v.push(km + nf + f.ax_xb[a]);
        }
        if e.reduce_or_insert(&mut v) || v.is_empty() {
            continue;
        }
        let mut key = 0u128;
        for &x in &v {
            key ^= fp128(0x414E_4348, x as u64);
        }
        if let Some(&ok) = memo.get(&key) {
            if ok {
                continue;
            }
        }
        fs.clear();
        bs.clear();
        for &x in &v {
            if x < km + nf {
                fs.push(x - km);
            } else {
                bs.push(x - km - nf);
            }
        }
        let z = fz.get_or_insert_with(|| FuncZero::new(f));
        if let Some(l) = z.witness(&fs, &bs) {
            return Err(bad(format!(
                "strict sign is not an operator: an axis combination ending at Q{a} has zero gauge and hidden sums but line {l} anticommutes with it"
            )));
        }
        memo.insert(key, true);
    }
    // Derived axes must not resolve to the identity.
    let mut t: Vec<u32> = Vec::new();
    for a in 0..a_cnt {
        if !f.is_derived(a) {
            continue;
        }
        let mut nonzero = false;
        for src in [&f.ax_g, &f.ax_h] {
            t.clear();
            for &p in f.parents(a) {
                t.extend_from_slice(src.row(p as usize));
            }
            xor_reduce(&mut t);
            nonzero |= !t.is_empty();
        }
        if !nonzero {
            return Err(bad(format!("derived axis Q{a} is a trivial identity axis")));
        }
    }
    Ok(())
}

/// §5.1: everything that is always checked at load.
pub fn validate_load(f: &FactoredXdem) -> Result<()> {
    validate_structure(f)?;
    validate_causality(f)?;
    validate_algebraic(f)
}

const SALT_LINE: u64 = 0x4C49_4E45;
const SALT_K: u64 = 0x4B4B;
const SALT_H: u64 = 0x4848;

fn axis_fps(f: &FactoredXdem, ax: &Axes) -> Vec<u128> {
    (0..f.num_axes())
        .map(|a| {
            let mut x = 0u128;
            for &g in ax.g.row(a) {
                x ^= fp128(SALT_K, g as u64);
            }
            for &h in ax.h.row(a) {
                x ^= fp128(SALT_H, h as u64);
            }
            x
        })
        .collect()
}

/// One family of bilinear witnesses `sum_r U_r(i) V_r(j) e_{a(r)}`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fam {
    /// §5.2 on one side: `U = m_r`, `V = A_r`, pairs `i < j`.
    Flat,
    /// §5.3 first identity: `U = [i < tc](A ^ T)`, `V = [j < tc] A`, late rots, all pairs.
    CutA,
    /// §5.3 second identity: `U = [i >= tc] A`, `V = [j < tc] A`, late rots, all pairs.
    CutB,
}

struct FlatCheck<'a> {
    f: &'a FactoredXdem,
    ax: Axes,
    kfp: Vec<u128>,
    rots_by_axis: Csr,
    r2b: bool,
}

#[derive(Default)]
struct Cols {
    hu: Vec<u128>,
    hv: Vec<u128>,
    nu: Vec<u32>,
    nv: Vec<u32>,
}

impl Cols {
    fn new(r: usize) -> Self {
        Cols { hu: vec![0; r], hv: vec![0; r], nu: vec![0; r], nv: vec![0; r] }
    }
}

/// Reversed line-lowering accumulator filled during a single reverse `FlatCheck` pass.
struct RevLower {
    flips_off: Vec<usize>,
    flips_col: Vec<i32>,
    tau_off: Vec<usize>,
    tau_ax: Vec<i32>,
    rot_off: Vec<usize>,
    rot: Vec<crate::xdem::Rot>,
    late_off: Vec<usize>,
    late: Vec<crate::xdem::Rot>,
}

impl RevLower {
    fn new(m: usize) -> Self {
        let mut flips_off = Vec::with_capacity(m + 1);
        let mut tau_off = Vec::with_capacity(m + 1);
        let mut rot_off = Vec::with_capacity(m + 1);
        let mut late_off = Vec::with_capacity(m + 1);
        flips_off.push(0);
        tau_off.push(0);
        rot_off.push(0);
        late_off.push(0);
        RevLower {
            flips_off,
            flips_col: Vec::new(),
            tau_off,
            tau_ax: Vec::new(),
            rot_off,
            rot: Vec::new(),
            late_off,
            late: Vec::new(),
        }
    }

    fn finish(self, f: &FactoredXdem, ax: &Axes) -> Result<super::lower::LoweredV1> {
        use crate::bits::{words_for, Bits};
        use crate::xdem::{Axis, XdemFile};
        let n = f.d + f.o;
        if n as i64 > crate::xdem::MAX_COLUMNS {
            return Err(XtimError::Capacity("xdem3: too many columns for xdem 1".into()));
        }
        let (nw, rw) = (words_for(n), words_for(f.r));
        let a_cnt = f.num_axes();
        let mut axes = Vec::with_capacity(a_cnt);
        for a in 0..a_cnt {
            let mut img = Bits { w: vec![0u64; nw] };
            for &c in ax.img.row(a) {
                img.w[(c >> 6) as usize] |= 1u64 << (c & 63);
            }
            let mut k = vec![0u64; rw];
            for &g in ax.g.row(a) {
                k[(g >> 6) as usize] |= 1u64 << (g & 63);
            }
            axes.push(Axis {
                img,
                k,
                hidden: ax.h.row(a).iter().map(|&h| h as i32).collect(),
                b: ax.sign[a],
            });
        }
        let m = f.num_lines();
        let mut flip_off = Vec::with_capacity(m + 1);
        let mut flip_cols = Vec::with_capacity(self.flips_col.len());
        let mut tau_off = Vec::with_capacity(m + 1);
        let mut tau_ax = Vec::with_capacity(self.tau_ax.len());
        let mut rot_off = Vec::with_capacity(m + 1);
        let mut rot = Vec::with_capacity(self.rot.len());
        let mut late_off = Vec::with_capacity(m + 1);
        let mut late = Vec::with_capacity(self.late.len());
        let mut src_line = Vec::with_capacity(m);
        flip_off.push(0);
        tau_off.push(0);
        rot_off.push(0);
        late_off.push(0);
        for i in 0..m {
            let r = m - 1 - i;
            flip_cols.extend_from_slice(&self.flips_col[self.flips_off[r]..self.flips_off[r + 1]]);
            flip_off.push(flip_cols.len() as u64);
            tau_ax.extend_from_slice(&self.tau_ax[self.tau_off[r]..self.tau_off[r + 1]]);
            tau_off.push(tau_ax.len() as u64);
            rot.extend_from_slice(&self.rot[self.rot_off[r]..self.rot_off[r + 1]]);
            rot_off.push(rot.len() as u64);
            late.extend_from_slice(&self.late[self.late_off[r]..self.late_off[r + 1]]);
            late_off.push(late.len() as u64);
            src_line.push((a_cnt + 2 + i) as i32);
        }
        let file = XdemFile {
            extended: true,
            d: f.d,
            o: f.o,
            r: f.r,
            m: f.m,
            tc: f.tc,
            axes,
            p: f.line_p.clone(),
            flip_off,
            flip_cols,
            tau_off,
            tau_ax,
            rot_off,
            rot,
            late_off,
            late,
            src_line,
        };
        Ok(super::lower::LoweredV1 { file, ext_to_line: f.input_lines() })
    }
}

impl<'a> FlatCheck<'a> {
    fn new(f: &'a FactoredXdem, r2b: bool) -> Self {
        let ax = f.resolve_axes();
        let kfp = axis_fps(f, &ax);
        let mut c = Csr::with_capacity(f.num_rots(), f.num_rots());
        for r in 0..f.num_rots() {
            c.idx.push(f.rot_axis[r]);
            c.close_row();
        }
        FlatCheck { f, ax, kfp, rots_by_axis: c.transpose(f.num_axes()), r2b }
    }

    /// Visit every nonzero `(family, rot, is_u, line)` incidence in reverse line order
    /// (`m - 1` down to `0`). Scanning in reverse tracks `seen_rot[r]` (`i < L_r`) on the fly,
    /// eliminating the separate `L_r` pre-pass. Optionally collects lowered line records in the
    /// exact same sweep.
    fn scan(&self, mut collect: Option<&mut RevLower>, mut visit: impl FnMut(Fam, u32, bool, u32)) {
        use crate::xdem::Rot;
        let f = self.f;
        let mut lw = Lowerer::new_bulk(f);
        let mut low = LineLow::default();
        let mut flips: Vec<u32> = Vec::new();
        let mut act = vec![0u8; f.num_rots()];
        let mut seen_rot = vec![false; f.num_rots()];
        let mut tm = vec![0u8; f.num_axes()];
        let (rtc, tc) = (f.rtc as u32, f.tc);
        for i in (0..f.num_lines()).rev() {
            lw.lower_line(i, true, &mut low);
            if let Some(rl) = collect.as_deref_mut() {
                lw.compat_flips(i, &low, &self.ax, &mut flips);
                rl.flips_col.extend(flips.iter().map(|&c| c as i32));
                rl.flips_off.push(rl.flips_col.len());
                rl.tau_ax.extend(low.tau.iter().map(|&a| a as i32));
                rl.tau_off.push(rl.tau_ax.len());
                for &(a, e) in &low.early {
                    if e & 1 != 0 {
                        rl.rot.push(Rot { axis: a as i32, e });
                    }
                }
                rl.rot_off.push(rl.rot.len());
                for &(a, e) in &low.late {
                    if e & 1 != 0 {
                        rl.late.push(Rot { axis: a as i32, e });
                    }
                }
                rl.late_off.push(rl.late.len());
            }
            if low.rots.is_empty() && low.tau.is_empty() {
                continue;
            }
            let iu = i as u32;
            for &a in &low.tau {
                tm[a as usize] = 1;
            }
            for &r in &low.rots {
                act[r as usize] = 1;
            }
            for &r in &low.rots {
                let ru = r as usize;
                let t = tm[f.rot_axis[ru] as usize] != 0;
                visit(Fam::Flat, r, false, iu);
                if !t && seen_rot[ru] {
                    visit(Fam::Flat, r, true, iu);
                }
                if self.r2b && r >= rtc {
                    if i < tc {
                        visit(Fam::CutA, r, false, iu);
                        if !t {
                            visit(Fam::CutA, r, true, iu);
                        }
                    } else {
                        visit(Fam::CutB, r, true, iu);
                    }
                }
            }
            for &a in &low.tau {
                for &r in self.rots_by_axis.row(a as usize) {
                    let ru = r as usize;
                    if act[ru] != 0 {
                        continue;
                    }
                    if seen_rot[ru] {
                        visit(Fam::Flat, r, true, iu);
                    }
                    if self.r2b && r >= rtc && i < tc {
                        visit(Fam::CutA, r, true, iu);
                    }
                }
            }
            for &r in &low.rots {
                seen_rot[r as usize] = true;
                act[r as usize] = 0;
            }
            for &a in &low.tau {
                tm[a as usize] = 0;
            }
        }
    }

    fn group_cancels(&self, rots: &[u32]) -> bool {
        let mut fp = 0u128;
        for &r in rots {
            fp ^= self.kfp[self.f.rot_axis[r as usize] as usize];
        }
        if fp != 0 {
            return false;
        }
        // Exact confirmation.
        let mut t: Vec<u32> = Vec::new();
        for src in [&self.ax.g, &self.ax.h] {
            t.clear();
            for &r in rots {
                t.extend_from_slice(src.row(self.f.rot_axis[r as usize] as usize));
            }
            xor_reduce(&mut t);
            if !t.is_empty() {
                return false;
            }
        }
        true
    }

    fn run(&mut self, collect: Option<&mut RevLower>) -> Result<()> {
        let f = self.f;
        let r_cnt = f.num_rots();
        if r_cnt == 0 && collect.is_none() {
            return Ok(());
        }
        // Single reverse pass: column hashes (and optional lowering capture) with per-run OS salt.
        let run_salt = {
            use std::collections::hash_map::RandomState;
            use std::hash::{BuildHasher, Hasher};
            let rs = RandomState::new();
            let mut h = rs.build_hasher();
            h.write_u64(SALT_LINE);
            h.finish()
        };
        let mut flat = Cols::new(r_cnt);
        let mut cut_a = if self.r2b { Cols::new(r_cnt) } else { Cols::default() };
        let mut cut_b_u = if self.r2b { (vec![0u128; r_cnt], vec![0u32; r_cnt]) } else { Default::default() };
        self.scan(collect, |fam, r, is_u, i| {
            let h = fp128(run_salt, i as u64);
            let ru = r as usize;
            match (fam, is_u) {
                (Fam::Flat, true) => {
                    flat.hu[ru] ^= h;
                    flat.nu[ru] += 1;
                }
                (Fam::Flat, false) => {
                    flat.hv[ru] ^= h;
                    flat.nv[ru] += 1;
                }
                (Fam::CutA, true) => {
                    cut_a.hu[ru] ^= h;
                    cut_a.nu[ru] += 1;
                }
                (Fam::CutA, false) => {
                    cut_a.hv[ru] ^= h;
                    cut_a.nv[ru] += 1;
                }
                (Fam::CutB, _) => {
                    cut_b_u.0[ru] ^= h;
                    cut_b_u.1[ru] += 1;
                }
            }
        });
        // Group and find residual rots per family.
        let mut residual: Vec<(Fam, Vec<u32>)> = Vec::new();
        let mut group = |fam: Fam, key_of: &dyn Fn(usize) -> Option<(u8, u128, u128)>| {
            let mut groups: FastMap<(u8, u128, u128), Vec<u32>> = FastMap::default();
            for r in 0..r_cnt {
                if let Some(k) = key_of(r) {
                    groups.entry(k).or_default().push(r as u32);
                }
            }
            let mut res: Vec<u32> = Vec::new();
            for (_, rots) in groups {
                if !self.group_cancels(&rots) {
                    res.extend_from_slice(&rots);
                }
            }
            if !res.is_empty() {
                res.sort_unstable();
                residual.push((fam, res));
            }
        };
        group(Fam::Flat, &|r| {
            (flat.nu[r] > 0 && flat.nv[r] > 0).then(|| (u8::from(r >= f.rtc), flat.hu[r], flat.hv[r]))
        });
        if self.r2b {
            group(Fam::CutA, &|r| {
                (cut_a.nu[r] > 0 && cut_a.nv[r] > 0).then(|| (2, cut_a.hu[r], cut_a.hv[r]))
            });
            group(Fam::CutB, &|r| {
                (cut_b_u.1[r] > 0 && cut_a.nv[r] > 0).then(|| (3, cut_b_u.0[r], cut_a.hv[r]))
            });
        }
        drop(group);
        if residual.is_empty() {
            return Ok(());
        }
        // Pass 3: exact residual pair check.
        let mut slot: Vec<FastMap<u32, u32>> = Vec::new();
        let mut us: Vec<Vec<Vec<u32>>> = Vec::new();
        let mut vs: Vec<Vec<Vec<u32>>> = Vec::new();
        for (_, rots) in &residual {
            slot.push(rots.iter().enumerate().map(|(i, &r)| (r, i as u32)).collect());
            us.push(vec![Vec::new(); rots.len()]);
            vs.push(vec![Vec::new(); rots.len()]);
        }
        let fam_idx = |fam: Fam| residual.iter().position(|(x, _)| *x == fam);
        let (i_flat, i_a, i_b) = (fam_idx(Fam::Flat), fam_idx(Fam::CutA), fam_idx(Fam::CutB));
        self.scan(None, |fam, r, is_u, i| {
            let put = |x: Option<usize>, is_u: bool, us: &mut Vec<Vec<Vec<u32>>>, vs: &mut Vec<Vec<Vec<u32>>>| {
                if let Some(x) = x {
                    if let Some(&s) = slot[x].get(&r) {
                        if is_u {
                            us[x][s as usize].push(i);
                        } else {
                            vs[x][s as usize].push(i);
                        }
                    }
                }
            };
            match fam {
                Fam::Flat => put(i_flat, is_u, &mut us, &mut vs),
                Fam::CutA => {
                    put(i_a, is_u, &mut us, &mut vs);
                    if !is_u {
                        put(i_b, false, &mut us, &mut vs);
                    }
                }
                Fam::CutB => put(i_b, true, &mut us, &mut vs),
            }
        });
        for (x, (fam, rots)) in residual.iter().enumerate() {
            let sides: &[u8] = if *fam == Fam::Flat { &[0, 1] } else { &[1] };
            for &side in sides {
                let side_rots: Vec<(usize, u32)> = rots
                    .iter()
                    .enumerate()
                    .filter(|&(_, &r)| u8::from(r as usize >= f.rtc) == side)
                    .map(|(s, &r)| (s, r))
                    .collect();
                if side_rots.is_empty() {
                    continue;
                }
                let err_msg = |detail: String| -> XtimError {
                    let what = match fam {
                        Fam::Flat => format!(
                            "flat-lowerability fails on the {} side of rtc",
                            if side == 0 { "early" } else { "late" }
                        ),
                        Fam::CutA => "cut-insertion equivalence fails (pre-cut pair)".to_string(),
                        Fam::CutB => "cut-insertion equivalence fails (post-cut / pre-cut pair)".to_string(),
                    };
                    bad(format!("{what}: {detail}"))
                };
                // Fail fast if only one residual rotation sits on this side.
                if side_rots.len() == 1 {
                    let (s, r) = side_rots[0];
                    if self.kfp[f.rot_axis[r as usize] as usize] != 0 {
                        for &i in &us[x][s] {
                            for &j in &vs[x][s] {
                                if *fam != Fam::Flat || i < j {
                                    return Err(err_msg(format!(
                                        "lines {i} and {j} leave a non-trivial sign residue (K^T d != 0 or H^T d != 0)"
                                    )));
                                }
                            }
                        }
                    }
                    continue;
                }
                let total_pairs: usize = side_rots.iter().fold(0usize, |acc, &(s, _)| {
                    acc.saturating_add(us[x][s].len().saturating_mul(vs[x][s].len()))
                });
                const EXACT_PAIR_CAP: usize = 2_000_000;
                if total_pairs <= EXACT_PAIR_CAP {
                    let mut acc: FastMap<(u32, u32), u128> = FastMap::default();
                    for &(s, r) in &side_rots {
                        let kf = self.kfp[f.rot_axis[r as usize] as usize];
                        for &i in &us[x][s] {
                            for &j in &vs[x][s] {
                                if *fam != Fam::Flat || i < j {
                                    *acc.entry((i, j)).or_insert(0) ^= kf;
                                }
                            }
                        }
                    }
                    let mut worst: Option<(u32, u32)> = None;
                    for (&k, &v) in &acc {
                        if v != 0 && worst.map_or(true, |w| k < w) {
                            worst = Some(k);
                        }
                    }
                    if let Some((i, j)) = worst {
                        return Err(err_msg(format!(
                            "lines {i} and {j} leave a non-trivial sign residue (K^T d != 0 or H^T d != 0)"
                        )));
                    }
                } else {
                    // 64-way bit-parallel Freivalds check in O(sum(|U| + |V|)) time and O(M) memory
                    // (false-pass probability <= 2^-64 per non-zero pair).
                    use std::collections::hash_map::RandomState;
                    use std::hash::{BuildHasher, Hasher};
                    let rs = RandomState::new();
                    let rand_u64 = |tag: u64, idx: usize| -> u64 {
                        let mut h = rs.build_hasher();
                        h.write_u64(tag);
                        h.write_usize(idx);
                        h.finish()
                    };
                    let ml = f.num_lines();
                    let rx: Vec<u64> = (0..ml).map(|i| rand_u64(0x9E37_79B9_7F4A_7C15, i)).collect();
                    let ry: Vec<u64> = (0..ml).map(|i| rand_u64(0xBF58_476D_1CE4_E5B9, i)).collect();
                    let mut trial = [0u128; 64];
                    for &(s, r) in &side_rots {
                        let kf = self.kfp[f.rot_axis[r as usize] as usize];
                        if kf == 0 {
                            continue;
                        }
                        let ul = &us[x][s];
                        let vl = &vs[x][s];
                        let term: u64 = if *fam != Fam::Flat {
                            let ux = ul.iter().fold(0u64, |a, &i| a ^ rx[i as usize]);
                            let vy = vl.iter().fold(0u64, |a, &j| a ^ ry[j as usize]);
                            ux & vy
                        } else {
                            let mut ui = 0usize;
                            let mut u_pref = 0u64;
                            let mut acc_t = 0u64;
                            for &j in vl {
                                while ui < ul.len() && ul[ui] < j {
                                    u_pref ^= rx[ul[ui] as usize];
                                    ui += 1;
                                }
                                acc_t ^= u_pref & ry[j as usize];
                            }
                            acc_t
                        };
                        let mut m = term;
                        while m != 0 {
                            let t = m.trailing_zeros() as usize;
                            m &= m - 1;
                            trial[t] ^= kf;
                        }
                    }
                    if trial.iter().any(|&v| v != 0) {
                        return Err(err_msg(
                            "non-trivial pair sign residue detected (K^T d != 0 or H^T d != 0)".into(),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// §5.2: partitioned flat-lowerability (required by `FlatDense` and `lower_to_v1()`).
pub fn validate_flat(f: &FactoredXdem) -> Result<()> {
    FlatCheck::new(f, false).run(None)
}

/// Validate §5.2 and lower to `XdemFile` (`xdem 1`) in a single reverse pass.
pub fn validate_and_lower_v1(f: &FactoredXdem) -> Result<super::lower::LoweredV1> {
    let mut fc = FlatCheck::new(f, false);
    let mut rl = RevLower::new(f.num_lines());
    fc.run(Some(&mut rl))?;
    rl.finish(f, &fc.ax)
}

/// §5.3: standalone `R2b` capability certification.
pub fn validate_r2b(f: &FactoredXdem) -> Result<()> {
    let n = Norm::compute(f);
    if !n.r2b.0 {
        return Err(bad(format!("§5.3 R2b predicates fail: {}", n.r2b.1)));
    }
    FlatCheck::new(f, true).run(None)
}

/// Run §5.1 always, §5.2 if `flat || r2b`, §5.3 if `r2b`.
pub fn validate(f: &FactoredXdem, flat: bool, r2b: bool) -> Result<()> {
    validate_load(f)?;
    if r2b {
        validate_r2b(f)
    } else if flat {
        validate_flat(f)
    } else {
        Ok(())
    }
}
