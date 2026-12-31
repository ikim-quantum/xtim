//! Purely algebraic Stim DEM export, graphlike error decomposition, erasure/Clifford-cutoff
//! expansion, `detector_determinism`, `dem_column_layout`, `expectation_frames`, and
//! `canonical_report` — zero bare state.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

use crate::bits::words_for;
use crate::rng::MixHashMap;
use crate::compiler::{
    canonical_report_from_parsed as compiler_canonical_report_from_parsed, compile_for_dem,
    detector_determinism_raw_from_parsed, CompileOptions,
};
use crate::error::{Result, XtimError};
use crate::output_state::{hermitian_sign, stabilize_magic_columns, strip_noise_for_analysis};
use crate::pauli::{Pauli, PauliBasis};
use crate::rotation_form::{
    build_parity_form, mod_pos, row_bit, row_first_bit, row_flip, row_xor,
};
use crate::stim::{defer_measurements, parse_stim_circuit, InstrKind, ParsedStim};
use crate::xdem::{
    emit_with_comment, format_g17, law_into as xdem_law_into, push_g17, push_g19, push_u32,
    AxisView, Composed, LawScratch,
};

pub type Sig = Vec<i32>;

pub const DEM_CLIFFORD_CUTOFF_DEFAULT: i32 = 2;
pub const DEM_SUPPORT_CAP: usize = 12;

#[inline]
fn xor_compose_p(a: f64, b: f64) -> f64 {
    a + b - 2.0 * a * b
}

// ============================================================================
// Graphlike DEM decomposition (`dem_decompose.cpp`)
// ============================================================================

/// Symmetric difference (GF(2) XOR) of two sorted target signatures.
pub fn sig_xor(a: &[i32], b: &[i32]) -> Sig {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        if a[i] < b[j] {
            out.push(a[i]);
            i += 1;
        } else if b[j] < a[i] {
            out.push(b[j]);
            j += 1;
        } else {
            i += 1;
            j += 1;
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}

#[inline]
fn det_count(s: &[i32], d: i32) -> usize {
    s.iter().filter(|&&t| t < d).count()
}

#[inline]
fn det_subset(e: &[i32], remnant: &[i32], d: i32) -> bool {
    for &t in e {
        if t >= d {
            continue;
        }
        if remnant.binary_search(&t).is_err() {
            return false;
        }
    }
    true
}

#[inline]
fn obs_subset(e: &[i32], remnant: &[i32], d: i32) -> bool {
    for &t in e {
        if t < d {
            continue;
        }
        if remnant.binary_search(&t).is_err() {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone)]
pub struct DecomposedMech {
    pub components: Vec<Sig>,
    pub p: f64,
}

#[derive(Debug, Clone)]
pub struct DemEdgeModel {
    pub edges: Vec<Sig>,
    pub edge_probs: Vec<f64>,
    pub edge_idx: BTreeMap<Sig, usize>,
    edge_dc: Vec<u8>,
    edge_has_obs: Vec<bool>,
    edges_by_det: Vec<Vec<usize>>,
}

pub fn dem_edge_model(
    acc: &BTreeMap<Sig, f64>,
    d: usize,
    extra_edges: Option<&BTreeMap<Sig, f64>>,
) -> DemEdgeModel {
    let d_i32 = d as i32;
    let mut merged;
    let src: &BTreeMap<Sig, f64> = if let Some(ex) = extra_edges.filter(|m| !m.is_empty()) {
        merged = acc.clone();
        for (k, &v) in ex {
            let e = merged.entry(k.clone()).or_insert(0.0);
            *e = xor_compose_p(*e, v);
        }
        &merged
    } else {
        acc
    };

    let mut edges = Vec::new();
    let mut edge_probs = Vec::new();
    let mut edge_idx = BTreeMap::new();
    let mut edge_dc = Vec::new();
    let mut edge_has_obs = Vec::new();
    let mut edges_by_det = vec![Vec::new(); d];
    for (sig, &prob) in src {
        let dc = det_count(sig, d_i32);
        if dc == 1 || dc == 2 {
            let ei = edges.len();
            edge_idx.insert(sig.clone(), ei);
            edges.push(sig.clone());
            edge_probs.push(prob);
            edge_dc.push(dc as u8);
            edge_has_obs.push(sig.len() > dc);
            if !sig.is_empty() && sig[0] < d_i32 {
                let d0 = sig[0] as usize;
                if d0 < d {
                    edges_by_det[d0].push(ei);
                }
            }
        }
    }
    DemEdgeModel {
        edges,
        edge_probs,
        edge_idx,
        edge_dc,
        edge_has_obs,
        edges_by_det,
    }
}

pub fn decompose_one(
    model: &DemEdgeModel,
    s: &Sig,
    p: f64,
    d: usize,
    ignore_failures: bool,
    out: &mut Vec<DecomposedMech>,
) -> Result<()> {
    if p <= 0.0 {
        return Ok(());
    }
    let d_i32 = d as i32;
    let s_dc = det_count(s, d_i32);
    if s_dc <= 2 {
        out.push(DecomposedMech {
            components: vec![s.clone()],
            p,
        });
        return Ok(());
    }

    // Collect only edges whose first detector is in `s` (each edge is indexed by `e[0]`,
    // guaranteeing no duplicates) and whose detectors are all in `s`.
    let mut cand: Vec<usize> = Vec::new();
    for &t in &s[..s_dc] {
        let tu = t as usize;
        if tu < model.edges_by_det.len() {
            for &ei in &model.edges_by_det[tu] {
                if det_subset(&model.edges[ei], s, d_i32) {
                    cand.push(ei);
                }
            }
        }
    }
    cand.sort_unstable();

    const MAX_COMPONENTS: usize = 4;
    struct Search<'a> {
        model: &'a DemEdgeModel,
        cand: &'a [usize],
        d_i32: i32,
        chosen: Vec<usize>,
        best_chosen: Vec<usize>,
        best_rem: Sig,
        best_score: f64,
    }
    impl<'a> Search<'a> {
        #[inline]
        fn edge_obs_prob(&self, ci: usize) -> f64 {
            if self.model.edge_has_obs[ci] {
                self.model.edge_probs[ci]
            } else {
                0.0
            }
        }

        fn rec(&mut self, remnant: &Sig, rem_dc: usize, min_pos: usize, acc_score: f64) {
            if rem_dc <= 2 {
                let Some(&idx) = self.model.edge_idx.get(remnant) else {
                    return;
                };
                let score = acc_score + self.edge_obs_prob(idx);
                if score > self.best_score {
                    self.best_score = score;
                    self.best_chosen.clear();
                    self.best_chosen.extend_from_slice(&self.chosen);
                    self.best_rem.clear();
                    self.best_rem.extend_from_slice(remnant);
                }
                return;
            }
            let rem_slots = MAX_COMPONENTS - self.chosen.len();
            if rem_slots <= 1 || rem_dc > 2 * rem_slots {
                return;
            }
            for pos in min_pos..self.cand.len() {
                let ci = self.cand[pos];
                let e = &self.model.edges[ci];
                if !det_subset(e, remnant, self.d_i32) {
                    continue;
                }
                let rem2 = sig_xor(remnant, e);
                let rem2_dc = det_count(&rem2, self.d_i32);
                if rem2_dc >= rem_dc {
                    continue;
                }
                let next_score = acc_score + self.edge_obs_prob(ci);
                self.chosen.push(ci);
                self.rec(&rem2, rem2_dc, pos, next_score);
                self.chosen.pop();
            }
        }
    }

    let mut search = Search {
        model,
        cand: &cand,
        d_i32,
        chosen: Vec::with_capacity(MAX_COMPONENTS),
        best_chosen: Vec::new(),
        best_rem: Vec::new(),
        best_score: -1.0,
    };
    search.rec(s, s_dc, 0, 0.0);
    if search.best_score >= 0.0 {
        let mut comps = Vec::with_capacity(search.best_chosen.len() + 1);
        for &ci in &search.best_chosen {
            comps.push(model.edges[ci].clone());
        }
        comps.push(search.best_rem);
        out.push(DecomposedMech {
            components: comps,
            p,
        });
        return Ok(());
    }

    // Fallback greedy peel allowing a <=2-detector remnant. Every valid peel edge is a subset
    // of `s`'s detectors, hence already present in `cand`.
    let mut comps = Vec::new();
    let mut remnant = s.clone();
    let mut ok = true;
    while det_count(&remnant, d_i32) > 2 {
        let mut best: Option<(usize, usize, bool, bool)> = None;
        for &ci in &cand {
            let e = &model.edges[ci];
            let ec = model.edge_dc[ci] as usize;
            if !det_subset(e, &remnant, d_i32) {
                continue;
            }
            let rem2 = sig_xor(&remnant, e);
            let compl_real = det_count(&rem2, d_i32) <= 2 && model.edge_idx.contains_key(&rem2);
            let eo = obs_subset(e, &remnant, d_i32);
            let better = match best {
                None => true,
                Some((_, b_dc, b_obs, b_compl)) => {
                    if compl_real != b_compl {
                        compl_real
                    } else if eo != b_obs {
                        eo
                    } else {
                        ec > b_dc
                    }
                }
            };
            if better {
                best = Some((ci, ec, eo, compl_real));
                if compl_real && eo && ec == 2 {
                    break;
                }
            }
        }
        let Some((bci, _, _, _)) = best else {
            ok = false;
            break;
        };
        let be = &model.edges[bci];
        comps.push(be.clone());
        remnant = sig_xor(&remnant, be);
    }
    if !ok {
        if ignore_failures {
            out.push(DecomposedMech {
                components: vec![s.clone()],
                p,
            });
            return Ok(());
        }
        return Err(XtimError::compile(format!(
            "failed to decompose error with {} detectors into graphlike components",
            det_count(s, d_i32)
        )));
    }
    comps.push(remnant);
    out.push(DecomposedMech {
        components: comps,
        p,
    });
    Ok(())
}

// ============================================================================
// Coset / Erasure Splitting for Clifford-cutoff Stim DEM Emission
// ============================================================================

#[derive(Debug, Clone)]
pub struct ErasureSplit {
    pub uw: usize,
    pub dm: Vec<u64>,
    pub g: Vec<Vec<u64>>,
    pub piv: Vec<usize>,
    pub h: Vec<Vec<u64>>,
    pub hpiv: Vec<usize>,
}

impl ErasureSplit {
    pub fn v(&self) -> usize {
        self.g.len() + self.h.len()
    }
}

pub fn erasure_q(p: f64, v: usize, offset: bool) -> Result<(f64, f64)> {
    let v_i32 = v as i32;
    if !offset {
        if !(1.0 - p > 1e-12) {
            return Err(XtimError::compile(
                "erasure_q: over-mixing probability (1 - p <= 0)",
            ));
        }
        let q = -((-p).ln_1p() * 2.0f64.powi(1 - v_i32)).exp_m1() / 2.0;
        Ok((q, 0.0))
    } else {
        if !(1.0 - 2.0 * p > 1e-12) {
            return Err(XtimError::compile(
                "erasure_q: over-mixing probability (1 - 2p <= 0)",
            ));
        }
        let l1 = (-p).ln_1p();
        let l2 = (-2.0 * p).ln_1p();
        let scale = 2.0f64.powi(-v_i32);
        let qw = -((2.0 * l1 - l2) * scale).exp_m1() / 2.0;
        let q = -(l2 * scale).exp_m1() / 2.0;
        Ok((q, qw))
    }
}

pub fn erasure_split(w_vecs: &[Vec<u64>], dm: &[u64]) -> ErasureSplit {
    let uw = dm.len();
    let mut g: Vec<Vec<u64>> = Vec::new();
    let mut piv: Vec<usize> = Vec::new();
    let mut h: Vec<Vec<u64>> = Vec::new();
    let mut hpiv: Vec<usize> = Vec::new();
    let mut d_buf = vec![0u64; uw];

    for w0 in w_vecs {
        let mut x = w0.clone();
        x.resize(uw, 0);
        for i in 0..g.len() {
            if row_bit(&x, piv[i]) {
                row_xor(&mut x, &g[i]);
            }
        }
        for wi in 0..uw {
            d_buf[wi] = x[wi] & dm[wi];
        }
        if let Some(pd) = row_first_bit(&d_buf) {
            for gi in &mut g {
                if row_bit(gi, pd) {
                    row_xor(gi, &x);
                }
            }
            g.push(x);
            piv.push(pd);
            continue;
        }
        for i in 0..h.len() {
            if row_bit(&x, hpiv[i]) {
                row_xor(&mut x, &h[i]);
            }
        }
        if let Some(ph) = row_first_bit(&x) {
            for hi in &mut h {
                if row_bit(hi, ph) {
                    row_xor(hi, &x);
                }
            }
            h.push(x);
            hpiv.push(ph);
        }
    }

    ErasureSplit {
        uw,
        dm: dm.to_vec(),
        g,
        piv,
        h,
        hpiv,
    }
}

pub fn erasure_pure(s: &ErasureSplit, c: &[u64]) -> bool {
    let mut x = c.to_vec();
    x.resize(s.uw, 0);
    for i in 0..s.g.len() {
        if row_bit(&x, s.piv[i]) {
            row_xor(&mut x, &s.g[i]);
        }
    }
    for i in 0..s.h.len() {
        if row_bit(&x, s.hpiv[i]) {
            row_xor(&mut x, &s.h[i]);
        }
    }
    row_first_bit(&x).is_none()
}

/// Number of candidate patterns `sum_{j <= t} C(r, j) * 2^k` for cutoff `t` (`< 0` = all).
pub fn erasure_candidates(s: &ErasureSplit, cutoff: i32) -> f64 {
    let r = s.g.len();
    let k = s.h.len();
    if cutoff < 0 || (cutoff as usize) >= r {
        return 2.0f64.powi((r + k) as i32);
    }
    let mut sum = 0.0;
    let mut binom = 1.0;
    for j in 0..=(cutoff as usize) {
        sum += binom;
        binom = binom * (r - j) as f64 / (j + 1) as f64;
    }
    sum * 2.0f64.powi(k as i32)
}

pub fn enumerate_erasure_split<F: FnMut(&[u64])>(
    s: &ErasureSplit,
    c: &[u64],
    pure: bool,
    cutoff: i32,
    mut cb: F,
) -> u64 {
    let r = s.g.len();
    let mut x = c.to_vec();
    x.resize(s.uw, 0);
    for i in 0..r {
        if row_bit(&x, s.piv[i]) {
            row_xor(&mut x, &s.g[i]);
        }
    }
    let depth = if cutoff < 0 || (cutoff as usize) > r {
        r
    } else {
        cutoff as usize
    };
    let mut kept = 0u64;

    fn rec<F: FnMut(&[u64])>(
        s: &ErasureSplit,
        x: &mut [u64],
        start: usize,
        left: usize,
        pure: bool,
        cutoff: i32,
        kept: &mut u64,
        cb: &mut F,
    ) {
        let wt: usize = (0..s.uw)
            .map(|w| (x[w] & s.dm[w]).count_ones() as usize)
            .sum();
        if cutoff < 0 || wt <= cutoff as usize {
            let k = s.h.len();
            let is_zero = |y: &[u64]| y.iter().all(|&w| w == 0);
            if !(pure && is_zero(x)) {
                cb(x);
                *kept += 1;
            }
            if k > 0 {
                let lim = 1u64 << k;
                for gidx in 1..lim {
                    row_xor(x, &s.h[gidx.trailing_zeros() as usize]);
                    if !(pure && is_zero(x)) {
                        cb(x);
                        *kept += 1;
                    }
                }
                row_xor(x, &s.h[k - 1]);
            }
        }
        if left == 0 {
            return;
        }
        for i in start..s.g.len() {
            row_xor(x, &s.g[i]);
            rec(s, x, i + 1, left - 1, pure, cutoff, kept, cb);
            row_xor(x, &s.g[i]);
        }
    }

    rec(s, &mut x, 0, depth, pure, cutoff, &mut kept, &mut cb);
    kept
}

// ============================================================================
// Public Algebraic Queries: canonical_report, detector_determinism,
// dem_column_layout, expectation_frames
// ============================================================================

/// Canonical single-stage form check on an already-parsed [`ParsedStim`].
pub fn canonical_report_from_parsed(ps: &ParsedStim) -> Result<Option<String>> {
    compiler_canonical_report_from_parsed(ps)
}

/// Canonical single-stage form check without exporting: returns `Ok(None)` iff canonical,
/// or `Ok(Some(reason))` naming the violation.
pub fn canonical_report(stim_text: &str) -> Result<Option<String>> {
    let ps = parse_stim_circuit(stim_text)?;
    canonical_report_from_parsed(&ps)
}

/// Exact noiseless detector/observable determinism partition (100% algebraic, zero bare state).
#[derive(Debug, Clone)]
pub struct DeterminismResult {
    pub num_detectors: usize,
    pub num_observables: usize,
    pub deterministic_detectors: Vec<usize>,
    pub gauge_detectors: Vec<usize>,
    pub deterministic_observables: Vec<usize>,
    pub gauge_observables: Vec<usize>,
    pub detector_parity: Vec<f64>,
    pub observable_parity: Vec<f64>,
}

pub fn detector_determinism_from_parsed(ps: &ParsedStim) -> Result<DeterminismResult> {
    let raw = detector_determinism_raw_from_parsed(ps)?;
    let nd_set: BTreeSet<usize> = raw.nondet.iter().copied().collect();
    let mut deterministic_detectors = Vec::new();
    let mut gauge_detectors = Vec::new();
    for d in 0..raw.d {
        if nd_set.contains(&d) {
            gauge_detectors.push(d);
        } else {
            deterministic_detectors.push(d);
        }
    }
    let mut deterministic_observables = Vec::new();
    let mut gauge_observables = Vec::new();
    for &oi in &raw.declared_obs {
        if nd_set.contains(&(raw.d + oi)) {
            gauge_observables.push(oi);
        } else {
            deterministic_observables.push(oi);
        }
    }
    Ok(DeterminismResult {
        num_detectors: raw.d,
        num_observables: raw.o,
        deterministic_detectors,
        gauge_detectors,
        deterministic_observables,
        gauge_observables,
        detector_parity: raw.det_parities,
        observable_parity: raw.obs_parities,
    })
}

pub fn detector_determinism(stim_text: &str) -> Result<DeterminismResult> {
    let ps = parse_stim_circuit(stim_text)?;
    detector_determinism_from_parsed(&ps)
}

/// Structural DEM column layout (`n_obs = O + R`, `logical_flip = [(decision_k, col)]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DemColumnLayout {
    pub n_obs: usize,
    pub logical_flip: Vec<(usize, usize)>,
}

pub fn dem_column_layout(stim_text: &str) -> Result<DemColumnLayout> {
    let ps = parse_stim_circuit(stim_text)?;
    let o = ps.observables.keys().next_back().map_or(0, |&k| k + 1);
    let r = ps.expectation_labels.len();
    let n_obs = o + r;
    let ndec = ps
        .decisions
        .iter()
        .map(|(k, _)| *k + 1)
        .max()
        .unwrap_or(0);
    let logical_flip = (0..ndec).map(|k| (k, o + r + k)).collect();
    Ok(DemColumnLayout {
        n_obs,
        logical_flip,
    })
}

/// Exact algebraic verification of declared `PAULI_EXPECTATION` byproduct frames (zero bare state).
#[derive(Debug, Clone)]
pub struct FrameCheckResult {
    pub num_columns: usize,
    pub required: Vec<Vec<usize>>,
    pub declared: Vec<Vec<usize>>,
    pub solvable: Vec<bool>,
    pub column_ok: Vec<bool>,
    pub all_ok: bool,
    pub refusal: String,
}

pub fn expectation_frames(stim_text: &str) -> Result<FrameCheckResult> {
    let ps = parse_stim_circuit(stim_text)?;
    if ps.circuit.has_feedback() {
        return Err(XtimError::compile(
            "classically-controlled Pauli feedback is not handled by the PAULI_EXPECTATION frame verifier",
        ));
    }
    let clean = strip_noise_for_analysis(&ps.circuit);
    let deferred = defer_measurements(&clean)?;
    let mut pf = build_parity_form(&deferred)?;
    if pf.rejected {
        return Err(XtimError::compile(format!(
            "expectation_frames: circuit outside parity-form class: {}",
            pf.reject_reason
        )));
    }
    let n = deferred.n;
    stabilize_magic_columns(&mut pf.columns, &mut pf.coeffs, pf.support.d)?;

    // Build exact fixed Pauli stabilizer subgroup G = stab(|S>) cap C(odd_axes) (zero bare state!).
    let mut s_gens = pf.psi_z_gens;
    let mut zodd = Vec::new();
    for (k, col) in pf.columns.iter().enumerate() {
        let (zm, off) = pf.support.z_string(col);
        let e = mod_pos(if off { pf.coeffs[k] } else { -pf.coeffs[k] }, 8);
        if (e & 1) == 0 {
            if e != 0 {
                let ph_add: u8 = if e == 2 { 1 } else { 3 };
                for g in &mut s_gens {
                    if g.commutes_with(&zm) {
                        continue;
                    }
                    if e == 4 {
                        g.phase = (g.phase + 2) & 3;
                    } else {
                        g.mul_assign(&zm);
                        g.phase = (g.phase + ph_add) & 3;
                    }
                }
            }
        } else {
            zodd.push(zm);
        }
    }
    for &gate in &pf.output_clifford {
        for g in &mut s_gens {
            g.conj_clifford(gate.kind, gate.a, gate.b);
        }
        for zm in &mut zodd {
            zm.conj_clifford(gate.kind, gate.a, gate.b);
        }
    }
    let mut axes = Vec::with_capacity(zodd.len());
    for mut q in zodd {
        let _ = hermitian_sign(&q)?;
        q.phase = (q.xz_overlap() & 3) as u8;
        axes.push(q);
    }

    // Kernel of commutation against odd axes -> fixed Pauli stabilizer generators `fixed_gens`.
    let fixed_gens: Vec<Pauli> = {
        let aw = axes.len() / 64 + 1;
        let mut basis: Vec<(Vec<u64>, Pauli, usize)> = Vec::new();
        let mut ker = Vec::new();
        for g in &s_gens {
            let mut v = vec![0u64; aw];
            for (k, ax) in axes.iter().enumerate() {
                if !g.commutes_with(ax) {
                    row_flip(&mut v, k);
                }
            }
            let mut p = g.clone();
            for (bv, bp, piv) in &basis {
                if row_bit(&v, *piv) {
                    row_xor(&mut v, bv);
                    p.mul_assign(bp);
                }
            }
            if let Some(piv) = row_first_bit(&v) {
                basis.push((v, p, piv));
            } else if !p.is_identity_xz() {
                ker.push(p);
            }
        }
        ker
    };

    // Terminal reads in record order.
    let mut reads: Vec<(PauliBasis, usize)> = Vec::new();
    for ins in &deferred.stream {
        if let InstrKind::Measure { basis, qubit, .. } = ins {
            reads.push((*basis, *qubit as usize));
        }
    }
    let m = reads.len();
    let nf = fixed_gens.len();
    let w_words = words_for(nf).max(1);
    let pw = words_for(m).max(1);

    let avec = |p: &Pauli| -> Vec<u64> {
        let mut v = vec![0u64; w_words];
        for (r, fg) in fixed_gens.iter().enumerate() {
            if p.anticommute_bit(fg) != 0 {
                row_flip(&mut v, r);
            }
        }
        v
    };

    // Global echelon basis over all reads with provenance.
    let mut basis: Vec<(Vec<u64>, Vec<u64>)> = Vec::new();
    let mut which: Vec<Option<usize>> = vec![None; nf.max(1)];
    let reduce = |v: &mut [u64],
                  prov: &mut [u64],
                  basis: &[(Vec<u64>, Vec<u64>)],
                  which: &[Option<usize>]| {
        for r in 0..nf {
            if !row_bit(v, r) {
                continue;
            }
            if let Some(bi) = which[r] {
                row_xor(v, &basis[bi].0);
                row_xor(prov, &basis[bi].1);
            }
        }
    };
    for (j, &(b, q)) in reads.iter().enumerate() {
        let mut v = avec(&Pauli::single(n, b, q));
        let mut prov = vec![0u64; pw];
        row_flip(&mut prov, j);
        reduce(&mut v, &mut prov, &basis, &which);
        if let Some(piv) = row_first_bit(&v) {
            which[piv] = Some(basis.len());
            basis.push((v, prov));
        }
    }

    // Collect declared PAULI_EXPECTATION columns.
    let mut exp_p = Vec::new();
    let mut declared_frames = Vec::new();
    for ins in &deferred.stream {
        if let InstrKind::Observable(ob) = ins {
            let mut p = Pauli::identity(n);
            for t in &ob.terms {
                match t.basis {
                    PauliBasis::X => p.set_x(t.qubit),
                    PauliBasis::Y => {
                        p.set_x(t.qubit);
                        p.set_z(t.qubit);
                        p.phase = (p.phase + 1) & 3;
                    }
                    PauliBasis::Z => p.set_z(t.qubit),
                }
            }
            exp_p.push(p);
            declared_frames.push(ob.frame.clone());
        }
    }

    let r_cols = exp_p.len();
    let mut required = Vec::with_capacity(r_cols);
    let mut declared = Vec::with_capacity(r_cols);
    let mut solvable = Vec::with_capacity(r_cols);
    let mut column_ok = Vec::with_capacity(r_cols);
    let mut all_ok = true;
    let mut refusal_body = String::new();

    for r in 0..r_cols {
        let mut dset = BTreeSet::new();
        for &idx in &declared_frames[r] {
            if idx < 0 || (idx as usize) >= m {
                return Err(XtimError::InvalidArg(
                    "a PAULI_EXPECTATION declared frame references an out-of-range record".into(),
                ));
            }
            dset.insert(idx as usize);
        }
        let dvec: Vec<usize> = dset.iter().copied().collect();

        let mut tv_vec = avec(&exp_p[r]);
        let mut tprov = vec![0u64; pw];
        reduce(&mut tv_vec, &mut tprov, &basis, &which);
        let is_solvable = tv_vec.iter().all(|&w| w == 0);
        let req_vec = if is_solvable {
            (0..m).filter(|&j| row_bit(&tprov, j)).collect()
        } else {
            Vec::new()
        };

        // Declared-only span check.
        let mut dbasis: Vec<Vec<u64>> = Vec::new();
        let mut dwhich: Vec<Option<usize>> = vec![None; nf.max(1)];
        let dreduce = |v: &mut [u64], dbasis: &[Vec<u64>], dwhich: &[Option<usize>]| {
            for g in 0..nf {
                if !row_bit(v, g) {
                    continue;
                }
                if let Some(bi) = dwhich[g] {
                    row_xor(v, &dbasis[bi]);
                }
            }
        };
        for &idx in &dvec {
            let (b, q) = reads[idx];
            let mut v = avec(&Pauli::single(n, b, q));
            dreduce(&mut v, &dbasis, &dwhich);
            if let Some(piv) = row_first_bit(&v) {
                dwhich[piv] = Some(dbasis.len());
                dbasis.push(v);
            }
        }
        let mut resid = avec(&exp_p[r]);
        dreduce(&mut resid, &dbasis, &dwhich);
        let unresolved: Vec<usize> = (0..nf).filter(|&g| row_bit(&resid, g)).collect();
        let ok = unresolved.is_empty();
        if !ok {
            all_ok = false;
            let _ = write!(
                refusal_body,
                "  column L{r}: declared frame does not determine <P>'s sign — unresolved generator(s)"
            );
            for g in unresolved {
                let _ = write!(refusal_body, " g#{g}");
            }
            refusal_body.push('\n');
        }

        required.push(req_vec);
        declared.push(dvec);
        solvable.push(is_solvable);
        column_ok.push(ok);
    }

    let refusal = if all_ok {
        String::new()
    } else {
        format!(
            "declared PAULI_EXPECTATION frame(s) do not determine <P>'s sign \
             (unresolved sign-controlling generator):\n{refusal_body}"
        )
    };

    Ok(FrameCheckResult {
        num_columns: r_cols,
        required,
        declared,
        solvable,
        column_ok,
        all_ok,
        refusal,
    })
}

// ============================================================================
// Unified DEM Export (`DemFormat::Stim` and `DemFormat::Xdem`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DemFormat {
    Stim,
    Xdem,
}

#[derive(Debug, Clone)]
pub struct DemOptions {
    pub format: DemFormat,
    pub approximate_disjoint_errors: f64,
    pub decompose_errors: bool,
    pub ignore_decomposition_failures: bool,
    pub drop_gauge_observables: bool,
    pub trusted_detectors: Vec<usize>,
    pub trusted_observables: Vec<usize>,
    pub clifford_cutoff: i32,
    pub erasure: bool,
    pub require_canonical: bool,
}

impl Default for DemOptions {
    fn default() -> Self {
        Self {
            format: DemFormat::Stim,
            approximate_disjoint_errors: 0.0,
            decompose_errors: false,
            ignore_decomposition_failures: false,
            drop_gauge_observables: false,
            trusted_detectors: Vec::new(),
            trusted_observables: Vec::new(),
            clifford_cutoff: DEM_CLIFFORD_CUTOFF_DEFAULT,
            erasure: false,
            require_canonical: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DemExportResult {
    pub dem: String,
    pub extended: bool,
    pub d: usize,
    pub o: usize,
    pub dropped_observables: Vec<usize>,
    pub clifford_faults: usize,
    pub clifford_dropped_mass: f64,
    pub absorbed_faults: u64,
    pub absorbed_mass: f64,
}

#[inline]
fn append_target(out: &mut String, t: i32, d: usize) {
    let tu = t as usize;
    if tu < d {
        out.push_str(" D");
        push_u32(out, tu as u32);
    } else {
        out.push_str(" L");
        push_u32(out, (tu - d) as u32);
    }
}

fn emit_sig_line(
    out: &mut String,
    sig: &[i32],
    p: f64,
    tag: &str,
    d: usize,
    covered: &mut [bool],
) {
    if p <= 0.0 {
        return;
    }
    out.push_str("error");
    out.push_str(tag);
    out.push('(');
    push_g17(out, p);
    out.push(')');
    for &t in sig {
        let tu = t as usize;
        if tu < covered.len() {
            covered[tu] = true;
        }
        append_target(out, t, d);
    }
    out.push('\n');
}

fn emit_decomposed_line(
    out: &mut String,
    m: &DecomposedMech,
    tag: &str,
    d: usize,
    covered: &mut [bool],
) {
    if m.p <= 0.0 {
        return;
    }
    out.push_str("error");
    out.push_str(tag);
    out.push('(');
    push_g17(out, m.p);
    out.push(')');
    for (ci, comp) in m.components.iter().enumerate() {
        if ci > 0 {
            out.push_str(" ^");
        }
        for &t in comp {
            let tu = t as usize;
            if tu < covered.len() {
                covered[tu] = true;
            }
            append_target(out, t, d);
        }
    }
    out.push('\n');
}

/// Export a Stim-compatible `.dem` or canonical `.xdem` v1 model using the zero-bare-state
/// algebraic engine.
pub fn export_dem(stim_text: &str, opts: &DemOptions) -> Result<DemExportResult> {
    if opts.require_canonical && opts.format != DemFormat::Xdem {
        return Err(XtimError::InvalidArg(
            "require_canonical=true is a format=Xdem option (refusing)".into(),
        ));
    }
    if opts.clifford_cutoff < -1 {
        return Err(XtimError::InvalidArg(format!(
            "clifford_cutoff must be >= 0 (or -1 = exact), got {}",
            opts.clifford_cutoff
        )));
    }
    if opts.erasure && opts.decompose_errors {
        return Err(XtimError::InvalidArg(
            "erasure output cannot be combined with decompose_errors".into(),
        ));
    }

    let comp_opts = CompileOptions {
        approximate_disjoint_errors: opts.approximate_disjoint_errors,
        require_canonical: opts.require_canonical && opts.format == DemFormat::Xdem,
    };
    let core = compile_for_dem(
        stim_text,
        comp_opts,
        opts.drop_gauge_observables,
        &opts.trusted_detectors,
        &opts.trusted_observables,
    )?;

    let d = core.file.d;
    let o = core.file.o;

    // Extended .xdem format output.
    if opts.format == DemFormat::Xdem && core.extended {
        if opts.decompose_errors
            || opts.ignore_decomposition_failures
            || opts.erasure
            || opts.drop_gauge_observables
            || !opts.trusted_detectors.is_empty()
            || !opts.trusted_observables.is_empty()
            || opts.clifford_cutoff != DEM_CLIFFORD_CUTOFF_DEFAULT
        {
            return Err(XtimError::InvalidArg(
                "export_dem(format=Xdem): decompose_errors, ignore_decomposition_failures, erasure, drop_gauge_observables, trusted_*, and non-default clifford_cutoff are not valid on an extended .xdem output"
                    .into(),
            ));
        }
        let comment = format!(
            "xdem absorbed_faults={} absorbed_mass={}",
            core.absorbed_faults,
            format_g17(core.absorbed_mass)
        );
        let text = emit_with_comment(&core.file, Some(&comment));
        return Ok(DemExportResult {
            dem: text,
            extended: true,
            d,
            o,
            dropped_observables: core.dropped_observables,
            clifford_faults: 0,
            clifford_dropped_mass: 0.0,
            absorbed_faults: core.absorbed_faults,
            absorbed_mass: core.absorbed_mass,
        });
    }

    // Plain Stim DEM emission (either non-extended circuit OR magic circuit lowered via
    // exact algebraic coset laws + clifford_cutoff / erasure).
    let mut pauli_hash: MixHashMap<Sig, f64> = MixHashMap::default();
    let mut pauli_btree: BTreeMap<Sig, f64> = if core.extended {
        pauli_hash.reserve(core.file.num_lines());
        for li in 0..core.file.num_lines() {
            let r0 = core.file.rot_off[li] as usize;
            let r1 = core.file.rot_off[li + 1] as usize;
            let l0 = core.file.late_off[li] as usize;
            let l1 = core.file.late_off[li + 1] as usize;
            let p = core.file.p[li];
            if r0 == r1 && l0 == l1 && p > 0.0 {
                let f0 = core.file.flip_off[li] as usize;
                let f1 = core.file.flip_off[li + 1] as usize;
                if f0 < f1 {
                    let mut sig: Sig = core.file.flip_cols[f0..f1].to_vec();
                    if !sig.windows(2).all(|w| w[0] <= w[1]) {
                        sig.sort_unstable();
                    }
                    let e = pauli_hash.entry(sig).or_insert(0.0);
                    *e = xor_compose_p(*e, p);
                }
            }
        }
        BTreeMap::new()
    } else {
        core.acc_plain
    };

    struct CachedEtaLaw {
        base_off: Vec<u64>,
        coins_flat: Vec<u64>,
        coin_pivs: Vec<usize>,
        w_sigs: Vec<Sig>,
        w_ids: Vec<i32>,
        w_split: ErasureSplit,
        w_v: usize,
        w_cand: f64,
        w_nonzero_lines: Option<Vec<Sig>>,
    }

    struct CliffRec {
        p: f64,
        v: usize,
        offset: bool,
        q: f64,
        qw: f64,
        eta_id: usize,
        /// `None` means support is identically `eta_entries[eta_id].w_ids`.
        supp_override: Option<Sig>,
        kept: u64,
        dropped: f64,
        erasure_line: bool,
        eoff: Sig,
        /// For `!erasure_line && offset`: the `c + W` coset patterns (emitted at `q`).
        /// Pure cosets and the `W\{0}` half of offset cosets stream from `eta_entries[eta_id].w_nonzero_lines`.
        c_lines: Vec<Sig>,
    }

    let mut eta_entries: Vec<CachedEtaLaw> = Vec::new();
    let mut records: Vec<CliffRec> = Vec::new();
    if core.extended && (d + o) > 0 {
        let nw = words_for(d + o);
        let ax_view = AxisView {
            base: &core.file.axes,
            extra: &[],
        };
        let mut scratch = LawScratch::default();
        let mut eta_cache: MixHashMap<Vec<(u32, u8)>, usize> = MixHashMap::default();
        let mut eta_key: Vec<(u32, u8)> = Vec::new();
        let mut off_buf: Vec<u64> = vec![0u64; nw];
        let mut comp_buf = Composed {
            flip: crate::bits::Bits::zeros(d + o),
            tau: Vec::new(),
            eta: Vec::new(),
        };

        let words_to_sig = |wslice: &[u64]| -> Sig {
            let mut s = Vec::new();
            for (w, &bits) in wslice.iter().enumerate() {
                let mut m = bits;
                while m != 0 {
                    s.push((w * 64 + m.trailing_zeros() as usize) as i32);
                    m &= m - 1;
                }
            }
            s
        };
        let from_ids_bits = |ids: &[i32], b: &[u64]| -> Sig {
            let mut s = Vec::new();
            for (w, &bits) in b.iter().enumerate() {
                let mut m = bits;
                while m != 0 {
                    s.push(ids[w * 64 + m.trailing_zeros() as usize]);
                    m &= m - 1;
                }
            }
            s
        };

        let mut c_in_bits: Vec<u64> = Vec::new();
        let mut c_out: Vec<i32> = Vec::new();
        for li in 0..core.file.num_lines() {
            let r0 = core.file.rot_off[li] as usize;
            let r1 = core.file.rot_off[li + 1] as usize;
            let l0 = core.file.late_off[li] as usize;
            let l1 = core.file.late_off[li + 1] as usize;
            let line_p = core.file.p[li];
            if (r0 == r1 && l0 == l1) || !(line_p > 0.0) {
                continue;
            }
            // Build normalized (axis, e mod 4) key for this single line (tau = 0 initially).
            eta_key.clear();
            for r in &core.file.rot[r0..r1] {
                eta_key.push((r.axis as u32, r.e & 3));
            }
            for r in &core.file.late[l0..l1] {
                eta_key.push((r.axis as u32, r.e & 3));
            }
            if !eta_key.windows(2).all(|w| w[0].0 < w[1].0) {
                eta_key.sort_unstable_by_key(|&(a, _)| a);
                // Fold duplicate axes mod 4 in place.
                let mut w_len = 0usize;
                let mut k = 0usize;
                while k < eta_key.len() {
                    let a = eta_key[k].0;
                    let mut e = eta_key[k].1;
                    k += 1;
                    while k < eta_key.len() && eta_key[k].0 == a {
                        e = e.wrapping_add(eta_key[k].1) & 3;
                        k += 1;
                    }
                    if e != 0 {
                        eta_key[w_len] = (a, e);
                        w_len += 1;
                    }
                }
                eta_key.truncate(w_len);
            }

            let eta_id = if let Some(&id) = eta_cache.get(&eta_key) {
                id
            } else {
                comp_buf.eta.clear();
                comp_buf.eta.extend(eta_key.iter().map(|&(a, e)| (a as usize, e)));
                // comp_buf.flip is always all-zero when building the cached eta law.
                xdem_law_into(
                    core.file.d,
                    core.file.o,
                    core.file.r,
                    &ax_view,
                    &comp_buf,
                    &mut scratch,
                )?;
                let mut coin_pivs = Vec::with_capacity(scratch.rank);
                let mut w_sigs = Vec::with_capacity(scratch.rank);
                for ci in 0..scratch.rank {
                    let row = &scratch.coins[ci * nw..(ci + 1) * nw];
                    let mut p = 0usize;
                    for w in (0..nw).rev() {
                        if row[w] != 0 {
                            p = w * 64 + (63 - row[w].leading_zeros() as usize);
                            break;
                        }
                    }
                    coin_pivs.push(p);
                    w_sigs.push(words_to_sig(row));
                }
                let mut w_ids: Vec<i32> = Vec::new();
                for ws in &w_sigs {
                    w_ids.extend_from_slice(ws);
                }
                w_ids.sort_unstable();
                w_ids.dedup();
                let uw = words_for(w_ids.len()).max(1);
                let mut dm = vec![0u64; uw];
                for (i, &t) in w_ids.iter().enumerate() {
                    if (t as usize) < d {
                        dm[i >> 6] |= 1u64 << (i & 63);
                    }
                }
                let w_bits: Vec<Vec<u64>> = w_sigs
                    .iter()
                    .map(|sig| {
                        let mut b = vec![0u64; uw];
                        for &t in sig {
                            let idx = w_ids.binary_search(&t).unwrap();
                            b[idx >> 6] ^= 1u64 << (idx & 63);
                        }
                        b
                    })
                    .collect();
                let w_split = erasure_split(&w_bits, &dm);
                let w_v = w_split.v();
                let w_cand = erasure_candidates(&w_split, opts.clifford_cutoff);
                let id = eta_entries.len();
                eta_entries.push(CachedEtaLaw {
                    base_off: scratch.off[..nw].to_vec(),
                    coins_flat: scratch.coins[..scratch.rank * nw].to_vec(),
                    coin_pivs,
                    w_sigs,
                    w_ids,
                    w_split,
                    w_v,
                    w_cand,
                    w_nonzero_lines: None,
                });
                eta_cache.insert(eta_key.clone(), id);
                id
            };

            let cached = &eta_entries[eta_id];
            // Compute exact reduced offset = reduce(base_off ^ flips, coins).
            off_buf.copy_from_slice(&cached.base_off);
            let f0 = core.file.flip_off[li] as usize;
            let f1 = core.file.flip_off[li + 1] as usize;
            for &col in &core.file.flip_cols[f0..f1] {
                let cu = col as usize;
                off_buf[cu >> 6] ^= 1u64 << (cu & 63);
            }
            for (ci, &p) in cached.coin_pivs.iter().enumerate() {
                if ((off_buf[p >> 6] >> (p & 63)) & 1) != 0 {
                    let row = &cached.coins_flat[ci * nw..(ci + 1) * nw];
                    for w in 0..nw {
                        off_buf[w] ^= row[w];
                    }
                }
            }
            let off_sig = words_to_sig(&off_buf);
            if cached.w_sigs.is_empty() {
                if !off_sig.is_empty() {
                    let e = pauli_hash.entry(off_sig).or_insert(0.0);
                    *e = xor_compose_p(*e, line_p);
                }
                continue;
            }

            // Because `coins` is full RREF and `off_buf` was reduced modulo all pivot bits,
            // `off_buf` lies in `W` iff `off_sig` is empty.
            let pure = off_sig.is_empty();
            let v = cached.w_v;
            if !opts.erasure {
                if opts.clifford_cutoff < 0 && v > DEM_SUPPORT_CAP {
                    return Err(XtimError::InvalidArg(format!(
                        "export_dem: fault {li} has coset support dimension v={v} > DEM_SUPPORT_CAP={DEM_SUPPORT_CAP} under exact clifford_cutoff=-1; use a finite clifford_cutoff or erasure=true or format=Xdem"
                    )));
                }
                let cand = cached.w_cand;
                if cand > (1u64 << DEM_SUPPORT_CAP) as f64 {
                    return Err(XtimError::InvalidArg(format!(
                        "export_dem: fault {li} has {cand:.0} candidate patterns (> 2^{DEM_SUPPORT_CAP}) at clifford_cutoff={}; use a smaller clifford_cutoff or erasure=true or format=Xdem",
                        opts.clifford_cutoff
                    )));
                }
            }

            // Partition `off_sig` into bits inside `w_ids` (`c_in_bits`) and outside (`c_out`).
            c_out.clear();
            let uw = cached.w_split.uw;
            c_in_bits.clear();
            c_in_bits.resize(uw, 0);
            if !pure {
                let w_ids = &cached.w_ids;
                let mut wi = 0usize;
                for &t in &off_sig {
                    while wi < w_ids.len() && w_ids[wi] < t {
                        wi += 1;
                    }
                    if wi < w_ids.len() && w_ids[wi] == t {
                        c_in_bits[wi >> 6] |= 1u64 << (wi & 63);
                    } else {
                        c_out.push(t);
                    }
                }
            }
            let supp_override = if c_out.is_empty() {
                None
            } else {
                Some(sig_xor(&cached.w_ids, &c_out))
            };

            if opts.erasure {
                records.push(CliffRec {
                    p: line_p,
                    v,
                    offset: !pure,
                    q: 0.0,
                    qw: 0.0,
                    eta_id,
                    supp_override,
                    kept: 1,
                    dropped: 0.0,
                    erasure_line: true,
                    eoff: off_sig,
                    c_lines: Vec::new(),
                });
            } else {
                let (q, qw) = erasure_q(line_p, v, !pure)?;
                let total_pts = 2.0f64.powi(v as i32);
                let need_w_lines = pure || qw > 0.0;
                if need_w_lines && eta_entries[eta_id].w_nonzero_lines.is_none() {
                    let entry = &mut eta_entries[eta_id];
                    let zero_bits = vec![0u64; entry.w_split.uw];
                    let mut w_lines = Vec::new();
                    let w_ids_ref = &entry.w_ids;
                    enumerate_erasure_split(
                        &entry.w_split,
                        &zero_bits,
                        true,
                        opts.clifford_cutoff,
                        |x| w_lines.push(from_ids_bits(w_ids_ref, x)),
                    );
                    entry.w_nonzero_lines = Some(w_lines);
                }
                if pure {
                    let kept = eta_entries[eta_id]
                        .w_nonzero_lines
                        .as_ref()
                        .unwrap()
                        .len() as u64;
                    let dropped = if opts.clifford_cutoff < 0 {
                        0.0
                    } else {
                        let kept_all = kept + 1;
                        line_p * (total_pts - kept_all as f64) / total_pts
                    };
                    records.push(CliffRec {
                        p: line_p,
                        v,
                        offset: false,
                        q,
                        qw: 0.0,
                        eta_id,
                        supp_override: None,
                        kept,
                        dropped,
                        erasure_line: false,
                        eoff: Vec::new(),
                        c_lines: Vec::new(),
                    });
                } else {
                    let det_out = det_count(&c_out, d as i32) as i32;
                    let eff_cutoff = if opts.clifford_cutoff < 0 {
                        -1
                    } else {
                        opts.clifford_cutoff - det_out
                    };
                    let mut c_lines = Vec::new();
                    let kept_c = if opts.clifford_cutoff >= 0 && eff_cutoff < 0 {
                        0
                    } else {
                        let entry = &eta_entries[eta_id];
                        let w_ids_ref = &entry.w_ids;
                        if c_out.is_empty() {
                            enumerate_erasure_split(
                                &entry.w_split,
                                &c_in_bits,
                                false,
                                eff_cutoff,
                                |x| c_lines.push(from_ids_bits(w_ids_ref, x)),
                            )
                        } else {
                            enumerate_erasure_split(
                                &entry.w_split,
                                &c_in_bits,
                                false,
                                eff_cutoff,
                                |x| {
                                    let w_sig = from_ids_bits(w_ids_ref, x);
                                    c_lines.push(sig_xor(&w_sig, &c_out));
                                },
                            )
                        }
                    };
                    let kept_w = if qw > 0.0 {
                        eta_entries[eta_id]
                            .w_nonzero_lines
                            .as_ref()
                            .unwrap()
                            .len() as u64
                    } else {
                        0
                    };
                    let kept = kept_c + kept_w;
                    let dropped = if opts.clifford_cutoff < 0 {
                        0.0
                    } else {
                        line_p * (total_pts - kept_c as f64) / total_pts
                    };
                    records.push(CliffRec {
                        p: line_p,
                        v,
                        offset: true,
                        q,
                        qw,
                        eta_id,
                        supp_override,
                        kept,
                        dropped,
                        erasure_line: false,
                        eoff: Vec::new(),
                        c_lines,
                    });
                }
            }
        }
    }

    // Build sorted Pauli list once (or BTreeMap if decomposition needs `dem_edge_model`).
    let mut pauli_sorted: Vec<(Sig, f64)> = Vec::new();
    let edge_model: Option<DemEdgeModel> = if opts.decompose_errors {
        if core.extended {
            for (k, v) in pauli_hash {
                pauli_btree.insert(k, v);
            }
        }
        let mut extra_edges: BTreeMap<Sig, f64> = BTreeMap::new();
        for r in &records {
            if r.erasure_line {
                continue;
            }
            if !r.offset {
                if let Some(ref wlines) = eta_entries[r.eta_id].w_nonzero_lines {
                    for sig in wlines {
                        if det_count(sig, d as i32) <= 2 {
                            let e = extra_edges.entry(sig.clone()).or_insert(0.0);
                            *e = xor_compose_p(*e, r.q);
                        }
                    }
                }
            } else {
                for sig in &r.c_lines {
                    if det_count(sig, d as i32) <= 2 {
                        let e = extra_edges.entry(sig.clone()).or_insert(0.0);
                        *e = xor_compose_p(*e, r.q);
                    }
                }
                if r.qw > 0.0 {
                    if let Some(ref wlines) = eta_entries[r.eta_id].w_nonzero_lines {
                        for sig in wlines {
                            if det_count(sig, d as i32) <= 2 {
                                let e = extra_edges.entry(sig.clone()).or_insert(0.0);
                                *e = xor_compose_p(*e, r.qw);
                            }
                        }
                    }
                }
            }
        }
        Some(dem_edge_model(&pauli_btree, d, Some(&extra_edges)))
    } else {
        if core.extended {
            pauli_sorted = pauli_hash.into_iter().filter(|(_, p)| *p > 0.0).collect();
            pauli_sorted.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        }
        None
    };

    let est_pauli = if core.extended && edge_model.is_none() {
        pauli_sorted.len()
    } else {
        pauli_btree.len()
    };
    let est_rec_lines: usize = records.iter().map(|r| (r.kept as usize).max(1)).sum();
    let mut out = String::with_capacity((est_pauli + est_rec_lines) * 48 + d * 24 + 256);
    let mut covered = vec![false; (d + o).max(1)];
    let mut clifford_dropped_mass = 0.0;
    if !records.is_empty() {
        for r in &records {
            clifford_dropped_mass += r.dropped;
        }
        out.push_str("# clifford faults=");
        push_u32(&mut out, records.len() as u32);
        out.push_str(" cutoff=");
        if opts.clifford_cutoff < 0 {
            out.push_str("inf");
        } else {
            push_u32(&mut out, opts.clifford_cutoff as u32);
        }
        out.push_str(" dropped_mass=");
        push_g17(&mut out, clifford_dropped_mass);
        if opts.erasure {
            out.push_str(" mode=erasure");
        }
        out.push('\n');
    }

    let mut dl = Vec::new();
    if let Some(ref model) = edge_model {
        for (sig, &prob) in &pauli_btree {
            dl.clear();
            decompose_one(
                model,
                sig,
                prob,
                d,
                opts.ignore_decomposition_failures,
                &mut dl,
            )?;
            for m in &dl {
                emit_decomposed_line(&mut out, m, "", d, &mut covered);
            }
        }
    } else if core.extended {
        for (sig, prob) in &pauli_sorted {
            emit_sig_line(&mut out, sig, *prob, "", d, &mut covered);
        }
    } else {
        for (sig, &prob) in &pauli_btree {
            emit_sig_line(&mut out, sig, prob, "", d, &mut covered);
        }
    }

    let mut tag_buf = String::with_capacity(24);
    for (id, r) in records.iter().enumerate() {
        out.push_str("# clifford f");
        push_u32(&mut out, id as u32);
        out.push_str(": p=");
        push_g17(&mut out, r.p);
        out.push_str(" v=");
        push_u32(&mut out, r.v as u32);
        out.push_str(" offset=");
        out.push(if r.offset { '1' } else { '0' });
        if r.offset && !r.erasure_line {
            out.push_str(" qW=");
            push_g17(&mut out, r.qw);
        }
        out.push_str(" support=");
        let supp: &[i32] = r
            .supp_override
            .as_deref()
            .unwrap_or(&eta_entries[r.eta_id].w_ids);
        for (i, &t) in supp.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            if (t as usize) < d {
                out.push('D');
                push_u32(&mut out, t as u32);
            } else {
                out.push('L');
                push_u32(&mut out, (t as usize - d) as u32);
            }
        }
        out.push_str(" kept=");
        let _ = write!(out, "{}", r.kept);
        out.push_str(" dropped=");
        push_g17(&mut out, r.dropped);
        out.push('\n');

        tag_buf.clear();
        tag_buf.push_str("[clifford:f");
        push_u32(&mut tag_buf, id as u32);
        tag_buf.push(']');
        if r.erasure_line {
            out.push_str("erasure");
            out.push_str(&tag_buf);
            out.push('(');
            push_g17(&mut out, r.p);
            out.push(')');
            for &t in &r.eoff {
                let tu = t as usize;
                if tu < covered.len() {
                    covered[tu] = true;
                }
                append_target(&mut out, t, d);
            }
            for g in &eta_entries[r.eta_id].w_sigs {
                out.push_str(" |");
                for &t in g {
                    let tu = t as usize;
                    if tu < covered.len() {
                        covered[tu] = true;
                    }
                    append_target(&mut out, t, d);
                }
            }
            out.push('\n');
        } else {
            let mut emit_rec_sig = |sig: &Sig, prob: f64| -> Result<()> {
                if let Some(ref model) = edge_model {
                    dl.clear();
                    decompose_one(
                        model,
                        sig,
                        prob,
                        d,
                        opts.ignore_decomposition_failures,
                        &mut dl,
                    )?;
                    for m in &dl {
                        emit_decomposed_line(&mut out, m, &tag_buf, d, &mut covered);
                    }
                } else {
                    emit_sig_line(&mut out, sig, prob, &tag_buf, d, &mut covered);
                }
                Ok(())
            };
            if !r.offset {
                if let Some(ref wlines) = eta_entries[r.eta_id].w_nonzero_lines {
                    for sig in wlines {
                        emit_rec_sig(sig, r.q)?;
                    }
                }
            } else {
                for sig in &r.c_lines {
                    emit_rec_sig(sig, r.q)?;
                }
                if r.qw > 0.0 {
                    if let Some(ref wlines) = eta_entries[r.eta_id].w_nonzero_lines {
                        for sig in wlines {
                            emit_rec_sig(sig, r.qw)?;
                        }
                    }
                }
            }
        }
    }

    // Detector coordinate / uncovered detector lines.
    for det in 0..d {
        let coords = core.detector_coords.get(det).map(Vec::as_slice).unwrap_or(&[]);
        if !coords.is_empty() {
            out.push_str("detector(");
            for (i, &c) in coords.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                push_g19(&mut out, c);
            }
            out.push_str(") D");
            push_u32(&mut out, det as u32);
            out.push('\n');
        } else if !covered[det] {
            out.push_str("detector D");
            push_u32(&mut out, det as u32);
            out.push('\n');
        }
    }
    for &oid in &core.declared_obs {
        if d + oid < covered.len() && !covered[d + oid] {
            out.push_str("logical_observable L");
            push_u32(&mut out, oid as u32);
            out.push('\n');
        }
    }

    Ok(DemExportResult {
        dem: out,
        extended: false,
        d,
        o,
        dropped_observables: core.dropped_observables,
        clifford_faults: records.len(),
        clifford_dropped_mass,
        absorbed_faults: core.absorbed_faults,
        absorbed_mass: core.absorbed_mass,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detector_determinism_algebraic_exact() {
        let text = "\
R 0 1 2
H 0
CX 0 1
M 0 !1 2
DETECTOR rec[-3] rec[-2]
DETECTOR rec[-3]
OBSERVABLE_INCLUDE(0) rec[-1]
OBSERVABLE_INCLUDE(1) rec[-2]
";
        let r = detector_determinism(text).unwrap();
        assert_eq!(r.deterministic_detectors, vec![0]);
        assert_eq!(r.gauge_detectors, vec![1]);
        assert_eq!(r.deterministic_observables, vec![0]);
        assert_eq!(r.gauge_observables, vec![1]);
        // D0 = Z0 * (-Z1) on Bell state -> parity -1.0!
        assert!((r.detector_parity[0] - (-1.0)).abs() < 1e-9);
        assert!(r.detector_parity[1].abs() < 1e-9);
        assert!((r.observable_parity[0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn expectation_frames_and_column_layout() {
        // Bell pair teleportation with PAULI_EXPECTATION(0) Z2 rec[-1]
        let text = "\
R 0 1 2
H 1
CX 1 2
CX 0 1
H 0
M 0 1
PAULI_EXPECTATION(0) Z2 rec[-1]
PAULI_EXPECTATION(1) Z2
DECISION(0) rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]
";
        let layout = dem_column_layout(text).unwrap();
        assert_eq!(layout.n_obs, 3); // O=1 + R=2
        assert_eq!(layout.logical_flip, vec![(0, 3)]);

        let fc = expectation_frames(text).unwrap();
        assert_eq!(fc.num_columns, 2);
        assert_eq!(fc.solvable, vec![true, true]);
        assert_eq!(fc.column_ok, vec![true, false]);
        assert!(!fc.all_ok);
        assert_eq!(fc.required[0], vec![1]);
    }

    #[test]
    fn dem_export_decompose_drop_gauge_and_erasure() {
        // 3-detector hyperedge (CORRELATED_ERROR X0 X1 X2) decomposed into real edges
        // (D0 D1 and D2) via BFS/DP graphlike decomposition.
        let text = "\
R 0 1 2
X_ERROR(0.01) 2
CORRELATED_ERROR(0.01) X0 X1
CORRELATED_ERROR(0.005) X0 X1 X2
M 0 1 2
DETECTOR rec[-3]
DETECTOR rec[-2]
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-1]
";
        let mut opts = DemOptions::default();
        opts.decompose_errors = true;
        let res = export_dem(text, &opts).unwrap();
        assert!(res.dem.contains(" ^ "), "expected decomposed hyperedge:\n{}", res.dem);
        assert!(
            res.dem.contains(") D0 D1 ^ D2 L0") || res.dem.contains(") D2 L0 ^ D0 D1"),
            "unexpected decomposition:\n{}",
            res.dem
        );

        // Drop gauge observable test.
        let g_text = "\
R 0 1
H 0
X_ERROR(0.01) 1
M 0 1
DETECTOR rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
";
        let mut g_opts = DemOptions::default();
        g_opts.drop_gauge_observables = true;
        let g_res = export_dem(g_text, &g_opts).unwrap();
        assert_eq!(g_res.dropped_observables, vec![0]);
        assert!(!g_res.dem.contains("L0"));

        // Magic circuit lowered to Stim DEM with erasure=true and clifford_cutoff=2.
        let m_text = "\
R 0 1
H 0
CX 0 1
X_ERROR(0.01) 0
T 0
T_DAG 1
MX 0 1
DETECTOR rec[-2] rec[-1]
";
        let mut e_opts = DemOptions::default();
        e_opts.format = DemFormat::Stim;
        e_opts.erasure = true;
        let e_res = export_dem(m_text, &e_opts).unwrap();
        assert_eq!(e_res.clifford_faults, 1);
        assert!(e_res.dem.contains("erasure[clifford:f0]("), "{}", e_res.dem);

        let mut c_opts = DemOptions::default();
        c_opts.format = DemFormat::Stim;
        c_opts.clifford_cutoff = 2;
        let c_res = export_dem(m_text, &c_opts).unwrap();
        assert_eq!(c_res.clifford_faults, 1);
        assert!(c_res.dem.contains("error[clifford:f0]("), "{}", c_res.dem);
    }
}
