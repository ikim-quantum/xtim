//! `xdem 3` open-port compiler, representation ([`FactoredPort`]), and native runtime
//! ([`FactoredPortModel`], [`FactoredPortGadget`]).
//!
//! Compiles an [`OpenPortSpec`] directly to a factored Clifford-only [`FactoredXdem`] core plus
//! [`PortMeta`] (with sparse environmental elimination and sparse `pauli_frame` certification), and
//! executes exact conditional instruments and single-fault decoder tables natively on
//! [`FactoredXdem`] without lowering to quadratic flat `xdem 1` / `xdem 2`.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use crate::error::{Result, XtimError};
use crate::pauli::PauliBasis;
use crate::xdem3::compile::{compile_stim_to_xdem3_with_pullbacks, CompileV3Options, SparseSignedPauli};
use crate::xdem3::{lower, validate, xor_sorted_into, Csr, FactoredXdem, QueryScratch, QueryV3, SparseComposed, NONE};

use super::algebra::{words, BitMask, LPauli};
use super::compile::{
    assemble_augmented, count_sites_and_records, parse_code, BodyFault, FaultMap, FaultSite, OpenPortSpec,
};
use super::format::{split_readout, Contract, Direction, ObsRole, PortMeta, XdemFile2};
use super::instrument::{
    apply_core_on_state, next_model_uid, AxisTableRef, InstrumentCache, InstrumentCore, OutcomeKey, ShotInstrument,
    ShotRng, ShotScratch,
};
use super::runner::{FrameRegister, GadgetOutcome, LineSampler, LogicalState};
use super::window::{decompose_branch_paulis, FaultBranch};

/// An open-port gadget backed by a factored `xdem 3` core ([`FactoredXdem`]) and the separate ideal
/// logical promise ([`PortMeta`]).
///
/// Lines `0..n_in` of `core` are the `input` lines (probability `0`, external ids `0..n_in`); lines
/// `n_in..core.num_lines()` are the physical error lines.
#[derive(Debug, Clone)]
pub struct FactoredPort {
    pub port: PortMeta,
    pub core: FactoredXdem,
    pub n_in: usize,
}

impl FactoredPort {
    #[inline]
    pub fn k(&self) -> usize {
        self.port.k
    }

    #[inline]
    pub fn num_inputs(&self) -> usize {
        self.n_in
    }

    #[inline]
    pub fn num_errors(&self) -> usize {
        self.core.num_lines() - self.n_in
    }

    /// Axes appearing in at least one `rot` record of `core`.
    pub fn rotatable_axes(&self) -> Vec<bool> {
        let mut r = vec![false; self.core.num_axes()];
        for &a in &self.core.rot_axis {
            r[a as usize] = true;
        }
        r
    }

    /// Lower this `FactoredPort` to a flat `xdem 2` [`XdemFile2`] for interoperability with legacy
    /// `xdem 2` tools (`OpenPortModel`, `WindowDem`, `Runner`, `emit_v2`).
    pub fn to_v2(&self) -> Result<XdemFile2> {
        let low = lower::lower_to_v1_unchecked(&self.core)?;
        Ok(XdemFile2 {
            port: self.port.clone(),
            core: low.file,
            n_in: self.n_in,
        })
    }

    /// Sparse `pauli_frame` contract certification directly on [`FactoredXdem`]: verifies that no
    /// product of rotatable axes flips output syndrome bits with empty detector image.
    pub fn certify_pauli_frame(&self) -> Result<()> {
        if self.port.syndrome.is_empty() {
            return Ok(());
        }
        let roles = self.port.obs_roles();
        let d = self.core.d;
        let rot = self.rotatable_axes();
        let ax_res = self.core.resolve_axes();
        // Sparse echelon pivoted on lowest detector column: piv -> (det_cols, syn_cols, axes).
        let mut ech: BTreeMap<u32, (Vec<u32>, Vec<u32>, Vec<u32>)> = BTreeMap::new();
        let mut tmp = Vec::new();
        'axes: for (a, &is_rot) in rot.iter().enumerate() {
            if !is_rot {
                continue;
            }
            let mut dv: Vec<u32> = Vec::new();
            let mut sv: Vec<u32> = Vec::new();
            for &c in ax_res.img.row(a) {
                let cu = c as usize;
                if cu < d {
                    dv.push(c);
                } else if let ObsRole::Syn(si) = roles[cu - d] {
                    sv.push(si as u32);
                }
            }
            sv.sort_unstable();
            let mut av = vec![a as u32];
            while let Some(&piv) = dv.first() {
                if let Some((rd, rs, ra)) = ech.get(&piv) {
                    tmp.clear();
                    xor_sorted_into(&dv, rd, &mut tmp);
                    std::mem::swap(&mut dv, &mut tmp);
                    tmp.clear();
                    xor_sorted_into(&sv, rs, &mut tmp);
                    std::mem::swap(&mut sv, &mut tmp);
                    tmp.clear();
                    xor_sorted_into(&av, ra, &mut tmp);
                    std::mem::swap(&mut av, &mut tmp);
                } else {
                    ech.insert(piv, (dv, sv, av));
                    continue 'axes;
                }
            }
            if !sv.is_empty() {
                let product: Vec<String> = av.iter().map(|b| format!("Q{b}")).collect();
                let mut sm = BitMask::ZERO;
                for &s in &sv {
                    sm.flip(s as usize);
                }
                return Err(XtimError::compile(format!(
                    "open-port contract pauli_frame refused: the rotatable axis product {} flips \
                     output syndrome bits {sm} with no detector image (an unmeasured coherent \
                     syndrome residual would be twirled at the seam)",
                    product.join("*"),
                )));
            }
        }
        Ok(())
    }

    /// Validate the `FactoredXdem` core, port metadata dimensions, and (if `PauliFrame`) contract.
    pub fn validate(&self, flat: bool) -> Result<()> {
        validate::validate(&self.core, flat, false)?;
        let o = 2 * self.port.k + self.port.syndrome.len();
        if self.core.o != o {
            return Err(XtimError::XdemFile(format!(
                "open port: core has {} observables, expected {o}",
                self.core.o
            )));
        }
        if self.n_in > self.core.num_lines() {
            return Err(XtimError::XdemFile("open port: n_in exceeds core line count".into()));
        }
        for i in 0..self.n_in {
            if self.core.line_ext[i] != i as u32 || self.core.line_p[i] != 0.0 {
                return Err(XtimError::XdemFile(format!(
                    "open port: line {i} is not input {i} with probability 0"
                )));
            }
        }
        if self.port.contract == Contract::PauliFrame {
            self.certify_pauli_frame()?;
        }
        Ok(())
    }
}

/// Compile an [`OpenPortSpec`] directly to a [`FactoredPort`] (`xdem 3` core, sparse environmental
/// elimination, never materializing flat `xdem 1` / `xdem 2`).
pub fn compile_open_port_v3(spec: &OpenPortSpec) -> Result<FactoredPort> {
    Ok(compile_open_port_v3_impl(spec, false)?.0)
}

/// [`compile_open_port_v3`] plus exact single-fault provenance of the body ([`FaultMap`]).
pub fn compile_open_port_v3_traced(spec: &OpenPortSpec) -> Result<(FactoredPort, FaultMap)> {
    let (port, map) = compile_open_port_v3_impl(spec, true)?;
    Ok((port, map.unwrap_or_default()))
}

fn extract_core_v3(f: FactoredXdem, d: usize, o: usize, n_in: usize) -> Result<(FactoredXdem, Vec<usize>)> {
    let ow = d + o;
    if f.ax_img.idx.iter().any(|&c| c as usize >= ow) {
        return Err(XtimError::Internal("open port: an axis reads an input tag".into()));
    }
    let nl = f.num_lines();
    let mut tag_line = vec![usize::MAX; n_in];
    for i in 0..nl {
        let mut found: Option<usize> = None;
        for &c in f.l_flip.row(i) {
            let cu = c as usize;
            if cu >= ow {
                let ti = cu - ow;
                if found.is_some() || tag_line[ti] != usize::MAX {
                    return Err(XtimError::Internal(
                        "open port: an input tag was merged with another mechanism".into(),
                    ));
                }
                found = Some(ti);
            }
        }
        if let Some(ti) = found {
            tag_line[ti] = i;
        }
    }
    if tag_line.iter().any(|&l| l == usize::MAX) {
        return Err(XtimError::compile(
            "open port: an input destabilizer has no line (it was absorbed); refusing",
        ));
    }
    if f.num_axes() > 0 && (0..n_in).any(|i| tag_line[i] != i) {
        return Err(XtimError::compile(
            "open port: input mechanisms are not the earliest lines (is the input encoder noisy?)",
        ));
    }
    let mut is_tag = vec![false; nl];
    for &l in &tag_line {
        is_tag[l] = true;
    }
    let mut order: Vec<usize> = tag_line;
    order.extend((0..nl).filter(|&i| !is_tag[i]));

    let mut line_p = Vec::with_capacity(nl);
    let mut line_ext = Vec::with_capacity(nl);
    let mut l_flip = Csr::with_capacity(nl, f.l_flip.nnz());
    let mut l_f = Csr::with_capacity(nl, f.l_f.nnz());
    let mut l_b = Csr::with_capacity(nl, f.l_b.nnz());
    for (pos, &i) in order.iter().enumerate() {
        if pos < n_in {
            line_p.push(0.0);
            line_ext.push(pos as u32);
        } else {
            line_p.push(f.line_p[i]);
            line_ext.push(NONE);
        }
        for &c in f.l_flip.row(i) {
            if (c as usize) < ow {
                l_flip.idx.push(c);
            }
        }
        l_flip.close_row();
        l_f.push_row(f.l_f.row(i));
        l_b.push_row(f.l_b.row(i));
    }
    let mut core = f;
    core.o = o;
    core.line_p = line_p;
    core.line_ext = line_ext;
    core.l_flip = l_flip;
    core.l_f = l_f;
    core.l_b = l_b;
    Ok((core, order))
}

fn compute_directions_v3(
    port: &mut FactoredPort,
    pulls: &[SparseSignedPauli],
    spec: &OpenPortSpec,
    refs: &[usize],
    tags: &[usize],
) -> Result<()> {
    let rot = port.rotatable_axes();
    let rot_axes: Vec<usize> = (0..rot.len()).filter(|&a| rot[a]).collect();
    if rot_axes.is_empty() {
        return Ok(());
    }
    if pulls.len() != port.core.num_axes() {
        return Err(XtimError::Internal("open port: pullback/axis count mismatch".into()));
    }
    let k = spec.k;
    let d = port.core.d;
    let roles = port.port.obs_roles();
    let ax_res = port.core.resolve_axes();
    let input_map: BTreeMap<u32, usize> =
        spec.input_qubits.iter().enumerate().map(|(j, &q)| (q as u32, j)).collect();
    let ref_or_tag: HashSet<u32> = refs.iter().chain(tags.iter()).map(|&q| q as u32).collect();

    // Sparse environmental X-elimination: env_piv -> (p, img_cols, g_cols, neg).
    let mut env: BTreeMap<u32, (SparseSignedPauli, Vec<u32>, Vec<u32>, bool)> = BTreeMap::new();
    // Sparse lowest-bit RREF basis of signed logical directions L: piv_g -> (g_cols, LPauli).
    let mut dirs: BTreeMap<u32, (Vec<u32>, LPauli)> = BTreeMap::new();
    let mut tmp = Vec::new();

    for &a in &rot_axes {
        let mut p = pulls[a].clone();
        for j in 0..k {
            p.conj_h(spec.input_qubits[j] as u32);
            p.conj_cx(spec.input_qubits[j] as u32, refs[j] as u32);
        }
        if p.x.iter().chain(p.z.iter()).any(|q| ref_or_tag.contains(q)) {
            return Err(XtimError::Internal(format!(
                "open port: rotatable axis Q{a} pulls back onto a reference or tag qubit"
            )));
        }
        let mut img: Vec<u32> = ax_res.img.row(a).to_vec();
        let mut g: Vec<u32> = ax_res.g.row(a).to_vec();
        let mut neg = ax_res.sign[a] != 0;

        loop {
            if let Some(&q) = p.x.iter().find(|q| !input_map.contains_key(q)) {
                if let Some((ep, eimg, eg, eneg)) = env.get(&q) {
                    p.mul_assign(ep);
                    tmp.clear();
                    xor_sorted_into(&img, eimg, &mut tmp);
                    std::mem::swap(&mut img, &mut tmp);
                    tmp.clear();
                    xor_sorted_into(&g, eg, &mut tmp);
                    std::mem::swap(&mut g, &mut tmp);
                    neg ^= *eneg;
                    continue;
                }
                env.insert(q, (p, img, g, neg));
                break;
            }
            let mut lp = LPauli { x: 0, z: 0, phase: p.phase };
            for &q in &p.x {
                if let Some(&j) = input_map.get(&q) {
                    lp.x |= 1u64 << j;
                }
            }
            for &q in &p.z {
                if let Some(&j) = input_map.get(&q) {
                    lp.z |= 1u64 << j;
                }
            }
            if lp.herm_sign().is_none() {
                return Err(XtimError::Internal("open port: non-Hermitian logical pullback".into()));
            }
            let w0 = spec.ideal.conjugate_pauli(lp).ok_or_else(|| {
                XtimError::compile(format!(
                    "open port: the ideal V maps the logical pullback {} of an axis product to a \
                     non-Pauli operator (refusing)",
                    lp.label()
                ))
            })?;
            if w0.herm_sign().is_none() {
                return Err(XtimError::compile(format!(
                    "open port: V {} V^dag is not a signed Hermitian Pauli",
                    lp.label()
                )));
            }
            let (dm, sm, lx, lz) = split_readout(img.iter().map(|&c| c as usize), d, &roles);
            if !dm.is_zero() || !sm.is_zero() || (lx, lz) != w0.bell_flips() {
                return Err(XtimError::Internal(format!(
                    "open port: logical axis product {} has an inconsistent readout image",
                    w0.label()
                )));
            }
            let mut w = w0.signed(neg);
            for (&piv, (dg, dw)) in &dirs {
                if g.binary_search(&piv).is_ok() {
                    tmp.clear();
                    xor_sorted_into(&g, dg, &mut tmp);
                    std::mem::swap(&mut g, &mut tmp);
                    w = w.mul(dw);
                }
            }
            if let Some(&piv) = g.first() {
                for (dg, dw) in dirs.values_mut() {
                    if dg.binary_search(&piv).is_ok() {
                        tmp.clear();
                        xor_sorted_into(dg, &g, &mut tmp);
                        std::mem::swap(dg, &mut tmp);
                        *dw = dw.mul(&w);
                    }
                }
                dirs.insert(piv, (g, w));
            } else if w != LPauli::IDENTITY {
                return Err(XtimError::Internal(format!(
                    "open port: a gauge-trivial logical axis product acts as {} (sign inconsistency)",
                    w.label()
                )));
            }
            break;
        }
    }

    if dirs.len() > k {
        return Err(XtimError::Internal("open port: logical subspace exceeds k".into()));
    }
    let gw = words(port.core.r);
    for (g, pauli) in dirs.into_values() {
        let mut gauge = vec![0u64; gw];
        for b in g {
            gauge[(b >> 6) as usize] |= 1u64 << (b & 63);
        }
        port.port.directions.push(Direction { gauge, pauli });
    }
    Ok(())
}

fn compile_open_port_v3_impl(spec: &OpenPortSpec, trace: bool) -> Result<(FactoredPort, Option<FaultMap>)> {
    let k = spec.k;
    if k == 0 || k > 24 {
        return Err(XtimError::InvalidArg("open port: k must be in 1..=24".into()));
    }
    if spec.input_qubits.len() != k {
        return Err(XtimError::InvalidArg("open port: input_qubits.len() != k".into()));
    }
    if spec.ideal.width() > k {
        return Err(XtimError::InvalidArg("open port: ideal circuit wider than k".into()));
    }
    if spec.body.contains("OBSERVABLE_INCLUDE") {
        return Err(XtimError::InvalidArg(
            "open port: the body may not declare observables (the Bell checks are the observables)".into(),
        ));
    }
    let out = parse_code(&spec.output_code, k, false, "output code")?;
    let input = match (&spec.input_code, spec.input_frame) {
        (Some(c), true) => Some(parse_code(c, k, true, "input code")?),
        (None, true) => {
            return Err(XtimError::InvalidArg("open port: input_frame needs input_code".into()));
        }
        _ => None,
    };
    let n_s = if spec.contract == Contract::PauliFrame { out.stabs.len() } else { 0 };
    let n_in = input.as_ref().map_or(0, |c| c.destabs.len());

    let (text, refs, tags) = assemble_augmented(spec, &out, input.as_ref(), n_s, n_in)?;
    let (res, pb) = compile_stim_to_xdem3_with_pullbacks(
        &text,
        CompileV3Options {
            handles: false,
            trace,
            ..Default::default()
        },
    )
    .map_err(|e| match e {
        XtimError::Compile { message, .. } if message.contains("non-deterministic observable") => {
            XtimError::compile(format!(
                "open port: the ideal promise V = '{}' is violated (a Bell check or output syndrome \
                 is not deterministic on the noiseless gadget): {message}",
                spec.ideal.to_text()
            ))
        }
        other => other,
    })?;
    for (oi, &e) in pb.obs_expectations.iter().enumerate() {
        if (e - 1.0).abs() > 1e-9 {
            return Err(XtimError::compile(format!(
                "open port: the ideal promise V = '{}' is violated: noiseless observable L{oi} has \
                 expectation {e} (expected +1)",
                spec.ideal.to_text()
            )));
        }
    }
    let d = res.model.d;
    let o = 2 * k + n_s;
    if res.model.o != o + n_in {
        return Err(XtimError::Internal("open port: observable count mismatch".into()));
    }
    let (core, order) = extract_core_v3(res.model, d, o, n_in)?;
    validate::validate_load(&core)?;

    let fault_map = if trace {
        let (enc_sites, enc_recs) = count_sites_and_records(&spec.input_encoder)?;
        let (body_sites, body_recs) = count_sites_and_records(&spec.body)?;
        let s0 = enc_sites + n_in;
        let mut core_pos = vec![usize::MAX; order.len()];
        for (pos, &i) in order.iter().enumerate() {
            core_pos[i] = pos;
        }
        let mut map = FaultMap::default();
        for tf in &res.trace {
            let site = match tf.site {
                crate::causal::FaultSite::Noise { site, slot } if (s0..s0 + body_sites).contains(&site) => {
                    FaultSite::Noise { site: site - s0, slot }
                }
                crate::causal::FaultSite::Readout { record } if (enc_recs..enc_recs + body_recs).contains(&record) => {
                    FaultSite::Readout { record: record - enc_recs }
                }
                _ => continue,
            };
            let line = match tf.line {
                Some(l) => {
                    let pos = core_pos[l as usize];
                    if pos < n_in {
                        return Err(XtimError::Internal(
                            "open port: a body fault was traced to an input line".into(),
                        ));
                    }
                    Some(pos)
                }
                None => None,
            };
            let pauli = tf
                .pauli
                .iter()
                .map(|&(q, b)| {
                    let c = match b {
                        PauliBasis::X => 'X',
                        PauliBasis::Y => 'Y',
                        PauliBasis::Z => 'Z',
                    };
                    (c, q)
                })
                .collect();
            map.faults.push(BodyFault { site, pauli, line });
        }
        Some(map)
    } else {
        None
    };

    let mut port = FactoredPort {
        port: PortMeta {
            k,
            contract: spec.contract,
            bell: (0..k).map(|j| (2 * j, 2 * j + 1)).collect(),
            syndrome: (0..n_s).map(|i| 2 * k + i).collect(),
            ideal: spec.ideal.clone(),
            directions: Vec::new(),
        },
        core,
        n_in,
    };
    compute_directions_v3(&mut port, &pb.axis_pullbacks, spec, &refs, &tags)?;
    if spec.contract == Contract::PauliFrame {
        port.certify_pauli_frame()?;
    }
    Ok((port, fault_map))
}

// ============================================================================
// Native FactoredPortModel & FactoredPortGadget (zero lowering to XdemFile2)
// ============================================================================

/// Native `xdem 3` open-port runtime model: composes fired lines sparsely via [`QueryV3`] and
/// executes exact conditional instruments directly via [`InstrumentCore`] without ever lowering to
/// flat `xdem 1` / `xdem 2`.
#[derive(Clone, Debug)]
pub struct FactoredPortModel {
    pub port: PortMeta,
    pub n_in: usize,
    pub query: QueryV3,
    uid: u64,
    pub k: usize,
    pub d: usize,
    pub n_s: usize,
    d_words: usize,
    s_words: usize,
    g_words: usize,
    obs_roles: Vec<ObsRole>,
    ax_beta: Vec<u64>,
    ax_w: Vec<LPauli>,
    ax_d: Vec<u64>,
    ax_s: Vec<u64>,
    ax_lx: Vec<u64>,
    ax_lz: Vec<u64>,
}

impl FactoredPortModel {
    pub fn new(fp: FactoredPort) -> Result<Self> {
        let k = fp.port.k;
        let d = fp.core.d;
        let n_s = fp.port.syndrome.len();
        let d_words = words(d);
        let s_words = words(n_s);
        let g_words = words(fp.core.r);
        let roles = fp.port.obs_roles();
        let ax_res = fp.core.resolve_axes();
        let na = fp.core.num_axes();

        let mut ax_beta = vec![0u64; na * g_words];
        let mut ax_w = Vec::with_capacity(na);
        let mut ax_d = vec![0u64; na * d_words];
        let mut ax_s = vec![0u64; na * s_words];
        let mut ax_lx = Vec::with_capacity(na);
        let mut ax_lz = Vec::with_capacity(na);
        let mut g_buf = vec![0u64; g_words];

        for a in 0..na {
            g_buf.fill(0);
            for &gb in ax_res.g.row(a) {
                g_buf[(gb >> 6) as usize] |= 1u64 << (gb & 63);
            }
            let (alpha, beta) = fp.port.split_gauge(&g_buf);
            ax_beta[a * g_words..(a + 1) * g_words].copy_from_slice(&beta);
            ax_w.push(fp.port.w_of_alpha(alpha).signed(ax_res.sign[a] != 0));
            let (dm, sm, lx, lz) = split_readout(ax_res.img.row(a).iter().map(|&c| c as usize), d, &roles);
            let dw = dm.as_words();
            ax_d[a * d_words..a * d_words + dw.len()].copy_from_slice(dw);
            let sw = sm.as_words();
            ax_s[a * s_words..a * s_words + sw.len()].copy_from_slice(sw);
            ax_lx.push(lx);
            ax_lz.push(lz);
        }

        let query = QueryV3::new(fp.core);
        Ok(Self {
            port: fp.port,
            n_in: fp.n_in,
            query,
            uid: next_model_uid(),
            k,
            d,
            n_s,
            d_words,
            s_words,
            g_words,
            obs_roles: roles,
            ax_beta,
            ax_w,
            ax_d,
            ax_s,
            ax_lx,
            ax_lz,
        })
    }

    #[inline]
    pub fn num_axes(&self) -> usize {
        self.ax_w.len()
    }

    #[inline]
    pub fn num_lines(&self) -> usize {
        self.query.num_lines()
    }

    #[inline]
    fn axis_table(&self) -> AxisTableRef<'_> {
        AxisTableRef {
            d: self.d,
            n_s: self.n_s,
            d_words: self.d_words,
            s_words: self.s_words,
            g_words: self.g_words,
            ax_beta: &self.ax_beta,
            ax_w: &self.ax_w,
            ax_d: &self.ax_d,
            ax_s: &self.ax_s,
            ax_lx: &self.ax_lx,
            ax_lz: &self.ax_lz,
        }
    }

    /// Split a sparse composite `(flips, eta)` into affine base `(d, s, lx, lz)` (folding `eta == 2`
    /// axes directly) and sorted odd axes `(axis_id, eta == 3)`.
    fn split_and_fold(&self, comp: &SparseComposed, odd_out: &mut Vec<(usize, bool)>) -> (BitMask, BitMask, u64, u64) {
        let (mut base_d, mut base_s, mut base_lx, mut base_lz) =
            split_readout(comp.flips.iter().map(|&c| c as usize), self.d, &self.obs_roles);
        odd_out.clear();
        for &(a, e) in &comp.eta {
            let au = a as usize;
            if e == 2 {
                if self.d_words > 0 {
                    base_d.xor_slice(&self.ax_d[au * self.d_words..(au + 1) * self.d_words]);
                }
                if self.s_words > 0 {
                    base_s.xor_slice(&self.ax_s[au * self.s_words..(au + 1) * self.s_words]);
                }
                base_lx ^= self.ax_lx[au];
                base_lz ^= self.ax_lz[au];
            } else if e & 1 == 1 {
                odd_out.push((au, e == 3));
            }
        }
        (base_d, base_s, base_lx, base_lz)
    }

    /// Exact conditional instrument for fired core line ids `ids`.
    pub fn instrument_for(
        &self,
        ids: &[u32],
        qsc: &mut QueryScratch,
        cache: &mut InstrumentCache,
        key_buf: &mut Vec<u8>,
    ) -> Result<ShotInstrument> {
        let comp = self.query.compose_sparse(ids, qsc)?;
        let mut odd = Vec::new();
        let (base_d, base_s, base_lx, base_lz) = self.split_and_fold(&comp, &mut odd);
        let tbl = self.axis_table();
        let core = cache.get_or_build_sparse(self.uid, &tbl, &odd, key_buf)?;
        Ok(ShotInstrument { core, base_d, base_s, base_lx, base_lz })
    }

    /// Apply fired core line ids `ids` to `state` on logical `qubits` (sampling one branch).
    pub fn apply_lines(
        &self,
        ids: &[u32],
        state: &mut LogicalState,
        qubits: &[usize],
        rng: &mut ShotRng,
        qsc: &mut QueryScratch,
        scratch: &mut ShotScratch,
    ) -> Result<(OutcomeKey, usize)> {
        let mut comp = SparseComposed::default();
        self.query.compose_sparse_into(ids, qsc, &mut comp)?;
        let mut odd = Vec::new();
        let (base_d, base_s, base_lx, base_lz) = self.split_and_fold(&comp, &mut odd);
        if odd.is_empty() {
            state.apply_circuit(&self.port.ideal, qubits);
            if (base_lx | base_lz) != 0 {
                LPauli::from_bell_flips(base_lx, base_lz).apply(&mut state.amps, qubits);
            }
            return Ok((OutcomeKey { detectors: base_d, syndrome: base_s }, 0));
        }
        let tbl = self.axis_table();
        let core = scratch
            .cache
            .get_or_build_sparse(self.uid, &tbl, &odd, &mut scratch.eta_key)?;
        state.apply_circuit(&self.port.ideal, qubits);
        let key = apply_core_on_state(
            &core,
            base_d,
            base_s,
            base_lx,
            base_lz,
            &mut state.amps,
            qubits,
            rng,
            scratch,
        )?;
        Ok((key, odd.len()))
    }

    /// Expand every positive-probability error line (`n_in..num_lines`) into exact decoder branches
    /// using sparse per-line propagation (no lowering to `xdem 1` / `xdem 2`).
    pub fn single_fault_table(&self, twirl_non_pauli: bool) -> Result<Vec<FaultBranch>> {
        let nl = self.num_lines();
        let mut out = Vec::with_capacity(nl.saturating_sub(self.n_in));
        let mut qsc = self.query.scratch();
        let mut comp = SparseComposed::default();
        let mut odd = Vec::new();
        let tbl = self.axis_table();
        for i in self.n_in..nl {
            let p = self.query.line_prob(i);
            if !(p > 0.0) {
                continue;
            }
            if self.query.is_untwisted(i) {
                let (detectors, syndrome, lx, lz) =
                    split_readout(self.query.line_flips(i).iter().map(|&c| c as usize), self.d, &self.obs_roles);
                out.push(FaultBranch {
                    line: i,
                    prob: p,
                    detectors,
                    syndrome,
                    logical: Some(LPauli::from_bell_flips(lx, lz)),
                    is_rotating: false,
                });
                continue;
            }
            self.query.compose_sparse_into(&[i as u32], &mut qsc, &mut comp)?;
            let (base_d, base_s, base_lx, base_lz) = self.split_and_fold(&comp, &mut odd);
            if odd.is_empty() {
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
            let core = InstrumentCore::build_from_axes(&tbl, &odd)?;
            if core.rho > 20 {
                return Err(XtimError::Capacity(format!(
                    "single_fault_table: line {i} has {} environment pivots",
                    core.rho
                )));
            }
            let rw = words(core.rho);
            for nu_i in 0u64..(1u64 << core.rho) {
                let mut nu = vec![0u64; rw];
                nu[0] = nu_i;
                let g = core.g_all(&nu);
                if g.iter().all(|x| x.is_none()) {
                    continue;
                }
                let (key, post) = core.outcome_with_base(base_d.clone(), base_s.clone(), base_lx, base_lz, &nu);
                let (total, terms) = decompose_branch_paulis(&core.gens, &g, post);
                if terms.len() == 1 {
                    out.push(FaultBranch {
                        line: i,
                        prob: p * total,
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
                        prob: p * total,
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

/// A live `xdem 3` open-port gadget with its own geometric-skip line sampler and reusable scratch.
pub struct FactoredPortGadget {
    pub model: Arc<FactoredPortModel>,
    sampler: LineSampler,
    qsc: QueryScratch,
    scratch: ShotScratch,
    ids: Vec<u32>,
}

impl FactoredPortGadget {
    pub fn new(model: Arc<FactoredPortModel>, seed: u64) -> Result<Self> {
        let sampler = LineSampler::from_probs(&model.query.f.line_p, model.n_in, seed)?;
        let qsc = model.query.scratch();
        let scratch = ShotScratch::for_dims(model.d, model.n_s);
        Ok(Self { model, sampler, qsc, scratch, ids: Vec::with_capacity(16) })
    }

    /// Execute one noisy shot of this gadget on `qubits` of `state`, consuming `in_frame` (if
    /// `n_in > 0`) and returning the observed detectors, output syndrome, and fired error lines.
    pub fn apply(
        &mut self,
        state: &mut LogicalState,
        qubits: &[usize],
        in_frame: Option<&BitMask>,
        rng: &mut ShotRng,
    ) -> Result<GadgetOutcome> {
        self.ids.clear();
        if let Some(frame) = in_frame {
            for b in frame.iter_ones() {
                if b >= self.model.n_in {
                    return Err(XtimError::InvalidArg(format!(
                        "open port: input frame bit {b} out of range (n_in = {})",
                        self.model.n_in
                    )));
                }
                self.ids.push(b as u32);
            }
        }
        let fired = self.sampler.next_shot();
        for &l in fired {
            self.ids.push(l as u32);
        }
        let (key, odd_axes) =
            self.model.apply_lines(&self.ids, state, qubits, rng, &mut self.qsc, &mut self.scratch)?;
        Ok(GadgetOutcome {
            key,
            fired: self.ids.iter().map(|&x| x as usize).collect(),
            odd_axes,
        })
    }

    /// Apply this gadget across a [`FrameRegister`] seam (`qubits` carry input syndromes in `frames`
    /// and receive output syndromes back into `frames` when `contract == PauliFrame`).
    pub fn apply_with_frames(
        &mut self,
        state: &mut LogicalState,
        qubits: &[usize],
        frames: &mut FrameRegister,
        rng: &mut ShotRng,
    ) -> Result<GadgetOutcome> {
        let in_frame = if self.model.n_in > 0 { Some(frames.gather(qubits)?) } else { None };
        let res = self.apply(state, qubits, in_frame.as_ref(), rng)?;
        if self.model.port.contract == Contract::PauliFrame {
            frames.scatter(qubits, &res.key.syndrome)?;
        }
        Ok(res)
    }
}
