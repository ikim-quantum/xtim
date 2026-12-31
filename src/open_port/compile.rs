//! Direct open-port (`xdem 2`) compiler (zero bare state).
//!
//! Four pure stages:
//! 1. Validate spec and parse input/output stabilizer codes.
//! 2. Assemble the Choi-augmented Stim circuit (Bell pairs, noiseless encoder, tagged input
//!    destabilizer lines, noisy body, `V*` on references, Bell/syndrome/tag observables).
//! 3. Run the `xdem 1` lean compiler with axis pullbacks (optionally traced) and split off the
//!    input lines into canonical `0..n_in` order.
//! 4. Compress the rotatable axis pullbacks into the signed logical subspace `L <= G`, certify
//!    `pauli_frame` if requested, and validate the resulting `xdem 2`.

use crate::bits::Bits;
use crate::compiler::{compile_stim_to_xdem_traced, AxisPullbacks, CompileOptions, TracedSite};
use crate::error::{Result, XtimError};
use crate::pauli::{Pauli, PauliBasis};
use crate::stim::{parse_stim_circuit, InstrKind};
use crate::xdem::{Axis, XdemFile};

use super::algebra::{wbit, wlowest, words, wxor, wzero, Echelon, LPauli, LogicalCircuit};
use super::format::{
    bits_iter, certify_pauli_frame, split_readout, validate_core, Contract, Direction, PortMeta,
    XdemFile2,
};

/// A physical Pauli product given in Stim `MPP` syntax (`"X0*Z3*Y5"`), always with sign `+`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PauliStr {
    pub terms: Vec<(char, usize)>,
}

impl PauliStr {
    pub fn parse(s: &str) -> Result<Self> {
        let mut terms = Vec::new();
        for piece in s.split('*') {
            let piece = piece.trim();
            let mut ch = piece.chars();
            let b = ch.next().ok_or_else(|| XtimError::InvalidArg(format!("bad Pauli string '{s}'")))?;
            if !matches!(b, 'X' | 'Y' | 'Z') {
                return Err(XtimError::InvalidArg(format!("bad Pauli string '{s}'")));
            }
            let q: usize = ch
                .as_str()
                .parse()
                .map_err(|_| XtimError::InvalidArg(format!("bad Pauli string '{s}'")))?;
            if terms.iter().any(|&(_, q2)| q2 == q) {
                return Err(XtimError::InvalidArg(format!("Pauli string '{s}' repeats qubit {q}")));
            }
            terms.push((b, q));
        }
        if terms.is_empty() {
            return Err(XtimError::InvalidArg("empty Pauli string".into()));
        }
        Ok(Self { terms })
    }

    pub fn max_qubit(&self) -> usize {
        self.terms.iter().map(|t| t.1).max().unwrap_or(0)
    }

    pub fn mpp(&self) -> String {
        self.terms.iter().map(|(b, q)| format!("{b}{q}")).collect::<Vec<_>>().join("*")
    }

    pub fn targets(&self) -> String {
        self.terms.iter().map(|(b, q)| format!("{b}{q}")).collect::<Vec<_>>().join(" ")
    }

    /// Positive Hermitian Pauli on `n` qubits.
    pub fn to_pauli(&self, n: usize) -> Pauli {
        let mut p = Pauli::identity(n);
        let mut ny = 0u8;
        for &(b, q) in &self.terms {
            match b {
                'X' => p.set_x(q),
                'Z' => p.set_z(q),
                _ => {
                    p.set_x(q);
                    p.set_z(q);
                    ny += 1;
                }
            }
        }
        p.phase = ny & 3;
        p
    }
}

/// A code block at a seam: logical representatives, stabilizers and (for an input frame) destabilizers.
#[derive(Debug, Clone, Default)]
pub struct CodeBlock {
    pub logical_x: Vec<String>,
    pub logical_z: Vec<String>,
    pub stabilizers: Vec<String>,
    pub destabilizers: Vec<String>,
}

impl CodeBlock {
    pub fn bare(qubits: &[usize]) -> Self {
        Self {
            logical_x: qubits.iter().map(|q| format!("X{q}")).collect(),
            logical_z: qubits.iter().map(|q| format!("Z{q}")).collect(),
            stabilizers: Vec::new(),
            destabilizers: Vec::new(),
        }
    }

    pub fn new(lx: &[&str], lz: &[&str], stabs: &[&str], destabs: &[&str]) -> Self {
        let f = |v: &[&str]| v.iter().map(|s| s.to_string()).collect();
        Self {
            logical_x: f(lx),
            logical_z: f(lz),
            stabilizers: f(stabs),
            destabilizers: f(destabs),
        }
    }
}

/// Specification of an open-port gadget.
#[derive(Debug, Clone)]
pub struct OpenPortSpec {
    pub k: usize,
    pub body: String,
    pub ideal: LogicalCircuit,
    pub input_qubits: Vec<usize>,
    pub input_encoder: String,
    pub input_code: Option<CodeBlock>,
    pub input_frame: bool,
    pub output_code: CodeBlock,
    pub contract: Contract,
}

impl OpenPortSpec {
    pub fn bare(body: &str, ideal: &str, qubits: &[usize]) -> Result<Self> {
        let k = qubits.len();
        Ok(Self {
            k,
            body: body.to_string(),
            ideal: LogicalCircuit::parse(ideal, k)?,
            input_qubits: qubits.to_vec(),
            input_encoder: String::new(),
            input_code: None,
            input_frame: false,
            output_code: CodeBlock::bare(qubits),
            contract: Contract::CleanLogical,
        })
    }
}

/// Location of a traced single physical fault in the gadget body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FaultSite {
    Noise { site: usize, slot: usize },
    Readout { record: usize },
}

/// One single-fault alternative of the body and the `xdem 2` core line that represents it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyFault {
    pub site: FaultSite,
    pub pauli: Vec<(char, usize)>,
    pub line: Option<usize>,
}

/// Exact single-fault provenance of an open-port gadget body (from [`compile_open_port_traced`]).
#[derive(Debug, Clone, Default)]
pub struct FaultMap {
    pub faults: Vec<BodyFault>,
}

impl FaultMap {
    pub fn find(&self, site: FaultSite, pauli: &[(char, usize)]) -> Option<&BodyFault> {
        let mut want = pauli.to_vec();
        want.sort_by_key(|t| t.1);
        self.faults.iter().find(|f| {
            if f.site != site || f.pauli.len() != want.len() {
                return false;
            }
            let mut have = f.pauli.clone();
            have.sort_by_key(|t| t.1);
            have == want
        })
    }
}

/// Compile an open-port gadget to `xdem 2`.
pub fn compile_open_port(spec: &OpenPortSpec) -> Result<XdemFile2> {
    Ok(compile_open_port_impl(spec, false)?.0)
}

/// [`compile_open_port`] plus exact single-fault provenance of the body ([`FaultMap`]).
pub fn compile_open_port_traced(spec: &OpenPortSpec) -> Result<(XdemFile2, FaultMap)> {
    let (file, map) = compile_open_port_impl(spec, true)?;
    Ok((file, map.unwrap_or_default()))
}

// ============================================================================
// Stage 1: Spec & code validation
// ============================================================================

pub(crate) struct ParsedCode {
    pub(crate) lx: Vec<PauliStr>,
    pub(crate) lz: Vec<PauliStr>,
    pub(crate) stabs: Vec<PauliStr>,
    pub(crate) destabs: Vec<PauliStr>,
}

pub(crate) fn parse_code(c: &CodeBlock, k: usize, need_destabs: bool, what: &str) -> Result<ParsedCode> {
    let p = |v: &Vec<String>| -> Result<Vec<PauliStr>> { v.iter().map(|s| PauliStr::parse(s)).collect() };
    let pc = ParsedCode {
        lx: p(&c.logical_x)?,
        lz: p(&c.logical_z)?,
        stabs: p(&c.stabilizers)?,
        destabs: p(&c.destabilizers)?,
    };
    if pc.lx.len() != k || pc.lz.len() != k {
        return Err(XtimError::InvalidArg(format!("{what}: need {k} logical X and Z representatives")));
    }
    if need_destabs && pc.destabs.len() != pc.stabs.len() {
        return Err(XtimError::InvalidArg(format!(
            "{what}: an input Pauli frame needs one destabilizer per stabilizer"
        )));
    }
    let n = 1 + pc
        .lx
        .iter()
        .chain(&pc.lz)
        .chain(&pc.stabs)
        .chain(&pc.destabs)
        .map(|s| s.max_qubit())
        .max()
        .unwrap_or(0);
    let ps = |v: &Vec<PauliStr>| -> Vec<Pauli> { v.iter().map(|s| s.to_pauli(n)).collect() };
    let (lx, lz, st, ds) = (ps(&pc.lx), ps(&pc.lz), ps(&pc.stabs), ps(&pc.destabs));
    let bad = |m: &str| Err(XtimError::InvalidArg(format!("{what}: {m}")));
    for i in 0..k {
        for j in 0..k {
            if lx[i].commutes_with(&lz[j]) == (i == j) {
                return bad("logical X_i and Z_j must anticommute iff i == j");
            }
            if !lx[i].commutes_with(&lx[j]) || !lz[i].commutes_with(&lz[j]) {
                return bad("logical X's (Z's) must commute");
            }
        }
    }
    for (i, s) in st.iter().enumerate() {
        for l in lx.iter().chain(lz.iter()).chain(&st[(i + 1)..]) {
            if !s.commutes_with(l) {
                return bad(&format!("stabilizer {i} must commute with every logical and stabilizer"));
            }
        }
    }
    if need_destabs {
        for (i, t) in ds.iter().enumerate() {
            for l in lx.iter().chain(lz.iter()) {
                if !t.commutes_with(l) {
                    return bad(&format!("destabilizer {i} must commute with every logical"));
                }
            }
            for (j, s) in st.iter().enumerate() {
                if t.commutes_with(s) == (i == j) {
                    return bad(&format!("destabilizer {i} must anticommute exactly with stabilizer {i}"));
                }
            }
        }
    }
    Ok(pc)
}

fn max_qubit_of_text(text: &str) -> Result<usize> {
    if text.trim().is_empty() {
        return Ok(0);
    }
    Ok(parse_stim_circuit(text)?.num_user_qubits)
}

// ============================================================================
// Stage 2: Choi-augmented circuit assembly
// ============================================================================

pub(crate) fn assemble_augmented(
    spec: &OpenPortSpec,
    out: &ParsedCode,
    input: Option<&ParsedCode>,
    n_s: usize,
    n_in: usize,
) -> Result<(String, Vec<usize>, Vec<usize>)> {
    let k = spec.k;
    let mut nq = max_qubit_of_text(&spec.body)?.max(max_qubit_of_text(&spec.input_encoder)?);
    for &q in &spec.input_qubits {
        nq = nq.max(q + 1);
    }
    for s in out.lx.iter().chain(&out.lz).chain(&out.stabs) {
        nq = nq.max(s.max_qubit() + 1);
    }
    if let Some(c) = input {
        for s in &c.destabs {
            nq = nq.max(s.max_qubit() + 1);
        }
    }
    let refs: Vec<usize> = (0..k).map(|j| nq + j).collect();
    let tags: Vec<usize> = (0..n_in).map(|i| nq + k + i).collect();

    let mut text = String::new();
    for j in 0..k {
        text.push_str(&format!("H {}\nCX {} {}\n", spec.input_qubits[j], spec.input_qubits[j], refs[j]));
    }
    text.push_str(&spec.input_encoder);
    text.push('\n');
    if let Some(c) = input {
        for (i, t) in c.destabs.iter().enumerate() {
            text.push_str(&format!("E(0.25) X{} {}\n", tags[i], t.targets()));
        }
    }
    text.push_str(&spec.body);
    text.push('\n');
    text.push_str(&spec.ideal.conjugate_stim(&refs));
    let mut obs = 0usize;
    for j in 0..k {
        text.push_str(&format!("MPP {}*X{}\nOBSERVABLE_INCLUDE({obs}) rec[-1]\n", out.lx[j].mpp(), refs[j]));
        obs += 1;
        text.push_str(&format!("MPP {}*Z{}\nOBSERVABLE_INCLUDE({obs}) rec[-1]\n", out.lz[j].mpp(), refs[j]));
        obs += 1;
    }
    for s in out.stabs.iter().take(n_s) {
        text.push_str(&format!("MPP {}\nOBSERVABLE_INCLUDE({obs}) rec[-1]\n", s.mpp()));
        obs += 1;
    }
    for &t in &tags {
        text.push_str(&format!("M {t}\nOBSERVABLE_INCLUDE({obs}) rec[-1]\n"));
        obs += 1;
    }
    Ok((text, refs, tags))
}

// ============================================================================
// Stage 3: Tag stripping and canonical input-first core ordering
// ============================================================================

fn extract_core(f: XdemFile, d: usize, o: usize, n_in: usize) -> Result<(XdemFile, Vec<usize>)> {
    let nl = f.num_lines();
    let mut tag_line = vec![usize::MAX; n_in];
    for i in 0..nl {
        let cols = &f.flip_cols[f.flip_off[i] as usize..f.flip_off[i + 1] as usize];
        let mut found: Option<usize> = None;
        for &c in cols {
            let cu = c as usize;
            if cu >= d + o {
                let ti = cu - d - o;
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
    if f.extended && (0..n_in).any(|i| tag_line[i] != i) {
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

    let ow = d + o;
    let mut flip_off = Vec::with_capacity(nl + 1);
    flip_off.push(0);
    let mut tau_off = Vec::with_capacity(nl + 1);
    tau_off.push(0);
    let mut rot_off = Vec::with_capacity(nl + 1);
    rot_off.push(0);
    let mut late_off = Vec::with_capacity(nl + 1);
    late_off.push(0);
    let mut core = XdemFile {
        extended: true,
        d,
        o,
        r: f.r,
        m: f.m,
        tc: if f.extended { f.tc } else { nl },
        axes: Vec::with_capacity(f.axes.len()),
        p: Vec::with_capacity(nl),
        flip_off,
        flip_cols: Vec::with_capacity(f.flip_cols.len()),
        tau_off,
        tau_ax: Vec::with_capacity(f.tau_ax.len()),
        rot_off,
        rot: Vec::with_capacity(f.rot.len()),
        late_off,
        late: Vec::with_capacity(f.late.len()),
        src_line: Vec::with_capacity(nl),
    };
    for ax in &f.axes {
        let mut img = Bits::zeros(ow);
        for c in bits_iter(&ax.img) {
            if c >= ow {
                return Err(XtimError::Internal("open port: an axis reads an input tag".into()));
            }
            img.w[c >> 6] |= 1u64 << (c & 63);
        }
        core.axes.push(Axis {
            img,
            k: ax.k.clone(),
            hidden: ax.hidden.clone(),
            b: ax.b,
        });
    }
    for (pos, &i) in order.iter().enumerate() {
        core.p.push(if pos < n_in { 0.0 } else { f.p[i] });
        for &c in &f.flip_cols[f.flip_off[i] as usize..f.flip_off[i + 1] as usize] {
            if (c as usize) < ow {
                core.flip_cols.push(c);
            }
        }
        core.flip_off.push(core.flip_cols.len() as u64);
        core.tau_ax
            .extend_from_slice(&f.tau_ax[f.tau_off[i] as usize..f.tau_off[i + 1] as usize]);
        core.tau_off.push(core.tau_ax.len() as u64);
        core.rot
            .extend_from_slice(&f.rot[f.rot_off[i] as usize..f.rot_off[i + 1] as usize]);
        core.rot_off.push(core.rot.len() as u64);
        core.late
            .extend_from_slice(&f.late[f.late_off[i] as usize..f.late_off[i + 1] as usize]);
        core.late_off.push(core.late.len() as u64);
        core.src_line.push(pos as i32 + 1);
    }
    Ok((core, order))
}

// ============================================================================
// Stage 4: Logical subspace compression
// ============================================================================

fn compute_directions(
    file: &mut XdemFile2,
    pb: &AxisPullbacks,
    spec: &OpenPortSpec,
    refs: &[usize],
    tags: &[usize],
) -> Result<()> {
    let rot = file.rotatable_axes();
    let rot_axes: Vec<usize> = (0..rot.len()).filter(|&a| rot[a]).collect();
    if rot_axes.is_empty() {
        return Ok(());
    }
    if pb.axis_p0.len() != file.core.axes.len() {
        return Err(XtimError::Internal("open port: pullback/axis count mismatch".into()));
    }
    let k = spec.k;
    let d = file.core.d;
    let ow = d + file.core.o;
    let n = pb.n;
    let nw = words(n);
    let mut port_bit = vec![usize::MAX; n];
    for (j, &q) in spec.input_qubits.iter().enumerate() {
        port_bit[q] = j;
    }
    let mut is_ref = vec![false; n];
    for &r in refs.iter().chain(tags.iter()) {
        if r < n {
            is_ref[r] = true;
        }
    }
    let roles = file.port.obs_roles();

    // Pullbacks past the Bell preparation.
    let mut pin: Vec<Pauli> = Vec::with_capacity(rot_axes.len());
    let mut xenv: Vec<Vec<u64>> = Vec::with_capacity(rot_axes.len());
    for &a in &rot_axes {
        let mut p = pb.axis_p0[a].clone();
        for j in 0..k {
            p.conj_h(spec.input_qubits[j]);
            p.conj_cx(spec.input_qubits[j], refs[j]);
        }
        let mut xe = vec![0u64; nw];
        for q in 0..n {
            if (p.xbit(q) || p.zbit(q)) && is_ref[q] {
                return Err(XtimError::Internal(format!(
                    "open port: rotatable axis Q{a} pulls back onto a reference or tag qubit"
                )));
            }
            if p.xbit(q) && port_bit[q] == usize::MAX {
                xe[q >> 6] |= 1u64 << (q & 63);
            }
        }
        pin.push(p);
        xenv.push(xe);
    }

    // H = kernel of a -> x_env(a) over rotatable axes (flat forward-REF, zero back-substitution).
    let ra = rot_axes.len();
    let rw = words(ra);
    let max_rank = ra.min(nw * 64);
    let mut ech_v: Vec<u64> = Vec::with_capacity(max_rank * nw);
    let mut ech_c: Vec<u64> = Vec::with_capacity(max_rank * rw);
    let mut ech_pivs: Vec<usize> = Vec::with_capacity(max_rank);
    let mut ech_clim: Vec<usize> = Vec::with_capacity(max_rank);
    let mut v = vec![0u64; nw];
    let mut c = vec![0u64; rw];
    let mut kernel: Vec<u64> = Vec::new();
    let mut n_kernel = 0usize;
    for i in 0..ra {
        v.copy_from_slice(&xenv[i]);
        c.fill(0);
        c[i >> 6] |= 1u64 << (i & 63);
        for (q, &p) in ech_pivs.iter().enumerate() {
            if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                let rv = &ech_v[q * nw..(q + 1) * nw];
                for wi in 0..nw {
                    v[wi] ^= rv[wi];
                }
                let lim = ech_clim[q];
                let rc = &ech_c[q * rw..q * rw + lim];
                for wi in 0..lim {
                    c[wi] ^= rc[wi];
                }
            }
        }
        if let Some(p) = wlowest(&v) {
            ech_pivs.push(p);
            ech_clim.push((i >> 6) + 1);
            ech_v.extend_from_slice(&v);
            ech_c.extend_from_slice(&c);
        } else {
            kernel.extend_from_slice(&c);
            n_kernel += 1;
        }
    }

    let gw = words(file.core.r);
    let mut hk: Vec<(Vec<u64>, LPauli)> = Vec::with_capacity(n_kernel);
    let mut img = vec![0u64; words(ow)];
    for ki in 0..n_kernel {
        let h = &kernel[ki * rw..(ki + 1) * rw];
        let mut p = Pauli::identity(n);
        let mut kap = vec![0u64; gw];
        let mut bsum = false;
        img.fill(0);
        for (wi, &word) in h.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let i = wi * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                p.mul_assign(&pin[i]);
                let ax = &file.core.axes[rot_axes[i]];
                for kw in 0..ax.k.len().min(gw) {
                    kap[kw] ^= ax.k[kw];
                }
                bsum ^= ax.b != 0;
                wxor(&mut img, &ax.img.w);
            }
        }
        let mut lp = LPauli {
            x: 0,
            z: 0,
            phase: p.phase,
        };
        for q in 0..n {
            let j = port_bit[q];
            if p.xbit(q) {
                if j == usize::MAX {
                    return Err(XtimError::Internal("open port: kernel product moves the environment".into()));
                }
                lp.x |= 1u64 << j;
            }
            if p.zbit(q) && j != usize::MAX {
                lp.z |= 1u64 << j;
            }
        }
        if lp.herm_sign().is_none() {
            return Err(XtimError::Internal("open port: non-Hermitian logical pullback".into()));
        }
        let w = spec.ideal.conjugate_pauli(lp).ok_or_else(|| {
            XtimError::compile(format!(
                "open port: the ideal V maps the logical pullback {} of an axis product to a \
                 non-Pauli operator (refusing)",
                lp.label()
            ))
        })?;
        if w.herm_sign().is_none() {
            return Err(XtimError::compile(format!(
                "open port: V {} V^dag is not a signed Hermitian Pauli",
                lp.label()
            )));
        }
        let (dm, sm, lx, lz) = split_readout(bits_iter(&Bits { w: img.clone() }), d, &roles);
        if !dm.is_zero() || !sm.is_zero() || (lx, lz) != w.bell_flips() {
            return Err(XtimError::Internal(format!(
                "open port: logical axis product {} has an inconsistent readout image",
                w.label()
            )));
        }
        hk.push((kap, w.signed(bsum)));
    }

    // RREF basis of kappa(H); kernel of kappa on H must act as +I.
    let hw = words(hk.len());
    let mut kech = Echelon::default();
    for (i, (kap, _)) in hk.iter().enumerate() {
        let mut v = kap.clone();
        let mut c = vec![0u64; hw];
        c[i >> 6] |= 1u64 << (i & 63);
        if kech.reduce(&mut v, &mut c) {
            kech.insert(v, c);
        } else {
            let mut prod = LPauli::IDENTITY;
            for (i2, (_, w)) in hk.iter().enumerate() {
                if wbit(&c, i2) {
                    prod = prod.mul(w);
                }
            }
            if prod != LPauli::IDENTITY {
                return Err(XtimError::Internal(format!(
                    "open port: a gauge-trivial logical axis product acts as {} (sign inconsistency)",
                    prod.label()
                )));
            }
        }
    }
    let mut rows: Vec<(usize, Vec<u64>, Vec<u64>)> = kech
        .rows
        .iter()
        .zip(kech.combos.iter())
        .zip(kech.pivots.iter())
        .map(|((r, c), &p)| (p, r.clone(), c.clone()))
        .collect();
    rows.sort_by_key(|r| r.0);
    if rows.len() > k {
        return Err(XtimError::Internal("open port: logical subspace exceeds k".into()));
    }
    for (_, g, c) in &rows {
        let mut w = LPauli::IDENTITY;
        for (i2, (_, wi)) in hk.iter().enumerate() {
            if wbit(c, i2) {
                w = w.mul(wi);
            }
        }
        file.port.directions.push(Direction {
            gauge: g.clone(),
            pauli: w,
        });
    }
    for (kap, w) in &hk {
        let (alpha, beta) = file.port.split_gauge(kap);
        if !wzero(&beta) || file.port.w_of_alpha(alpha) != *w {
            return Err(XtimError::Internal(
                "open port: logical directions are not a homomorphism on H".into(),
            ));
        }
    }
    Ok(())
}

// ============================================================================
// Provenance post-pass (traced compiles only)
// ============================================================================

pub(crate) fn count_sites_and_records(text: &str) -> Result<(usize, usize)> {
    if text.trim().is_empty() {
        return Ok((0, 0));
    }
    let p = parse_stim_circuit(text)?;
    let mut sites = 0usize;
    let mut recs = 0usize;
    for ins in &p.circuit.stream {
        match ins {
            InstrKind::Noise(_) => sites += 1,
            InstrKind::Measure { .. } => recs += 1,
            _ => {}
        }
    }
    Ok((sites, recs))
}

fn remap_provenance(pb: &AxisPullbacks, spec: &OpenPortSpec, order: &[usize], n_in: usize) -> Result<FaultMap> {
    let (enc_sites, enc_recs) = count_sites_and_records(&spec.input_encoder)?;
    let (body_sites, body_recs) = count_sites_and_records(&spec.body)?;
    let s0 = enc_sites + n_in;
    let mut core_pos = vec![usize::MAX; order.len()];
    for (pos, &i) in order.iter().enumerate() {
        core_pos[i] = pos;
    }
    let mut map = FaultMap::default();
    for tf in &pb.traced {
        let site = match tf.site {
            TracedSite::Noise { site, slot } if (s0..s0 + body_sites).contains(&site) => {
                FaultSite::Noise { site: site - s0, slot }
            }
            TracedSite::Readout { record } if (enc_recs..enc_recs + body_recs).contains(&record) => {
                FaultSite::Readout { record: record - enc_recs }
            }
            _ => continue,
        };
        let line = match tf.line {
            Some(l) => {
                let pos = core_pos[l];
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
    Ok(map)
}

fn compile_open_port_impl(spec: &OpenPortSpec, trace: bool) -> Result<(XdemFile2, Option<FaultMap>)> {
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
    let n_s = if spec.contract == Contract::PauliFrame {
        out.stabs.len()
    } else {
        0
    };
    let n_in = input.as_ref().map_or(0, |c| c.destabs.len());

    let (text, refs, tags) = assemble_augmented(spec, &out, input.as_ref(), n_s, n_in)?;

    let (res, pb) = compile_stim_to_xdem_traced(&text, CompileOptions::default(), trace).map_err(|e| match e {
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
    let d = res.file.d;
    let o = 2 * k + n_s;
    if res.file.o != o + n_in {
        return Err(XtimError::Internal("open port: observable count mismatch".into()));
    }
    let (core, order) = extract_core(res.file, d, o, n_in)?;
    let fault_map = if trace {
        Some(remap_provenance(&pb, spec, &order, n_in)?)
    } else {
        None
    };

    let mut file = XdemFile2 {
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
    compute_directions(&mut file, &pb, spec, &refs, &tags)?;
    if spec.contract == Contract::PauliFrame {
        certify_pauli_frame(&file)?;
    }
    validate_core(&file, false)?;
    Ok((file, fault_map))
}
