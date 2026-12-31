//! `xdem 2`: the open-logical-port extension of `xdem 1` (parser, canonical emitter, validator).
//!
//! ```text
//! xdem 2 detectors <D> observables <O> gauge <r> hidden <m> tc <t>
//! port qubits <k> contract clean_logical|pauli_frame
//! bell <j> lx L<a> lz L<b>                       (one per logical qubit j = 0..k-1, in order)
//! syndrome <i> L<c>                              (pauli_frame only; one per output stabilizer, in order)
//! ideal <gates>                                  (the promised logical unitary V; `ideal I` = identity)
//! direction <±P> gauge <g..>                     (<= k rows: basis of the signed logical subspace L)
//! axis Q<a> ...                                  (xdem 1 axis lines)
//! input <i> <targets> x <Q..> rot <±Q..> late <±Q..>   (externally activated input Pauli mechanisms)
//! error(<p>) <targets> x <Q..> rot <±Q..> late <±Q..>  (xdem 1 error lines)
//! ```

use std::fmt::Write as _;

use crate::bits::Bits;
use crate::error::{Result, XtimError};
use crate::xdem::{self, XdemFile};

use super::algebra::{
    wbit, wflip, wlowest, words, wxor, wzero, BitMask, Echelon, LPauli, LogicalCircuit,
};

/// Boundary contract of the output seam.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Contract {
    /// The next gadget receives a clean logical state (ideal recovery at the seam).
    CleanLogical,
    /// The physical output carries a Pauli frame: syndrome bits are reported (and carried into the next
    /// gadget's `input` lines); certified only when every rotatable axis's syndrome image is fixed by
    /// its detector image (no unmeasured coherent syndrome residual).
    PauliFrame,
}

impl Contract {
    pub fn name(self) -> &'static str {
        match self {
            Contract::CleanLogical => "clean_logical",
            Contract::PauliFrame => "pauli_frame",
        }
    }

    pub fn from_name(s: &str) -> Option<Contract> {
        match s {
            "clean_logical" => Some(Contract::CleanLogical),
            "pauli_frame" => Some(Contract::PauliFrame),
            _ => None,
        }
    }
}

/// One basis vector of the signed logical subspace `L <= G` (gauge coordinates) and its exact signed
/// logical Pauli `W_hat` (in the output logical frame, after `V`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Direction {
    /// Gauge coordinates (words over `r` bits).
    pub gauge: Vec<u64>,
    pub pauli: LPauli,
}

/// Open-port metadata of an `xdem 2` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PortMeta {
    pub k: usize,
    pub contract: Contract,
    /// Per logical qubit `j`: `(lx observable, lz observable)`.
    pub bell: Vec<(usize, usize)>,
    /// Observable index of each output syndrome bit.
    pub syndrome: Vec<usize>,
    pub ideal: LogicalCircuit,
    /// RREF (lowest-bit pivots, ascending) basis of `L`, at most `k` rows.
    pub directions: Vec<Direction>,
}

/// Role of an observable column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObsRole {
    /// Bell check `X'_j X_ref` (flipped by a Z component on logical `j`).
    Lx(usize),
    /// Bell check `Z'_j Z_ref` (flipped by an X component on logical `j`).
    Lz(usize),
    /// Output syndrome bit `i`.
    Syn(usize),
}

impl PortMeta {
    pub fn num_syndromes(&self) -> usize {
        self.syndrome.len()
    }

    /// Role of every observable (length `O = 2k + n_s`).
    pub fn obs_roles(&self) -> Vec<ObsRole> {
        let o = 2 * self.k + self.syndrome.len();
        let mut roles = vec![ObsRole::Syn(usize::MAX); o];
        for (j, &(lx, lz)) in self.bell.iter().enumerate() {
            roles[lx] = ObsRole::Lx(j);
            roles[lz] = ObsRole::Lz(j);
        }
        for (i, &c) in self.syndrome.iter().enumerate() {
            roles[c] = ObsRole::Syn(i);
        }
        roles
    }

    /// `W_hat_g` for `g = sum_t alpha_t l_t` (ascending-`t` product of commuting Hermitian Paulis).
    pub fn w_of_alpha(&self, alpha: u64) -> LPauli {
        let mut w = LPauli::IDENTITY;
        let mut a = alpha;
        while a != 0 {
            let t = a.trailing_zeros() as usize;
            a &= a - 1;
            w = w.mul(&self.directions[t].pauli);
        }
        w
    }

    /// Reduce gauge coordinates modulo `L`: returns `(alpha, beta)` with `g = sum alpha_t l_t + beta`
    /// and `beta` zero on every direction pivot.
    pub fn split_gauge(&self, g: &[u64]) -> (u64, Vec<u64>) {
        let mut beta = g.to_vec();
        let mut alpha = 0u64;
        for (t, dir) in self.directions.iter().enumerate() {
            let p = wlowest(&dir.gauge).expect("nonzero direction");
            if wbit(&beta, p) {
                wxor(&mut beta, &dir.gauge);
                alpha |= 1u64 << t;
            }
        }
        (alpha, beta)
    }
}

/// A parsed `xdem 2` file. `core` is an `xdem 1` structure whose lines `0..n_in` are the input lines
/// (probability `0`) followed by the error lines; `core.tc` counts both.
#[derive(Debug, Clone)]
pub struct XdemFile2 {
    pub port: PortMeta,
    pub core: XdemFile,
    pub n_in: usize,
}

impl XdemFile2 {
    pub fn k(&self) -> usize {
        self.port.k
    }

    pub fn num_inputs(&self) -> usize {
        self.n_in
    }

    pub fn num_errors(&self) -> usize {
        self.core.num_lines() - self.n_in
    }

    /// Axes appearing in some line's `rot` or `late` (input lines included).
    pub fn rotatable_axes(&self) -> Vec<bool> {
        let mut r = vec![false; self.core.axes.len()];
        for x in self.core.rot.iter().chain(self.core.late.iter()) {
            r[x.axis as usize] = true;
        }
        r
    }

    /// The `xdem 1` file of the error lines alone (what the mechanism sampler draws from); its line
    /// `i` is core line `n_in + i`.
    pub fn error_file(&self) -> XdemFile {
        slice_lines(&self.core, self.n_in)
    }
}

/// Lines `from..` of `f` as a standalone file (axes unchanged; `tc` shifted and clamped).
pub(crate) fn slice_lines(f: &XdemFile, from: usize) -> XdemFile {
    let n = f.num_lines();
    let mut out = XdemFile {
        extended: f.extended,
        d: f.d,
        o: f.o,
        r: f.r,
        m: f.m,
        tc: f.tc.saturating_sub(from).min(n - from),
        axes: f.axes.clone(),
        p: f.p[from..].to_vec(),
        flip_off: vec![0],
        flip_cols: Vec::new(),
        tau_off: vec![0],
        tau_ax: Vec::new(),
        rot_off: vec![0],
        rot: Vec::new(),
        late_off: vec![0],
        late: Vec::new(),
        src_line: f.src_line.get(from..).map(|s| s.to_vec()).unwrap_or_default(),
    };
    for i in from..n {
        out.flip_cols.extend_from_slice(
            &f.flip_cols[f.flip_off[i] as usize..f.flip_off[i + 1] as usize],
        );
        out.flip_off.push(out.flip_cols.len() as u64);
        out.tau_ax
            .extend_from_slice(&f.tau_ax[f.tau_off[i] as usize..f.tau_off[i + 1] as usize]);
        out.tau_off.push(out.tau_ax.len() as u64);
        out.rot
            .extend_from_slice(&f.rot[f.rot_off[i] as usize..f.rot_off[i + 1] as usize]);
        out.rot_off.push(out.rot.len() as u64);
        out.late
            .extend_from_slice(&f.late[f.late_off[i] as usize..f.late_off[i + 1] as usize]);
        out.late_off.push(out.late.len() as u64);
    }
    out
}

fn parse_dec(tok: &str) -> Option<usize> {
    if tok.is_empty()
        || !tok.bytes().all(|b| b.is_ascii_digit())
        || (tok.len() > 1 && tok.starts_with('0'))
        || tok.len() > 9
    {
        return None;
    }
    tok.parse().ok()
}

fn parse_obs(tok: &str) -> Option<usize> {
    tok.strip_prefix('L').and_then(parse_dec)
}

#[inline]
fn next_line<'a>(text: &'a str, pos: &mut usize) -> Option<(usize, &'a str)> {
    let bytes = text.as_bytes();
    if *pos >= bytes.len() {
        return None;
    }
    let start = *pos;
    let end = match bytes[start..].iter().position(|&b| b == b'\n') {
        Some(rel) => {
            *pos = start + rel + 1;
            let mut e = start + rel;
            if e > start && bytes[e - 1] == b'\r' {
                e -= 1;
            }
            e
        }
        None => {
            *pos = bytes.len();
            bytes.len()
        }
    };
    Some((start, &text[start..end]))
}

#[inline]
fn first_token(trimmed: &str) -> &str {
    match trimmed.find(char::is_whitespace) {
        Some(i) => &trimmed[..i],
        None => trimmed,
    }
}

/// Parse an `xdem 2` file and validate it.
pub fn parse_v2(text: &str) -> Result<XdemFile2> {
    let mut v1 = String::with_capacity(text.len() + 64);
    let mut header: Option<[usize; 5]> = None;
    let mut port_k: Option<(usize, Contract)> = None;
    let mut bell: Vec<(usize, usize)> = Vec::new();
    let mut syndrome: Vec<usize> = Vec::new();
    let mut ideal: Option<LogicalCircuit> = None;
    let mut dir_tokens: Vec<(usize, String, Vec<usize>)> = Vec::new();
    let mut n_in = 0usize;
    let mut seen_body = false;

    let mut pos = 0usize;
    let mut ln = 0usize;
    while let Some((line_start, raw)) = next_line(text, &mut pos) {
        ln += 1;
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            v1.push_str(raw);
            v1.push('\n');
            continue;
        }
        if header.is_none() {
            let toks: Vec<&str> = trimmed.split_whitespace().collect();
            if toks.len() != 12
                || toks[0] != "xdem"
                || toks[1] != "2"
                || toks[2] != "detectors"
                || toks[4] != "observables"
                || toks[6] != "gauge"
                || toks[8] != "hidden"
                || toks[10] != "tc"
            {
                return Err(XtimError::xdem_file(
                    ln,
                    "expected header 'xdem 2 detectors <D> observables <O> gauge <r> hidden <m> tc <t>'",
                ));
            }
            let mut v = [0usize; 5];
            for (i, idx) in [3usize, 5, 7, 9, 11].iter().enumerate() {
                v[i] = parse_dec(toks[*idx]).ok_or_else(|| {
                    XtimError::xdem_file(ln, format!("bad header number '{}'", toks[*idx]))
                })?;
            }
            header = Some(v);
            let _ = writeln!(
                v1,
                "xdem 1 detectors {} observables {} gauge {} hidden {} tc {}",
                v[0], v[1], v[2], v[3], v[4]
            );
            continue;
        }
        let kw = first_token(trimmed);
        let is_port_line = matches!(kw, "port" | "bell" | "syndrome" | "ideal" | "direction");
        if is_port_line && seen_body {
            return Err(XtimError::xdem_file(
                ln,
                format!("'{kw}' line after the first axis/input/error line"),
            ));
        }
        match kw {
            "port" => {
                if port_k.is_some() {
                    return Err(XtimError::xdem_file(ln, "duplicate 'port' line"));
                }
                let toks: Vec<&str> = trimmed.split_whitespace().collect();
                if toks.len() != 5 || toks[1] != "qubits" || toks[3] != "contract" {
                    return Err(XtimError::xdem_file(
                        ln,
                        "expected 'port qubits <k> contract clean_logical|pauli_frame'",
                    ));
                }
                let k = parse_dec(toks[2])
                    .filter(|&k| (1..=24).contains(&k))
                    .ok_or_else(|| XtimError::xdem_file(ln, "port qubits must be in 1..=24"))?;
                let c = Contract::from_name(toks[4])
                    .ok_or_else(|| XtimError::xdem_file(ln, format!("unknown contract '{}'", toks[4])))?;
                port_k = Some((k, c));
                v1.push_str("#\n");
            }
            "bell" => {
                let (k, _) = port_k.ok_or_else(|| XtimError::xdem_file(ln, "'bell' before 'port'"))?;
                if !syndrome.is_empty() || ideal.is_some() || !dir_tokens.is_empty() {
                    return Err(XtimError::xdem_file(ln, "'bell' lines must directly follow 'port'"));
                }
                let toks: Vec<&str> = trimmed.split_whitespace().collect();
                if toks.len() != 6 || toks[2] != "lx" || toks[4] != "lz" {
                    return Err(XtimError::xdem_file(ln, "expected 'bell <j> lx L<a> lz L<b>'"));
                }
                let j = parse_dec(toks[1]).ok_or_else(|| XtimError::xdem_file(ln, "bad bell index"))?;
                if j != bell.len() || j >= k {
                    return Err(XtimError::xdem_file(ln, format!("bell lines must be 0..{} in order", k - 1)));
                }
                let lx = parse_obs(toks[3]).ok_or_else(|| XtimError::xdem_file(ln, "bad lx observable"))?;
                let lz = parse_obs(toks[5]).ok_or_else(|| XtimError::xdem_file(ln, "bad lz observable"))?;
                bell.push((lx, lz));
                v1.push_str("#\n");
            }
            "syndrome" => {
                if port_k.is_none() || ideal.is_some() || !dir_tokens.is_empty() {
                    return Err(XtimError::xdem_file(ln, "'syndrome' lines go between 'bell' and 'ideal'"));
                }
                let toks: Vec<&str> = trimmed.split_whitespace().collect();
                if toks.len() != 3 {
                    return Err(XtimError::xdem_file(ln, "expected 'syndrome <i> L<c>'"));
                }
                let i = parse_dec(toks[1]).ok_or_else(|| XtimError::xdem_file(ln, "bad syndrome index"))?;
                if i != syndrome.len() {
                    return Err(XtimError::xdem_file(ln, "syndrome lines must be numbered in order"));
                }
                let c = parse_obs(toks[2]).ok_or_else(|| XtimError::xdem_file(ln, "bad syndrome observable"))?;
                syndrome.push(c);
                v1.push_str("#\n");
            }
            "ideal" => {
                let (k, _) = port_k.ok_or_else(|| XtimError::xdem_file(ln, "'ideal' before 'port'"))?;
                if ideal.is_some() {
                    return Err(XtimError::xdem_file(ln, "duplicate 'ideal' line"));
                }
                let rest = trimmed[kw.len()..].trim();
                if rest.is_empty() {
                    return Err(XtimError::xdem_file(ln, "empty 'ideal' line (use 'ideal I')"));
                }
                let c = LogicalCircuit::parse(rest, k)
                    .map_err(|e| XtimError::xdem_file(ln, format!("ideal: {e:?}")))?;
                ideal = Some(c);
                v1.push_str("#\n");
            }
            "direction" => {
                if ideal.is_none() {
                    return Err(XtimError::xdem_file(ln, "'direction' before 'ideal'"));
                }
                let toks: Vec<&str> = trimmed.split_whitespace().collect();
                if toks.len() < 4 || toks[2] != "gauge" {
                    return Err(XtimError::xdem_file(ln, "expected 'direction <±P> gauge <g..>'"));
                }
                let mut g = Vec::new();
                for t in &toks[3..] {
                    let v = t
                        .strip_prefix('g')
                        .and_then(parse_dec)
                        .ok_or_else(|| XtimError::xdem_file(ln, format!("bad gauge token '{t}'")))?;
                    if let Some(&last) = g.last() {
                        if v <= last {
                            return Err(XtimError::xdem_file(ln, "direction gauge qubits must ascend"));
                        }
                    }
                    g.push(v);
                }
                dir_tokens.push((ln, toks[1].to_string(), g));
                v1.push_str("#\n");
            }
            "input" => {
                if ideal.is_none() {
                    return Err(XtimError::xdem_file(ln, "body line before the port block ('ideal' missing)"));
                }
                seen_body = true;
                let mut it = trimmed.split_whitespace();
                let _ = it.next();
                let idx_tok = it
                    .next()
                    .ok_or_else(|| XtimError::xdem_file(ln, "expected 'input <i> ...'"))?;
                let i = parse_dec(idx_tok).ok_or_else(|| XtimError::xdem_file(ln, "bad input index"))?;
                if i != n_in {
                    return Err(XtimError::xdem_file(ln, "input lines must be numbered 0.. in order"));
                }
                n_in += 1;
                v1.push_str("error(0.5)");
                for tok in it {
                    v1.push(' ');
                    v1.push_str(tok);
                }
                v1.push('\n');
            }
            _ => {
                if ideal.is_none() {
                    return Err(XtimError::xdem_file(ln, "body line before the port block ('ideal' missing)"));
                }
                seen_body = true;
                if kw.starts_with("error") {
                    // Once the first error line begins, no remaining lines require rewriting; scan
                    // line starts only for forbidden late port/input keywords, then bulk-copy tail.
                    let mut scan_pos = pos;
                    let mut scan_ln = ln;
                    while let Some((_, raw_tail)) = next_line(text, &mut scan_pos) {
                        scan_ln += 1;
                        let t = raw_tail.trim_start();
                        if let Some(&b0) = t.as_bytes().first() {
                            if matches!(b0, b'p' | b'b' | b's' | b'i' | b'd') {
                                let tkw = first_token(t);
                                if matches!(tkw, "port" | "bell" | "syndrome" | "ideal" | "direction") {
                                    return Err(XtimError::xdem_file(
                                        scan_ln,
                                        format!("'{tkw}' line after the first axis/input/error line"),
                                    ));
                                }
                                if tkw == "input" {
                                    return Err(XtimError::xdem_file(
                                        scan_ln,
                                        "'input' line after an error line",
                                    ));
                                }
                            }
                        }
                    }
                    v1.push_str(&text[line_start..]);
                    if !v1.ends_with('\n') {
                        v1.push('\n');
                    }
                    break;
                }
                v1.push_str(raw);
                v1.push('\n');
            }
        }
    }
    let [_d, _o, r, _m, _tc] = header.ok_or_else(|| XtimError::XdemFile("xdem: missing 'xdem 2' header".into()))?;
    let (k, contract) = port_k.ok_or_else(|| XtimError::XdemFile("xdem 2: missing 'port' line".into()))?;
    let ideal = ideal.ok_or_else(|| XtimError::XdemFile("xdem 2: missing 'ideal' line".into()))?;
    if bell.len() != k {
        return Err(XtimError::XdemFile(format!("xdem 2: {} bell lines for {k} port qubits", bell.len())));
    }
    let mut core = xdem::parse(&v1)?;
    if core.num_lines() < n_in {
        return Err(XtimError::Internal("xdem 2: input line count mismatch".into()));
    }
    for p in core.p.iter_mut().take(n_in) {
        *p = 0.0;
    }

    let rw = words(r);
    let mut directions = Vec::with_capacity(dir_tokens.len());
    for (ln, ptok, g) in dir_tokens {
        let pauli = LPauli::parse_label(&ptok, k)
            .ok_or_else(|| XtimError::xdem_file(ln, format!("bad direction Pauli '{ptok}'")))?;
        let mut gv = vec![0u64; rw];
        for &b in &g {
            if b >= r {
                return Err(XtimError::xdem_file(ln, format!("gauge qubit g{b} out of range (r = {r})")));
            }
            gv[b >> 6] |= 1u64 << (b & 63);
        }
        if g.is_empty() {
            return Err(XtimError::xdem_file(ln, "direction with empty gauge vector"));
        }
        directions.push(Direction { gauge: gv, pauli });
    }
    let f = XdemFile2 {
        port: PortMeta {
            k,
            contract,
            bell,
            syndrome,
            ideal,
            directions,
        },
        core,
        n_in,
    };
    validate_core(&f, true)?;
    Ok(f)
}

/// Canonical `xdem 2` text (a fixed point of [`parse_v2`]).
pub fn emit_v2(f: &XdemFile2) -> String {
    let body = xdem::emit(&f.core);
    let pm = &f.port;
    let mut s = String::with_capacity(body.len() + 256);
    let _ = writeln!(
        s,
        "xdem 2 detectors {} observables {} gauge {} hidden {} tc {}",
        f.core.d, f.core.o, f.core.r, f.core.m, f.core.tc
    );
    let _ = writeln!(s, "port qubits {} contract {}", pm.k, pm.contract.name());
    for (j, &(lx, lz)) in pm.bell.iter().enumerate() {
        let _ = writeln!(s, "bell {j} lx L{lx} lz L{lz}");
    }
    for (i, &c) in pm.syndrome.iter().enumerate() {
        let _ = writeln!(s, "syndrome {i} L{c}");
    }
    s.push_str("ideal ");
    s.push_str(&pm.ideal.to_text());
    s.push('\n');
    for dir in &pm.directions {
        s.push_str("direction ");
        s.push_str(&dir.pauli.label());
        s.push_str(" gauge");
        for (wi, &w) in dir.gauge.iter().enumerate() {
            let mut x = w;
            while x != 0 {
                let b = x.trailing_zeros() as usize;
                x &= x - 1;
                let _ = write!(s, " g{}", wi * 64 + b);
            }
        }
        s.push('\n');
    }
    let mut pos = match body.find('\n') {
        Some(nl) => nl + 1,
        None => body.len(),
    };
    let mut err_idx = 0usize;
    while err_idx < f.n_in && pos < body.len() {
        let start = pos;
        let line_end = match body.as_bytes()[start..].iter().position(|&b| b == b'\n') {
            Some(rel) => {
                pos = start + rel + 1;
                start + rel
            }
            None => {
                pos = body.len();
                body.len()
            }
        };
        let line = &body[start..line_end];
        if line.starts_with("error(") {
            let close = line.find(')').expect("error line has ')'");
            let _ = write!(s, "input {err_idx}");
            s.push_str(&line[close + 1..]);
            s.push('\n');
            err_idx += 1;
        } else {
            s.push_str(line);
            s.push('\n');
        }
    }
    if pos < body.len() {
        s.push_str(&body[pos..]);
        if !s.ends_with('\n') {
            s.push('\n');
        }
    }
    s
}

/// Image of a readout column set split into detector mask, syndrome mask, and Bell flips `(lx, lz)`.
pub(crate) fn split_readout(
    cols: impl Iterator<Item = usize>,
    d: usize,
    roles: &[ObsRole],
) -> (BitMask, BitMask, u64, u64) {
    let mut dm = BitMask::ZERO;
    let mut sm = BitMask::ZERO;
    let mut lx = 0u64;
    let mut lz = 0u64;
    for c in cols {
        if c < d {
            dm.flip(c);
        } else {
            match roles[c - d] {
                ObsRole::Lx(j) => lx ^= 1u64 << j,
                ObsRole::Lz(j) => lz ^= 1u64 << j,
                ObsRole::Syn(i) => sm.flip(i),
            }
        }
    }
    (dm, sm, lx, lz)
}

pub(crate) fn bits_iter(b: &Bits) -> impl Iterator<Item = usize> + '_ {
    b.w.iter().enumerate().flat_map(|(wi, &w)| {
        let mut x = w;
        std::iter::from_fn(move || {
            if x == 0 {
                None
            } else {
                let t = x.trailing_zeros() as usize;
                x &= x - 1;
                Some(wi * 64 + t)
            }
        })
    })
}

/// Contract certification over the rotatable axes: `rank[img_D | img_S] == rank[img_D]`, i.e. every
/// product of rotatable axes with no detector image has no syndrome image.
pub(crate) fn certify_pauli_frame(f: &XdemFile2) -> Result<()> {
    if f.port.syndrome.is_empty() {
        return Ok(());
    }
    let roles = f.port.obs_roles();
    let core = &f.core;
    let d = core.d;
    let rot = f.rotatable_axes();
    let dw = words(d);
    let sw = words(f.port.syndrome.len());
    let mut ech = Echelon::default();
    for (a, &is_rot) in rot.iter().enumerate() {
        if !is_rot {
            continue;
        }
        let (dm, sm, _, _) = split_readout(bits_iter(&core.axes[a].img), d, &roles);
        let mut dv = dm.to_padded_words(dw);
        // Combination tracking `[syndrome image | axis set]` names the whole offending product.
        let mut cv = sm.to_padded_words(sw);
        cv.resize(sw + words(rot.len()), 0);
        wflip(&mut cv[sw..], a);
        if ech.reduce(&mut dv, &mut cv) {
            ech.insert(dv, cv);
        } else if !wzero(&cv[..sw]) {
            let axes = BitMask::from_words(&cv[sw..]);
            let product: Vec<String> = axes.iter_ones().map(|b| format!("Q{b}")).collect();
            let inputs: Vec<String> = (0..f.n_in)
                .filter(|&i| {
                    core.rot[core.rot_off[i] as usize..core.rot_off[i + 1] as usize]
                        .iter()
                        .chain(&core.late[core.late_off[i] as usize..core.late_off[i + 1] as usize])
                        .any(|r| axes.bit(r.axis as usize))
                })
                .map(|i| i.to_string())
                .collect();
            let cause = if inputs.is_empty() {
                String::new()
            } else {
                format!(" (rotated by input frame line(s) {})", inputs.join(", "))
            };
            return Err(XtimError::compile(format!(
                "open-port contract pauli_frame refused: the rotatable axis product {}{cause} flips \
                 output syndrome bits {} with no detector image (an unmeasured coherent syndrome \
                 residual would be twirled at the seam)",
                product.join("*"),
                BitMask::from_words(&cv[..sw])
            )));
        }
    }
    Ok(())
}

/// Validate the port block against the body. `check_pauli_frame` re-runs `certify_pauli_frame`
/// (mapping its refusal to `XtimError::XdemFile`); the compiler passes `false` because it already
/// certified the file and reports refusals as `XtimError::Compile`.
pub(crate) fn validate_core(f: &XdemFile2, check_pauli_frame: bool) -> Result<()> {
    let pm = &f.port;
    let k = pm.k;
    let core = &f.core;
    let o = core.o;
    let n_s = pm.syndrome.len();
    let bad = |m: String| Err(XtimError::XdemFile(format!("xdem 2: {m}")));
    if o != 2 * k + n_s {
        return bad(format!("observables {o} != 2k + syndromes = {}", 2 * k + n_s));
    }
    if pm.contract == Contract::CleanLogical && n_s != 0 {
        return bad("contract clean_logical carries no syndrome lines".into());
    }
    let mut used = vec![false; o];
    for &c in pm.bell.iter().flat_map(|(a, b)| [a, b]).chain(pm.syndrome.iter()) {
        if c >= o || used[c] {
            return bad(format!("observable L{c} out of range or assigned twice"));
        }
        used[c] = true;
    }
    if pm.ideal.width() > k {
        return bad("ideal circuit wider than the port".into());
    }
    let nd = pm.directions.len();
    if nd > k {
        return bad(format!("{nd} directions exceed k = {k}"));
    }
    let mut last_piv: Option<usize> = None;
    for (t, dir) in pm.directions.iter().enumerate() {
        if dir.gauge.len() != words(core.r) || wzero(&dir.gauge) {
            return bad(format!("direction {t}: bad gauge vector"));
        }
        let p = wlowest(&dir.gauge).unwrap();
        if last_piv.is_some_and(|lp| p <= lp) {
            return bad("directions are not in ascending-pivot RREF".into());
        }
        last_piv = Some(p);
        for (t2, d2) in pm.directions.iter().enumerate() {
            if t2 != t && wbit(&d2.gauge, p) {
                return bad("directions are not fully reduced (RREF)".into());
            }
        }
        if dir.pauli.herm_sign().is_none() || dir.pauli.is_identity_xz() {
            return bad(format!("direction {t}: Pauli must be a non-identity Hermitian Pauli"));
        }
        for d2 in &pm.directions[..t] {
            if !dir.pauli.commutes(&d2.pauli) {
                return bad("direction Paulis must commute".into());
            }
        }
    }
    {
        let mut ech = Echelon::default();
        for dir in &pm.directions {
            let mut v = vec![dir.pauli.x, dir.pauli.z];
            let mut c = vec![0u64];
            if !ech.reduce(&mut v, &mut c) {
                return bad("direction Paulis are dependent".into());
            }
            ech.insert(v, c);
        }
    }
    if nd > 0 {
        // Flat forward-REF over `(ax.k, ax.img)` directly (no back-substitution, no `words(na)` combos).
        let roles = pm.obs_roles();
        let gw = words(core.r);
        let iw = core.axes.iter().map(|a| a.img.w.len()).max().unwrap_or(0);
        let max_rank = core.axes.len().min(gw * 64);
        let mut ech_k: Vec<u64> = Vec::with_capacity(max_rank * gw);
        let mut ech_img: Vec<u64> = Vec::with_capacity(max_rank * iw);
        let mut ech_pivs: Vec<usize> = Vec::with_capacity(max_rank);
        let mut v = vec![0u64; gw];
        let mut img = vec![0u64; iw];
        for ax in &core.axes {
            v.fill(0);
            let klen = ax.k.len().min(gw);
            v[..klen].copy_from_slice(&ax.k[..klen]);
            img.fill(0);
            img[..ax.img.w.len()].copy_from_slice(&ax.img.w);
            for (i, &p) in ech_pivs.iter().enumerate() {
                if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                    let rk = &ech_k[i * gw..(i + 1) * gw];
                    for wi in 0..gw {
                        v[wi] ^= rk[wi];
                    }
                    let ri = &ech_img[i * iw..(i + 1) * iw];
                    for wi in 0..iw {
                        img[wi] ^= ri[wi];
                    }
                }
            }
            if let Some(p) = wlowest(&v) {
                ech_pivs.push(p);
                ech_k.extend_from_slice(&v);
                ech_img.extend_from_slice(&img);
            }
        }
        for (t, dir) in pm.directions.iter().enumerate() {
            v.copy_from_slice(&dir.gauge);
            img.fill(0);
            for (i, &p) in ech_pivs.iter().enumerate() {
                if (v[p >> 6] >> (p & 63)) & 1 != 0 {
                    let rk = &ech_k[i * gw..(i + 1) * gw];
                    for wi in 0..gw {
                        v[wi] ^= rk[wi];
                    }
                    let ri = &ech_img[i * iw..(i + 1) * iw];
                    for wi in 0..iw {
                        img[wi] ^= ri[wi];
                    }
                }
            }
            if !wzero(&v) {
                return bad(format!("direction {t} is not in the span of the axes' gauge coordinates"));
            }
            let (dm, sm, lx, lz) = split_readout(bits_iter(&Bits { w: img.clone() }), core.d, &roles);
            if !dm.is_zero() || !sm.is_zero() {
                return bad(format!("direction {t}: its axis product has a detector or syndrome image"));
            }
            if (lx, lz) != dir.pauli.bell_flips() {
                return bad(format!(
                    "direction {t}: label {} disagrees with its Bell image",
                    dir.pauli.label()
                ));
            }
        }
    }
    if check_pauli_frame && pm.contract == Contract::PauliFrame {
        certify_pauli_frame(f).map_err(|e| match e {
            XtimError::Compile { message, .. } => XtimError::XdemFile(format!("xdem 2: {message}")),
            other => other,
        })?;
    }
    Ok(())
}
