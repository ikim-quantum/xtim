//! Stim + non-Clifford (`T`, `T_DAG`, `CS`, `CS_DAG`, `CCZ`, `CH`, `TPP`, `TPP_DAG`) parser,
//! classical-feedback coherentizer, and O(L + n) measurement deferral.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};

use crate::rng::MixHashMap;

use crate::error::{Result, XtimError};
use crate::pauli::PauliBasis;

pub const MAX_QUBIT_INDEX: usize = 1_000_000;
const MAX_REPEAT_DEPTH: usize = 256;
const MAX_EMITTED_INSTRS: usize = 10_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GateKind {
    X,
    Y,
    Z,
    S,
    Sdg,
    CZ,
    CX,
    H,
    T,
    TDag,
    CS,
    CSDag,
    CCZ,
    CH,
}

impl GateKind {
    #[inline]
    pub fn is_nonclifford(self) -> bool {
        matches!(
            self,
            GateKind::T
                | GateKind::TDag
                | GateKind::CS
                | GateKind::CSDag
                | GateKind::CCZ
                | GateKind::CH
        )
    }

    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            GateKind::X => "X",
            GateKind::Y => "Y",
            GateKind::Z => "Z",
            GateKind::S => "S",
            GateKind::Sdg => "S_DAG",
            GateKind::CZ => "CZ",
            GateKind::CX => "CX",
            GateKind::H => "H",
            GateKind::T => "T",
            GateKind::TDag => "T_DAG",
            GateKind::CS => "CS",
            GateKind::CSDag => "CS_DAG",
            GateKind::CCZ => "CCZ",
            GateKind::CH => "CH",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NoiseChannel {
    XError,
    YError,
    ZError,
    Depolarize1,
    Depolarize2,
    PauliChannel1,
    PauliChannel2,
    Correlated,
}

impl NoiseChannel {
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            NoiseChannel::XError => "X_ERROR",
            NoiseChannel::YError => "Y_ERROR",
            NoiseChannel::ZError => "Z_ERROR",
            NoiseChannel::Depolarize1 => "DEPOLARIZE1",
            NoiseChannel::Depolarize2 => "DEPOLARIZE2",
            NoiseChannel::PauliChannel1 => "PAULI_CHANNEL_1",
            NoiseChannel::PauliChannel2 => "PAULI_CHANNEL_2",
            NoiseChannel::Correlated => "CORRELATED_ERROR",
        }
    }
}

/// Stim slot-to-Pauli mappings matching `circuit_ir.hpp`.
#[inline]
pub fn pc1_slot_basis(i: usize) -> PauliBasis {
    match i {
        0 => PauliBasis::X,
        1 => PauliBasis::Y,
        _ => PauliBasis::Z,
    }
}

#[inline]
pub fn pc2_first_code(t: usize) -> u8 {
    ((t + 1) >> 2) as u8
}

#[inline]
pub fn pc2_second_code(t: usize) -> u8 {
    ((t + 1) & 3) as u8
}

#[inline]
pub fn pauli_code_basis(code: u8) -> PauliBasis {
    match code {
        1 => PauliBasis::X,
        2 => PauliBasis::Y,
        _ => PauliBasis::Z,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstrOrigin {
    None,
    UserSite,
    ReadoutFold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PauliTerm {
    pub qubit: usize,
    pub basis: PauliBasis,
}

#[derive(Debug, Clone)]
pub struct NoiseInstr {
    pub channel: NoiseChannel,
    pub qubits: Vec<usize>,
    pub probs: Vec<f64>,
    /// For `Correlated`: `term * qubits.len() + qi` -> code in `0=I,1=X,2=Y,3=Z`.
    pub corr: Vec<u8>,
    pub origin: InstrOrigin,
    pub origin_index: i32,
}

#[derive(Debug, Clone)]
pub struct ObservableInstr {
    pub terms: Vec<PauliTerm>,
    pub frame: Vec<i32>,
}

#[derive(Debug, Clone)]
pub enum InstrKind {
    Gate {
        gate: GateKind,
        targets: [u32; 3],
        arity: u8,
    },
    Noise(Box<NoiseInstr>),
    Measure {
        basis: PauliBasis,
        qubit: u32,
        invert: bool,
        readout_flip_p: f64,
    },
    Reset {
        qubit: usize,
    },
    Observable(Box<ObservableInstr>),
    ControlledPauli {
        basis: PauliBasis,
        target: u32,
        control_rec_offset: u32,
    },
    IfBegin {
        cond_port: u32,
        cond_bit: u32,
        cond_value: bool,
    },
    IfEnd,
}

const _: () = assert!(std::mem::size_of::<InstrKind>() <= 24);

impl InstrKind {
    #[inline]
    pub fn gate1(gate: GateKind, q: usize) -> Self {
        InstrKind::Gate {
            gate,
            targets: [q as u32, 0, 0],
            arity: 1,
        }
    }
    #[inline]
    pub fn gate2(gate: GateKind, a: usize, b: usize) -> Self {
        InstrKind::Gate {
            gate,
            targets: [a as u32, b as u32, 0],
            arity: 2,
        }
    }
    #[inline]
    pub fn gate3(gate: GateKind, a: usize, b: usize, c: usize) -> Self {
        InstrKind::Gate {
            gate,
            targets: [a as u32, b as u32, c as u32],
            arity: 3,
        }
    }
    #[inline]
    pub fn gate_from_slice(gate: GateKind, ts: &[usize]) -> Self {
        debug_assert!(ts.len() <= 3);
        let mut targets = [0u32; 3];
        for (i, &q) in ts.iter().enumerate() {
            targets[i] = q as u32;
        }
        InstrKind::Gate {
            gate,
            targets,
            arity: ts.len() as u8,
        }
    }
    #[inline]
    pub fn noise(n: NoiseInstr) -> Self {
        InstrKind::Noise(Box::new(n))
    }
    #[inline]
    pub fn observable(terms: Vec<PauliTerm>, frame: Vec<i32>) -> Self {
        InstrKind::Observable(Box::new(ObservableInstr { terms, frame }))
    }
}

#[derive(Debug, Clone)]
pub struct OutputPort {
    pub name: String,
    pub qubits: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct InputPort {
    pub is_bits: bool,
    pub name: String,
    pub width: usize,
    pub qubits: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct Circuit {
    pub n: usize,
    pub stream: Vec<InstrKind>,
    pub inputs: Vec<InputPort>,
    pub outputs: Vec<OutputPort>,
}

impl Circuit {
    pub fn has_nonclifford(&self) -> bool {
        self.stream.iter().any(|ins| matches!(ins, InstrKind::Gate { gate, .. } if gate.is_nonclifford()))
    }

    pub fn has_feedback(&self) -> bool {
        self.stream.iter().any(|ins| matches!(ins, InstrKind::ControlledPauli { .. }))
    }

    pub fn has_branches(&self) -> bool {
        self.stream
            .iter()
            .any(|ins| matches!(ins, InstrKind::IfBegin { .. }))
    }
}

/// One active `IF` condition on the guard stack when a `DETECTOR` is declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IfGuard {
    pub cond_port: usize,
    pub cond_bit: usize,
    pub cond_value: bool,
}

/// Summary counts returned by [`ParsedStim::parse_info`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseInfo {
    pub num_qubits: usize,
    pub num_user_qubits: usize,
    pub num_measurements: usize,
    pub num_detectors: usize,
    pub num_observables: usize,
    pub num_decisions: usize,
    pub num_expectations: usize,
    pub num_instructions: usize,
    pub has_nonclifford: bool,
    pub has_feedback: bool,
    pub has_branches: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedStim {
    pub circuit: Circuit,
    pub detectors: Vec<Vec<i32>>,
    pub detector_coords: Vec<Vec<f64>>,
    pub detector_if_guards: Vec<Vec<IfGuard>>,
    pub observables: BTreeMap<usize, Vec<i32>>,
    /// Per-statement `(obs_id, abs_recs, if_guards)` preserving conditional `OBSERVABLE_INCLUDE`s.
    pub observable_includes: Vec<(usize, Vec<i32>, Vec<IfGuard>)>,
    pub decisions: Vec<(usize, Vec<i32>)>,
    pub decision_if_guards: Vec<Vec<IfGuard>>,
    pub expectation_labels: Vec<i32>,
    pub qubit_coords: BTreeMap<usize, Vec<f64>>,
    pub stream_line: Vec<i32>,
    pub stream_step: Vec<i32>,
    pub num_user_qubits: usize,
}

impl ParsedStim {
    pub fn has_decisions(&self) -> bool {
        !self.decisions.is_empty()
    }

    /// Flattened `INPUT_QUBITS` port qubit indices in declaration order.
    pub fn input_qubits(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for p in &self.circuit.inputs {
            if !p.is_bits {
                out.extend_from_slice(&p.qubits);
            }
        }
        out
    }

    /// Flattened `OUTPUT_QUBITS` port qubit indices in declaration order.
    pub fn output_qubits(&self) -> Vec<usize> {
        let mut out = Vec::new();
        for p in &self.circuit.outputs {
            out.extend_from_slice(&p.qubits);
        }
        out
    }

    pub fn num_measurements(&self) -> usize {
        self.circuit
            .stream
            .iter()
            .filter(|ins| matches!(ins, InstrKind::Measure { .. }))
            .count()
    }

    pub fn parse_info(&self) -> ParseInfo {
        let num_observables = self
            .observables
            .keys()
            .next_back()
            .map_or(0, |&k| k + 1);
        let num_decisions = self
            .decisions
            .iter()
            .map(|(k, _)| *k + 1)
            .max()
            .unwrap_or(0);
        ParseInfo {
            num_qubits: self.circuit.n,
            num_user_qubits: self.num_user_qubits,
            num_measurements: self.num_measurements(),
            num_detectors: self.detectors.len(),
            num_observables,
            num_decisions,
            num_expectations: self.expectation_labels.len(),
            num_instructions: self.circuit.stream.len(),
            has_nonclifford: self.circuit.has_nonclifford(),
            has_feedback: self.circuit.has_feedback(),
            has_branches: self.circuit.has_branches(),
        }
    }
}

/// Sequential -> categorical probability conversion for `E`/`ELSE_CORRELATED_ERROR`.
pub fn corr_outcome_probs(probs: &[f64]) -> Vec<f64> {
    let mut q = Vec::with_capacity(probs.len());
    let mut rem = 1.0f64;
    for &p in probs {
        q.push(p * rem);
        rem *= 1.0 - p;
    }
    q
}

// ============================================================================
// Basis rotations (matching clifford_frames.cpp)
// ============================================================================

fn push_rotate_to_z(out: &mut Vec<InstrKind>, b: PauliBasis, q: usize) {
    match b {
        PauliBasis::Z => {}
        PauliBasis::X => out.push(InstrKind::gate1(GateKind::H, q)),
        PauliBasis::Y => {
            out.push(InstrKind::gate1(GateKind::Sdg, q));
            out.push(InstrKind::gate1(GateKind::H, q));
        }
    }
}

fn push_rotate_from_z(out: &mut Vec<InstrKind>, b: PauliBasis, q: usize) {
    match b {
        PauliBasis::Z => {}
        PauliBasis::X => out.push(InstrKind::gate1(GateKind::H, q)),
        PauliBasis::Y => {
            out.push(InstrKind::gate1(GateKind::H, q));
            out.push(InstrKind::gate1(GateKind::S, q));
        }
    }
}

// ============================================================================
// Phase 1: Zero-copy line splitting & AST tree (REPEAT / IF)
// ============================================================================

#[derive(Debug, Clone)]
struct RawLine<'a> {
    lineno: i32,
    name: &'a str,
    args: Vec<f64>,
    targets: Vec<&'a str>,
}

#[derive(Debug, Clone)]
enum Node<'a> {
    Repeat {
        lineno: i32,
        count: u64,
        children: Vec<Node<'a>>,
    },
    If {
        lineno: i32,
        name: &'a str,
        bit: usize,
        value: bool,
        children: Vec<Node<'a>>,
    },
    Instr(RawLine<'a>),
}

#[inline]
fn upper_stack(s: &str, buf: &mut [u8; 32]) -> Option<usize> {
    let b = s.as_bytes();
    if b.len() > buf.len() {
        return None;
    }
    for (i, &ch) in b.iter().enumerate() {
        buf[i] = ch.to_ascii_uppercase();
    }
    Some(b.len())
}

fn split_lines(text: &str) -> Vec<(i32, &str)> {
    let mut lines = Vec::new();
    for (idx, raw_line) in text.split('\n').enumerate() {
        let no = (idx + 1) as i32;
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let code = match line.find('#') {
            Some(pos) => &line[..pos],
            None => line,
        };
        let trimmed = code.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut s = trimmed;
        while !s.is_empty() {
            if let Some(rest) = s.strip_prefix('}') {
                lines.push((no, "}"));
                s = rest.trim_start();
            } else if s.ends_with('}') && !s.contains('{') {
                let pos = s.rfind('}').unwrap();
                let before = s[..pos].trim_end();
                if !before.is_empty() {
                    lines.push((no, before));
                }
                lines.push((no, "}"));
                break;
            } else {
                lines.push((no, s));
                break;
            }
        }
    }
    lines
}

fn parse_stim_double(piece: &str) -> std::result::Result<f64, ()> {
    let s = piece.trim_matches(|c| c == ' ' || c == '\t');
    if s.len() > 63 {
        return Err(());
    }
    if s.is_empty() {
        return Ok(0.0);
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E' | b'+' | b'-'))
    {
        return Err(());
    }
    let v: f64 = s.parse().map_err(|_| ())?;
    if !v.is_finite() {
        return Err(());
    }
    Ok(v)
}

fn split_instruction<'a>(s: &'a str, lineno: i32) -> std::result::Result<RawLine<'a>, String> {
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    if i == 0 {
        return Err("expected an instruction name".to_string());
    }
    let name = &s[..i];
    // Optional Stim >= 1.14 `[tag]` suffix right after instruction name
    if i < bytes.len() && bytes[i] == b'[' {
        let close = s[i..]
            .find(']')
            .ok_or_else(|| "unterminated '[' tag".to_string())?;
        i += close + 1;
    }
    let mut args = Vec::new();
    if i < bytes.len() && bytes[i] == b'(' {
        let close_rel = s[i..]
            .find(')')
            .ok_or_else(|| "unterminated '(' argument list".to_string())?;
        let close = i + close_rel;
        let inside = &s[i + 1..close];
        for piece in inside.split(',') {
            let v = parse_stim_double(piece)
                .map_err(|_| format!("bad numeric argument '{piece}'"))?;
            args.push(v);
        }
        i = close + 1;
    }
    if i < bytes.len() && bytes[i] != b' ' && bytes[i] != b'\t' {
        return Err(format!(
            "expected spacing between '{}' and its targets",
            &s[..i]
        ));
    }
    let targets: Vec<&'a str> = s[i..].split_whitespace().collect();
    Ok(RawLine {
        lineno,
        name,
        args,
        targets,
    })
}

fn opens_block(s: &str, kw: &str) -> bool {
    let b = s.as_bytes();
    if b.len() <= kw.len() {
        return false;
    }
    if !b[..kw.len()].eq_ignore_ascii_case(kw.as_bytes()) {
        return false;
    }
    let next = b[kw.len()];
    next == b' ' || next == b'\t'
}

fn build_tree<'a>(
    lines: &[(i32, &'a str)],
    idx: &mut usize,
    in_block: bool,
    depth: usize,
) -> Result<Vec<Node<'a>>> {
    let mut out = Vec::new();
    while *idx < lines.len() {
        let (no, s) = lines[*idx];
        if s == "}" {
            if !in_block {
                return Err(XtimError::StimParse(format!("line {no}: unmatched '}}'")));
            }
            *idx += 1;
            return Ok(out);
        }
        if opens_block(s, "REPEAT") {
            let open = s.find('{').ok_or_else(|| {
                XtimError::StimParse(format!("line {no}: REPEAT missing '{{'"))
            })?;
            let after_brace = s[open + 1..].trim();
            if !after_brace.is_empty() {
                return Err(XtimError::StimParse(format!(
                    "line {no}: inline REPEAT body unsupported; put the body on separate lines"
                )));
            }
            let count_str = s[6..open].trim();
            let count: u64 = count_str.parse().map_err(|_| {
                XtimError::StimParse(format!("line {no}: bad REPEAT count '{count_str}'"))
            })?;
            *idx += 1;
            if depth >= MAX_REPEAT_DEPTH {
                return Err(XtimError::StimParse(format!(
                    "line {no}: REPEAT nesting too deep (cap {MAX_REPEAT_DEPTH})"
                )));
            }
            let children = build_tree(lines, idx, true, depth + 1)?;
            out.push(Node::Repeat {
                lineno: no,
                count,
                children,
            });
            continue;
        }
        if opens_block(s, "IF") {
            let open = s.find('{').ok_or_else(|| {
                XtimError::StimParse(format!("line {no}: IF missing '{{'"))
            })?;
            let after_brace = s[open + 1..].trim();
            if !after_brace.is_empty() {
                return Err(XtimError::StimParse(format!(
                    "line {no}: inline IF body unsupported; put the body on separate lines"
                )));
            }
            let cond = s[2..open].trim();
            // Accept both canonical C++ `IF [!]name[bit] {` and explicit `IF name[bit] == 0|1 {`.
            let (name, bit, value) = if let Some((lhs, rhs)) = cond.split_once("==") {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                let val = match rhs {
                    "0" => false,
                    "1" => true,
                    _ => {
                        return Err(XtimError::StimParse(format!(
                            "line {no}: IF value must be 0 or 1"
                        )));
                    }
                };
                let (nm, b) = if let Some(lb) = lhs.find('[') {
                    let rb = lhs.rfind(']').ok_or_else(|| {
                        XtimError::StimParse(format!("line {no}: IF condition missing ']'"))
                    })?;
                    if rb <= lb {
                        return Err(XtimError::StimParse(format!(
                            "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                        )));
                    }
                    let b: usize = lhs[lb + 1..rb].trim().parse().map_err(|_| {
                        XtimError::StimParse(format!("line {no}: bad IF bit index"))
                    })?;
                    (lhs[..lb].trim(), b)
                } else {
                    (lhs, 0)
                };
                if nm.is_empty() || nm.chars().any(char::is_whitespace) {
                    return Err(XtimError::StimParse(format!(
                        "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                    )));
                }
                (nm, b, val)
            } else {
                if cond.is_empty() || cond.chars().any(char::is_whitespace) {
                    return Err(XtimError::StimParse(format!(
                        "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                    )));
                }
                let (val, rest) = if let Some(r) = cond.strip_prefix('!') {
                    (false, r)
                } else {
                    (true, cond)
                };
                let lb = rest.find('[').ok_or_else(|| {
                    XtimError::StimParse(format!(
                        "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                    ))
                })?;
                let rb = rest.rfind(']').ok_or_else(|| {
                    XtimError::StimParse(format!(
                        "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                    ))
                })?;
                if rb <= lb || rb + 1 != rest.len() {
                    return Err(XtimError::StimParse(format!(
                        "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                    )));
                }
                let nm = &rest[..lb];
                let b: usize = rest[lb + 1..rb].parse().map_err(|_| {
                    XtimError::StimParse(format!(
                        "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                    ))
                })?;
                if nm.is_empty() {
                    return Err(XtimError::StimParse(format!(
                        "line {no}: malformed IF (expected 'IF [!]name[bit] {{')"
                    )));
                }
                (nm, b, val)
            };
            *idx += 1;
            if depth >= MAX_REPEAT_DEPTH {
                return Err(XtimError::StimParse(format!(
                    "line {no}: IF nesting too deep (cap {MAX_REPEAT_DEPTH})"
                )));
            }
            let children = build_tree(lines, idx, true, depth + 1)?;
            out.push(Node::If {
                lineno: no,
                name,
                bit,
                value,
                children,
            });
            continue;
        }
        let rl = split_instruction(s, no)
            .map_err(|m| XtimError::StimParse(format!("line {no}: {m}")))?;
        out.push(Node::Instr(rl));
        *idx += 1;
    }
    if in_block {
        let no = lines.last().map_or(0, |l| l.0);
        return Err(XtimError::StimParse(format!(
            "line {no}: REPEAT/IF block not closed"
        )));
    }
    Ok(out)
}

fn scan_max_qubit(nodes: &[Node<'_>]) -> Option<usize> {
    let mut mx: Option<usize> = None;
    let mut consider = |v: usize| {
        if v <= MAX_QUBIT_INDEX {
            mx = Some(mx.map_or(v, |cur| cur.max(v)));
        }
    };
    for nd in nodes {
        match nd {
            Node::Repeat { children, .. } | Node::If { children, .. } => {
                if let Some(sub) = scan_max_qubit(children) {
                    consider(sub);
                }
            }
            Node::Instr(rl) => {
                if rl.name.eq_ignore_ascii_case("INPUT_BITS") {
                    continue;
                }
                for &t0 in &rl.targets {
                    if t0.is_empty() {
                        continue;
                    }
                    let mut t: &str = t0;
                    if let Some(rest) = t.strip_prefix('!') {
                        if rest.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                            t = rest;
                        }
                    }
                    if t.starts_with('*') {
                        t = t.trim_start_matches('*');
                        if t.is_empty() {
                            continue;
                        }
                    }
                    let c0 = t.as_bytes()[0];
                    if matches!(c0, b'!' | b'X' | b'Y' | b'Z' | b'x' | b'y' | b'z') {
                        let body = t.strip_prefix('!').unwrap_or(t);
                        for mut piece in body.split('*') {
                            if let Some(r) = piece.strip_prefix('!') {
                                piece = r;
                            }
                            if piece.len() < 2 {
                                continue;
                            }
                            let pc = piece.as_bytes()[0].to_ascii_uppercase();
                            if matches!(pc, b'X' | b'Y' | b'Z') {
                                if let Ok(v) = piece[1..].parse::<usize>() {
                                    consider(v);
                                }
                            }
                        }
                        continue;
                    }
                    if c0.is_ascii_digit() {
                        if let Ok(v) = t.parse::<usize>() {
                            consider(v);
                        }
                    }
                }
            }
        }
    }
    mx
}

// ============================================================================
// Phase 2: Emitter & Clifford desugar table
// ============================================================================

#[derive(Clone, Copy)]
struct DesugarStep {
    kind: GateKind,
    t0: usize,
    t1: i8, // -1 for 1q gate
}

struct Desugar {
    arity: usize,
    word: &'static [DesugarStep],
}

const fn s1(kind: GateKind, t0: usize) -> DesugarStep {
    DesugarStep { kind, t0, t1: -1 }
}
const fn s2(kind: GateKind, t0: usize, t1: usize) -> DesugarStep {
    DesugarStep { kind, t0, t1: t1 as i8 }
}

fn lookup_desugar(nm: &str) -> Option<Desugar> {
    use GateKind as G;
    let key = match nm {
        "ZCY" => "CY",
        "SWAPCZ" => "CZSWAP",
        other => other,
    };
    let (arity, word): (usize, &'static [DesugarStep]) = match key {
        "SQRT_X" => (1, const { &[s1(G::H, 0), s1(G::S, 0), s1(G::H, 0)] }),
        "SQRT_X_DAG" => (1, const { &[s1(G::H, 0), s1(G::Sdg, 0), s1(G::H, 0)] }),
        "SQRT_Y" => (1, const { &[s1(G::H, 0), s1(G::X, 0)] }),
        "SQRT_Y_DAG" => (1, const { &[s1(G::H, 0), s1(G::Z, 0)] }),
        "H_XY" => (1, const { &[s1(G::S, 0), s1(G::Y, 0)] }),
        "H_YZ" => (1, const { &[s1(G::Sdg, 0), s1(G::H, 0), s1(G::S, 0)] }),
        "H_NXY" => (1, const { &[s1(G::S, 0), s1(G::X, 0)] }),
        "H_NXZ" => (1, const { &[s1(G::H, 0), s1(G::Y, 0)] }),
        "H_NYZ" => (1, const { &[s1(G::S, 0), s1(G::H, 0), s1(G::Sdg, 0)] }),
        "C_XYZ" => (1, const { &[s1(G::Sdg, 0), s1(G::H, 0)] }),
        "C_ZYX" => (1, const { &[s1(G::H, 0), s1(G::S, 0)] }),
        "C_NXYZ" => (1, const { &[s1(G::S, 0), s1(G::H, 0), s1(G::Y, 0)] }),
        "C_XNYZ" => (1, const { &[s1(G::S, 0), s1(G::H, 0)] }),
        "C_XYNZ" => (1, const { &[s1(G::S, 0), s1(G::H, 0), s1(G::Z, 0)] }),
        "C_NZYX" => (1, const { &[s1(G::H, 0), s1(G::S, 0), s1(G::X, 0)] }),
        "C_ZNYX" => (1, const { &[s1(G::H, 0), s1(G::Sdg, 0)] }),
        "C_ZYNX" => (1, const { &[s1(G::H, 0), s1(G::S, 0), s1(G::Y, 0)] }),
        "SWAP" => (2, const { &[s2(G::CX, 0, 1), s2(G::CX, 1, 0), s2(G::CX, 0, 1)] }),
        "ISWAP" => (
            2,
            const { &[s2(G::CX, 0, 1), s1(G::S, 1), s2(G::CX, 1, 0), s2(G::CX, 0, 1)] },
        ),
        "ISWAP_DAG" => (
            2,
            const { &[s2(G::CX, 0, 1), s1(G::Sdg, 1), s2(G::CX, 1, 0), s2(G::CX, 0, 1)] },
        ),
        "CXSWAP" => (2, const { &[s2(G::CX, 1, 0), s2(G::CX, 0, 1)] }),
        "SWAPCX" => (2, const { &[s2(G::CX, 0, 1), s2(G::CX, 1, 0)] }),
        "CZSWAP" => (
            2,
            const { &[s1(G::H, 0), s2(G::CX, 0, 1), s2(G::CX, 1, 0), s1(G::H, 1)] },
        ),
        "CY" => (2, const { &[s1(G::S, 0), s2(G::CZ, 0, 1), s2(G::CX, 0, 1)] }),
        "XCZ" => (2, const { &[s2(G::CX, 1, 0)] }),
        "YCZ" => (2, const { &[s1(G::S, 1), s2(G::CZ, 0, 1), s2(G::CX, 1, 0)] }),
        "XCX" => (2, const { &[s1(G::H, 0), s2(G::CX, 0, 1), s1(G::H, 0)] }),
        "XCY" => (
            2,
            const { &[s1(G::H, 0), s1(G::S, 0), s2(G::CZ, 0, 1), s2(G::CX, 0, 1), s1(G::H, 0)] },
        ),
        "YCX" => (
            2,
            const { &[s1(G::H, 1), s1(G::S, 1), s2(G::CZ, 0, 1), s2(G::CX, 1, 0), s1(G::H, 1)] },
        ),
        "YCY" => (
            2,
            const {
                &[
                    s1(G::Sdg, 0),
                    s1(G::Sdg, 1),
                    s1(G::H, 0),
                    s2(G::CX, 0, 1),
                    s1(G::H, 0),
                    s1(G::S, 0),
                    s1(G::S, 1),
                ]
            },
        ),
        "SQRT_ZZ" => (2, const { &[s1(G::S, 0), s1(G::S, 1), s2(G::CZ, 0, 1)] }),
        "SQRT_ZZ_DAG" => (2, const { &[s1(G::Sdg, 0), s1(G::Sdg, 1), s2(G::CZ, 0, 1)] }),
        "SQRT_XX" => (
            2,
            const { &[s1(G::Sdg, 0), s2(G::CX, 0, 1), s1(G::H, 0), s1(G::Sdg, 0), s2(G::CX, 0, 1)] },
        ),
        "SQRT_XX_DAG" => (
            2,
            const { &[s1(G::S, 0), s2(G::CX, 0, 1), s1(G::H, 0), s1(G::S, 0), s2(G::CX, 0, 1)] },
        ),
        "SQRT_YY" => (
            2,
            const {
                &[
                    s1(G::S, 0),
                    s2(G::CX, 1, 0),
                    s1(G::H, 1),
                    s1(G::Z, 0),
                    s2(G::CX, 1, 0),
                    s1(G::S, 0),
                ]
            },
        ),
        "SQRT_YY_DAG" => (
            2,
            const {
                &[
                    s1(G::S, 0),
                    s1(G::Z, 1),
                    s2(G::CX, 1, 0),
                    s1(G::H, 1),
                    s2(G::CX, 1, 0),
                    s1(G::Sdg, 0),
                ]
            },
        ),
        "II" => (2, &[]),
        _ => return None,
    };
    Some(Desugar { arity, word })
}

enum CompiledNode<'a> {
    Repeat {
        lineno: i32,
        count: u64,
        children: Vec<CompiledNode<'a>>,
    },
    If {
        lineno: i32,
        name: &'a str,
        bit: usize,
        value: bool,
        children: Vec<CompiledNode<'a>>,
    },
    Static {
        lineno: i32,
        max_q: isize,
        meas_inc: usize,
        instrs: Vec<InstrKind>,
    },
    StaticNoise {
        lineno: i32,
        max_q: isize,
        noise: NoiseInstr,
    },
    StaticFeedback {
        lineno: i32,
        nm: &'a str,
        max_q: isize,
        max_rec_k: usize,
        instrs: Vec<InstrKind>,
    },
    Mpp {
        lineno: i32,
        max_q: isize,
        flip_p: f64,
        prods: Vec<(Vec<PauliTerm>, bool)>,
    },
    Mpad {
        lineno: i32,
        bits: Vec<bool>,
    },
    Detector {
        lineno: i32,
        rec_ks: Vec<usize>,
        args: Vec<f64>,
    },
    ObservableInclude {
        lineno: i32,
        id: usize,
        rec_ks: Vec<usize>,
    },
    Decision {
        lineno: i32,
        id: usize,
        rec_ks: Vec<usize>,
    },
    ShiftCoords {
        lineno: i32,
        args: Vec<f64>,
    },
    QubitCoords {
        lineno: i32,
        qubit: usize,
        args: Vec<f64>,
    },
    Noop {
        lineno: i32,
        max_q: isize,
    },
    Dynamic(RawLine<'a>),
}

fn parse_qubit_static(
    lineno: i32,
    nm: &str,
    tok: &str,
    anc_base: usize,
    max_q: &mut isize,
) -> Result<usize> {
    if tok.starts_with("rec[") || tok.starts_with("sweep[") {
        return Err(XtimError::StimParse(format!(
            "line {lineno}: {nm}: classical target '{tok}' not allowed here"
        )));
    }
    let q: usize = tok.parse().map_err(|_| {
        XtimError::StimParse(format!("line {lineno}: {nm}: bad qubit target '{tok}'"))
    })?;
    if q > MAX_QUBIT_INDEX {
        return Err(XtimError::StimParse(format!(
            "line {lineno}: qubit index {q} too large (cap {MAX_QUBIT_INDEX})"
        )));
    }
    if q >= anc_base {
        return Err(XtimError::StimParse(format!(
            "line {lineno}: internal: user qubit {q} collides with desugar-ancilla base {anc_base}"
        )));
    }
    if (q as isize) > *max_q {
        *max_q = q as isize;
    }
    Ok(q)
}

fn parse_rec_offset_static(lineno: i32, nm: &str, tok: &str) -> Result<usize> {
    let inner = tok
        .strip_prefix("rec[")
        .and_then(|s| s.strip_suffix(']'))
        .ok_or_else(|| {
            XtimError::StimParse(format!("line {lineno}: {nm}: expected rec[-k], got '{tok}'"))
        })?;
    let off: i64 = inner.parse().map_err(|_| {
        XtimError::StimParse(format!("line {lineno}: {nm}: bad rec index '{tok}'"))
    })?;
    if off >= 0 {
        return Err(XtimError::StimParse(format!(
            "line {lineno}: {nm}: rec index must be negative, got '{tok}'"
        )));
    }
    Ok((-off) as usize)
}

fn join_products_static(lineno: i32, nm: &str, targets: &[&str]) -> Result<Vec<String>> {
    let mut prods: Vec<String> = Vec::new();
    let mut expect_join = false;
    for &tok in targets {
        if tok == "*" {
            if prods.is_empty() || expect_join {
                return Err(XtimError::StimParse(format!("line {lineno}: {nm}: stray '*'")));
            }
            expect_join = true;
        } else if let Some(rest) = tok.strip_prefix('*') {
            if prods.is_empty() || expect_join {
                return Err(XtimError::StimParse(format!(
                    "line {lineno}: {nm}: stray leading '*' in '{tok}'"
                )));
            }
            let last = prods.last_mut().unwrap();
            last.push('*');
            last.push_str(rest);
            if last.ends_with('*') {
                last.pop();
                expect_join = true;
            }
        } else if expect_join {
            let last = prods.last_mut().unwrap();
            last.push('*');
            last.push_str(tok);
            expect_join = false;
            if last.ends_with('*') {
                last.pop();
                expect_join = true;
            }
        } else if let Some(stripped) = tok.strip_suffix('*') {
            if stripped.is_empty() {
                return Err(XtimError::StimParse(format!("line {lineno}: {nm}: stray '*'")));
            }
            prods.push(stripped.to_string());
            expect_join = true;
        } else {
            prods.push(tok.to_string());
        }
    }
    if expect_join {
        return Err(XtimError::StimParse(format!("line {lineno}: {nm}: trailing '*'")));
    }
    Ok(prods)
}

fn parse_pauli_product_static(
    lineno: i32,
    nm: &str,
    prod: &str,
    anc_base: usize,
    max_q: &mut isize,
) -> Result<(Vec<PauliTerm>, bool)> {
    let mut inverted = false;
    let mut body = prod;
    if let Some(rest) = body.strip_prefix('!') {
        inverted = true;
        body = rest;
    }
    if body.is_empty() {
        return Err(XtimError::StimParse(format!(
            "line {lineno}: {nm}: empty Pauli product '{prod}'"
        )));
    }
    if body.starts_with('!') {
        return Err(XtimError::StimParse(format!(
            "line {lineno}: {nm}: double inversion '!!' in '{prod}'"
        )));
    }
    let mut terms: Vec<PauliTerm> = Vec::new();
    for mut piece in body.split('*') {
        if let Some(rest) = piece.strip_prefix('!') {
            inverted = !inverted;
            piece = rest;
        }
        if piece.len() < 2 {
            return Err(XtimError::StimParse(format!(
                "line {lineno}: {nm}: bad Pauli term '{piece}'"
            )));
        }
        let basis = match piece.as_bytes()[0].to_ascii_uppercase() {
            b'X' => PauliBasis::X,
            b'Y' => PauliBasis::Y,
            b'Z' => PauliBasis::Z,
            _ => {
                return Err(XtimError::StimParse(format!(
                    "line {lineno}: {nm}: bad Pauli term '{piece}'"
                )));
            }
        };
        let q = parse_qubit_static(lineno, nm, &piece[1..], anc_base, max_q)?;
        if terms.iter().any(|t| t.qubit == q) {
            return Err(XtimError::StimParse(format!(
                "line {lineno}: {nm}: duplicate qubit in product '{prod}'"
            )));
        }
        terms.push(PauliTerm { qubit: q, basis });
    }
    if terms.is_empty() {
        return Err(XtimError::StimParse(format!(
            "line {lineno}: {nm}: empty Pauli product '{prod}'"
        )));
    }
    Ok((terms, inverted))
}

fn compile_c2<'a>(
    rl: &RawLine<'a>,
    nm: &str,
    fb_basis: PauliBasis,
    normal_gate: Option<GateKind>,
    swap_pairs: bool,
    anc_base: usize,
) -> Result<CompiledNode<'a>> {
    if !rl.args.is_empty() {
        return Err(XtimError::StimParse(format!(
            "line {}: {nm} takes no () arguments",
            rl.lineno
        )));
    }
    if rl.targets.len() % 2 != 0 {
        return Err(XtimError::StimParse(format!(
            "line {}: {nm} requires an even number of targets",
            rl.lineno
        )));
    }
    let cy_word = lookup_desugar("CY").unwrap();
    let mut instrs = Vec::with_capacity(rl.targets.len() / 2);
    let mut max_q = -1isize;
    let mut max_rec_k = 0usize;
    for pair in rl.targets.chunks_exact(2) {
        let (ctrl_tok, tgt_tok) = if swap_pairs {
            (pair[1], pair[0])
        } else {
            (pair[0], pair[1])
        };
        if ctrl_tok.starts_with("sweep[") || tgt_tok.starts_with("sweep[") {
            return Err(XtimError::StimParse(format!(
                "line {}: {nm}: sweep targets are unsupported",
                rl.lineno
            )));
        }
        if ctrl_tok.starts_with("rec[") {
            let k = parse_rec_offset_static(rl.lineno, nm, ctrl_tok)?;
            let q = parse_qubit_static(rl.lineno, nm, tgt_tok, anc_base, &mut max_q)?;
            if k > max_rec_k {
                max_rec_k = k;
            }
            instrs.push(InstrKind::ControlledPauli {
                basis: fb_basis,
                target: q as u32,
                control_rec_offset: k as u32,
            });
        } else if tgt_tok.starts_with("rec[") {
            if fb_basis == PauliBasis::Z {
                let q = parse_qubit_static(rl.lineno, nm, ctrl_tok, anc_base, &mut max_q)?;
                let k = parse_rec_offset_static(rl.lineno, nm, tgt_tok)?;
                if k > max_rec_k {
                    max_rec_k = k;
                }
                instrs.push(InstrKind::ControlledPauli {
                    basis: PauliBasis::Z,
                    target: q as u32,
                    control_rec_offset: k as u32,
                });
            } else {
                return Err(XtimError::StimParse(format!(
                    "line {}: {nm}: rec target cannot be target of {nm}",
                    rl.lineno
                )));
            }
        } else {
            let c = parse_qubit_static(rl.lineno, nm, ctrl_tok, anc_base, &mut max_q)?;
            let t = parse_qubit_static(rl.lineno, nm, tgt_tok, anc_base, &mut max_q)?;
            if c == t {
                return Err(XtimError::StimParse(format!(
                    "line {}: {nm} duplicate qubit {c}",
                    rl.lineno
                )));
            }
            if let Some(g) = normal_gate {
                instrs.push(InstrKind::gate2(g, c, t));
            } else {
                let grp = [c, t];
                for step in cy_word.word {
                    if step.t1 < 0 {
                        instrs.push(InstrKind::gate1(step.kind, grp[step.t0]));
                    } else {
                        instrs.push(InstrKind::gate2(
                            step.kind,
                            grp[step.t0],
                            grp[step.t1 as usize],
                        ));
                    }
                }
            }
        }
    }
    if max_rec_k > 0 {
        Ok(CompiledNode::StaticFeedback {
            lineno: rl.lineno,
            nm: rl.name,
            max_q,
            max_rec_k,
            instrs,
        })
    } else {
        Ok(CompiledNode::Static {
            lineno: rl.lineno,
            max_q,
            meas_inc: 0,
            instrs,
        })
    }
}

fn compile_word<'a>(rl: &RawLine<'a>, nm: &str, d: &Desugar, anc_base: usize) -> Result<CompiledNode<'a>> {
    if !rl.args.is_empty() {
        return Err(XtimError::StimParse(format!(
            "line {}: {nm} takes no () arguments",
            rl.lineno
        )));
    }
    let mut max_q = -1isize;
    let mut qs = Vec::with_capacity(rl.targets.len());
    for &t in &rl.targets {
        qs.push(parse_qubit_static(rl.lineno, nm, t, anc_base, &mut max_q)?);
    }
    if qs.len() % d.arity != 0 {
        return Err(XtimError::StimParse(format!(
            "line {}: {nm} target count {} is not a multiple of {}",
            rl.lineno,
            qs.len(),
            d.arity
        )));
    }
    let mut instrs = Vec::with_capacity((qs.len() / d.arity) * d.word.len());
    for chunk in qs.chunks_exact(d.arity) {
        if d.arity == 2 && chunk[0] == chunk[1] {
            return Err(XtimError::StimParse(format!(
                "line {}: {nm} duplicate qubit {}",
                rl.lineno, chunk[0]
            )));
        }
        for step in d.word {
            if step.t1 < 0 {
                instrs.push(InstrKind::gate1(step.kind, chunk[step.t0]));
            } else {
                instrs.push(InstrKind::gate2(
                    step.kind,
                    chunk[step.t0],
                    chunk[step.t1 as usize],
                ));
            }
        }
    }
    Ok(CompiledNode::Static {
        lineno: rl.lineno,
        max_q,
        meas_inc: 0,
        instrs,
    })
}

fn compile_instr<'a>(rl: RawLine<'a>, anc_base: usize) -> Result<CompiledNode<'a>> {
    let mut nm_buf = [0u8; 32];
    let nm_owned;
    let nm: &str = if let Some(len) = upper_stack(rl.name, &mut nm_buf) {
        unsafe { std::str::from_utf8_unchecked(&nm_buf[..len]) }
    } else {
        nm_owned = rl.name.to_ascii_uppercase();
        nm_owned.as_str()
    };

    let compile_gate = |gate: GateKind, arity: usize| -> Result<CompiledNode<'a>> {
        if !rl.args.is_empty() {
            return Err(XtimError::StimParse(format!(
                "line {}: {nm} takes no () arguments",
                rl.lineno
            )));
        }
        let mut max_q = -1isize;
        let mut qs = Vec::with_capacity(rl.targets.len());
        for &t in &rl.targets {
            qs.push(parse_qubit_static(rl.lineno, nm, t, anc_base, &mut max_q)?);
        }
        if qs.len() % arity != 0 {
            return Err(XtimError::StimParse(format!(
                "line {}: {nm} target count {} is not a multiple of {arity}",
                rl.lineno,
                qs.len()
            )));
        }
        let mut instrs = Vec::with_capacity(qs.len() / arity);
        for chunk in qs.chunks_exact(arity) {
            for a in 0..arity {
                for b in (a + 1)..arity {
                    if chunk[a] == chunk[b] {
                        return Err(XtimError::StimParse(format!(
                            "line {}: {nm} duplicate qubit {}",
                            rl.lineno, chunk[a]
                        )));
                    }
                }
            }
            if matches!(nm, "CCX" | "TOFFOLI") {
                instrs.push(InstrKind::gate1(GateKind::H, chunk[2]));
                instrs.push(InstrKind::gate_from_slice(gate, chunk));
                instrs.push(InstrKind::gate1(GateKind::H, chunk[2]));
            } else {
                instrs.push(InstrKind::gate_from_slice(gate, chunk));
            }
        }
        Ok(CompiledNode::Static {
            lineno: rl.lineno,
            max_q,
            meas_inc: 0,
            instrs,
        })
    };

    let compile_measure =
        |basis: PauliBasis, reset: bool, rx: bool, ry: bool| -> Result<CompiledNode<'a>> {
            if rl.args.len() > 1 {
                return Err(XtimError::StimParse(format!(
                    "line {}: {nm} takes at most 1 probability argument",
                    rl.lineno
                )));
            }
            let flip_p = rl.args.first().copied().unwrap_or(0.0);
            if !flip_p.is_finite() || !(0.0..=1.0).contains(&flip_p) {
                return Err(XtimError::StimParse(format!(
                    "line {}: {nm} flip probability out of [0,1]",
                    rl.lineno
                )));
            }
            let mut max_q = -1isize;
            let per = 1 + usize::from(reset) + usize::from(rx) + usize::from(ry);
            let mut instrs = Vec::with_capacity(rl.targets.len() * per);
            for &tok in &rl.targets {
                let (invert, qstr) = match tok.strip_prefix('!') {
                    Some(rest) => (true, rest),
                    None => (false, tok),
                };
                let q = parse_qubit_static(rl.lineno, nm, qstr, anc_base, &mut max_q)?;
                instrs.push(InstrKind::Measure {
                    basis,
                    qubit: q as u32,
                    invert,
                    readout_flip_p: flip_p,
                });
                if reset {
                    instrs.push(InstrKind::Reset { qubit: q });
                    if rx {
                        instrs.push(InstrKind::gate1(GateKind::H, q));
                    }
                    if ry {
                        instrs.push(InstrKind::gate1(GateKind::S, q));
                    }
                }
            }
            Ok(CompiledNode::Static {
                lineno: rl.lineno,
                max_q,
                meas_inc: rl.targets.len(),
                instrs,
            })
        };

    let compile_reset = |rx: bool, ry: bool| -> Result<CompiledNode<'a>> {
        if !rl.args.is_empty() {
            return Err(XtimError::StimParse(format!(
                "line {}: {nm} takes no () arguments",
                rl.lineno
            )));
        }
        let mut max_q = -1isize;
        let per = 1 + usize::from(rx) + usize::from(ry);
        let mut instrs = Vec::with_capacity(rl.targets.len() * per);
        for &tok in &rl.targets {
            let q = parse_qubit_static(rl.lineno, nm, tok, anc_base, &mut max_q)?;
            instrs.push(InstrKind::Reset { qubit: q });
            if rx {
                instrs.push(InstrKind::gate1(GateKind::H, q));
            }
            if ry {
                instrs.push(InstrKind::gate1(GateKind::S, q));
            }
        }
        Ok(CompiledNode::Static {
            lineno: rl.lineno,
            max_q,
            meas_inc: 0,
            instrs,
        })
    };

    let compile_noise =
        |channel: NoiseChannel, nargs: usize, arity: usize| -> Result<CompiledNode<'a>> {
            if rl.args.len() != nargs {
                return Err(XtimError::StimParse(format!(
                    "line {}: {nm} expects {nargs} probability argument(s), got {}",
                    rl.lineno,
                    rl.args.len()
                )));
            }
            let mut sum = 0.0f64;
            for &p in &rl.args {
                if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                    return Err(XtimError::StimParse(format!(
                        "line {}: {nm} probability out of [0,1]",
                        rl.lineno
                    )));
                }
                sum += p;
            }
            if sum > 1.0 + 1e-12 {
                return Err(XtimError::StimParse(format!(
                    "line {}: {nm} probability sum {sum} > 1",
                    rl.lineno
                )));
            }
            let mut max_q = -1isize;
            let mut qs = Vec::with_capacity(rl.targets.len());
            for &t in &rl.targets {
                qs.push(parse_qubit_static(rl.lineno, nm, t, anc_base, &mut max_q)?);
            }
            if qs.len() % arity != 0 {
                return Err(XtimError::StimParse(format!(
                    "line {}: {nm} target count {} not divisible by {arity}",
                    rl.lineno,
                    qs.len()
                )));
            }
            if arity == 2 {
                for pair in qs.chunks_exact(2) {
                    if pair[0] == pair[1] {
                        return Err(XtimError::StimParse(format!(
                            "line {}: {nm} duplicate qubit {}",
                            rl.lineno, pair[0]
                        )));
                    }
                }
            }
            if qs.is_empty() {
                return Ok(CompiledNode::Noop {
                    lineno: rl.lineno,
                    max_q,
                });
            }
            Ok(CompiledNode::StaticNoise {
                lineno: rl.lineno,
                max_q,
                noise: NoiseInstr {
                    channel,
                    qubits: qs,
                    probs: rl.args.clone(),
                    corr: Vec::new(),
                    origin: InstrOrigin::None,
                    origin_index: -1,
                },
            })
        };

    let compile_parity = |basis: PauliBasis| -> Result<CompiledNode<'a>> {
        if rl.args.len() > 1 {
            return Err(XtimError::StimParse(format!(
                "line {}: MPP takes at most 1 probability argument",
                rl.lineno
            )));
        }
        let flip_p = rl.args.first().copied().unwrap_or(0.0);
        if !flip_p.is_finite() || !(0.0..=1.0).contains(&flip_p) {
            return Err(XtimError::StimParse(format!(
                "line {}: MPP flip probability out of [0,1]",
                rl.lineno
            )));
        }
        if rl.targets.len() % 2 != 0 {
            return Err(XtimError::StimParse(format!(
                "line {}: {nm} requires an even number of targets",
                rl.lineno
            )));
        }
        let mut max_q = -1isize;
        let mut prods = Vec::with_capacity(rl.targets.len() / 2);
        for pair in rl.targets.chunks_exact(2) {
            let mut inv = false;
            let t0 = match pair[0].strip_prefix('!') {
                Some(r) => {
                    inv = !inv;
                    r
                }
                None => pair[0],
            };
            let t1 = match pair[1].strip_prefix('!') {
                Some(r) => {
                    inv = !inv;
                    r
                }
                None => pair[1],
            };
            let q0 = parse_qubit_static(rl.lineno, "MPP", t0, anc_base, &mut max_q)?;
            let q1 = parse_qubit_static(rl.lineno, "MPP", t1, anc_base, &mut max_q)?;
            if q0 == q1 {
                return Err(XtimError::StimParse(format!(
                    "line {}: MPP: duplicate qubit in product",
                    rl.lineno
                )));
            }
            prods.push((
                vec![
                    PauliTerm { qubit: q0, basis },
                    PauliTerm { qubit: q1, basis },
                ],
                inv,
            ));
        }
        Ok(CompiledNode::Mpp {
            lineno: rl.lineno,
            max_q,
            flip_p,
            prods,
        })
    };

    let compile_spp = |dag: bool, tee: bool| -> Result<CompiledNode<'a>> {
        if !rl.args.is_empty() {
            return Err(XtimError::StimParse(format!(
                "line {}: {nm} takes no () arguments",
                rl.lineno
            )));
        }
        let prods = join_products_static(rl.lineno, nm, &rl.targets)?;
        let mut max_q = -1isize;
        let mut instrs = Vec::new();
        for prod in prods {
            let (terms, invert) =
                parse_pauli_product_static(rl.lineno, nm, &prod, anc_base, &mut max_q)?;
            let pivot = terms[0].qubit;
            for t in &terms {
                push_rotate_to_z(&mut instrs, t.basis, t.qubit);
            }
            for t in &terms[1..] {
                instrs.push(InstrKind::gate2(GateKind::CX, t.qubit, pivot));
            }
            let eff_dag = dag ^ invert;
            let rot = match (tee, eff_dag) {
                (false, false) => GateKind::S,
                (false, true) => GateKind::Sdg,
                (true, false) => GateKind::T,
                (true, true) => GateKind::TDag,
            };
            instrs.push(InstrKind::gate1(rot, pivot));
            for t in terms[1..].iter().rev() {
                instrs.push(InstrKind::gate2(GateKind::CX, t.qubit, pivot));
            }
            for t in &terms {
                push_rotate_from_z(&mut instrs, t.basis, t.qubit);
            }
        }
        Ok(CompiledNode::Static {
            lineno: rl.lineno,
            max_q,
            meas_inc: 0,
            instrs,
        })
    };

    match nm {
        "CORRELATED_ERROR"
        | "E"
        | "ELSE_CORRELATED_ERROR"
        | "PAULI_EXPECTATION"
        | "INPUT_QUBITS"
        | "INPUT_BITS"
        | "OUTPUT_QUBITS" => Ok(CompiledNode::Dynamic(rl)),
        "I" => {
            if !rl.args.is_empty() {
                return Err(XtimError::StimParse(format!(
                    "line {}: I takes no () arguments",
                    rl.lineno
                )));
            }
            let mut max_q = -1isize;
            for &t in &rl.targets {
                parse_qubit_static(rl.lineno, "I", t, anc_base, &mut max_q)?;
            }
            Ok(CompiledNode::Noop {
                lineno: rl.lineno,
                max_q,
            })
        }
        "H" | "H_XZ" => compile_gate(GateKind::H, 1),
        "S" | "SQRT_Z" => compile_gate(GateKind::S, 1),
        "S_DAG" | "SQRT_Z_DAG" => compile_gate(GateKind::Sdg, 1),
        "X" => compile_gate(GateKind::X, 1),
        "Y" => compile_gate(GateKind::Y, 1),
        "Z" => compile_gate(GateKind::Z, 1),
        "CX" | "CNOT" | "ZCX" => compile_c2(&rl, nm, PauliBasis::X, Some(GateKind::CX), false, anc_base),
        "CY" | "ZCY" => compile_c2(&rl, nm, PauliBasis::Y, None, false, anc_base),
        "CZ" | "ZCZ" => compile_c2(&rl, nm, PauliBasis::Z, Some(GateKind::CZ), false, anc_base),
        "XCZ" | "YCZ" => {
            let any_rec = rl
                .targets
                .iter()
                .any(|t| t.starts_with("rec") || t.starts_with("sweep"));
            if any_rec {
                if nm == "XCZ" {
                    compile_c2(&rl, nm, PauliBasis::X, Some(GateKind::CX), true, anc_base)
                } else {
                    compile_c2(&rl, nm, PauliBasis::Y, None, true, anc_base)
                }
            } else {
                let d = lookup_desugar(nm).unwrap();
                compile_word(&rl, nm, &d, anc_base)
            }
        }
        "T" => compile_gate(GateKind::T, 1),
        "T_DAG" => compile_gate(GateKind::TDag, 1),
        "CS" => compile_gate(GateKind::CS, 2),
        "CS_DAG" => compile_gate(GateKind::CSDag, 2),
        "CCZ" | "CCX" | "TOFFOLI" => compile_gate(GateKind::CCZ, 3),
        "CH" => compile_gate(GateKind::CH, 2),
        "M" | "MZ" => compile_measure(PauliBasis::Z, false, false, false),
        "MX" => compile_measure(PauliBasis::X, false, false, false),
        "MY" => compile_measure(PauliBasis::Y, false, false, false),
        "R" | "RZ" => compile_reset(false, false),
        "RX" => compile_reset(true, false),
        "RY" => compile_reset(true, true),
        "MR" | "MRZ" => compile_measure(PauliBasis::Z, true, false, false),
        "MRX" => compile_measure(PauliBasis::X, true, true, false),
        "MRY" => compile_measure(PauliBasis::Y, true, true, true),
        "X_ERROR" => compile_noise(NoiseChannel::XError, 1, 1),
        "Y_ERROR" => compile_noise(NoiseChannel::YError, 1, 1),
        "Z_ERROR" => compile_noise(NoiseChannel::ZError, 1, 1),
        "DEPOLARIZE1" => compile_noise(NoiseChannel::Depolarize1, 1, 1),
        "DEPOLARIZE2" => compile_noise(NoiseChannel::Depolarize2, 1, 2),
        "PAULI_CHANNEL_1" => compile_noise(NoiseChannel::PauliChannel1, 3, 1),
        "PAULI_CHANNEL_2" => compile_noise(NoiseChannel::PauliChannel2, 15, 2),
        "TICK" => {
            if !rl.args.is_empty() || !rl.targets.is_empty() {
                return Err(XtimError::StimParse(format!(
                    "line {}: TICK takes no arguments or targets",
                    rl.lineno
                )));
            }
            Ok(CompiledNode::Noop {
                lineno: rl.lineno,
                max_q: -1,
            })
        }
        "QUBIT_COORDS" => {
            if rl.targets.len() != 1 {
                return Err(XtimError::StimParse(format!(
                    "line {}: QUBIT_COORDS expects 1 qubit target",
                    rl.lineno
                )));
            }
            let mut max_q = -1isize;
            let q = parse_qubit_static(rl.lineno, "QUBIT_COORDS", rl.targets[0], anc_base, &mut max_q)?;
            Ok(CompiledNode::QubitCoords {
                lineno: rl.lineno,
                qubit: q,
                args: rl.args,
            })
        }
        "SHIFT_COORDS" => {
            if !rl.targets.is_empty() {
                return Err(XtimError::StimParse(format!(
                    "line {}: SHIFT_COORDS takes no targets",
                    rl.lineno
                )));
            }
            Ok(CompiledNode::ShiftCoords {
                lineno: rl.lineno,
                args: rl.args,
            })
        }
        "MPP" => {
            if rl.args.len() > 1 {
                return Err(XtimError::StimParse(format!(
                    "line {}: MPP takes at most 1 probability argument",
                    rl.lineno
                )));
            }
            let flip_p = rl.args.first().copied().unwrap_or(0.0);
            if !flip_p.is_finite() || !(0.0..=1.0).contains(&flip_p) {
                return Err(XtimError::StimParse(format!(
                    "line {}: MPP flip probability out of [0,1]",
                    rl.lineno
                )));
            }
            let prod_strs = join_products_static(rl.lineno, "MPP", &rl.targets)?;
            let mut max_q = -1isize;
            let mut prods = Vec::with_capacity(prod_strs.len());
            for ps in prod_strs {
                prods.push(parse_pauli_product_static(
                    rl.lineno,
                    "MPP",
                    &ps,
                    anc_base,
                    &mut max_q,
                )?);
            }
            Ok(CompiledNode::Mpp {
                lineno: rl.lineno,
                max_q,
                flip_p,
                prods,
            })
        }
        "MXX" => compile_parity(PauliBasis::X),
        "MYY" => compile_parity(PauliBasis::Y),
        "MZZ" => compile_parity(PauliBasis::Z),
        "SPP" => compile_spp(false, false),
        "SPP_DAG" => compile_spp(true, false),
        "TPP" => compile_spp(false, true),
        "TPP_DAG" => compile_spp(true, true),
        "MPAD" => {
            if !rl.args.is_empty() {
                return Err(XtimError::StimParse(format!(
                    "line {}: MPAD takes no () arguments",
                    rl.lineno
                )));
            }
            let mut bits = Vec::with_capacity(rl.targets.len());
            for &tok in &rl.targets {
                let v = match tok {
                    "0" => false,
                    "1" => true,
                    _ => {
                        return Err(XtimError::StimParse(format!(
                            "line {}: MPAD target must be 0 or 1, got '{tok}'",
                            rl.lineno
                        )));
                    }
                };
                bits.push(v);
            }
            Ok(CompiledNode::Mpad {
                lineno: rl.lineno,
                bits,
            })
        }
        "I_ERROR" | "II_ERROR" => {
            for &a in &rl.args {
                if !a.is_finite() || !(0.0..=1.0).contains(&a) {
                    return Err(XtimError::StimParse(format!(
                        "line {}: {nm} probability out of [0,1]",
                        rl.lineno
                    )));
                }
            }
            let arity = if nm == "II_ERROR" { 2 } else { 1 };
            let mut max_q = -1isize;
            for &t in &rl.targets {
                parse_qubit_static(rl.lineno, nm, t, anc_base, &mut max_q)?;
            }
            if arity == 2 && rl.targets.len() % 2 != 0 {
                return Err(XtimError::StimParse(format!(
                    "line {}: II_ERROR target count must be even",
                    rl.lineno
                )));
            }
            Ok(CompiledNode::Noop {
                lineno: rl.lineno,
                max_q,
            })
        }
        "DETECTOR" => {
            let mut rec_ks = Vec::with_capacity(rl.targets.len());
            for &tok in &rl.targets {
                rec_ks.push(parse_rec_offset_static(rl.lineno, "DETECTOR", tok)?);
            }
            Ok(CompiledNode::Detector {
                lineno: rl.lineno,
                rec_ks,
                args: rl.args,
            })
        }
        "OBSERVABLE_INCLUDE" => {
            if rl.args.len() != 1 {
                return Err(XtimError::StimParse(format!(
                    "line {}: OBSERVABLE_INCLUDE expects 1 integer index",
                    rl.lineno
                )));
            }
            let id_f = rl.args[0];
            if !id_f.is_finite() || id_f < 0.0 || id_f.fract() != 0.0 || id_f > 1_048_576.0 {
                return Err(XtimError::StimParse(format!(
                    "line {}: OBSERVABLE_INCLUDE bad index {}",
                    rl.lineno, id_f
                )));
            }
            let mut rec_ks = Vec::with_capacity(rl.targets.len());
            for &tok in &rl.targets {
                rec_ks.push(parse_rec_offset_static(rl.lineno, "OBSERVABLE_INCLUDE", tok)?);
            }
            Ok(CompiledNode::ObservableInclude {
                lineno: rl.lineno,
                id: id_f as usize,
                rec_ks,
            })
        }
        "DECISION" => {
            if rl.args.len() != 1 {
                return Err(XtimError::StimParse(format!(
                    "line {}: DECISION expects 1 integer index",
                    rl.lineno
                )));
            }
            let id_f = rl.args[0];
            if id_f < 0.0 || id_f.fract() != 0.0 || id_f > 1e9 {
                return Err(XtimError::StimParse(format!(
                    "line {}: DECISION bad index {}",
                    rl.lineno, id_f
                )));
            }
            let mut rec_ks = Vec::with_capacity(rl.targets.len());
            for &tok in &rl.targets {
                rec_ks.push(parse_rec_offset_static(rl.lineno, "DECISION", tok)?);
            }
            Ok(CompiledNode::Decision {
                lineno: rl.lineno,
                id: id_f as usize,
                rec_ks,
            })
        }
        "HERALDED_ERASE" | "HERALDED_PAULI_CHANNEL_1" => Err(XtimError::StimParse(format!(
            "line {}: '{nm}' heralded/erasure instruction is not supported",
            rl.lineno
        ))),
        _ => {
            if let Some(d) = lookup_desugar(nm) {
                compile_word(&rl, nm, &d, anc_base)
            } else {
                Err(XtimError::StimParse(format!(
                    "line {}: unknown instruction '{nm}'",
                    rl.lineno
                )))
            }
        }
    }
}

fn compile_nodes<'a>(nodes: Vec<Node<'a>>, anc_base: usize) -> Result<Vec<CompiledNode<'a>>> {
    let mut out = Vec::with_capacity(nodes.len());
    for nd in nodes {
        match nd {
            Node::Repeat {
                lineno,
                count,
                children,
            } => {
                let compiled_children = if count == 0 {
                    Vec::new()
                } else {
                    compile_nodes(children, anc_base)?
                };
                out.push(CompiledNode::Repeat {
                    lineno,
                    count,
                    children: compiled_children,
                });
            }
            Node::If {
                lineno,
                name,
                bit,
                value,
                children,
            } => {
                let compiled_children = compile_nodes(children, anc_base)?;
                out.push(CompiledNode::If {
                    lineno,
                    name,
                    bit,
                    value,
                    children: compiled_children,
                });
            }
            Node::Instr(rl) => {
                out.push(compile_instr(rl, anc_base)?);
            }
        }
    }
    Ok(out)
}

fn estimate_stream_len(nodes: &[CompiledNode<'_>]) -> usize {
    let mut tot = 0usize;
    for nd in nodes {
        let add = match nd {
            CompiledNode::Repeat { count, children, .. } => {
                estimate_stream_len(children).saturating_mul((*count).min(MAX_EMITTED_INSTRS as u64) as usize)
            }
            CompiledNode::If { children, .. } => estimate_stream_len(children).saturating_add(2),
            CompiledNode::Static { instrs, .. } | CompiledNode::StaticFeedback { instrs, .. } => {
                instrs.len()
            }
            CompiledNode::StaticNoise { .. } | CompiledNode::Dynamic(_) => 1,
            CompiledNode::Mpp { prods, .. } => prods.len() * 4,
            CompiledNode::Mpad { bits, .. } => bits.len(),
            CompiledNode::Detector { .. }
            | CompiledNode::ObservableInclude { .. }
            | CompiledNode::Decision { .. }
            | CompiledNode::ShiftCoords { .. }
            | CompiledNode::QubitCoords { .. }
            | CompiledNode::Noop { .. } => 0,
        };
        tot = tot.saturating_add(add).min(MAX_EMITTED_INSTRS);
    }
    tot
}

struct Emitter {
    out: ParsedStim,
    meas_count: usize,
    max_qubit: isize,
    anc_next: usize,
    anc_base: usize,
    processed: usize,
    coord_shift: Vec<f64>,
    corr_open: Option<usize>,
    if_guards: Vec<IfGuard>,
}

impl Emitter {
    fn new(anc_base: usize, est_stream: usize) -> Self {
        let cap = est_stream.min(2_000_000);
        let mut out = ParsedStim {
            num_user_qubits: anc_base,
            ..Default::default()
        };
        out.circuit.stream.reserve(cap);
        out.stream_line.reserve(cap);
        out.stream_step.reserve(cap);
        Self {
            out,
            meas_count: 0,
            max_qubit: -1,
            anc_next: anc_base,
            anc_base,
            processed: 0,
            coord_shift: Vec::new(),
            corr_open: None,
            if_guards: Vec::new(),
        }
    }

    #[inline]
    fn note_source(&mut self, lineno: i32) {
        let len = self.out.circuit.stream.len();
        self.out.stream_line.resize(len, lineno);
        self.out.stream_step.resize(len, self.processed as i32);
    }

    #[inline]
    fn touch(&mut self, q: usize) {
        if (q as isize) > self.max_qubit {
            self.max_qubit = q as isize;
        }
    }

    fn touch_user(&mut self, lineno: i32, q: usize) -> Result<()> {
        if q >= self.anc_base {
            return Err(XtimError::StimParse(format!(
                "line {lineno}: internal: user qubit {q} collides with desugar-ancilla base {}",
                self.anc_base
            )));
        }
        self.touch(q);
        Ok(())
    }

    fn parse_qubit_tok(&mut self, lineno: i32, nm: &str, tok: &str) -> Result<usize> {
        if tok.starts_with("rec[") || tok.starts_with("sweep[") {
            return Err(XtimError::StimParse(format!(
                "line {lineno}: {nm}: classical target '{tok}' not allowed here"
            )));
        }
        let q: usize = tok.parse().map_err(|_| {
            XtimError::StimParse(format!("line {lineno}: {nm}: bad qubit target '{tok}'"))
        })?;
        if q > MAX_QUBIT_INDEX {
            return Err(XtimError::StimParse(format!(
                "line {lineno}: qubit index {q} too large (cap {MAX_QUBIT_INDEX})"
            )));
        }
        self.touch_user(lineno, q)?;
        Ok(q)
    }

    fn parse_rec_tok(&self, lineno: i32, nm: &str, tok: &str) -> Result<usize> {
        let k = parse_rec_offset_static(lineno, nm, tok)?;
        if k > self.meas_count {
            return Err(XtimError::StimParse(format!(
                "line {lineno}: {nm}: rec[-{k}] refers before first measurement (only {} so far)",
                self.meas_count
            )));
        }
        Ok(k)
    }

    #[inline]
    fn shifted(&self, raw: &[f64]) -> Vec<f64> {
        let mut r = raw.to_vec();
        if !self.coord_shift.is_empty() {
            for (dst, &sh) in r.iter_mut().zip(self.coord_shift.iter()) {
                *dst += sh;
            }
        }
        r
    }

    fn emit_correlated(&mut self, rl: &RawLine<'_>, is_else: bool) -> Result<()> {
        if rl.args.len() != 1 {
            return Err(XtimError::StimParse(format!(
                "line {}: {} expects 1 probability argument",
                rl.lineno, rl.name
            )));
        }
        let p = rl.args[0];
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(XtimError::StimParse(format!(
                "line {}: {} probability out of [0,1]",
                rl.lineno, rl.name
            )));
        }
        let mut term_map: Vec<(usize, u8)> = Vec::with_capacity(rl.targets.len());
        let mut seen = BTreeSet::new();
        for &tok in &rl.targets {
            if tok.len() < 2 {
                return Err(XtimError::StimParse(format!(
                    "line {}: {}: bad Pauli target '{tok}'",
                    rl.lineno, rl.name
                )));
            }
            let code = match tok.as_bytes()[0].to_ascii_uppercase() {
                b'X' => 1u8,
                b'Y' => 2u8,
                b'Z' => 3u8,
                _ => {
                    return Err(XtimError::StimParse(format!(
                        "line {}: {}: bad Pauli target '{tok}'",
                        rl.lineno, rl.name
                    )));
                }
            };
            let q = self.parse_qubit_tok(rl.lineno, rl.name, &tok[1..])?;
            if !seen.insert(q) {
                return Err(XtimError::StimParse(format!(
                    "line {}: {}: duplicate qubit {q}",
                    rl.lineno, rl.name
                )));
            }
            term_map.push((q, code));
        }

        if !is_else {
            let qubits: Vec<usize> = term_map.iter().map(|&(q, _)| q).collect();
            let corr: Vec<u8> = term_map.iter().map(|&(_, c)| c).collect();
            let idx = self.out.circuit.stream.len();
            self.out.circuit.stream.push(InstrKind::noise(NoiseInstr {
                channel: NoiseChannel::Correlated,
                qubits,
                probs: vec![p],
                corr,
                origin: InstrOrigin::None,
                origin_index: -1,
            }));
            self.corr_open = Some(idx);
            return Ok(());
        }

        let Some(open_idx) = self.corr_open else {
            return Err(XtimError::StimParse(format!(
                "line {}: ELSE_CORRELATED_ERROR without preceding CORRELATED_ERROR",
                rl.lineno
            )));
        };
        if let InstrKind::Noise(ref mut nd) = self.out.circuit.stream[open_idx] {
            let qubits = &mut nd.qubits;
            let probs = &mut nd.probs;
            let corr = &mut nd.corr;
            let old_n = qubits.len();
            let old_t = probs.len();
            let mut new_qs = Vec::new();
            for &(q, _) in &term_map {
                if !qubits.contains(&q) {
                    new_qs.push(q);
                }
            }
            if !new_qs.is_empty() {
                let new_n = old_n + new_qs.len();
                let mut resized = vec![0u8; old_t * new_n];
                for t in 0..old_t {
                    resized[t * new_n..t * new_n + old_n]
                        .copy_from_slice(&corr[t * old_n..(t + 1) * old_n]);
                }
                qubits.extend_from_slice(&new_qs);
                *corr = resized;
            }
            let n = qubits.len();
            let row_start = corr.len();
            corr.resize(row_start + n, 0u8);
            for &(q, c) in &term_map {
                let pos = qubits.iter().position(|&x| x == q).unwrap();
                corr[row_start + pos] = c;
            }
            probs.push(p);
        }
        Ok(())
    }

    fn emit_mpp_compiled(&mut self, flip_p: f64, prods: &[(Vec<PauliTerm>, bool)]) {
        let cy_word = lookup_desugar("CY").unwrap();
        for (terms, inverted) in prods {
            let a = self.anc_next;
            self.anc_next += 1;
            self.touch(a);
            let all_z = terms.iter().all(|t| t.basis == PauliBasis::Z);
            let read_basis = if all_z {
                for t in terms {
                    self.out.circuit.stream.push(InstrKind::gate2(GateKind::CX, t.qubit, a));
                }
                PauliBasis::Z
            } else {
                self.out.circuit.stream.push(InstrKind::gate1(GateKind::H, a));
                for t in terms {
                    match t.basis {
                        PauliBasis::X => {
                            self.out.circuit.stream.push(InstrKind::gate2(GateKind::CX, a, t.qubit));
                        }
                        PauliBasis::Z => {
                            self.out.circuit.stream.push(InstrKind::gate2(GateKind::CZ, a, t.qubit));
                        }
                        PauliBasis::Y => {
                            let grp = [a, t.qubit];
                            for step in cy_word.word {
                                if step.t1 < 0 {
                                    self.out
                                        .circuit
                                        .stream
                                        .push(InstrKind::gate1(step.kind, grp[step.t0]));
                                } else {
                                    self.out.circuit.stream.push(InstrKind::gate2(
                                        step.kind,
                                        grp[step.t0],
                                        grp[step.t1 as usize],
                                    ));
                                }
                            }
                        }
                    }
                }
                PauliBasis::X
            };
            self.out.circuit.stream.push(InstrKind::Measure {
                basis: read_basis,
                qubit: a as u32,
                invert: *inverted,
                readout_flip_p: flip_p,
            });
            self.meas_count += 1;
        }
    }

    fn emit_expectation(&mut self, rl: &RawLine<'_>) -> Result<()> {
        if rl.args.len() != 1 || rl.args[0].fract() != 0.0 || !rl.args[0].is_finite() {
            return Err(XtimError::StimParse(format!(
                "line {}: PAULI_EXPECTATION: needs one integer label argument",
                rl.lineno
            )));
        }
        let label = rl.args[0] as i32;
        if self.out.expectation_labels.contains(&label) {
            return Err(XtimError::StimParse(format!(
                "line {}: PAULI_EXPECTATION: duplicate label {label}",
                rl.lineno
            )));
        }
        if rl.targets.is_empty() {
            return Err(XtimError::StimParse(format!(
                "line {}: PAULI_EXPECTATION: missing *-joined Pauli product",
                rl.lineno
            )));
        }
        let mut terms: Vec<PauliTerm> = Vec::new();
        for piece in rl.targets[0].split('*') {
            if piece.len() < 2 {
                return Err(XtimError::StimParse(format!(
                    "line {}: PAULI_EXPECTATION: bad term '{piece}'",
                    rl.lineno
                )));
            }
            let basis = match piece.as_bytes()[0].to_ascii_uppercase() {
                b'X' => PauliBasis::X,
                b'Y' => PauliBasis::Y,
                b'Z' => PauliBasis::Z,
                _ => {
                    return Err(XtimError::StimParse(format!(
                        "line {}: PAULI_EXPECTATION: bad term '{piece}'",
                        rl.lineno
                    )));
                }
            };
            let q: usize = piece[1..].parse().map_err(|_| {
                XtimError::StimParse(format!(
                    "line {}: PAULI_EXPECTATION: bad term '{piece}'",
                    rl.lineno
                ))
            })?;
            if q > MAX_QUBIT_INDEX {
                return Err(XtimError::StimParse(format!(
                    "line {}: qubit index too large (cap {MAX_QUBIT_INDEX})",
                    rl.lineno
                )));
            }
            if terms.iter().any(|t| t.qubit == q) {
                return Err(XtimError::StimParse(format!(
                    "line {}: PAULI_EXPECTATION: duplicate qubit in product",
                    rl.lineno
                )));
            }
            self.touch_user(rl.lineno, q)?;
            terms.push(PauliTerm { qubit: q, basis });
        }
        if terms.is_empty() {
            return Err(XtimError::StimParse(format!(
                "line {}: PAULI_EXPECTATION: empty product",
                rl.lineno
            )));
        }
        let mut frame = Vec::with_capacity(rl.targets.len().saturating_sub(1));
        for &tok in &rl.targets[1..] {
            let k = self.parse_rec_tok(rl.lineno, "PAULI_EXPECTATION", tok)?;
            frame.push((self.meas_count - k) as i32);
        }
        self.out.expectation_labels.push(label);
        self.out
            .circuit
            .stream
            .push(InstrKind::observable(terms, frame));
        Ok(())
    }

    fn dispatch_dynamic(&mut self, rl: &RawLine<'_>) -> Result<()> {
        let mut nm_buf = [0u8; 32];
        let nm_owned;
        let nm: &str = if let Some(len) = upper_stack(rl.name, &mut nm_buf) {
            unsafe { std::str::from_utf8_unchecked(&nm_buf[..len]) }
        } else {
            nm_owned = rl.name.to_ascii_uppercase();
            nm_owned.as_str()
        };
        if nm == "CORRELATED_ERROR" || nm == "E" {
            return self.emit_correlated(rl, false);
        }
        if nm == "ELSE_CORRELATED_ERROR" {
            return self.emit_correlated(rl, true);
        }
        self.corr_open = None;
        match nm {
            "PAULI_EXPECTATION" => self.emit_expectation(rl),
            "INPUT_QUBITS" | "INPUT_BITS" => {
                if !rl.args.is_empty() {
                    return Err(XtimError::StimParse(format!(
                        "line {}: {nm} takes no () arguments",
                        rl.lineno
                    )));
                }
                let &port_nm = rl.targets.first().ok_or_else(|| {
                    XtimError::StimParse(format!("line {}: {nm}: missing input name", rl.lineno))
                })?;
                if port_nm.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(XtimError::StimParse(format!(
                        "line {}: {nm}: first target must be port name, got '{port_nm}'",
                        rl.lineno
                    )));
                }
                if self.out.circuit.inputs.iter().any(|p| p.name == port_nm) {
                    return Err(XtimError::StimParse(format!(
                        "line {}: duplicate input name '{port_nm}'",
                        rl.lineno
                    )));
                }
                if nm == "INPUT_QUBITS" {
                    let mut qs = Vec::new();
                    for &t in &rl.targets[1..] {
                        qs.push(self.parse_qubit_tok(rl.lineno, nm, t)?);
                    }
                    self.out.circuit.inputs.push(InputPort {
                        is_bits: false,
                        name: port_nm.to_string(),
                        width: 0,
                        qubits: qs,
                    });
                } else {
                    let &w_tok = rl.targets.get(1).ok_or_else(|| {
                        XtimError::StimParse(format!("line {}: INPUT_BITS: missing width", rl.lineno))
                    })?;
                    let w: usize = w_tok.parse().map_err(|_| {
                        XtimError::StimParse(format!(
                            "line {}: INPUT_BITS: invalid width '{w_tok}'",
                            rl.lineno
                        ))
                    })?;
                    if w == 0 || w > (1 << 20) {
                        return Err(XtimError::StimParse(format!(
                            "line {}: INPUT_BITS: width {w} out of range (1..={})",
                            rl.lineno,
                            1usize << 20
                        )));
                    }
                    self.out.circuit.inputs.push(InputPort {
                        is_bits: true,
                        name: port_nm.to_string(),
                        width: w,
                        qubits: Vec::new(),
                    });
                }
                Ok(())
            }
            "OUTPUT_QUBITS" => {
                if !rl.args.is_empty() {
                    return Err(XtimError::StimParse(format!(
                        "line {}: OUTPUT_QUBITS takes no () arguments",
                        rl.lineno
                    )));
                }
                let &port_nm = rl.targets.first().ok_or_else(|| {
                    XtimError::StimParse(format!("line {}: OUTPUT_QUBITS: missing name", rl.lineno))
                })?;
                if port_nm.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(XtimError::StimParse(format!(
                        "line {}: OUTPUT_QUBITS: first target must be port name, got '{port_nm}'",
                        rl.lineno
                    )));
                }
                if self.out.circuit.outputs.iter().any(|p| p.name == port_nm) {
                    return Err(XtimError::StimParse(format!(
                        "line {}: duplicate output name '{port_nm}'",
                        rl.lineno
                    )));
                }
                let mut qs = Vec::new();
                for &t in &rl.targets[1..] {
                    qs.push(self.parse_qubit_tok(rl.lineno, "OUTPUT_QUBITS", t)?);
                }
                self.out.circuit.outputs.push(OutputPort {
                    name: port_nm.to_string(),
                    qubits: qs,
                });
                Ok(())
            }
            _ => unreachable!("unexpected dynamic instruction '{nm}'"),
        }
    }

    fn walk(&mut self, nodes: &[CompiledNode<'_>]) -> Result<()> {
        for nd in nodes {
            match nd {
                CompiledNode::Repeat {
                    lineno,
                    count,
                    children,
                } => {
                    self.corr_open = None;
                    for _ in 0..*count {
                        self.corr_open = None;
                        self.processed += 1;
                        if self.processed > MAX_EMITTED_INSTRS {
                            return Err(XtimError::Capacity(format!(
                                "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                            )));
                        }
                        self.walk(children)?;
                    }
                    self.corr_open = None;
                }
                CompiledNode::If {
                    lineno,
                    name,
                    bit,
                    value,
                    children,
                } => {
                    self.corr_open = None;
                    let port = self
                        .out
                        .circuit
                        .inputs
                        .iter()
                        .position(|p| p.is_bits && p.name == *name)
                        .ok_or_else(|| {
                            XtimError::StimParse(format!(
                                "line {lineno}: IF: unknown decision port '{name}'"
                            ))
                        })?;
                    if *bit >= self.out.circuit.inputs[port].width {
                        return Err(XtimError::StimParse(format!(
                            "line {lineno}: IF: bit index out of range"
                        )));
                    }
                    self.if_guards.push(IfGuard {
                        cond_port: port,
                        cond_bit: *bit,
                        cond_value: *value,
                    });
                    self.out.circuit.stream.push(InstrKind::IfBegin {
                        cond_port: port as u32,
                        cond_bit: *bit as u32,
                        cond_value: *value,
                    });
                    self.note_source(*lineno);
                    self.walk(children)?;
                    self.out.circuit.stream.push(InstrKind::IfEnd);
                    self.note_source(*lineno);
                    self.if_guards.pop();
                    self.corr_open = None;
                    self.processed += 1;
                }
                CompiledNode::Static {
                    lineno,
                    max_q,
                    meas_inc,
                    instrs,
                } => {
                    self.corr_open = None;
                    if *max_q > self.max_qubit {
                        self.max_qubit = *max_q;
                    }
                    self.out.circuit.stream.extend(instrs.iter().cloned());
                    self.meas_count += *meas_inc;
                    self.note_source(*lineno);
                    self.processed += 1;
                    if self.out.circuit.stream.len() > MAX_EMITTED_INSTRS
                        || self.processed > MAX_EMITTED_INSTRS
                    {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::StaticNoise {
                    lineno,
                    max_q,
                    noise,
                } => {
                    self.corr_open = None;
                    if *max_q > self.max_qubit {
                        self.max_qubit = *max_q;
                    }
                    self.out
                        .circuit
                        .stream
                        .push(InstrKind::noise(noise.clone()));
                    self.note_source(*lineno);
                    self.processed += noise.qubits.len().max(noise.corr.len()).max(1);
                    if self.out.circuit.stream.len() > MAX_EMITTED_INSTRS
                        || self.processed > MAX_EMITTED_INSTRS
                    {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::StaticFeedback {
                    lineno,
                    nm,
                    max_q,
                    max_rec_k,
                    instrs,
                } => {
                    self.corr_open = None;
                    if *max_rec_k > self.meas_count {
                        return Err(XtimError::StimParse(format!(
                            "line {lineno}: {nm}: rec[-{max_rec_k}] refers before first measurement (only {} so far)",
                            self.meas_count
                        )));
                    }
                    if *max_q > self.max_qubit {
                        self.max_qubit = *max_q;
                    }
                    self.out.circuit.stream.extend(instrs.iter().cloned());
                    self.note_source(*lineno);
                    self.processed += 1;
                    if self.out.circuit.stream.len() > MAX_EMITTED_INSTRS
                        || self.processed > MAX_EMITTED_INSTRS
                    {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::Mpp {
                    lineno,
                    max_q,
                    flip_p,
                    prods,
                } => {
                    self.corr_open = None;
                    if *max_q > self.max_qubit {
                        self.max_qubit = *max_q;
                    }
                    self.emit_mpp_compiled(*flip_p, prods);
                    self.note_source(*lineno);
                    self.processed += 1;
                    if self.out.circuit.stream.len() > MAX_EMITTED_INSTRS
                        || self.processed > MAX_EMITTED_INSTRS
                    {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::Mpad { lineno, bits } => {
                    self.corr_open = None;
                    for &v in bits {
                        let a = self.anc_next;
                        self.anc_next += 1;
                        self.touch(a);
                        self.out.circuit.stream.push(InstrKind::Measure {
                            basis: PauliBasis::Z,
                            qubit: a as u32,
                            invert: v,
                            readout_flip_p: 0.0,
                        });
                        self.meas_count += 1;
                    }
                    self.note_source(*lineno);
                    self.processed += 1;
                    if self.out.circuit.stream.len() > MAX_EMITTED_INSTRS
                        || self.processed > MAX_EMITTED_INSTRS
                    {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::Detector {
                    lineno,
                    rec_ks,
                    args,
                } => {
                    self.corr_open = None;
                    let mut recs = Vec::with_capacity(rec_ks.len());
                    for &k in rec_ks {
                        if k > self.meas_count {
                            return Err(XtimError::StimParse(format!(
                                "line {lineno}: DETECTOR: rec[-{k}] refers before first measurement (only {} so far)",
                                self.meas_count
                            )));
                        }
                        recs.push((self.meas_count - k) as i32);
                    }
                    self.out.detectors.push(recs);
                    self.out.detector_coords.push(self.shifted(args));
                    self.out.detector_if_guards.push(self.if_guards.clone());
                    self.note_source(*lineno);
                    self.processed += rec_ks.len().max(1);
                    if self.processed > MAX_EMITTED_INSTRS {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::ObservableInclude { lineno, id, rec_ks } => {
                    self.corr_open = None;
                    let entry = self.out.observables.entry(*id).or_default();
                    entry.reserve(rec_ks.len());
                    let mut stmt_recs = Vec::with_capacity(rec_ks.len());
                    for &k in rec_ks {
                        if k > self.meas_count {
                            return Err(XtimError::StimParse(format!(
                                "line {lineno}: OBSERVABLE_INCLUDE: rec[-{k}] refers before first measurement (only {} so far)",
                                self.meas_count
                            )));
                        }
                        let r = (self.meas_count - k) as i32;
                        entry.push(r);
                        stmt_recs.push(r);
                    }
                    self.out
                        .observable_includes
                        .push((*id, stmt_recs, self.if_guards.clone()));
                    self.note_source(*lineno);
                    self.processed += rec_ks.len().max(1);
                    if self.processed > MAX_EMITTED_INSTRS {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::Decision { lineno, id, rec_ks } => {
                    self.corr_open = None;
                    let mut recs = Vec::with_capacity(rec_ks.len());
                    for &k in rec_ks {
                        if k > self.meas_count {
                            return Err(XtimError::StimParse(format!(
                                "line {lineno}: DECISION: rec[-{k}] refers before first measurement (only {} so far)",
                                self.meas_count
                            )));
                        }
                        recs.push((self.meas_count - k) as i32);
                    }
                    self.out.decisions.push((*id, recs));
                    self.out.decision_if_guards.push(self.if_guards.clone());
                    self.note_source(*lineno);
                    self.processed += rec_ks.len().max(1);
                    if self.processed > MAX_EMITTED_INSTRS {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::ShiftCoords { lineno, args } => {
                    self.corr_open = None;
                    if self.coord_shift.len() < args.len() {
                        self.coord_shift.resize(args.len(), 0.0);
                    }
                    for (i, &v) in args.iter().enumerate() {
                        let sum = self.coord_shift[i] + v;
                        if !sum.is_finite() {
                            return Err(XtimError::StimParse(format!(
                                "line {lineno}: SHIFT_COORDS overflow to non-finite coordinate"
                            )));
                        }
                        self.coord_shift[i] = sum;
                    }
                    self.note_source(*lineno);
                    self.processed += 1;
                    if self.processed > MAX_EMITTED_INSTRS {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::QubitCoords {
                    lineno,
                    qubit,
                    args,
                } => {
                    self.corr_open = None;
                    self.touch(*qubit);
                    let c = self.shifted(args);
                    self.out.qubit_coords.insert(*qubit, c);
                    self.note_source(*lineno);
                    self.processed += 1;
                    if self.processed > MAX_EMITTED_INSTRS {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::Noop { lineno, max_q } => {
                    self.corr_open = None;
                    if *max_q > self.max_qubit {
                        self.max_qubit = *max_q;
                    }
                    self.note_source(*lineno);
                    self.processed += 1;
                    if self.processed > MAX_EMITTED_INSTRS {
                        return Err(XtimError::Capacity(format!(
                            "line {lineno}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})"
                        )));
                    }
                }
                CompiledNode::Dynamic(rl) => {
                    self.dispatch_dynamic(rl)?;
                    self.note_source(rl.lineno);
                    self.processed += 1;
                    if self.out.circuit.stream.len() > MAX_EMITTED_INSTRS
                        || self.processed > MAX_EMITTED_INSTRS
                    {
                        return Err(XtimError::Capacity(format!(
                            "line {}: circuit too large after REPEAT unrolling (cap {MAX_EMITTED_INSTRS})",
                            rl.lineno
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    fn verify_output_qubits(&self) -> Result<()> {
        if self.out.circuit.outputs.is_empty() {
            return Ok(());
        }
        let mut measured = BTreeSet::new();
        for ins in &self.out.circuit.stream {
            if let InstrKind::Measure { qubit, .. } = ins {
                measured.insert(*qubit as usize);
            }
        }
        for port in &self.out.circuit.outputs {
            for &q in &port.qubits {
                if measured.contains(&q) {
                    return Err(XtimError::StimParse(format!(
                        "OUTPUT_QUBITS '{}': qubit {q} is measured in the circuit",
                        port.name
                    )));
                }
            }
        }
        Ok(())
    }
}

pub fn parse_stim_circuit(text: &str) -> Result<ParsedStim> {
    let lines = split_lines(text);
    let mut idx = 0usize;
    let tree = build_tree(&lines, &mut idx, false, 0)?;
    let anc_base = scan_max_qubit(&tree).map_or(0, |m| m + 1);
    let compiled = compile_nodes(tree, anc_base)?;
    let est = estimate_stream_len(&compiled);
    let mut em = Emitter::new(anc_base, est);
    em.walk(&compiled)?;
    em.verify_output_qubits()?;
    em.out.circuit.n = if em.max_qubit < 0 {
        0
    } else {
        (em.max_qubit + 1) as usize
    };
    Ok(em.out)
}

// ============================================================================
// Classical feedback coherentization (`coherentize_all = true`)
// ============================================================================

#[derive(Clone, Copy)]
struct FeedbackSource {
    resolved: bool,
    measure_stream_index: usize,
    control_qubit: usize,
    basis: PauliBasis,
    invert: bool,
    readout_flip_p: f64,
    idle: bool,
}

fn resolve_all_feedback_sources(user: &Circuit) -> Vec<FeedbackSource> {
    let mut out = Vec::new();
    let mut meas_stream: Vec<usize> = Vec::new();
    let mut last_touch: Vec<isize> = vec![-1; user.n];
    let touch_one = |lt: &mut Vec<isize>, q: usize, i: usize| {
        if q >= lt.len() {
            lt.resize(q + 1, -1);
        }
        lt[q] = i as isize;
    };
    for (i, ins) in user.stream.iter().enumerate() {
        match ins {
            InstrKind::ControlledPauli {
                target,
                control_rec_offset,
                ..
            } => {
                let cro = *control_rec_offset as usize;
                let mut src = FeedbackSource {
                    resolved: false,
                    measure_stream_index: 0,
                    control_qubit: 0,
                    basis: PauliBasis::Z,
                    invert: false,
                    readout_flip_p: 0.0,
                    idle: false,
                };
                if cro >= 1 && cro <= meas_stream.len() {
                    let record_idx = meas_stream.len() - cro;
                    let mi = meas_stream[record_idx];
                    if let InstrKind::Measure {
                        basis,
                        qubit,
                        invert,
                        readout_flip_p,
                    } = user.stream[mi]
                    {
                        let qu = qubit as usize;
                        src.resolved = true;
                        src.measure_stream_index = mi;
                        src.control_qubit = qu;
                        src.basis = basis;
                        src.invert = invert;
                        src.readout_flip_p = readout_flip_p;
                        src.idle = !(qu < last_touch.len() && last_touch[qu] > mi as isize);
                    }
                }
                out.push(src);
                touch_one(&mut last_touch, *target as usize, i);
            }
            InstrKind::Gate { targets, arity, .. } => {
                for &q in &targets[..*arity as usize] {
                    touch_one(&mut last_touch, q as usize, i);
                }
            }
            InstrKind::Measure { qubit, .. } => {
                touch_one(&mut last_touch, *qubit as usize, i);
                meas_stream.push(i);
            }
            InstrKind::Reset { qubit } => touch_one(&mut last_touch, *qubit, i),
            InstrKind::Noise(nd) => {
                for &q in &nd.qubits {
                    touch_one(&mut last_touch, q, i);
                }
            }
            _ => {}
        }
    }
    out
}

/// Single O(L + n) backward liveness pass computing for every `Measure` instruction at stream index `i`
/// whether its control qubit is observed by any later `Observable`, `Gate`, `Measure`, `ControlledPauli`
/// target, or `outputs` port before being reset.
fn observed_after_measures(c: &Circuit) -> Vec<bool> {
    let mut obs = vec![false; c.stream.len()];
    let mut live = vec![false; c.n];
    for port in &c.outputs {
        for &q in &port.qubits {
            if q < live.len() {
                live[q] = true;
            }
        }
    }
    for (i, ins) in c.stream.iter().enumerate().rev() {
        match ins {
            InstrKind::Reset { qubit } => {
                if *qubit < live.len() {
                    live[*qubit] = false;
                }
            }
            InstrKind::Measure { qubit, .. } => {
                let qu = *qubit as usize;
                if qu < live.len() {
                    obs[i] = live[qu];
                    live[qu] = true;
                }
            }
            InstrKind::Gate { targets, arity, .. } => {
                for &q in &targets[..*arity as usize] {
                    let qu = q as usize;
                    if qu < live.len() {
                        live[qu] = true;
                    }
                }
            }
            InstrKind::Observable(ob) => {
                for t in &ob.terms {
                    if t.qubit < live.len() {
                        live[t.qubit] = true;
                    }
                }
            }
            InstrKind::ControlledPauli { target, .. } => {
                let qu = *target as usize;
                if qu < live.len() {
                    live[qu] = true;
                }
            }
            InstrKind::Noise(_) | InstrKind::IfBegin { .. } | InstrKind::IfEnd => {}
        }
    }
    obs
}

fn emit_coherent_feedback(
    out: &mut Vec<InstrKind>,
    a: usize,
    b: PauliBasis,
    q: usize,
    p: PauliBasis,
    invert: bool,
) -> Result<()> {
    if a == q {
        return Err(XtimError::Internal(
            "emit_coherent_feedback: control wire equals target wire".into(),
        ));
    }
    push_rotate_to_z(out, b, a);
    match p {
        PauliBasis::X => out.push(InstrKind::gate2(GateKind::CX, a, q)),
        PauliBasis::Z => out.push(InstrKind::gate2(GateKind::CZ, a, q)),
        PauliBasis::Y => {
            out.push(InstrKind::gate1(GateKind::Sdg, q));
            out.push(InstrKind::gate2(GateKind::CX, a, q));
            out.push(InstrKind::gate1(GateKind::S, q));
        }
    }
    push_rotate_from_z(out, b, a);
    if invert {
        let pg = match p {
            PauliBasis::X => GateKind::X,
            PauliBasis::Y => GateKind::Y,
            PauliBasis::Z => GateKind::Z,
        };
        out.push(InstrKind::gate1(pg, q));
    }
    Ok(())
}

/// Zero-clone borrowing variant of [`coherentize_feedback_all`]: borrows `user` directly when no
/// classical feedback exists.
pub(crate) fn coherentize_feedback_cow<'a>(user: &'a Circuit) -> Result<Cow<'a, Circuit>> {
    if !user.has_feedback() {
        return Ok(Cow::Borrowed(user));
    }
    Ok(Cow::Owned(coherentize_feedback_all(user)?))
}

/// Coherentizes EVERY `ControlledPauli` instruction into pure Clifford gates (copy ancillas for
/// reused/self-target/undone controls, readout-flip folding with held flip ancilla when observed).
pub fn coherentize_feedback_all(user: &Circuit) -> Result<Circuit> {
    if !user.has_feedback() {
        return Ok(user.clone());
    }
    struct CpPlan {
        cp_index: usize,
        src: FeedbackSource,
        needs_copy: bool,
        copy_anc: Option<usize>,
    }

    let all_src = resolve_all_feedback_sources(user);
    let has_noisy_fb = all_src
        .iter()
        .any(|s| s.resolved && s.readout_flip_p > 0.0);
    let obs_after = if has_noisy_fb {
        observed_after_measures(user)
    } else {
        Vec::new()
    };

    let mut plans: Vec<CpPlan> = Vec::with_capacity(all_src.len());
    let mut noisy_meas: BTreeSet<usize> = BTreeSet::new();
    let mut undo_meas: BTreeSet<usize> = BTreeSet::new();

    let mut cp_ord = 0usize;
    for (i, ins) in user.stream.iter().enumerate() {
        let InstrKind::ControlledPauli { target, .. } = ins else {
            continue;
        };
        let src = all_src[cp_ord];
        cp_ord += 1;
        if !src.resolved {
            return Err(XtimError::compile(
                "unresolved feedback control record (acausal or out-of-range rec[-k])",
            ));
        }
        let undone = src.readout_flip_p > 0.0 && obs_after[src.measure_stream_index];
        let self_target = (*target as usize) == src.control_qubit;
        let needs_copy = !src.idle || undone || self_target;
        if src.readout_flip_p > 0.0 {
            noisy_meas.insert(src.measure_stream_index);
            if undone {
                undo_meas.insert(src.measure_stream_index);
            }
        }
        plans.push(CpPlan {
            cp_index: i,
            src,
            needs_copy,
            copy_anc: None,
        });
    }

    let mut next_anc = user.n;
    let mut mi_anc: MixHashMap<usize, usize> = MixHashMap::default();
    for pl in &mut plans {
        if !pl.needs_copy {
            continue;
        }
        let anc = *mi_anc
            .entry(pl.src.measure_stream_index)
            .or_insert_with(|| {
                let a = next_anc;
                next_anc += 1;
                a
            });
        pl.copy_anc = Some(anc);
    }
    let mut mi_flip_anc: MixHashMap<usize, usize> = MixHashMap::default();
    for &mi in &undo_meas {
        mi_flip_anc.insert(mi, next_anc);
        next_anc += 1;
    }

    let mut by_cp: MixHashMap<usize, usize> =
        MixHashMap::with_capacity_and_hasher(plans.len(), Default::default());
    for (idx, pl) in plans.iter().enumerate() {
        by_cp.insert(pl.cp_index, idx);
    }

    let mut out = Circuit {
        n: next_anc,
        stream: Vec::with_capacity(user.stream.len() + plans.len() * 4),
        inputs: user.inputs.clone(),
        outputs: user.outputs.clone(),
    };

    let mut record = -1i32;
    for (i, ins) in user.stream.iter().enumerate() {
        match ins {
            InstrKind::Measure {
                basis,
                qubit,
                invert,
                readout_flip_p,
            } => {
                record += 1;
                let ctrl = *qubit as usize;
                let noisy = noisy_meas.contains(&i);
                let copy_anc = mi_anc.get(&i).copied();
                let flip_anc = mi_flip_anc.get(&i).copied();

                if noisy {
                    if let Some(fa) = flip_anc {
                        out.stream.push(InstrKind::noise(NoiseInstr {
                            channel: NoiseChannel::XError,
                            qubits: vec![fa],
                            probs: vec![*readout_flip_p],
                            corr: Vec::new(),
                            origin: InstrOrigin::ReadoutFold,
                            origin_index: record,
                        }));
                        let g = if *basis == PauliBasis::X {
                            GateKind::CZ
                        } else {
                            GateKind::CX
                        };
                        out.stream.push(InstrKind::gate2(g, fa, ctrl));
                    } else {
                        let ch = if *basis == PauliBasis::X {
                            NoiseChannel::ZError
                        } else {
                            NoiseChannel::XError
                        };
                        out.stream.push(InstrKind::noise(NoiseInstr {
                            channel: ch,
                            qubits: vec![ctrl],
                            probs: vec![*readout_flip_p],
                            corr: Vec::new(),
                            origin: InstrOrigin::ReadoutFold,
                            origin_index: record,
                        }));
                    }
                }

                if let Some(anc) = copy_anc {
                    match basis {
                        PauliBasis::Z => out.stream.push(InstrKind::gate2(GateKind::CX, ctrl, anc)),
                        PauliBasis::X => {
                            out.stream.push(InstrKind::gate1(GateKind::H, anc));
                            out.stream.push(InstrKind::gate2(GateKind::CX, anc, ctrl));
                        }
                        PauliBasis::Y => {
                            push_rotate_to_z(&mut out.stream, PauliBasis::Y, ctrl);
                            out.stream.push(InstrKind::gate2(GateKind::CX, ctrl, anc));
                            push_rotate_from_z(&mut out.stream, PauliBasis::Y, ctrl);
                        }
                    }
                }

                out.stream.push(InstrKind::Measure {
                    basis: *basis,
                    qubit: *qubit,
                    invert: *invert,
                    readout_flip_p: if noisy { 0.0 } else { *readout_flip_p },
                });

                if let Some(fa) = flip_anc {
                    let g = if *basis == PauliBasis::X {
                        GateKind::CZ
                    } else {
                        GateKind::CX
                    };
                    out.stream.push(InstrKind::gate2(g, fa, ctrl));
                }
            }
            InstrKind::ControlledPauli { basis, target, .. } => {
                let pl = &plans[by_cp[&i]];
                if pl.needs_copy {
                    let anc = pl.copy_anc.unwrap();
                    let anc_read = if pl.src.basis == PauliBasis::X {
                        PauliBasis::X
                    } else {
                        PauliBasis::Z
                    };
                    emit_coherent_feedback(
                        &mut out.stream,
                        anc,
                        anc_read,
                        *target as usize,
                        *basis,
                        pl.src.invert,
                    )?;
                } else {
                    emit_coherent_feedback(
                        &mut out.stream,
                        pl.src.control_qubit,
                        pl.src.basis,
                        *target as usize,
                        *basis,
                        pl.src.invert,
                    )?;
                }
            }
            other => out.stream.push(other.clone()),
        }
    }

    Ok(out)
}

// ============================================================================
// Measurement deferral (`deferral.cpp` — O(L + n) backward liveness)
// ============================================================================

fn abandoned_measurements(c: &Circuit) -> Vec<bool> {
    let mut is_abandoned = vec![false; c.stream.len()];
    let mut live = vec![false; c.n];
    for port in &c.outputs {
        for &q in &port.qubits {
            if q < live.len() {
                live[q] = true;
            }
        }
    }
    for (i, ins) in c.stream.iter().enumerate().rev() {
        match ins {
            InstrKind::Reset { qubit } => {
                if *qubit < live.len() {
                    live[*qubit] = false;
                }
            }
            InstrKind::Measure { qubit, .. } => {
                let qu = *qubit as usize;
                if qu < live.len() {
                    is_abandoned[i] = !live[qu];
                    live[qu] = true;
                }
            }
            InstrKind::Gate { targets, arity, .. } => {
                for &q in &targets[..*arity as usize] {
                    let qu = q as usize;
                    if qu < live.len() {
                        live[qu] = true;
                    }
                }
            }
            InstrKind::Observable(ob) => {
                for t in &ob.terms {
                    if t.qubit < live.len() {
                        live[t.qubit] = true;
                    }
                }
            }
            InstrKind::Noise(_)
            | InstrKind::ControlledPauli { .. }
            | InstrKind::IfBegin { .. }
            | InstrKind::IfEnd => {}
        }
    }
    is_abandoned
}

/// Defers all mid-circuit measurements and resets to terminal reads, also returning the
/// final deferred wire index for each original circuit qubit `0..c.n`.
pub fn defer_measurements_with_map(c: &Circuit) -> Result<(Circuit, Vec<usize>)> {
    if c.has_feedback() {
        return Err(XtimError::Internal(
            "defer_measurements: feedback must be coherentized before deferral".into(),
        ));
    }
    if c.has_branches() {
        return Err(XtimError::compile(
            "IF blocks (DECISION-conditioned branches) are outside the xdem format (refusing)",
        ));
    }
    let abandoned = abandoned_measurements(c);
    let mut cur_wire: Vec<usize> = (0..c.n).collect();
    let mut used = vec![false; c.n];
    let mut needs_fresh = vec![false; c.n];
    let mut next_wire = c.n;

    let get_wire = |q: usize,
                        cur_wire: &mut [usize],
                        used: &mut [bool],
                        needs_fresh: &mut [bool],
                        next_wire: &mut usize|
     -> usize {
        if needs_fresh[q] {
            cur_wire[q] = *next_wire;
            *next_wire += 1;
            needs_fresh[q] = false;
        }
        used[q] = true;
        cur_wire[q]
    };

    let mut stream = Vec::with_capacity(c.stream.len());
    let mut terminal_reads: Vec<(PauliBasis, usize)> = Vec::new();

    for (i, ins) in c.stream.iter().enumerate() {
        match ins {
            InstrKind::Gate {
                gate,
                targets,
                arity,
            } => {
                let mut mapped = [0u32; 3];
                for j in 0..(*arity as usize) {
                    mapped[j] = get_wire(
                        targets[j] as usize,
                        &mut cur_wire,
                        &mut used,
                        &mut needs_fresh,
                        &mut next_wire,
                    ) as u32;
                }
                stream.push(InstrKind::Gate {
                    gate: *gate,
                    targets: mapped,
                    arity: *arity,
                });
            }
            InstrKind::Noise(nd) => {
                let mapped: Vec<usize> = nd
                    .qubits
                    .iter()
                    .map(|&q| get_wire(q, &mut cur_wire, &mut used, &mut needs_fresh, &mut next_wire))
                    .collect();
                stream.push(InstrKind::noise(NoiseInstr {
                    channel: nd.channel,
                    qubits: mapped,
                    probs: nd.probs.clone(),
                    corr: nd.corr.clone(),
                    origin: nd.origin,
                    origin_index: nd.origin_index,
                }));
            }
            InstrKind::Reset { qubit } => {
                if used[*qubit] {
                    needs_fresh[*qubit] = true;
                }
            }
            InstrKind::Measure { basis, qubit, .. } => {
                let qu = *qubit as usize;
                let w = get_wire(
                    qu,
                    &mut cur_wire,
                    &mut used,
                    &mut needs_fresh,
                    &mut next_wire,
                );
                if abandoned[i] {
                    // Wire is never read again before Reset or end: retire directly as terminal read.
                    terminal_reads.push((*basis, w));
                    needs_fresh[qu] = true;
                } else {
                    // Live wire: copy eigenvalue in `basis` onto a fresh Z-basis ancilla.
                    let anc = next_wire;
                    next_wire += 1;
                    push_rotate_to_z(&mut stream, *basis, w);
                    stream.push(InstrKind::gate2(GateKind::CX, w, anc));
                    push_rotate_from_z(&mut stream, *basis, w);
                    terminal_reads.push((PauliBasis::Z, anc));
                }
            }
            InstrKind::Observable(ob) => {
                let mapped: Vec<PauliTerm> = ob
                    .terms
                    .iter()
                    .map(|t| PauliTerm {
                        qubit: get_wire(
                            t.qubit,
                            &mut cur_wire,
                            &mut used,
                            &mut needs_fresh,
                            &mut next_wire,
                        ),
                        basis: t.basis,
                    })
                    .collect();
                stream.push(InstrKind::observable(mapped, ob.frame.clone()));
            }
            InstrKind::ControlledPauli { .. } | InstrKind::IfBegin { .. } | InstrKind::IfEnd => {
                unreachable!()
            }
        }
    }

    for (basis, w) in terminal_reads {
        stream.push(InstrKind::Measure {
            basis,
            qubit: w as u32,
            invert: false,
            readout_flip_p: 0.0,
        });
    }

    let outputs: Vec<OutputPort> = c
        .outputs
        .iter()
        .map(|p| OutputPort {
            name: p.name.clone(),
            qubits: p
                .qubits
                .iter()
                .map(|&q| get_wire(q, &mut cur_wire, &mut used, &mut needs_fresh, &mut next_wire))
                .collect(),
        })
        .collect();

    // Ensure any qubit that ended in Reset (`needs_fresh`) points to a clean |0> wire in `final_wire`.
    for q in 0..c.n {
        if needs_fresh[q] {
            cur_wire[q] = next_wire;
            next_wire += 1;
            needs_fresh[q] = false;
        }
    }

    Ok((
        Circuit {
            n: next_wire,
            stream,
            inputs: c.inputs.clone(),
            outputs,
        },
        cur_wire,
    ))
}

/// Defers all mid-circuit measurements and resets to terminal reads at the end of the circuit.
pub fn defer_measurements(c: &Circuit) -> Result<Circuit> {
    defer_measurements_with_map(c).map(|(circ, _)| circ)
}
