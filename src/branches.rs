//! IR-level `IF`-branch resolver and Stim-superset re-emitter:
//! - [`resolve_branches`]: inline/drop `IF [!]name[bit] { ... }` spans using a bit assignment.
//! - [`if_driving_bits`], [`if_driving_global_offsets`], [`bits_total_width`]: port/bit queries.
//! - [`emit_resolved_text`], [`resolve_branches_text`]: re-emit a branch-free Stim-superset text
//!   with exact `rec[-k]` remapping across measurement-bearing branches and loud refusal on
//!   references into dropped branches.
//! - [`detector_branch_spans`]: per-detector guard conditions as `(global_bit_offset, cond_value)`.

use std::collections::BTreeSet;
use std::fmt::Write;

use crate::error::{Result, XtimError};
use crate::pauli::PauliBasis;
use crate::stim::{
    parse_stim_circuit, pauli_code_basis, Circuit, GateKind, IfGuard, InputPort, InstrKind,
    NoiseChannel, ParsedStim,
};

/// Compute the global bit offset for each port in `inputs`.
/// `INPUT_BITS` ports advance the offset by `width`; `INPUT_QUBITS` ports contribute 0.
fn compute_port_offsets(inputs: &[InputPort]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(inputs.len());
    let mut offset = 0usize;
    for p in inputs {
        offsets.push(offset);
        if p.is_bits {
            offset += p.width;
        }
    }
    offsets
}

#[inline]
fn eval_if(
    cond_port: usize,
    cond_bit: usize,
    cond_value: bool,
    inputs: &[InputPort],
    port_offsets: &[usize],
    bit_values: &[u8],
) -> bool {
    if cond_port >= inputs.len() {
        return false;
    }
    let gb = port_offsets[cond_port] + cond_bit;
    let bv = bit_values.get(gb).copied().unwrap_or(0) != 0;
    bv == cond_value
}

#[inline]
fn guards_satisfied(
    guards: &[IfGuard],
    inputs: &[InputPort],
    port_offsets: &[usize],
    bit_values: &[u8],
) -> bool {
    guards
        .iter()
        .all(|g| eval_if(g.cond_port, g.cond_bit, g.cond_value, inputs, port_offsets, bit_values))
}

/// Resolve all `IF` spans in `c` using `bit_values` (indexed by global decision-bit offset).
///
/// The returned `Circuit` contains no `IfBegin`/`IfEnd` instructions, drops `INPUT_BITS` ports
/// while keeping `INPUT_QUBITS` and `OUTPUT_QUBITS` ports, and preserves `c.n`.
pub fn resolve_branches(c: &Circuit, bit_values: &[u8]) -> Circuit {
    let qubits_inputs: Vec<InputPort> = c
        .inputs
        .iter()
        .filter(|p| !p.is_bits)
        .cloned()
        .collect();

    if !c.has_branches() {
        return Circuit {
            n: c.n,
            stream: c.stream.clone(),
            inputs: qubits_inputs,
            outputs: c.outputs.clone(),
        };
    }

    let port_offsets = compute_port_offsets(&c.inputs);
    let mut stream = Vec::with_capacity(c.stream.len());
    let mut keep_stack: Vec<bool> = Vec::new();
    let mut keep = true;

    for ins in &c.stream {
        match *ins {
            InstrKind::IfBegin {
                cond_port,
                cond_bit,
                cond_value,
            } => {
                keep = keep
                    && eval_if(
                        cond_port as usize,
                        cond_bit as usize,
                        cond_value,
                        &c.inputs,
                        &port_offsets,
                        bit_values,
                    );
                keep_stack.push(keep);
            }
            InstrKind::IfEnd => {
                keep_stack.pop();
                keep = keep_stack.last().copied().unwrap_or(true);
            }
            _ => {
                if keep {
                    stream.push(ins.clone());
                }
            }
        }
    }

    Circuit {
        n: c.n,
        stream,
        inputs: qubits_inputs,
        outputs: c.outputs.clone(),
    }
}

/// Deduplicated `(port_idx, bit_idx)` pairs driving any `IF` condition in `c`, in first-seen order.
pub fn if_driving_bits(c: &Circuit) -> Vec<(usize, usize)> {
    let mut result = Vec::new();
    let mut seen = BTreeSet::new();
    for ins in &c.stream {
        if let InstrKind::IfBegin {
            cond_port,
            cond_bit,
            ..
        } = *ins
        {
            if seen.insert((cond_port as usize, cond_bit as usize)) {
                result.push((cond_port as usize, cond_bit as usize));
            }
        }
    }
    result
}

/// Deduplicated global bit offsets driving any `IF` condition in `c`, in first-seen order.
pub fn if_driving_global_offsets(c: &Circuit) -> Vec<usize> {
    let port_offsets = compute_port_offsets(&c.inputs);
    let total = bits_total_width(c);
    let mut result = Vec::new();
    let mut seen = vec![false; total];
    let mut seen_extra = BTreeSet::new();
    for ins in &c.stream {
        if let InstrKind::IfBegin {
            cond_port,
            cond_bit,
            ..
        } = *ins
        {
            let cp = cond_port as usize;
            let cb = cond_bit as usize;
            if cp < c.inputs.len() {
                let global = port_offsets[cp] + cb;
                let fresh = if global < total {
                    let s = &mut seen[global];
                    if *s {
                        false
                    } else {
                        *s = true;
                        true
                    }
                } else {
                    seen_extra.insert(global)
                };
                if fresh {
                    result.push(global);
                }
            }
        }
    }
    result
}

/// Total width of all `INPUT_BITS` ports in `c`.
pub fn bits_total_width(c: &Circuit) -> usize {
    c.inputs
        .iter()
        .filter(|p| p.is_bits)
        .map(|p| p.width)
        .sum()
}

/// Per-detector `IF` guard conditions as `(global_bit_offset, cond_value)` pairs (parallel to
/// `ps.detectors`). An empty inner vector means the detector is outside all `IF` blocks.
pub fn detector_branch_spans(ps: &ParsedStim) -> Vec<Vec<(usize, bool)>> {
    let port_offsets = compute_port_offsets(&ps.circuit.inputs);
    ps.detector_if_guards
        .iter()
        .map(|guards| {
            guards
                .iter()
                .map(|g| (port_offsets[g.cond_port] + g.cond_bit, g.cond_value))
                .collect()
        })
        .collect()
}

fn gate_name_for_emit(g: GateKind) -> &'static str {
    g.name()
}

fn noise_name_for_emit(ch: NoiseChannel) -> &'static str {
    match ch {
        NoiseChannel::Correlated => "E",
        _ => ch.name(),
    }
}

fn pauli_char_for_emit(b: PauliBasis) -> char {
    match b {
        PauliBasis::X => 'X',
        PauliBasis::Y => 'Y',
        PauliBasis::Z => 'Z',
    }
}

/// Re-emit a resolved circuit directly from `original` in a single pass with `bit_values`.
///
/// When `bit_values` is non-empty, handles measurement-bearing branches exactly:
/// - `DETECTOR` declarations inside dropped `IF` branches are omitted.
/// - `rec[-k]` references in live `ControlledPauli`, `PAULI_EXPECTATION`, `DETECTOR`,
///   `OBSERVABLE_INCLUDE`, and `DECISION` annotations are remapped to the resolved measurement
///   indices.
/// - Any live reference into a dropped branch returns an explicit error (loud refusal).
pub fn emit_resolved_text_from_parsed(
    original: &ParsedStim,
    bit_values: &[u8],
) -> Result<String> {
    emit_resolved_text_impl(&original.circuit.inputs, &original.circuit.outputs, original, bit_values)
}

/// Re-emit a resolved circuit as parseable Stim-superset text.
pub fn emit_resolved_text(
    resolved: &Circuit,
    original: &ParsedStim,
    bit_values: &[u8],
) -> Result<String> {
    emit_resolved_text_impl(&resolved.inputs, &resolved.outputs, original, bit_values)
}

fn emit_resolved_text_impl(
    inputs: &[InputPort],
    outputs: &[crate::stim::OutputPort],
    original: &ParsedStim,
    bit_values: &[u8],
) -> Result<String> {
    let est_cap = original.circuit.stream.len() * 16 + original.detectors.len() * 24 + 256;
    let mut out = String::with_capacity(est_cap);

    // 1. INPUT_QUBITS headers (INPUT_BITS ports were consumed).
    for p in inputs {
        if !p.is_bits {
            out.push_str("INPUT_QUBITS ");
            out.push_str(&p.name);
            for &q in &p.qubits {
                out.push(' ');
                crate::xdem::push_u32(&mut out, q as u32);
            }
            out.push('\n');
        }
    }

    // 1b. OUTPUT_QUBITS headers.
    for p in outputs {
        out.push_str("OUTPUT_QUBITS ");
        out.push_str(&p.name);
        for &q in &p.qubits {
            out.push(' ');
            crate::xdem::push_u32(&mut out, q as u32);
        }
        out.push('\n');
    }

    let total_bits = bits_total_width(&original.circuit);
    if bit_values.len() != total_bits {
        return Err(XtimError::InvalidArg(format!(
            "emit_resolved_text: expected {total_bits} INPUT_BITS value(s), got {}",
            bit_values.len()
        )));
    }
    let has_bits = total_bits > 0;
    let port_offsets = if has_bits {
        compute_port_offsets(&original.circuit.inputs)
    } else {
        Vec::new()
    };
    // Populated incrementally during the single stream walk (all rec[-k] references are strictly backward).
    let mut orig_to_res: Vec<Option<usize>> = if has_bits {
        Vec::with_capacity(original.circuit.stream.len() / 8 + 16)
    } else {
        Vec::new()
    };

    // 2. Single-pass walk of original stream with O(1) monotonic keep_stack.
    let mut meas_count = 0usize;
    let mut orig_meas_count = 0usize;
    let mut exp_idx = 0usize;
    let mut keep_stack: Vec<bool> = Vec::new();
    let mut keep = true;

    for ins in &original.circuit.stream {
        match ins {
            InstrKind::IfBegin {
                cond_port,
                cond_bit,
                cond_value,
            } => {
                if has_bits {
                    keep = keep
                        && eval_if(
                            *cond_port as usize,
                            *cond_bit as usize,
                            *cond_value,
                            &original.circuit.inputs,
                            &port_offsets,
                            bit_values,
                        );
                    keep_stack.push(keep);
                }
                continue;
            }
            InstrKind::IfEnd => {
                if has_bits {
                    keep_stack.pop();
                    keep = keep_stack.last().copied().unwrap_or(true);
                }
                continue;
            }
            _ => {}
        }

        match ins {
            InstrKind::Gate {
                gate,
                targets,
                arity,
            } => {
                if keep {
                    out.push_str(gate_name_for_emit(*gate));
                    for &t in &targets[..*arity as usize] {
                        out.push(' ');
                        crate::xdem::push_u32(&mut out, t);
                    }
                    out.push('\n');
                }
            }
            InstrKind::Measure {
                basis,
                qubit,
                invert,
                readout_flip_p,
            } => {
                if keep {
                    let nm = match basis {
                        PauliBasis::X => "MX",
                        PauliBasis::Y => "MY",
                        PauliBasis::Z => "M",
                    };
                    out.push_str(nm);
                    if *readout_flip_p > 0.0 {
                        let _ = write!(out, "({readout_flip_p})");
                    }
                    if *invert {
                        out.push_str(" !");
                    } else {
                        out.push(' ');
                    }
                    crate::xdem::push_u32(&mut out, *qubit as u32);
                    out.push('\n');
                    if has_bits {
                        orig_to_res.push(Some(meas_count));
                    }
                    meas_count += 1;
                } else if has_bits {
                    orig_to_res.push(None);
                }
                orig_meas_count += 1;
            }
            InstrKind::Reset { qubit } => {
                if keep {
                    out.push_str("R ");
                    crate::xdem::push_u32(&mut out, *qubit as u32);
                    out.push('\n');
                }
            }
            InstrKind::Noise(nd) => {
                let channel = &nd.channel;
                let qubits = &nd.qubits;
                let probs = &nd.probs;
                let corr = &nd.corr;
                if keep {
                    if *channel == NoiseChannel::Correlated {
                        let nq = qubits.len();
                        let n_terms = probs.len();
                        for t in 0..n_terms {
                            let kw = if t == 0 { "E" } else { "ELSE_CORRELATED_ERROR" };
                            let _ = write!(out, "{kw}({})", probs[t]);
                            for qi in 0..nq {
                                let code = corr[t * nq + qi];
                                if code != 0 {
                                    out.push(' ');
                                    out.push(pauli_char_for_emit(pauli_code_basis(code)));
                                    crate::xdem::push_u32(&mut out, qubits[qi] as u32);
                                }
                            }
                            out.push('\n');
                        }
                    } else {
                        out.push_str(noise_name_for_emit(*channel));
                        out.push('(');
                        for (i, &p) in probs.iter().enumerate() {
                            if i > 0 {
                                out.push(',');
                            }
                            let _ = write!(out, "{p}");
                        }
                        out.push(')');
                        for &q in qubits {
                            out.push(' ');
                            crate::xdem::push_u32(&mut out, q as u32);
                        }
                        out.push('\n');
                    }
                }
            }
            InstrKind::Observable(ob) => {
                let terms = &ob.terms;
                let frame = &ob.frame;
                let label = original.expectation_labels.get(exp_idx).copied().unwrap_or(0);
                if keep {
                    out.push_str("PAULI_EXPECTATION(");
                    let _ = write!(out, "{label})");
                    for (i, t) in terms.iter().enumerate() {
                        out.push(if i == 0 { ' ' } else { '*' });
                        out.push(pauli_char_for_emit(t.basis));
                        crate::xdem::push_u32(&mut out, t.qubit as u32);
                    }
                    for &abs_idx in frame {
                        let res_abs = if abs_idx < 0 {
                            None
                        } else if !has_bits {
                            Some(abs_idx as usize)
                        } else {
                            orig_to_res.get(abs_idx as usize).copied().flatten()
                        }
                        .ok_or_else(|| {
                            XtimError::InvalidArg(format!(
                                "emit_resolved_text: rec[-k] remapping error — PAULI_EXPECTATION label {label} \
                                 obs_frame references original measurement index {abs_idx} which belongs to a dropped IF branch."
                            ))
                        })?;
                        out.push_str(" rec[-");
                        crate::xdem::push_u32(&mut out, (meas_count - res_abs) as u32);
                        out.push(']');
                    }
                    out.push('\n');
                }
                exp_idx += 1;
            }
            InstrKind::ControlledPauli {
                basis,
                target,
                control_rec_offset,
            } => {
                if keep {
                    let orig_abs = orig_meas_count as i32 - *control_rec_offset as i32;
                    let g = match basis {
                        PauliBasis::X => "CX",
                        PauliBasis::Y => "CY",
                        PauliBasis::Z => "CZ",
                    };
                    let res_abs = if orig_abs < 0 {
                        None
                    } else if !has_bits {
                        Some(orig_abs as usize)
                    } else {
                        orig_to_res.get(orig_abs as usize).copied().flatten()
                    }
                    .ok_or_else(|| {
                        XtimError::InvalidArg(format!(
                            "emit_resolved_text: rec[-k] remapping error — ControlledPauli ({g} rec[-{control_rec_offset}] {target}) \
                             references original measurement index {orig_abs} which belongs to a dropped IF branch."
                        ))
                    })?;
                    out.push_str(g);
                    out.push_str(" rec[-");
                    crate::xdem::push_u32(&mut out, (meas_count - res_abs) as u32);
                    out.push_str("] ");
                    crate::xdem::push_u32(&mut out, *target as u32);
                    out.push('\n');
                }
            }
            InstrKind::IfBegin { .. } | InstrKind::IfEnd => unreachable!(),
        }
    }

    let remap = |abs_idx: i32| -> Option<usize> {
        if abs_idx < 0 {
            return None;
        }
        let u = abs_idx as usize;
        if !has_bits {
            Some(u)
        } else {
            orig_to_res.get(u).copied().flatten()
        }
    };

    // 3. DETECTOR annotations.
    for (i, det) in original.detectors.iter().enumerate() {
        if has_bits {
            let guards = original
                .detector_if_guards
                .get(i)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if !guards_satisfied(guards, &original.circuit.inputs, &port_offsets, bit_values) {
                continue;
            }
        }
        out.push_str("DETECTOR");
        for &abs_idx in det {
            let res_idx = remap(abs_idx).ok_or_else(|| {
                XtimError::InvalidArg(format!(
                    "emit_resolved_text: rec[-k] remapping error — detector {i} references original \
                     measurement index {abs_idx} which belongs to a dropped IF branch."
                ))
            })?;
            out.push_str(" rec[-");
            crate::xdem::push_u32(&mut out, (meas_count - res_idx) as u32);
            out.push(']');
        }
        out.push('\n');
    }

    // 4. OBSERVABLE_INCLUDE annotations (respecting IF guards per statement).
    if !original.observable_includes.is_empty() {
        let mut active_obs: std::collections::BTreeMap<usize, Vec<i32>> =
            std::collections::BTreeMap::new();
        for (obs_id, recs, guards) in &original.observable_includes {
            if has_bits
                && !guards_satisfied(guards, &original.circuit.inputs, &port_offsets, bit_values)
            {
                continue;
            }
            active_obs.entry(*obs_id).or_default().extend_from_slice(recs);
        }
        for (obs_id, recs) in active_obs {
            out.push_str("OBSERVABLE_INCLUDE(");
            crate::xdem::push_u32(&mut out, obs_id as u32);
            out.push(')');
            for abs_idx in recs {
                let res_idx = remap(abs_idx).ok_or_else(|| {
                    XtimError::InvalidArg(format!(
                        "emit_resolved_text: rec[-k] remapping error — observable {obs_id} references original \
                         measurement index {abs_idx} which belongs to a dropped IF branch."
                    ))
                })?;
                out.push_str(" rec[-");
                crate::xdem::push_u32(&mut out, (meas_count - res_idx) as u32);
                out.push(']');
            }
            out.push('\n');
        }
    } else {
        for (&obs_id, recs) in &original.observables {
            out.push_str("OBSERVABLE_INCLUDE(");
            crate::xdem::push_u32(&mut out, obs_id as u32);
            out.push(')');
            for &abs_idx in recs {
                let res_idx = remap(abs_idx).ok_or_else(|| {
                    XtimError::InvalidArg(format!(
                        "emit_resolved_text: rec[-k] remapping error — observable {obs_id} references original \
                         measurement index {abs_idx} which belongs to a dropped IF branch."
                    ))
                })?;
                out.push_str(" rec[-");
                crate::xdem::push_u32(&mut out, (meas_count - res_idx) as u32);
                out.push(']');
            }
            out.push('\n');
        }
    }

    // 5. DECISION annotations (respecting IF guards).
    for (di, (dec_id, recs)) in original.decisions.iter().enumerate() {
        if has_bits {
            let guards = original
                .decision_if_guards
                .get(di)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            if !guards_satisfied(guards, &original.circuit.inputs, &port_offsets, bit_values) {
                continue;
            }
        }
        out.push_str("DECISION(");
        crate::xdem::push_u32(&mut out, *dec_id as u32);
        out.push(')');
        for &abs_idx in recs {
            let res_idx = remap(abs_idx).ok_or_else(|| {
                XtimError::InvalidArg(format!(
                    "emit_resolved_text: rec[-k] remapping error — decision {dec_id} references original \
                     measurement index {abs_idx} which belongs to a dropped IF branch."
                ))
            })?;
            out.push_str(" rec[-");
            crate::xdem::push_u32(&mut out, (meas_count - res_idx) as u32);
            out.push(']');
        }
        out.push('\n');
    }

    Ok(out)
}

/// Parse `text`, resolve all `IF` blocks with `bit_values`, and re-emit parseable Stim-superset text.
pub fn resolve_branches_text(text: &str, bit_values: &[u8]) -> Result<String> {
    let ps = parse_stim_circuit(text)?;
    emit_resolved_text_from_parsed(&ps, bit_values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::{compile_stim_to_xdem, CompileOptions};

    #[test]
    fn resolve_nested_if_and_driving_bits() {
        let text = "\
INPUT_QUBITS data 0 1
INPUT_BITS d0 2
INPUT_BITS d1 1
OUTPUT_QUBITS out 1
H 0
IF d0[1] {
    X 0
    IF !d1[0] {
        T 0
    }
}
IF d0[0] {
    Z 1
}
M 0
DETECTOR rec[-1]
";
        let ps = parse_stim_circuit(text).unwrap();
        assert_eq!(bits_total_width(&ps.circuit), 3);
        assert_eq!(if_driving_bits(&ps.circuit), vec![(1, 1), (2, 0), (1, 0)]);
        assert_eq!(if_driving_global_offsets(&ps.circuit), vec![1, 2, 0]);
        assert_eq!(ps.input_qubits(), vec![0, 1]);
        assert_eq!(ps.output_qubits(), vec![1]);

        // d0 = [0, 1], d1 = [0] -> both outer d0[1] and inner !d1[0] taken, d0[0] dropped.
        let r = resolve_branches(&ps.circuit, &[0, 1, 0]);
        assert!(!r.has_branches());
        assert_eq!(r.inputs.len(), 1);
        assert!(!r.inputs[0].is_bits);
        assert_eq!(r.outputs.len(), 1);
        let gates: Vec<GateKind> = r
            .stream
            .iter()
            .filter_map(|ins| match ins {
                InstrKind::Gate { gate, .. } => Some(*gate),
                _ => None,
            })
            .collect();
        assert_eq!(gates, vec![GateKind::H, GateKind::X, GateKind::T]);

        // d0 = [1, 1], d1 = [1] -> outer d0[1] taken, inner !d1[0] dropped, d0[0] taken.
        let r2 = resolve_branches(&ps.circuit, &[1, 1, 1]);
        let gates2: Vec<GateKind> = r2
            .stream
            .iter()
            .filter_map(|ins| match ins {
                InstrKind::Gate { gate, .. } => Some(*gate),
                _ => None,
            })
            .collect();
        assert_eq!(gates2, vec![GateKind::H, GateKind::X, GateKind::Z]);
    }

    #[test]
    fn emit_resolved_remaps_measurements_and_refuses_dangling_rec() {
        let text = "\
INPUT_BITS flag 1
R 0 1 2
IF flag[0] {
    X_ERROR(0.01) 0
    M 0
    DETECTOR rec[-1]
}
X_ERROR(0.02) 1
M 1
CX rec[-1] 2
M 2
PAULI_EXPECTATION(7) Z2 rec[-1]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-1]
DECISION(0) rec[-2]
";
        let ps = parse_stim_circuit(text).unwrap();
        let spans = detector_branch_spans(&ps);
        assert_eq!(spans, vec![vec![(0, true)], vec![]]);

        // Branch dropped (flag[0] = 0): measurement 0 dropped, remaining 2 measurements remapped cleanly.
        let txt0 = resolve_branches_text(text, &[0]).unwrap();
        let reparsed0 = parse_stim_circuit(&txt0).unwrap();
        assert_eq!(reparsed0.num_measurements(), 2);
        assert_eq!(reparsed0.detectors.len(), 1);
        assert_eq!(reparsed0.detectors[0], vec![0, 1]);
        assert_eq!(reparsed0.observables[&0], vec![1]);
        assert_eq!(reparsed0.decisions, vec![(0, vec![0])]);
        assert_eq!(reparsed0.expectation_labels, vec![7]);

        // Branch taken (flag[0] = 1): all 3 measurements kept, both detectors present.
        let txt1 = resolve_branches_text(text, &[1]).unwrap();
        let reparsed1 = parse_stim_circuit(&txt1).unwrap();
        assert_eq!(reparsed1.num_measurements(), 3);
        assert_eq!(reparsed1.detectors.len(), 2);
        assert_eq!(reparsed1.detectors[0], vec![0]);
        assert_eq!(reparsed1.detectors[1], vec![1, 2]);
        assert_eq!(reparsed1.observables[&0], vec![2]);

        // Loud refusal when an outer detector references a measurement inside a dropped branch.
        let bad = "\
INPUT_BITS flag 1
IF flag[0] {
    M 0
}
M 1
DETECTOR rec[-2]
";
        let err = resolve_branches_text(bad, &[0]).unwrap_err();
        assert!(err.to_string().contains("dropped IF branch"));
    }

    #[test]
    fn resolved_branch_compiles_to_xdem() {
        // Bell pair (|00> + |11>)/sqrt(2): T(0) * T_DAG(1) acts as identity on the noiseless state
        // (keeping X0*X1 deterministic), while X_ERROR(0) before the IF crosses T(0) when sel[0]=1.
        let text = "\
INPUT_BITS sel 1
R 0 1
H 0
CX 0 1
X_ERROR(0.01) 0
IF sel[0] {
    T 0
    T_DAG 1
}
MX 0 1
DETECTOR rec[-2] rec[-1]
";
        let txt_clifford = resolve_branches_text(text, &[0]).unwrap();
        let c0 = compile_stim_to_xdem(&txt_clifford, CompileOptions::default()).unwrap();
        assert!(!c0.extended);

        let txt_magic = resolve_branches_text(text, &[1]).unwrap();
        let c1 = compile_stim_to_xdem(&txt_magic, CompileOptions::default()).unwrap();
        assert!(c1.extended);
        assert!(c1.file.axes.len() >= 1);
    }
}
