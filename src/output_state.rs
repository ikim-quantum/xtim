//! Purely algebraic GF(2)/Z_8 output-state inspection (`output_candidates`,
//! `output_state_check`, `output_state`) with zero amplitudes and zero bare state.

use std::collections::BTreeMap;

use crate::bits::words_for;
use crate::error::{Result, XtimError};
use crate::pauli::Pauli;
use crate::rotation_form::{
    build_parity_form, mod_pos, row_bit, row_first_bit, row_flip, row_xor, row_zero, Projector,
};
use crate::stim::{
    coherentize_feedback_cow, defer_measurements_with_map, parse_stim_circuit, Circuit, InstrKind,
    ParsedStim,
};

#[inline]
fn row_dot(a: &[u64], b: &[u64]) -> bool {
    let mut s = 0u64;
    let k = a.len().min(b.len());
    for i in 0..k {
        s ^= a[i] & b[i];
    }
    (s.count_ones() & 1) != 0
}

#[inline]
fn sym_index(i: usize, j: usize, r: usize) -> usize {
    i * r - i * i.saturating_sub(1) / 2 + (j - i)
}

fn merge_columns(cols: &mut Vec<Vec<u64>>, coeffs: &mut Vec<i32>, dw: usize) {
    let mut comb: BTreeMap<Vec<u64>, i32> = BTreeMap::new();
    let mut order: Vec<Vec<u64>> = Vec::new();
    for (k, col) in cols.iter().enumerate() {
        let mut c = col.clone();
        c.resize(dw, 0);
        if row_zero(&c) {
            continue;
        }
        if let Some(v) = comb.get_mut(&c) {
            *v = mod_pos(*v + coeffs[k], 16);
        } else {
            comb.insert(c.clone(), mod_pos(coeffs[k], 16));
            order.push(c);
        }
    }
    cols.clear();
    coeffs.clear();
    for c in order {
        let v = comb[&c];
        if v == 0 || v == 8 {
            continue;
        }
        coeffs.push(v);
        cols.push(c);
    }
}

fn shift_kernel_in(odd: &[Vec<u64>], d: usize) -> (Projector, Vec<Vec<u64>>) {
    let dw = words_for(d).max(1);
    let mut p_sys = Projector::new(dw);
    for c in odd {
        let mut cc = c.clone();
        cc.resize(dw, 0);
        p_sys.extend(cc);
    }
    let r = p_sys.rank();
    if odd.len() == r {
        return (p_sys, Vec::new());
    }
    let nsym = r * (r + 1) / 2;
    let sw = words_for(nsym).max(1);
    let mut acol = vec![vec![0u64; sw]; r];
    let mut on = Vec::with_capacity(r);
    let mut s = vec![0u64; sw];
    for c in odd {
        // `p_sys` is in RREF and `c` is in its span, so coordinate `i` is simply bit `pivot[i]` of `c`!
        on.clear();
        for i in 0..r {
            let pb = p_sys.pivot[i];
            if (pb >> 6) < c.len() && row_bit(c, pb) {
                on.push(i);
            }
        }
        s.fill(0);
        for a in 0..on.len() {
            for b in a..on.len() {
                row_flip(&mut s, sym_index(on[a], on[b], r));
            }
        }
        for &i in &on {
            row_xor(&mut acol[i], &s);
        }
    }

    let rw = words_for(r).max(1);
    let mut basis: Vec<(Vec<u64>, Vec<u64>, usize)> = Vec::new();
    let mut ker: Vec<Vec<u64>> = Vec::new();
    for i in 0..r {
        let mut v = std::mem::take(&mut acol[i]);
        let mut comb = vec![0u64; rw];
        row_flip(&mut comb, i);
        for (bv, bc, bp) in &basis {
            if row_bit(&v, *bp) {
                row_xor(&mut v, bv);
                row_xor(&mut comb, bc);
            }
        }
        if let Some(p) = row_first_bit(&v) {
            basis.push((v, comb, p));
        } else {
            ker.push(comb);
        }
    }
    (p_sys, ker)
}

/// Lemma 1: residue-space kernel `Y` of the odd magic columns (`d`-bit rows over the support's free variables).
pub fn magic_shift_kernel(odd: &[Vec<u64>], d: usize) -> Vec<Vec<u64>> {
    shift_kernel_in(odd, d).1
}

/// Merge equal columns (coeffs add mod 16), drop constant columns (zero direction or coeff 0/8),
/// and iteratively apply Lemma 1 shift steps until `magic_shift_kernel` is empty.
/// Returns the number of shift steps taken (`<= odd rank`).
pub fn stabilize_magic_columns(
    cols: &mut Vec<Vec<u64>>,
    coeffs: &mut Vec<i32>,
    d: usize,
) -> Result<usize> {
    let dw = words_for(d).max(1);
    let mut steps = 0usize;
    loop {
        merge_columns(cols, coeffs, dw);
        let mut odd = Vec::new();
        let mut oc = Vec::new();
        let mut ev = Vec::new();
        let mut ec = Vec::new();
        for (k, c) in cols.iter().enumerate() {
            if (coeffs[k] & 1) != 0 {
                odd.push(c.clone());
                oc.push(coeffs[k]);
            } else {
                ev.push(c.clone());
                ec.push(coeffs[k]);
            }
        }
        let (p_sys, y_ker) = shift_kernel_in(&odd, d);
        if y_ker.is_empty() {
            return Ok(steps);
        }
        let ys = &y_ker[0];
        let mut w = vec![0u64; dw];
        let mut first_j: Option<usize> = None;
        for i in 0..p_sys.rank() {
            if row_bit(ys, i) {
                row_flip(&mut w, p_sys.pivot[i]);
                if first_j.is_none() {
                    first_j = Some(i);
                }
            }
        }
        let lam = p_sys.basis[first_j.unwrap()].clone();
        let mut kappa = 0i32;
        // 2-bit bit-sliced mod-4 accumulator across all `d` coordinates (64 coordinates/word).
        let mut acc_lo = vec![0u64; dw];
        let mut acc_hi = vec![0u64; dw];
        for (k, col) in odd.iter().enumerate() {
            if !row_dot(col, &w) {
                continue;
            }
            let a = mod_pos(-oc[k], 8);
            kappa = mod_pos(kappa + a, 8);
            let add_lo = (a & 1) != 0;
            let add_hi = (a & 2) != 0;
            let nw_col = col.len().min(dw);
            for wi in 0..nw_col {
                let m = col[wi];
                if m == 0 {
                    continue;
                }
                let b0 = if add_lo { m } else { 0 };
                let b1 = if add_hi { m } else { 0 };
                let carry = acc_lo[wi] & b0;
                acc_lo[wi] ^= b0;
                acc_hi[wi] ^= b1 ^ carry;
            }
        }
        if acc_lo.iter().any(|&v| v != 0) {
            return Err(XtimError::Internal(
                "stabilize_magic_columns: odd linear coefficient on kernel".into(),
            ));
        }
        let mu = acc_hi;
        let beta = if row_dot(&mu, &w) { 1 } else { 0 };
        for col in &mut odd {
            if row_dot(col, &w) {
                row_xor(col, &lam);
            }
        }
        let mut emit = |dir: Vec<u64>, a8: i32| {
            let a8 = mod_pos(a8, 8);
            if a8 == 0 || row_zero(&dir) {
                return;
            }
            ev.push(dir);
            ec.push(mod_pos(8 - a8, 8));
        };
        let mut lm = lam.clone();
        row_xor(&mut lm, &mu);
        emit(lam, kappa + 4 * beta + 2);
        emit(mu, 2);
        emit(lm, 6);

        odd.extend(ev);
        oc.extend(ec);
        *cols = odd;
        *coeffs = oc;
        steps += 1;
    }
}

/// How each user qubit ends in the circuit stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QubitEnd {
    Untouched,
    Gate,
    Measured,
    Reset,
}

/// Classify how each user qubit `0..ps.num_user_qubits` ends in `ps`.
pub fn qubit_ends(ps: &ParsedStim) -> Vec<QubitEnd> {
    let nu = ps.num_user_qubits;
    let mut end = vec![QubitEnd::Untouched; nu];
    let mut reset_step = vec![-1i32; nu];
    for (i, ins) in ps.circuit.stream.iter().enumerate() {
        let step = ps.stream_step.get(i).copied().unwrap_or(i as i32);
        match ins {
            InstrKind::Gate { targets, arity, .. } => {
                for &q_u32 in &targets[..*arity as usize] {
                    let q = q_u32 as usize;
                    if q < nu {
                        end[q] = if reset_step[q] == step {
                            QubitEnd::Reset
                        } else {
                            QubitEnd::Gate
                        };
                    }
                }
            }
            InstrKind::Measure { qubit, .. } => {
                let q = *qubit as usize;
                if q < nu {
                    end[q] = QubitEnd::Measured;
                }
            }
            InstrKind::Reset { qubit } => {
                if *qubit < nu {
                    end[*qubit] = QubitEnd::Reset;
                    reset_step[*qubit] = step;
                }
            }
            InstrKind::ControlledPauli { target, .. } => {
                let q = *target as usize;
                if q < nu {
                    end[q] = if reset_step[q] == step {
                        QubitEnd::Reset
                    } else {
                        QubitEnd::Gate
                    };
                }
            }
            _ => {}
        }
    }
    end
}

/// Ascending list of live user qubits whose last non-noise operation is a gate.
pub fn output_candidates(ps: &ParsedStim) -> Vec<usize> {
    qubit_ends(ps)
        .into_iter()
        .enumerate()
        .filter_map(|(q, e)| if e == QubitEnd::Gate { Some(q) } else { None })
        .collect()
}

/// Hermitian sign `+1` or `-1` relative to `i^{#Y} X^x Z^z`; returns error if anti-Hermitian.
pub fn hermitian_sign(p: &Pauli) -> Result<i8> {
    p.signed_hermitian()
        .ok_or_else(|| XtimError::Internal("output_state: non-Hermitian Pauli".into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputVerdict {
    Deterministic,
    CrossStabilizer,
    CoupledMagic,
    CoupledStabilizer,
    Undecided,
    OutOfClass,
}

#[derive(Debug, Clone)]
pub struct OutputAnalysis {
    pub verdict: OutputVerdict,
    pub witnesses: Vec<Pauli>,
    pub reject_reason: String,
    pub reject_terms: Vec<Pauli>,
    pub rotations: Vec<Pauli>,
    pub pauli_stabilizers: Vec<Pauli>,
    pub clifford_paulis: Vec<Pauli>,
    pub shift_steps: usize,
}

#[inline]
fn sbit(p: &Pauli, i: usize) -> bool {
    let nx = p.x.len() * 64;
    if i < nx {
        ((p.x[i >> 6] >> (i & 63)) & 1) != 0
    } else {
        let j = i - nx;
        ((p.z[j >> 6] >> (j & 63)) & 1) != 0
    }
}

fn first_sbit(p: &Pauli) -> Option<usize> {
    if let Some(b) = row_first_bit(&p.x) {
        return Some(b);
    }
    row_first_bit(&p.z).map(|b| p.x.len() * 64 + b)
}

struct SignedSpan {
    rows: Vec<(Pauli, usize)>,
}

impl SignedSpan {
    fn new() -> Self {
        Self { rows: Vec::new() }
    }

    fn reduce(&self, mut p: Pauli) -> Pauli {
        for (ep, piv) in &self.rows {
            if sbit(&p, *piv) {
                p.mul_assign(ep);
            }
        }
        p
    }

    fn add(&mut self, p: Pauli) -> bool {
        let r = self.reduce(p);
        let Some(v) = first_sbit(&r) else {
            return false;
        };
        self.rows.push((r, v));
        true
    }
}

fn kernel_products<F>(gens: &[Pauli], key: F) -> Vec<Pauli>
where
    F: Fn(&Pauli) -> Vec<u64>,
{
    let mut basis: Vec<(Vec<u64>, Pauli, usize)> = Vec::new();
    let mut ker: Vec<Pauli> = Vec::new();
    for g in gens {
        let mut v = key(g);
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
}

fn fold_even(gens: &mut [Pauli], a: &Pauli, e: i32) {
    let e = mod_pos(e, 8);
    if e == 0 {
        return;
    }
    let ph_add: u8 = if e == 2 { 1 } else { 3 };
    for g in gens.iter_mut() {
        if g.commutes_with(a) {
            continue;
        }
        if e == 4 {
            g.phase = (g.phase + 2) & 3;
            continue;
        }
        // `a` and `g` anticommute, so `a * g = - g * a = i^2 * (g * a)`.
        // Adding `(2 + (if e == 2 { 3 } else { 1 })) & 3 = ph_add` yields `a * g` in place.
        g.mul_assign(a);
        g.phase = (g.phase + ph_add) & 3;
    }
}

fn to_local(p: &Pauli, wires: &[usize]) -> Pauli {
    let mut l = Pauli::identity(wires.len());
    for (i, &w) in wires.iter().enumerate() {
        if p.xbit(w) {
            l.set_x(i);
        }
        if p.zbit(w) {
            l.set_z(i);
        }
    }
    l.phase = p.phase & 3;
    l
}

fn rref_generators(g: &mut [Pauli], n: usize) -> Result<()> {
    let mut r = 0usize;
    for col in 0..(2 * n) {
        if r == g.len() {
            break;
        }
        let is_x = col < n;
        let q = if is_x { col } else { col - n };
        let has = |p: &Pauli| if is_x { p.xbit(q) } else { p.zbit(q) };
        let Some(piv) = (r..g.len()).find(|&i| has(&g[i])) else {
            continue;
        };
        g.swap(r, piv);
        for i in 0..g.len() {
            if i != r && has(&g[i]) {
                if i < r {
                    let (lo, hi) = g.split_at_mut(r);
                    lo[i].mul_assign(&hi[0]);
                } else {
                    let (lo, hi) = g.split_at_mut(i);
                    hi[0].mul_assign(&lo[r]);
                }
            }
        }
        r += 1;
    }
    if r != g.len() {
        return Err(XtimError::Internal(
            "output_state: dependent Pauli stabilizer generators".into(),
        ));
    }
    Ok(())
}

/// Exact purity / outcome-independence check and noiseless output-state extraction on `out_wires`
/// of a deferred circuit (GF(2)/Z_8 algebra only; zero amplitudes).
pub fn analyze_output(
    deferred: &Circuit,
    out_wires: &[usize],
    want_state: bool,
) -> Result<OutputAnalysis> {
    let n = deferred.n;
    let mut seen = vec![false; n];
    for &w in out_wires {
        if w >= n {
            return Err(XtimError::InvalidArg(format!(
                "malformed qubit list: wire {w} is out of range (the circuit has {n} wires)"
            )));
        }
        if seen[w] {
            return Err(XtimError::InvalidArg(format!(
                "malformed qubit list: wire {w} is listed twice"
            )));
        }
        seen[w] = true;
    }

    let mut pf = build_parity_form(deferred)?;
    if pf.rejected {
        return Ok(OutputAnalysis {
            verdict: OutputVerdict::OutOfClass,
            witnesses: Vec::new(),
            reject_reason: pf.reject_reason,
            reject_terms: pf.reject_terms,
            rotations: Vec::new(),
            pauli_stabilizers: Vec::new(),
            clifford_paulis: Vec::new(),
            shift_steps: 0,
        });
    }

    let nw = words_for(n);
    let no = out_wires.len();
    let shift_steps = stabilize_magic_columns(&mut pf.columns, &mut pf.coeffs, pf.support.d)?;

    // 3. |S> (even columns folded in psi frame), odd axes, end frame via direct Clifford replay.
    let mut s_gens = pf.psi_z_gens;
    let mut zodd = Vec::new();
    let mut eodd = Vec::new();
    let mut oddcols = Vec::new();
    for (k, col) in pf.columns.iter().enumerate() {
        let (zm, off) = pf.support.z_string(col);
        let e = mod_pos(if off { pf.coeffs[k] } else { -pf.coeffs[k] }, 8);
        if (e & 1) == 0 {
            fold_even(&mut s_gens, &zm, e);
        } else {
            zodd.push(zm);
            eodd.push(e);
            oddcols.push(col.clone());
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
    let mut cnt = Vec::with_capacity(zodd.len());
    for (k, mut q) in zodd.into_iter().enumerate() {
        let hs = hermitian_sign(&q)? as i32;
        q.phase = (q.xz_overlap() & 3) as u8;
        axes.push(q);
        cnt.push(mod_pos(hs * eodd[k], 8));
    }

    let mut om = vec![0u64; nw];
    for &w in out_wires {
        om[w >> 6] |= 1u64 << (w & 63);
    }
    let side = |p: &Pauli, rest: bool| -> Pauli {
        let mut r = Pauli::identity(n);
        for w in 0..nw {
            let m = if rest { !om[w] } else { om[w] };
            r.x[w] = p.x[w] & m;
            r.z[w] = p.z[w] & m;
        }
        r
    };
    let om_ref = om.as_slice();
    let vanish_on = |rest: bool| {
        move |g: &Pauli| -> Vec<u64> {
            let mut v = vec![0u64; 2 * nw];
            for w in 0..nw {
                let m = if rest { !om_ref[w] } else { om_ref[w] };
                v[w] = g.x[w] & m;
                v[nw + w] = g.z[w] & m;
            }
            v
        }
    };
    let cross = |all: &[Pauli], a: &[Pauli], b: &[Pauli]| -> Vec<Pauli> {
        let mut sp = SignedSpan::new();
        for g in a {
            sp.add(g.clone());
        }
        for g in b {
            sp.add(g.clone());
        }
        let mut out = Vec::new();
        for g in all {
            if sp.add(g.clone()) {
                out.push(g.clone());
            }
        }
        out
    };

    // 4. G = stab(S) cap C(axes); check split across O | R.
    let g_gens = kernel_products(&s_gens, |g| {
        let mut v = vec![0u64; axes.len() / 64 + 1];
        for (k, ax) in axes.iter().enumerate() {
            if !g.commutes_with(ax) {
                row_flip(&mut v, k);
            }
        }
        v
    });
    let go = kernel_products(&g_gens, vanish_on(true));
    let gr = kernel_products(&g_gens, vanish_on(false));
    if go.len() + gr.len() < g_gens.len() {
        return Ok(OutputAnalysis {
            verdict: OutputVerdict::CrossStabilizer,
            witnesses: cross(&g_gens, &go, &gr),
            reject_reason: String::new(),
            reject_terms: Vec::new(),
            rotations: Vec::new(),
            pauli_stabilizers: Vec::new(),
            clifford_paulis: Vec::new(),
            shift_steps,
        });
    }

    // 5. Classify axes: local-O, local-R, straddling.
    let mut s_go = SignedSpan::new();
    for g in &go {
        s_go.add(g.clone());
    }
    let mut s_gr = SignedSpan::new();
    for g in &gr {
        s_gr.add(g.clone());
    }
    let mut straddle = Vec::new();
    let mut local_o = Vec::new();
    let mut qphase = vec![0u8; axes.len()];
    for (k, ax) in axes.iter().enumerate() {
        let rr = s_gr.reduce(side(ax, true));
        if rr.is_identity_xz() {
            local_o.push(k);
            qphase[k] = rr.phase & 3;
            continue;
        }
        if s_go.reduce(side(ax, false)).is_identity_xz() {
            continue;
        }
        straddle.push(k);
    }
    if !straddle.is_empty() {
        // Single-pass exact coloop detector: a column `k` is a coloop (independent of all `j != k`)
        // iff it is a basis row and never participates in any dependent row's linear expression.
        let m_odd = oddcols.len();
        let dw = words_for(pf.support.d).max(1);
        let mw = words_for(m_odd).max(1);
        let mut basis: Vec<(Vec<u64>, Vec<u64>, usize)> = Vec::new();
        let mut in_circuit = vec![0u64; mw];
        for (j, col) in oddcols.iter().enumerate() {
            let mut v = vec![0u64; dw];
            let clen = col.len().min(dw);
            v[..clen].copy_from_slice(&col[..clen]);
            let mut expr = vec![0u64; mw];
            for (bv, be, pb) in &basis {
                if row_bit(&v, *pb) {
                    row_xor(&mut v, bv);
                    row_xor(&mut expr, be);
                }
            }
            if let Some(pb) = row_first_bit(&v) {
                row_flip(&mut expr, j);
                basis.push((v, expr, pb));
            } else {
                row_flip(&mut in_circuit, j);
                for w in 0..mw {
                    in_circuit[w] |= expr[w];
                }
            }
        }
        for &k in &straddle {
            if !row_bit(&in_circuit, k) {
                return Ok(OutputAnalysis {
                    verdict: OutputVerdict::CoupledMagic,
                    witnesses: vec![axes[k].clone()],
                    reject_reason: String::new(),
                    reject_terms: Vec::new(),
                    rotations: Vec::new(),
                    pauli_stabilizers: Vec::new(),
                    clifford_paulis: Vec::new(),
                    shift_steps,
                });
            }
        }
        return Ok(OutputAnalysis {
            verdict: OutputVerdict::Undecided,
            witnesses: straddle.iter().map(|&k| axes[k].clone()).collect(),
            reject_reason: String::new(),
            reject_terms: Vec::new(),
            rotations: Vec::new(),
            pauli_stabilizers: Vec::new(),
            clifford_paulis: Vec::new(),
            shift_steps,
        });
    }

    // 6. Every axis local: deterministic iff |S> splits (when `axes` is empty, `g_gens == s_gens`).
    let (sog, srg) = if axes.is_empty() {
        (go.clone(), gr.clone())
    } else {
        (
            kernel_products(&s_gens, vanish_on(true)),
            kernel_products(&s_gens, vanish_on(false)),
        )
    };
    if sog.len() + srg.len() != n {
        return Ok(OutputAnalysis {
            verdict: OutputVerdict::CoupledStabilizer,
            witnesses: cross(&s_gens, &sog, &srg),
            reject_reason: String::new(),
            reject_terms: Vec::new(),
            rotations: Vec::new(),
            pauli_stabilizers: Vec::new(),
            clifford_paulis: Vec::new(),
            shift_steps,
        });
    }

    let mut pauli_stabilizers: Vec<Pauli> = go.iter().map(|g| to_local(g, out_wires)).collect();
    if !want_state {
        return Ok(OutputAnalysis {
            verdict: OutputVerdict::Deterministic,
            witnesses: Vec::new(),
            reject_reason: String::new(),
            reject_terms: Vec::new(),
            rotations: Vec::new(),
            pauli_stabilizers,
            clifford_paulis: Vec::new(),
            shift_steps,
        });
    }
    rref_generators(&mut pauli_stabilizers, no)?;

    let mut so: Vec<Pauli> = sog.iter().map(|g| to_local(g, out_wires)).collect();
    let mut rotations = Vec::with_capacity(local_o.len());
    for &k in &local_o {
        let mut ao = side(&axes[k], false);
        ao.phase = (axes[k].phase + qphase[k]) & 3;
        let loc = to_local(&ao, out_wires);
        let au = loc.unsigned_hermitian();
        let e = mod_pos(hermitian_sign(&loc)? as i32 * cnt[k], 8);
        let s = if e % 4 == 1 { 1 } else { -1 };
        fold_even(&mut so, &au, mod_pos(e - s, 8));
        let mut out_r = au;
        if s < 0 {
            out_r.phase = (out_r.phase + 2) & 3;
        }
        rotations.push(out_r);
    }

    // Invariant check (debug builds): G_O == stab(S_O) cap C(rotations), signs included.
    #[cfg(debug_assertions)]
    {
        let rax: Vec<Pauli> = rotations.iter().map(|r| r.unsigned_hermitian()).collect();
        let gs = kernel_products(&so, |g| {
            let mut v = vec![0u64; rax.len() / 64 + 1];
            for (k, ax) in rax.iter().enumerate() {
                if !g.commutes_with(ax) {
                    row_flip(&mut v, k);
                }
            }
            v
        });
        let mut want = SignedSpan::new();
        for g in &pauli_stabilizers {
            want.add(g.clone());
        }
        let mut got = SignedSpan::new();
        for g in &gs {
            got.add(g.clone());
        }
        for g in &pauli_stabilizers {
            let r = got.reduce(g.clone());
            if !r.is_identity_xz() || (r.phase & 3) != 0 {
                return Err(XtimError::Internal(
                    "output_state: G_O is not in stab(S_O) cap C(axes)".into(),
                ));
            }
        }
        for g in &gs {
            let r = want.reduce(g.clone());
            if !r.is_identity_xz() || (r.phase & 3) != 0 {
                return Err(XtimError::Internal(
                    "output_state: stab(S_O) cap C(axes) exceeds G_O".into(),
                ));
            }
        }
    }

    let mut ps_span = SignedSpan::new();
    for g in &pauli_stabilizers {
        ps_span.add(g.clone());
    }
    let mut clifford_paulis = Vec::new();
    for g in so {
        let r = ps_span.reduce(g);
        if r.is_identity_xz() {
            continue;
        }
        ps_span.add(r.clone());
        clifford_paulis.push(r);
    }
    if pauli_stabilizers.len() + clifford_paulis.len() != no {
        return Err(XtimError::Internal(
            "output_state: stabilizer count does not match output size".into(),
        ));
    }

    Ok(OutputAnalysis {
        verdict: OutputVerdict::Deterministic,
        witnesses: Vec::new(),
        reject_reason: String::new(),
        reject_terms: Vec::new(),
        rotations,
        pauli_stabilizers,
        clifford_paulis,
        shift_steps,
    })
}

/// Strip noise instructions and readout flip probabilities for noiseless algebraic analysis.
pub(crate) fn strip_noise_for_analysis(c: &Circuit) -> Circuit {
    let mut stream = Vec::with_capacity(c.stream.len());
    for ins in &c.stream {
        match ins {
            InstrKind::Noise(_) => {}
            InstrKind::Measure {
                basis,
                qubit,
                invert,
                ..
            } => {
                stream.push(InstrKind::Measure {
                    basis: *basis,
                    qubit: *qubit,
                    invert: *invert,
                    readout_flip_p: 0.0,
                });
            }
            other => stream.push(other.clone()),
        }
    }
    Circuit {
        n: c.n,
        stream,
        inputs: c.inputs.clone(),
        outputs: c.outputs.clone(),
    }
}

/// High-level helper on an already-parsed [`ParsedStim`]: strips noise and readout flips,
/// coherentizes classical feedback, defers measurements, maps `qubits` to final deferred wires,
/// and runs [`analyze_output`].
pub fn analyze_output_from_parsed(
    ps: &ParsedStim,
    qubits: &[usize],
    want_state: bool,
) -> Result<OutputAnalysis> {
    let clean = strip_noise_for_analysis(&ps.circuit);
    let coh = coherentize_feedback_cow(&clean)?;
    let (deferred, final_wire) = defer_measurements_with_map(&coh)?;
    let mut out_wires = Vec::with_capacity(qubits.len());
    for &q in qubits {
        if q >= final_wire.len() {
            return Err(XtimError::InvalidArg(format!(
                "malformed qubit list: qubit {q} is out of range (circuit has {} qubits)",
                final_wire.len()
            )));
        }
        out_wires.push(final_wire[q]);
    }
    analyze_output(&deferred, &out_wires, want_state)
}

/// High-level helper matching Python `xtim.output_state(text, qubits)` / `output_state_check`:
/// parses `text`, strips noise, coherentizes classical feedback, defers measurements, maps
/// `qubits` to final deferred wires, and runs [`analyze_output`].
pub fn analyze_output_from_text(
    text: &str,
    qubits: &[usize],
    want_state: bool,
) -> Result<OutputAnalysis> {
    let ps = parse_stim_circuit(text)?;
    analyze_output_from_parsed(&ps, qubits, want_state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lp(s: &str, sign: i8) -> Pauli {
        let n = s.len();
        let mut p = Pauli::identity(n);
        let mut y = 0u8;
        for (i, ch) in s.chars().enumerate() {
            if ch == 'X' || ch == 'Y' {
                p.set_x(i);
            }
            if ch == 'Z' || ch == 'Y' {
                p.set_z(i);
            }
            if ch == 'Y' {
                y += 1;
            }
        }
        p.phase = (y + if sign < 0 { 2 } else { 0 }) & 3;
        p
    }

    #[test]
    fn qubit_end_classification_matches_cpp() {
        let ends = |t: &str| qubit_ends(&parse_stim_circuit(t).unwrap());
        assert_eq!(ends("H 0 1\nMPP X0*X1\n")[0], QubitEnd::Gate);
        assert_eq!(ends("H 0\nMX 0\n")[0], QubitEnd::Measured);
        assert_eq!(ends("H 0\nMRX 0\n")[0], QubitEnd::Reset);
        assert_eq!(ends("H 0\nRX 0\n")[0], QubitEnd::Reset);
        assert_eq!(ends("H 0\nM 0\nH 0\n")[0], QubitEnd::Gate);
        assert_eq!(ends("H 0\nM 0\nCX rec[-1] 1\n")[1], QubitEnd::Gate);
        assert_eq!(ends("X_ERROR(0.1) 0\nH 1\n")[0], QubitEnd::Untouched);
    }

    #[test]
    fn shift_kernel_and_stabilize_magic_columns() {
        // 8 directions with bit 0 set on d = 4 -> non-trivial shift kernel!
        let d = 4;
        let mut cols: Vec<Vec<u64>> = (0u64..16)
            .filter(|v| (v & 1) != 0)
            .map(|v| vec![v])
            .collect();
        let mut coeffs = vec![7i32; cols.len()];
        assert!(!magic_shift_kernel(&cols, d).is_empty());
        let steps = stabilize_magic_columns(&mut cols, &mut coeffs, d).unwrap();
        assert!(steps >= 1);
        let odd: Vec<Vec<u64>> = cols
            .iter()
            .zip(coeffs.iter())
            .filter_map(|(c, &k)| if (k & 1) != 0 { Some(c.clone()) } else { None })
            .collect();
        assert!(magic_shift_kernel(&odd, d).is_empty());
    }

    #[test]
    fn deterministic_not_deterministic_and_undecided_toys() {
        // T|+>
        let r = analyze_output_from_text("H 0\nT 0\n", &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations, vec![lp("Z", 1)]);
        assert!(r.pauli_stabilizers.is_empty());
        assert_eq!(r.clifford_paulis, vec![lp("X", 1)]);

        // T_DAG|+>
        let r = analyze_output_from_text("H 0\nT_DAG 0\n", &[0], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations.len(), 1);
        assert_eq!(r.clifford_paulis.len(), 1);
        assert!(
            (r.rotations[0] == lp("Z", -1) && r.clifford_paulis[0] == lp("X", 1))
                || (r.rotations[0] == lp("Z", 1) && r.clifford_paulis[0] == lp("Y", -1))
        );

        // Teleported T|+> with classical Pauli feedback!
        let tele = "RX 0\nT 0\nR 1 2\nH 1\nCX 1 2\nCX 0 1\nH 0\nM 0 1\nCX rec[-1] 2\nCZ rec[-2] 2\n";
        let r = analyze_output_from_text(tele, &[2], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations, vec![lp("Z", 1)]);
        assert_eq!(r.clifford_paulis, vec![lp("X", 1)]);

        // Bell state -> 2 Pauli stabilizers, 0 rotations
        let r = analyze_output_from_text("H 0\nCX 0 1\n", &[0, 1], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert!(r.rotations.is_empty());
        assert!(r.clifford_paulis.is_empty());
        assert_eq!(r.pauli_stabilizers.len(), 2);

        // CCZ|+++> -> 7 rotations, 3 Clifford Paulis
        let r = analyze_output_from_text("H 0 1 2\nCCZ 0 1 2\n", &[0, 1, 2], true).unwrap();
        assert_eq!(r.verdict, OutputVerdict::Deterministic);
        assert_eq!(r.rotations.len(), 7);
        assert_eq!(r.clifford_paulis.len(), 3);

        // Entangled Bell half -> CrossStabilizer
        assert_eq!(
            analyze_output_from_text("H 0\nCX 0 1\n", &[0], true)
                .unwrap()
                .verdict,
            OutputVerdict::CrossStabilizer
        );
        // CoupledStabilizer (local axes, Bell S)
        assert_eq!(
            analyze_output_from_text("H 0\nCX 0 1\nT 0\nH 1\nT 1\nH 1\n", &[0], true)
                .unwrap()
                .verdict,
            OutputVerdict::CoupledStabilizer
        );
        // CoupledMagic (Lemma 4a)
        let cm = analyze_output_from_text(
            "H 0\nT 0\nH 0\nH 0 1\nCX 0 1\nT 1\nCX 0 1\nH 0 1\n",
            &[0],
            true,
        )
        .unwrap();
        assert_eq!(cm.verdict, OutputVerdict::CoupledMagic);
        assert_eq!(cm.witnesses.len(), 1);

        // Undecided: one qubit of CCZ|+++>
        let u = analyze_output_from_text("H 0 1 2\nCCZ 0 1 2\n", &[0], true).unwrap();
        assert_eq!(u.verdict, OutputVerdict::Undecided);
        assert!(!u.witnesses.is_empty());
    }
}
