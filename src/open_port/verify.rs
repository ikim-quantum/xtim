//! Exact dense-matrix and Choi verification helpers for `xdem 2` open ports.
//!
//! Kept outside the hot runtime core (`algebra`, `instrument`, `runner`) so normal compilation and
//! sampling never allocate `2^k x 2^k` matrices or pull in dense Choi evaluation.

use std::collections::{BTreeMap, HashMap};

use crate::error::{Result, XtimError};

use super::algebra::{words, BitMask, Cx, LPauli, LogicalCircuit};
use super::instrument::{Composite, OpenPortModel, OutcomeKey, ShotRng};
use super::runner::LogicalState;

// ============================================================================
// Dense square complex matrix (row-major)
// ============================================================================

/// Dense square complex matrix (row-major `dim x dim`), for Kraus operators and Choi matrices.
#[derive(Debug, Clone, PartialEq)]
pub struct CMatrix {
    pub dim: usize,
    pub data: Vec<Cx>,
}

impl CMatrix {
    pub fn zeros(dim: usize) -> Self {
        Self {
            dim,
            data: vec![Cx::ZERO; dim * dim],
        }
    }

    pub fn identity(dim: usize) -> Self {
        let mut m = Self::zeros(dim);
        for i in 0..dim {
            m.data[i * dim + i] = Cx::ONE;
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Cx {
        self.data[r * self.dim + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, v: Cx) {
        self.data[r * self.dim + c] = v;
    }

    pub fn mul(&self, o: &CMatrix) -> CMatrix {
        let n = self.dim;
        let mut out = CMatrix::zeros(n);
        for i in 0..n {
            for k in 0..n {
                let a = self.data[i * n + k];
                if a == Cx::ZERO {
                    continue;
                }
                for j in 0..n {
                    out.data[i * n + j] += a * o.data[k * n + j];
                }
            }
        }
        out
    }

    pub fn adjoint(&self) -> CMatrix {
        let n = self.dim;
        let mut out = CMatrix::zeros(n);
        for i in 0..n {
            for j in 0..n {
                out.data[j * n + i] = self.data[i * n + j].conj();
            }
        }
        out
    }

    pub fn add_assign(&mut self, o: &CMatrix) {
        for (a, &b) in self.data.iter_mut().zip(o.data.iter()) {
            *a += b;
        }
    }

    pub fn scale(&mut self, s: Cx) {
        for a in &mut self.data {
            *a = *a * s;
        }
    }

    pub fn trace(&self) -> Cx {
        let mut t = Cx::ZERO;
        for i in 0..self.dim {
            t += self.data[i * self.dim + i];
        }
        t
    }

    pub fn max_abs_diff(&self, o: &CMatrix) -> f64 {
        assert_eq!(self.dim, o.dim);
        self.data
            .iter()
            .zip(o.data.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    pub fn mul_vec(&self, v: &[Cx]) -> Vec<Cx> {
        let n = self.dim;
        (0..n)
            .map(|i| {
                let mut acc = Cx::ZERO;
                for (j, &x) in v.iter().enumerate().take(n) {
                    acc += self.data[i * n + j] * x;
                }
                acc
            })
            .collect()
    }

    pub fn column(&self, c: usize) -> Vec<Cx> {
        (0..self.dim).map(|r| self.get(r, c)).collect()
    }

    /// Accumulate `w * v v^dag` into `self`.
    pub fn add_outer(&mut self, v: &[Cx], w: f64) {
        let n = self.dim;
        debug_assert_eq!(v.len(), n);
        for i in 0..n {
            let vi = v[i];
            if vi == Cx::ZERO {
                continue;
            }
            let vi = vi * w;
            for j in 0..n {
                self.data[i * n + j] += vi * v[j].conj();
            }
        }
    }
}

/// Dense `2^k x 2^k` matrix of a logical Pauli.
pub fn lpauli_matrix(p: &LPauli, k: usize) -> CMatrix {
    let dim = 1usize << k;
    let mut m = CMatrix::zeros(dim);
    let qubits: Vec<usize> = (0..k).collect();
    for c in 0..dim {
        let mut col = vec![Cx::ZERO; dim];
        col[c] = Cx::ONE;
        p.apply(&mut col, &qubits);
        for r in 0..dim {
            m.set(r, c, col[r]);
        }
    }
    m
}

/// Dense `2^k x 2^k` unitary of a logical circuit.
pub fn circuit_matrix(circ: &LogicalCircuit, k: usize) -> CMatrix {
    let dim = 1usize << k;
    let mut m = CMatrix::zeros(dim);
    let qubits: Vec<usize> = (0..k).collect();
    for c in 0..dim {
        let mut col = vec![Cx::ZERO; dim];
        col[c] = Cx::ONE;
        circ.apply(&mut col, &qubits);
        for r in 0..dim {
            m.set(r, c, col[r]);
        }
    }
    m
}

/// Decompose a dense `2^k x 2^k` matrix as `c * P` for a positive Hermitian Pauli `P`.
pub fn pauli_decompose(m: &CMatrix, k: usize, tol: f64) -> Option<(Cx, LPauli)> {
    let dim = 1usize << k;
    assert_eq!(m.dim, dim);
    let mut xm = None;
    for r in 0..dim {
        if m.get(r, 0).abs() > tol {
            if xm.is_some() {
                return None;
            }
            xm = Some(r as u64);
        }
    }
    let x = xm?;
    let c0 = m.get(x as usize, 0);
    let mut z = 0u64;
    for j in 0..k {
        let col = 1usize << j;
        let v = m.get((x as usize) ^ col, col);
        if (v * c0.conj()).re < 0.0 {
            z |= 1u64 << j;
        }
    }
    let p = LPauli::hermitian(x, z);
    let pm = lpauli_matrix(&p, k);
    let c = pm.adjoint().mul(m).trace().scale(1.0 / dim as f64);
    let mut cp = pm;
    cp.scale(c);
    if cp.max_abs_diff(m) > tol {
        return None;
    }
    Some((c, p))
}

/// Apply a dense `2^m x 2^m` matrix to `qubits` of a dense state.
pub fn apply_matrix(state: &mut [Cx], m: &CMatrix, qubits: &[usize]) {
    let mq = qubits.len();
    let dim = 1usize << mq;
    debug_assert_eq!(m.dim, dim);
    let mut mask = 0usize;
    for &q in qubits {
        mask |= 1usize << q;
    }
    let offs: Vec<usize> = (0..dim)
        .map(|s| {
            let mut o = 0usize;
            for (t, &q) in qubits.iter().enumerate() {
                if (s >> t) & 1 == 1 {
                    o |= 1usize << q;
                }
            }
            o
        })
        .collect();
    let mut buf = vec![Cx::ZERO; dim];
    let mut out = vec![Cx::ZERO; dim];
    for base in 0..state.len() {
        if base & mask != 0 {
            continue;
        }
        for s in 0..dim {
            buf[s] = state[base | offs[s]];
        }
        for (r, o) in out.iter_mut().enumerate() {
            let mut acc = Cx::ZERO;
            for c in 0..dim {
                acc += m.data[r * dim + c] * buf[c];
            }
            *o = acc;
        }
        for s in 0..dim {
            state[base | offs[s]] = out[s];
        }
    }
}

/// Explicit small Kraus branch instrument (e.g. repeat-until-success or verification helpers).
#[derive(Debug, Clone)]
pub struct LogicalBranchInstrument {
    pub k: usize,
    pub outcomes: Vec<Vec<CMatrix>>,
}

impl LogicalBranchInstrument {
    pub fn from_kraus(outcomes: Vec<Vec<CMatrix>>) -> Result<Self> {
        let dim = outcomes
            .iter()
            .flat_map(|v| v.iter())
            .map(|m| m.dim)
            .next()
            .ok_or_else(|| XtimError::InvalidArg("branch instrument without Kraus operators".into()))?;
        let k = dim.trailing_zeros() as usize;
        if dim != 1usize << k {
            return Err(XtimError::InvalidArg("Kraus dimension must be a power of two".into()));
        }
        let mut sum = CMatrix::zeros(dim);
        for m in outcomes.iter().flat_map(|v| v.iter()) {
            if m.dim != dim {
                return Err(XtimError::InvalidArg("Kraus operators of mixed dimension".into()));
            }
            sum.add_assign(&m.adjoint().mul(m));
        }
        if sum.max_abs_diff(&CMatrix::identity(dim)) > 1e-10 {
            return Err(XtimError::InvalidArg("branch instrument is not trace preserving".into()));
        }
        Ok(Self { k, outcomes })
    }

    pub fn probabilities(&self, state: &LogicalState, qubits: &[usize]) -> Vec<f64> {
        self.outcomes
            .iter()
            .map(|ks| {
                ks.iter()
                    .map(|m| {
                        let mut s = state.clone();
                        apply_matrix(&mut s.amps, m, qubits);
                        s.norm_sqr()
                    })
                    .sum()
            })
            .collect()
    }

    pub fn apply(&self, state: &mut LogicalState, qubits: &[usize], rng: &mut ShotRng) -> usize {
        let mut cands: Vec<(usize, LogicalState, f64)> = Vec::new();
        for (o, ks) in self.outcomes.iter().enumerate() {
            for m in ks {
                let mut s = state.clone();
                apply_matrix(&mut s.amps, m, qubits);
                let p = s.norm_sqr();
                cands.push((o, s, p));
            }
        }
        let tot: f64 = cands.iter().map(|c| c.2).sum();
        let mut u = rng.next_f64() * tot;
        let mut pick = cands.len() - 1;
        for (i, c) in cands.iter().enumerate() {
            if u < c.2 {
                pick = i;
                break;
            }
            u -= c.2;
        }
        let (o, mut s, p) = cands.swap_remove(pick);
        let inv = 1.0 / p.sqrt();
        for a in &mut s.amps {
            *a = *a * inv;
        }
        *state = s;
        o
    }
}

// ============================================================================
// Exact Kraus-branch and conditional Choi evaluation on OpenPortModel
// ============================================================================

/// Every Kraus branch `(key, K_nu V)` of a composite, computed on demand without storing `V` in `OpenPortModel`.
pub fn kraus_branches(model: &OpenPortModel, c: &Composite) -> Result<Vec<(OutcomeKey, CMatrix)>> {
    let inst = model.instrument(c)?;
    let k = model.k;
    let dim = 1usize << k;
    let qubits: Vec<usize> = (0..k).collect();
    if inst.core.rho > 20 {
        return Err(XtimError::Capacity(format!(
            "kraus_branches: {} environment pivots (2^rho branches)",
            inst.core.rho
        )));
    }
    let vm = circuit_matrix(&model.file.port.ideal, k);
    let proj: Vec<Vec<Vec<Cx>>> = (0..dim)
        .map(|col| inst.core.project_all(&vm.column(col), &qubits))
        .collect();
    let mut res = Vec::new();
    let rw = words(inst.core.rho);
    for nu_i in 0u64..(1u64 << inst.core.rho) {
        let mut nu = vec![0u64; rw];
        nu[0] = nu_i;
        let g = inst.core.g_all(&nu);
        if g.iter().all(|x| x.is_none()) {
            continue;
        }
        let (key, post) = inst.outcome(&nu);
        let mut km = CMatrix::zeros(dim);
        for (x, pj) in proj.iter().enumerate() {
            let mut col = vec![Cx::ZERO; dim];
            for (lam, gv) in g.iter().enumerate() {
                if let Some(gc) = gv {
                    for (o, &a) in col.iter_mut().zip(pj[lam].iter()) {
                        *o += *gc * a;
                    }
                }
            }
            post.apply(&mut col, &qubits);
            for (y, &a) in col.iter().enumerate() {
                km.set(y, x, a);
            }
        }
        res.push((key, km));
    }
    Ok(res)
}

fn accumulate_choi(
    model: &OpenPortModel,
    c: &Composite,
    w: f64,
    out: &mut BTreeMap<OutcomeKey, CMatrix>,
) -> Result<()> {
    let dim = 1usize << model.k;
    let norm = 1.0 / dim as f64;
    for (key, km) in kraus_branches(model, c)? {
        let mut v = vec![Cx::ZERO; dim * dim];
        for x in 0..dim {
            for y in 0..dim {
                v[y + dim * x] = km.get(y, x);
            }
        }
        out.entry(key)
            .or_insert_with(|| CMatrix::zeros(dim * dim))
            .add_outer(&v, w * norm);
    }
    Ok(())
}

/// Exact conditional Choi matrices `J_key` over every error-line subset (with `input_frame` active).
pub fn exact_choi(
    model: &OpenPortModel,
    input_frame: &BitMask,
    max_states: usize,
) -> Result<BTreeMap<OutcomeKey, CMatrix>> {
    let mut start = model.identity_composite();
    for i in model.input_ids(input_frame)? {
        model.push_line(&mut start, i);
    }
    let mut states: HashMap<Composite, f64> = HashMap::new();
    states.insert(start, 1.0);
    let core = &model.file.core;
    for i in model.file.n_in..core.num_lines() {
        let p = core.p[i];
        if p == 0.0 {
            continue;
        }
        let mut next: HashMap<Composite, f64> = HashMap::with_capacity(states.len() * 2);
        for (c, w) in states {
            let mut c2 = c.clone();
            model.push_line(&mut c2, i);
            *next.entry(c).or_insert(0.0) += w * (1.0 - p);
            *next.entry(c2).or_insert(0.0) += w * p;
        }
        states = next;
        if states.len() > max_states {
            return Err(XtimError::Capacity(format!(
                "exact_choi: more than {max_states} distinct composites"
            )));
        }
    }
    let mut out: BTreeMap<OutcomeKey, CMatrix> = BTreeMap::new();
    let mut items: Vec<(Composite, f64)> = states.into_iter().collect();
    items.sort_by(|a, b| {
        (&a.0.d, &a.0.s, a.0.lx, a.0.lz, &a.0.tau, &a.0.eta).cmp(&(
            &b.0.d, &b.0.s, b.0.lx, b.0.lz, &b.0.tau, &b.0.eta,
        ))
    });
    for (c, w) in items {
        if w == 0.0 {
            continue;
        }
        accumulate_choi(model, &c, w, &mut out)?;
    }
    Ok(out)
}

/// Conditional Choi matrices of one fired configuration (core line ids), weight 1.
pub fn choi_of_lines(model: &OpenPortModel, ids: &[usize]) -> Result<BTreeMap<OutcomeKey, CMatrix>> {
    let c = model.compose(ids);
    let mut out = BTreeMap::new();
    accumulate_choi(model, &c, 1.0, &mut out)?;
    Ok(out)
}
