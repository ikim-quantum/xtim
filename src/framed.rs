//! Standalone shared-frame stabilizer superposition (`FramedSuperposition`),
//! Clifford + Pauli-rotation evolution, exact Born expectation/measurement kernels,
//! canonicalization, and batch/reference measurement — zero `CanonicalStabSum` / `AffineState`.
//!
//! Represents
//!   `|phi> = sum_{(x, c) in entries} c * (prod_{d: x_d=1} x_row[free[d]]) |ref>`
//! where `(x_row, z_row)` is a symplectic `CliffordTableau` (`U`) and `|ref>` is the unique
//! stabilizer state with `z_row[a] |ref> = (-1)^{eps[a]} |ref>` for all `a in 0..n`.

use std::f64::consts::PI;

use crate::bits::{words_for, PextPlan};
use crate::error::{Result, XtimError};
use crate::pauli::{Pauli, PauliBasis};
use crate::rotation_form::C64;
use crate::stim::{Circuit, GateKind, InstrKind};
use crate::tableau::{CliffGate, CliffordTableau, SparsePauli};

const IPOW4: [C64; 4] = [
    C64 { re: 1.0, im: 0.0 },
    C64 { re: 0.0, im: 1.0 },
    C64 { re: -1.0, im: 0.0 },
    C64 { re: 0.0, im: -1.0 },
];

const PARTNER_HASH_CHI_MIN: usize = 64;
const PRUNE_TOL: f64 = 1e-13;
const PRUNE_TOL2: f64 = PRUNE_TOL * PRUNE_TOL;

/// Open-addressed Fibonacci/SplitMix hash table mapping `u64` branch keys to `u32` indices
/// (`u32::MAX` sentinel for empty slots). Replaces SipHash `HashMap` in framed hot paths.
struct FastKeyTable {
    slots: Vec<(u64, u32)>,
    mask: usize,
    shift: u32,
}

impl FastKeyTable {
    #[inline]
    fn with_capacity_for(n_items: usize) -> Self {
        let cap = (n_items.saturating_mul(2)).next_power_of_two().max(16);
        Self {
            slots: vec![(0u64, u32::MAX); cap],
            mask: cap - 1,
            shift: 64 - cap.trailing_zeros(),
        }
    }

    #[inline(always)]
    fn slot_index(&self, key: u64) -> usize {
        let h = (key ^ (key >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
        (h >> self.shift) as usize
    }

    #[inline(always)]
    fn get(&self, key: u64) -> Option<usize> {
        let mut i = self.slot_index(key);
        loop {
            let (sk, sv) = unsafe { *self.slots.get_unchecked(i) };
            if sv == u32::MAX {
                return None;
            }
            if sk == key {
                return Some(sv as usize);
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn insert_unique(&mut self, key: u64, val: u32) -> bool {
        let mut i = self.slot_index(key);
        loop {
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            if slot.1 == u32::MAX {
                *slot = (key, val);
                return true;
            }
            if slot.0 == key {
                return false;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline(always)]
    fn add_term(&mut self, key: u64, val: C64, next: &mut Vec<(u64, C64)>) {
        let mut i = self.slot_index(key);
        loop {
            let slot = unsafe { self.slots.get_unchecked_mut(i) };
            if slot.1 == u32::MAX {
                let idx = next.len();
                *slot = (key, idx as u32);
                next.push((key, val));
                return;
            }
            if slot.0 == key {
                let idx = slot.1 as usize;
                next[idx].1 = next[idx].1.add(val);
                return;
            }
            i = (i + 1) & self.mask;
        }
    }
}

#[inline]
fn key_low_mask(k: usize) -> u64 {
    if k >= 64 {
        u64::MAX
    } else {
        (1u64 << k) - 1
    }
}

#[inline]
fn key_bit(key: u64, d: usize) -> u8 {
    ((key >> d) & 1) as u8
}

/// First qubit `b < n` with `q.xbit(b)` and `b not in free` (stack-buffered for `n <= 1024`).
#[inline]
fn first_x_off_free(q: &Pauli, n: usize, free: &[usize]) -> Option<usize> {
    let nw = words_for(n);
    if nw <= 16 {
        let mut free_mask = [0u64; 16];
        for &f in free {
            free_mask[f >> 6] |= 1u64 << (f & 63);
        }
        for w in 0..nw {
            let mut m = q.x[w] & !free_mask[w];
            if w == nw - 1 && (n & 63) != 0 {
                m &= (1u64 << (n & 63)) - 1;
            }
            if m != 0 {
                return Some((w << 6) + m.trailing_zeros() as usize);
            }
        }
        None
    } else {
        let mut free_mask = vec![0u64; nw];
        for &f in free {
            free_mask[f >> 6] |= 1u64 << (f & 63);
        }
        for w in 0..nw {
            let mut m = q.x[w] & !free_mask[w];
            if w == nw - 1 && (n & 63) != 0 {
                m &= (1u64 << (n & 63)) - 1;
            }
            if m != 0 {
                return Some((w << 6) + m.trailing_zeros() as usize);
            }
        }
        None
    }
}

/// Parity of `sum_{a: q.zbit(a)} eps[a]` via sparse set-bit iteration over `q.z`.
#[inline]
fn eps_z_parity(q: &Pauli, eps: &[u8]) -> u8 {
    let mut par = 0u8;
    for (w, &bits) in q.z.iter().enumerate() {
        let mut m = bits;
        let base = w << 6;
        while m != 0 {
            let a = base + m.trailing_zeros() as usize;
            m &= m - 1;
            par ^= eps[a];
        }
    }
    par & 1
}

/// Packed free-set X mask `y` where bit `d` is `q.xbit(free[d])`.
#[inline]
fn free_x_bits(q: &Pauli, free: &[usize]) -> u64 {
    let mut y = 0u64;
    for (d, &f) in free.iter().enumerate() {
        if q.xbit(f) {
            y |= 1u64 << d;
        }
    }
    y
}

/// Packed free-set Z mask where bit `d` is `q.zbit(free[d])`.
#[inline]
fn free_z_bits(q: &Pauli, free: &[usize]) -> u64 {
    let mut z = 0u64;
    for (d, &f) in free.iter().enumerate() {
        if q.zbit(f) {
            z |= 1u64 << d;
        }
    }
    z
}

/// Shared-frame stabilizer superposition `|phi> = sum_x c_x (prod_{d: x_d=1} D_{free[d]}) |ref>`.
#[derive(Debug, Clone)]
pub struct FramedSuperposition {
    /// Symplectic Clifford frame (`x_row[a] = U X_a U^\dagger`, `z_row[a] = U Z_a U^\dagger`).
    pub frame: CliffordTableau,
    /// Reference stabilizer eigenvalue bits (`z_row[a] |ref> = (-1)^{eps[a]} |ref>`).
    pub eps: Vec<u8>,
    /// Distinguished destabilizer indices (`free.len() <= 64`, unique in `0..n`).
    pub free: Vec<usize>,
    /// Sparse `(sigma_key, coeff)` entries in iteration order (bit `d` of `sigma_key` toggles `x_row[free[d]]`).
    pub entries: Vec<(u64, C64)>,
}

/// Result of a single-qubit reference read (`reference_read` / `reference_read_toward`).
#[derive(Debug, Clone, Copy)]
pub struct RefReadResult {
    /// Reference outcome `+1` or `-1`.
    pub out: i8,
    /// Pre-collapse Born probabilities `P(+1)` and `P(-1)`.
    pub pp: f64,
    pub pm: f64,
    /// True iff both `pp > 1e-12` and `pm > 1e-12`.
    pub is_coin: bool,
    /// True iff `U^\dagger P U` has zero X-bits (commutes with all frame Z stabilizers).
    pub commuting: bool,
    /// Branch count `chi` before collapse.
    pub chi_pre: usize,
}

impl FramedSuperposition {
    /// Computational basis state `|0...0>` on `n` qubits (`chi = 1`, `free = []`).
    pub fn computational_zero(n: usize) -> Self {
        Self {
            frame: CliffordTableau::identity_with_dual(n),
            eps: vec![0u8; n],
            free: Vec::new(),
            entries: vec![(0u64, C64::ONE)],
        }
    }

    /// Construct and validate a `FramedSuperposition` from explicit frame rows, `eps`, `free`, and `entries`.
    pub fn from_rows(
        x_row: Vec<Pauli>,
        z_row: Vec<Pauli>,
        eps: Vec<u8>,
        free: Vec<usize>,
        entries: Vec<(u64, C64)>,
    ) -> Result<Self> {
        let frame = CliffordTableau::from_rows(x_row, z_row)?;
        let n = frame.n;
        if eps.len() != n {
            return Err(XtimError::InvalidArg(format!(
                "FramedSuperposition::from_rows: eps len {} != n={n}",
                eps.len()
            )));
        }
        if free.len() > 64 {
            return Err(XtimError::InvalidArg(format!(
                "FramedSuperposition::from_rows: free len {} exceeds 64-bit key width",
                free.len()
            )));
        }
        let mut seen_f = vec![false; n];
        for &f in &free {
            if f >= n {
                return Err(XtimError::InvalidArg(format!(
                    "FramedSuperposition::from_rows: free index {f} out of range 0..{n}"
                )));
            }
            if seen_f[f] {
                return Err(XtimError::InvalidArg(format!(
                    "FramedSuperposition::from_rows: duplicate free index {f}"
                )));
            }
            seen_f[f] = true;
        }
        if entries.is_empty() {
            return Err(XtimError::InvalidArg(
                "FramedSuperposition::from_rows: entries must be non-empty".into(),
            ));
        }
        let mask = key_low_mask(free.len());
        let mut seen_k = FastKeyTable::with_capacity_for(entries.len());
        let mut norm2 = 0.0;
        for &(k, c) in &entries {
            if (k & !mask) != 0 {
                return Err(XtimError::InvalidArg(format!(
                    "FramedSuperposition::from_rows: entry key {k:#x} has bits above k={}",
                    free.len()
                )));
            }
            if !seen_k.insert_unique(k, 0) {
                return Err(XtimError::InvalidArg(format!(
                    "FramedSuperposition::from_rows: duplicate entry key {k:#x}"
                )));
            }
            norm2 += c.norm_sqr();
        }
        if !((norm2 - 1.0).abs() <= 1e-6) {
            return Err(XtimError::InvalidArg(format!(
                "FramedSuperposition::from_rows: state not unit-normalized (norm^2 = {norm2})"
            )));
        }
        let mut st = Self {
            frame,
            eps: eps.into_iter().map(|b| b & 1).collect(),
            free,
            entries,
        };
        st.canonicalise();
        Ok(st)
    }

    /// Execute a noiseless Clifford + `{T, T_DAG, CS, CS_DAG, CCZ, CH}` circuit starting from `|0...0>`,
    /// capping branch count at `max_chi`. Measurement instructions are rejected (use `defer_measurements`
    /// or `measure_pauli` directly); `Reset` resets a qubit via Z-measurement at `u = 0.0` + conditional X.
    pub fn from_circuit(circuit: &Circuit, max_chi: usize) -> Result<Self> {
        let mut st = Self::computational_zero(circuit.n);
        for ins in &circuit.stream {
            match ins {
                InstrKind::Gate { gate, targets, .. } => {
                    let q0 = targets[0] as usize;
                    let q1 = targets[1] as usize;
                    let q2 = targets[2] as usize;
                    match *gate {
                        GateKind::H
                        | GateKind::S
                        | GateKind::Sdg
                        | GateKind::X
                        | GateKind::Y
                        | GateKind::Z
                        | GateKind::CX
                        | GateKind::CZ => {
                            st.apply_clifford(*gate, q0, q1)?;
                        }
                        GateKind::T => st.apply_t(q0, max_chi)?,
                        GateKind::TDag => st.apply_tdg(q0, max_chi)?,
                        GateKind::CS => st.apply_cs(q0, q1, max_chi)?,
                        GateKind::CSDag => st.apply_csdg(q0, q1, max_chi)?,
                        GateKind::CCZ => st.apply_ccz(q0, q1, q2, max_chi)?,
                        GateKind::CH => st.apply_ch(q0, q1, max_chi)?,
                    }
                }
                InstrKind::Reset { qubit } => {
                    let q = *qubit;
                    let pz = Pauli::single(st.n(), PauliBasis::Z, q);
                    let m = st.measure_pauli(&pz, 0.0);
                    if m == -1 {
                        st.apply_clifford(GateKind::X, q, 0)?;
                    }
                }
                InstrKind::Measure { .. } => {
                    return Err(XtimError::InvalidArg(
                        "FramedSuperposition::from_circuit: Measure not allowed in unitary state build (defer measurements first)"
                            .into(),
                    ));
                }
                InstrKind::IfBegin { .. } | InstrKind::IfEnd => {
                    return Err(XtimError::InvalidArg(
                        "FramedSuperposition::from_circuit: unresolved IF branch (resolve_branches first)"
                            .into(),
                    ));
                }
                InstrKind::Noise(_)
                | InstrKind::Observable(_)
                | InstrKind::ControlledPauli { .. } => {}
            }
        }
        Ok(st)
    }

    #[inline]
    pub fn n(&self) -> usize {
        self.frame.n
    }

    #[inline]
    pub fn k(&self) -> usize {
        self.free.len()
    }

    #[inline]
    pub fn chi(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn norm2(&self) -> f64 {
        self.entries.iter().map(|(_, c)| c.norm_sqr()).sum()
    }

    /// Normalize `entries` to unit norm in place.
    pub fn normalize(&mut self) {
        let n2 = self.norm2();
        if n2 > 0.0 {
            let inv = 1.0 / n2.sqrt();
            for (_, c) in &mut self.entries {
                *c = c.scale(inv);
            }
        }
    }

    /// Multiply every branch amplitude by a global scalar `g`.
    pub fn scale_global(&mut self, g: C64) {
        for (_, c) in &mut self.entries {
            *c = c.mul(g);
        }
    }

    /// Tensor `k` fresh `|0>` qubits onto the end (`n..n+k`).
    pub fn grow_identity_qubits(&mut self, k: usize) {
        if k == 0 {
            return;
        }
        self.frame.grow_identity_qubits(k);
        self.eps.resize(self.frame.n, 0);
    }

    /// Tensor product `self \otimes other` (requiring `self.k() + other.k() <= 64`).
    pub fn tensor(&self, other: &FramedSuperposition) -> Result<FramedSuperposition> {
        let k1 = self.k();
        let k2 = other.k();
        if k1 + k2 > 64 {
            return Err(XtimError::InvalidArg(format!(
                "FramedSuperposition::tensor: combined free width {} exceeds 64",
                k1 + k2
            )));
        }
        let n1 = self.n();
        let frame = self.frame.tensor(&other.frame);
        let mut eps = self.eps.clone();
        eps.extend_from_slice(&other.eps);
        let mut free = self.free.clone();
        for &f in &other.free {
            free.push(n1 + f);
        }
        let mut entries = Vec::with_capacity(self.entries.len() * other.entries.len());
        for &(x1, c1) in &self.entries {
            for &(x2, c2) in &other.entries {
                let c = c1.mul(c2);
                if c.norm_sqr() >= PRUNE_TOL2 {
                    entries.push((x1 | (x2 << k1), c));
                }
            }
        }
        Ok(FramedSuperposition {
            frame,
            eps,
            free,
            entries,
        })
    }

    // ------------------------------------------------------------------------
    // Unitary gates (Clifford + Pauli rotations)
    // ------------------------------------------------------------------------

    /// Apply an elementary Clifford gate (`H, S, Sdg, X, Y, Z, CX, CZ`) in O(n), leaving
    /// `eps`, `free`, and `entries` untouched.
    pub fn apply_clifford(&mut self, kind: GateKind, a: usize, b: usize) -> Result<()> {
        match kind {
            GateKind::H
            | GateKind::S
            | GateKind::Sdg
            | GateKind::X
            | GateKind::Y
            | GateKind::Z => {
                if a >= self.n() {
                    return Err(XtimError::InvalidArg(format!(
                        "apply_clifford: qubit {a} out of range 0..{}",
                        self.n()
                    )));
                }
                self.frame.left_gate(CliffGate::g1(kind, a));
                Ok(())
            }
            GateKind::CX | GateKind::CZ => {
                if a >= self.n() || b >= self.n() || a == b {
                    return Err(XtimError::InvalidArg(format!(
                        "apply_clifford: invalid 2q targets ({a}, {b}) for n={}",
                        self.n()
                    )));
                }
                self.frame.left_gate(CliffGate::g2(kind, a, b));
                Ok(())
            }
            _ => Err(XtimError::InvalidArg(format!(
                "apply_clifford: gate {kind:?} is not a Clifford gate"
            ))),
        }
    }

    /// Apply a batched diagonal Clifford `X^v * (prod CZ) * (prod S^{a_q})` directly to the frame.
    pub fn apply_diag_clifford(&mut self, a: &[u8], cz: &[(usize, usize)], v: &[u8]) {
        self.frame.conjugate_by_diag_clifford(a, cz, v);
    }

    /// Pullback of a Z-product `prod_{q in qs} Z_q` without allocating intermediate `Pauli`s
    /// Direct O(|qs| * nw) pullback of a pure-Z product `prod_{q in qs} Z_q`.
    #[inline]
    fn pullback_z_prod(&self, qs: &[usize]) -> Pauli {
        self.frame.pullback_z_prod(qs)
    }

    /// Core frame-space rotation `global_phase * (cos(theta) I - i sin(theta) U Q U^\dagger)`.
    fn apply_pauli_rotation_q(
        &mut self,
        mut q: Pauli,
        theta: f64,
        global_phase: Option<C64>,
        max_chi: usize,
    ) -> Result<()> {
        let n = self.n();
        let mut promoted = false;
        if let Some(j) = first_x_off_free(&q, n, &self.free) {
            if self.free.len() >= 64 {
                return Err(XtimError::InvalidArg(
                    "apply_pauli_rotation: free register exceeds 64-bit key width".into(),
                ));
            }
            // Clean all other rows b != j with q.xbit(b) in one O(n * nw) batch right-CNOT:
            // Zrow[b] *= Zrow[j], eps[b] ^= eps[j], Xrow[j] *= prod Xrow[b], updating `inv_signs` in-place.
            let ej = self.eps[j];
            let nw = q.x.len();
            self.frame.apply_row_cnot_batch(j, &q.x);
            for w in 0..nw {
                let mut m = q.x[w];
                let base = w << 6;
                while m != 0 {
                    let b = base + m.trailing_zeros() as usize;
                    m &= m - 1;
                    if b == j {
                        continue;
                    }
                    self.eps[b] ^= ej;
                    q.conj_cx(j, b);
                }
            }
            self.free.push(j);
            promoted = true;
            debug_assert!(first_x_off_free(&q, n, &self.free).is_none());
        }

        let y = free_x_bits(&q, &self.free);
        let z_mask = free_z_bits(&q, &self.free);
        let p0 = eps_z_parity(&q, &self.eps);
        let mut c = IPOW4[(q.phase & 3) as usize];
        if p0 != 0 {
            c = c.scale(-1.0);
        }

        let mut ca = C64::new(theta.cos(), 0.0);
        let mut cb = C64::new(0.0, -theta.sin()).mul(c);
        if let Some(g) = global_phase {
            ca = ca.mul(g);
            cb = cb.mul(g);
        }

        if y == 0 {
            // Diagonal in branch keys: in-place O(chi) update with zero allocation.
            let c_plus = ca.add(cb);
            let c_minus = ca.sub(cb);
            for (x, amp) in &mut self.entries {
                let mult = if ((*x & z_mask).count_ones() & 1) != 0 {
                    c_minus
                } else {
                    c_plus
                };
                *amp = mult.mul(*amp);
            }
            self.entries.retain(|&(_, amp)| amp.norm_sqr() >= PRUNE_TOL2);
            if self.entries.len() > max_chi {
                return Err(XtimError::InvalidArg(format!(
                    "apply_pauli_rotation: branch count {} exceeds max_chi={max_chi}",
                    self.entries.len()
                )));
            }
            self.canonicalise();
            return Ok(());
        }

        if promoted {
            // Newly promoted free bit is 0 in every existing key and 1 in `y`, so `{x}` and `{x ^ y}`
            // are strictly disjoint — zero hashing needed!
            let mut next: Vec<(u64, C64)> = Vec::with_capacity(self.entries.len() * 2);
            for &(x, amp) in &self.entries {
                let v0 = ca.mul(amp);
                if v0.norm_sqr() >= PRUNE_TOL2 {
                    next.push((x, v0));
                }
                let sgn = if ((x & z_mask).count_ones() & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                let v1 = cb.scale(sgn).mul(amp);
                if v1.norm_sqr() >= PRUNE_TOL2 {
                    next.push((x ^ y, v1));
                }
            }
            if next.len() > max_chi {
                return Err(XtimError::InvalidArg(format!(
                    "apply_pauli_rotation: branch count {} exceeds max_chi={max_chi}",
                    next.len()
                )));
            }
            self.entries = next;
            self.canonicalise();
            return Ok(());
        }

        // General non-diagonal case: combine `ca * alpha + cb * shift_y(diag_z(alpha))` via FastKeyTable.
        let mut table = FastKeyTable::with_capacity_for(self.entries.len() * 2);
        let mut next: Vec<(u64, C64)> = Vec::with_capacity(self.entries.len() * 2);
        for &(x, amp) in &self.entries {
            table.add_term(x, ca.mul(amp), &mut next);
            let sgn = if ((x & z_mask).count_ones() & 1) != 0 {
                -1.0
            } else {
                1.0
            };
            table.add_term(x ^ y, cb.scale(sgn).mul(amp), &mut next);
        }
        next.retain(|&(_, amp)| amp.norm_sqr() >= PRUNE_TOL2);
        if next.len() > max_chi {
            return Err(XtimError::InvalidArg(format!(
                "apply_pauli_rotation: branch count {} exceeds max_chi={max_chi}",
                next.len()
            )));
        }
        self.entries = next;
        self.canonicalise();
        Ok(())
    }

    /// Apply an arbitrary Hermitian Pauli rotation `exp(-i * theta * P) = cos(theta) I - i sin(theta) P`.
    ///
    /// If `Q = U^\dagger P U` anticommutes with an active (non-free) stabilizer, a single symplectic
    /// cleanup promotes one pivot row into `free`; otherwise the frame is untouched and the rotation
    /// acts purely on `entries`, followed by `canonicalise()`.
    pub fn apply_pauli_rotation(&mut self, p: &Pauli, theta: f64, max_chi: usize) -> Result<()> {
        if p.n != self.n() {
            return Err(XtimError::InvalidArg(format!(
                "apply_pauli_rotation: Pauli width {} != n={}",
                p.n,
                self.n()
            )));
        }
        if p.herm_sign() < 0 {
            return Err(XtimError::InvalidArg(
                "apply_pauli_rotation: Pauli operator must be Hermitian".into(),
            ));
        }
        let q = self.frame.pullback(p);
        self.apply_pauli_rotation_q(q, theta, None, max_chi)
    }

    /// Apply `T = diag(1, e^{i pi/4})` on qubit `q` (exact global phase).
    pub fn apply_t(&mut self, q: usize, max_chi: usize) -> Result<()> {
        let qf = self.frame.pullback_single(PauliBasis::Z, q);
        self.apply_pauli_rotation_q(qf, PI / 8.0, Some(C64::polar(1.0, PI / 8.0)), max_chi)
    }

    /// Apply `T^\dagger = diag(1, e^{-i pi/4})` on qubit `q` (exact global phase).
    pub fn apply_tdg(&mut self, q: usize, max_chi: usize) -> Result<()> {
        let qf = self.frame.pullback_single(PauliBasis::Z, q);
        self.apply_pauli_rotation_q(qf, -PI / 8.0, Some(C64::polar(1.0, -PI / 8.0)), max_chi)
    }

    /// Apply `CS = diag(1, 1, 1, i)` on `(a, b)` (exact global phase).
    pub fn apply_cs(&mut self, a: usize, b: usize, max_chi: usize) -> Result<()> {
        let qa = self.frame.pullback_single(PauliBasis::Z, a);
        self.apply_pauli_rotation_q(qa, PI / 8.0, None, max_chi)?;
        let qb = self.frame.pullback_single(PauliBasis::Z, b);
        self.apply_pauli_rotation_q(qb, PI / 8.0, None, max_chi)?;
        let qab = self.pullback_z_prod(&[a, b]);
        self.apply_pauli_rotation_q(qab, -PI / 8.0, Some(C64::polar(1.0, PI / 8.0)), max_chi)
    }

    /// Apply `CS^\dagger = diag(1, 1, 1, -i)` on `(a, b)` (exact global phase).
    pub fn apply_csdg(&mut self, a: usize, b: usize, max_chi: usize) -> Result<()> {
        let qa = self.frame.pullback_single(PauliBasis::Z, a);
        self.apply_pauli_rotation_q(qa, -PI / 8.0, None, max_chi)?;
        let qb = self.frame.pullback_single(PauliBasis::Z, b);
        self.apply_pauli_rotation_q(qb, -PI / 8.0, None, max_chi)?;
        let qab = self.pullback_z_prod(&[a, b]);
        self.apply_pauli_rotation_q(qab, PI / 8.0, Some(C64::polar(1.0, -PI / 8.0)), max_chi)
    }

    /// Apply `CCZ = diag(1,...,1,-1)` on `(a, b, c)` (exact global phase).
    pub fn apply_ccz(&mut self, a: usize, b: usize, c: usize, max_chi: usize) -> Result<()> {
        let qa = self.frame.pullback_single(PauliBasis::Z, a);
        self.apply_pauli_rotation_q(qa, PI / 8.0, None, max_chi)?;
        let qb = self.frame.pullback_single(PauliBasis::Z, b);
        self.apply_pauli_rotation_q(qb, PI / 8.0, None, max_chi)?;
        let qc = self.frame.pullback_single(PauliBasis::Z, c);
        self.apply_pauli_rotation_q(qc, PI / 8.0, None, max_chi)?;
        let qab = self.pullback_z_prod(&[a, b]);
        self.apply_pauli_rotation_q(qab, -PI / 8.0, None, max_chi)?;
        let qac = self.pullback_z_prod(&[a, c]);
        self.apply_pauli_rotation_q(qac, -PI / 8.0, None, max_chi)?;
        let qbc = self.pullback_z_prod(&[b, c]);
        self.apply_pauli_rotation_q(qbc, -PI / 8.0, None, max_chi)?;
        let qabc = self.pullback_z_prod(&[a, b, c]);
        self.apply_pauli_rotation_q(qabc, PI / 8.0, Some(C64::polar(1.0, PI / 8.0)), max_chi)
    }

    /// Apply `CH(c, t) = R_y(+pi/4)_t * CZ(c, t) * R_y(-pi/4)_t` (exact global phase).
    pub fn apply_ch(&mut self, c: usize, t: usize, max_chi: usize) -> Result<()> {
        let qy0 = self.frame.pullback_single(PauliBasis::Y, t);
        self.apply_pauli_rotation_q(qy0, -PI / 8.0, None, max_chi)?;
        self.apply_clifford(GateKind::CZ, c, t)?;
        let qy1 = self.frame.pullback_single(PauliBasis::Y, t);
        self.apply_pauli_rotation_q(qy1, PI / 8.0, None, max_chi)
    }

    // ------------------------------------------------------------------------
    // Certified stabilizers & exact Pauli expectations / Born probabilities
    // ------------------------------------------------------------------------

    /// Exact `+1` Pauli stabilizers of `|phi>` certified directly from the frame (`a not in free`):
    /// `(-1)^{eps[a]} * z_row[a]`.
    pub fn certified_stabilizers(&self) -> Vec<Pauli> {
        let n = self.n();
        let mut is_free = vec![false; n];
        for &f in &self.free {
            is_free[f] = true;
        }
        let mut gens = Vec::with_capacity(n - self.k());
        for a in 0..n {
            if is_free[a] {
                continue;
            }
            let mut g = self.frame.z_row_pauli(a);
            if self.eps[a] != 0 {
                g.phase = (g.phase + 2) & 3;
            }
            gens.push(g);
        }
        gens
    }

    /// Sparse form of `certified_stabilizers()` without intermediate dense `Pauli` clones.
    pub fn certified_stabilizers_sparse(&self) -> Vec<SparsePauli> {
        let n = self.n();
        let mut is_free = vec![false; n];
        for &f in &self.free {
            is_free[f] = true;
        }
        let mut gens = Vec::with_capacity(n - self.k());
        for a in 0..n {
            if is_free[a] {
                continue;
            }
            gens.push(self.frame.z_row_sparse(a, self.eps[a] != 0));
        }
        gens
    }

    /// Exact expectation `<phi|P|phi>` for a Hermitian Pauli `P` (real in `[-1, 1]`).
    pub fn expectation(&self, p: &Pauli) -> f64 {
        let q = self.frame.pullback(p);
        self.expectation_frame(&q)
    }

    /// Exact expectation `<phi|P_q|phi>` for a single-qubit Hermitian lab Pauli on wire `q`.
    pub fn expectation_single(&self, basis: PauliBasis, q: usize) -> f64 {
        let qf = self.frame.pullback_single(basis, q);
        self.expectation_frame(&qf)
    }

    /// Exact expectation `<phi|U Q U^\dagger|phi>` given frame-conjugated Hermitian Pauli `Q = U^\dagger P U`.
    pub fn expectation_frame(&self, q: &Pauli) -> f64 {
        if first_x_off_free(q, self.n(), &self.free).is_some() {
            return 0.0;
        }
        let y = free_x_bits(q, &self.free);
        let z_mask = free_z_bits(q, &self.free);
        let par = eps_z_parity(q, &self.eps);
        let mut c = IPOW4[(q.phase & 3) as usize];
        if par != 0 {
            c = c.scale(-1.0);
        }

        let nrm2 = self.norm2();
        if nrm2 < 1e-30 {
            return 0.0;
        }
        let inner = self.inner_with_shift_diag(y, z_mask);
        (c.mul(inner)).re / nrm2
    }

    /// Exact `<phi|P|phi>` for an arbitrary (possibly non-Hermitian) Pauli `P = i^{phase} X^x Z^z`.
    pub fn pauli_expectation(&self, p: &Pauli) -> C64 {
        let d = (p.xz_overlap() & 3) as u8;
        let ph = p.phase.wrapping_sub(d) & 3;
        let mut q = self.frame.pullback(p);
        q.phase = q.phase.wrapping_sub(ph) & 3;
        let (pp, pm) = self.born_probabilities_frame(&q);
        let h_exp = pp - pm;
        IPOW4[ph as usize].scale(h_exp)
    }

    /// Exact Born `(P(+1), P(-1))` for Hermitian lab Pauli `P`.
    pub fn born_probabilities(&self, p: &Pauli) -> (f64, f64) {
        let q = self.frame.pullback(p);
        self.born_probabilities_frame(&q)
    }

    /// Exact Born `(P(+1), P(-1))` for Hermitian frame Pauli `Q = U^\dagger P U`.
    /// Matches C++ `framed_born_from_conjugated`, including exact `(1.0, 0.0)` / `(0.0, 1.0)`
    /// when `Q` is Z-only with zero support on `free`, and exact `(0.5, 0.5)` when `Q` has X off `free`.
    pub fn born_probabilities_frame(&self, q: &Pauli) -> (f64, f64) {
        let any_x = q.x.iter().any(|&w| w != 0);
        if !any_x {
            let mut s0: i32 = if (q.phase & 3) == 2 { -1 } else { 1 };
            if eps_z_parity(q, &self.eps) != 0 {
                s0 = -s0;
            }
            let qmask = free_z_bits(q, &self.free);
            if qmask == 0 {
                return if s0 == 1 { (1.0, 0.0) } else { (0.0, 1.0) };
            }
            let mut pp = 0.0;
            let mut tot = 0.0;
            for &(key, amp) in &self.entries {
                let n2 = amp.norm_sqr();
                tot += n2;
                let lam = if ((key & qmask).count_ones() & 1) != 0 {
                    -s0
                } else {
                    s0
                };
                if lam == 1 {
                    pp += n2;
                }
            }
            let pp = if tot > 1e-30 {
                (pp / tot).clamp(0.0, 1.0)
            } else {
                0.5
            };
            return (pp, 1.0 - pp);
        }
        let exp_p = self.expectation_frame(q).clamp(-1.0, 1.0);
        let pp = (0.5 * (1.0 + exp_p)).clamp(0.0, 1.0);
        (pp, 1.0 - pp)
    }

    /// Sparse overload of `born_probabilities_frame` (`O(|Q| + |free| log |Q|)` for Z-only `Q`).
    pub fn born_probabilities_frame_sparse(&self, q: &SparsePauli) -> (f64, f64) {
        if !q.x.is_empty() {
            return self.born_probabilities_frame(&q.to_dense());
        }
        let mut s0: i32 = if (q.phase & 3) == 2 { -1 } else { 1 };
        for &a in &q.z {
            if self.eps[a as usize] != 0 {
                s0 = -s0;
            }
        }
        let mut qmask = 0u64;
        for (d, &f) in self.free.iter().enumerate() {
            if q.z.binary_search(&(f as u32)).is_ok() {
                qmask |= 1u64 << d;
            }
        }
        if qmask == 0 {
            return if s0 == 1 { (1.0, 0.0) } else { (0.0, 1.0) };
        }
        let mut pp = 0.0;
        let mut pm = 0.0;
        for &(key, amp) in &self.entries {
            let lam = if ((key & qmask).count_ones() & 1) != 0 {
                -s0
            } else {
                s0
            };
            let w = amp.norm_sqr();
            if lam == 1 {
                pp += w;
            } else {
                pm += w;
            }
        }
        let tot = pp + pm;
        if tot <= 0.0 {
            return (0.5, 0.5);
        }
        let pp = (pp / tot).clamp(0.0, 1.0);
        (pp, 1.0 - pp)
    }

    /// Born `+1` probability `(1 + <P>)/2` without collapsing, matching `measure_pauli(P, u)`.
    pub fn born_p1(&self, p: &Pauli) -> f64 {
        self.born_probabilities(p).0
    }

    /// Compute `<alpha | shift_y(diag_{(-1)^z_mask}(alpha))> = sum_i conj(a_i) * (-1)^{popcount(x_j & z_mask)} * a_j`
    /// where `x_j = x_i ^ y`.
    fn inner_with_shift_diag(&self, y: u64, z_mask: u64) -> C64 {
        let entries = &self.entries;
        let x = entries.len();
        if y == 0 {
            let mut re = 0.0;
            for &(xi, ai) in entries {
                let n2 = ai.norm_sqr();
                if ((xi & z_mask).count_ones() & 1) != 0 {
                    re -= n2;
                } else {
                    re += n2;
                }
            }
            return C64::new(re, 0.0);
        }
        let same_pair_sign = ((y & z_mask).count_ones() & 1) == 0;
        let mut acc_re = 0.0;
        let mut acc_im = 0.0;
        if x < PARTNER_HASH_CHI_MIN {
            for i in 0..x {
                let (xi, ai) = entries[i];
                let target = xi ^ y;
                for &(xj, aj) in &entries[i + 1..] {
                    if xj == target {
                        let sgn = if ((xj & z_mask).count_ones() & 1) != 0 {
                            -2.0
                        } else {
                            2.0
                        };
                        let p = ai.conj().mul(aj);
                        if same_pair_sign {
                            acc_re += sgn * p.re;
                        } else {
                            acc_im += sgn * p.im;
                        }
                        break;
                    }
                }
            }
        } else {
            let mut table = FastKeyTable::with_capacity_for(x);
            for (j, &(xj, _)) in entries.iter().enumerate() {
                table.insert_unique(xj, j as u32);
            }
            for (i, &(xi, ai)) in entries.iter().enumerate() {
                let target = xi ^ y;
                if let Some(j) = table.get(target) {
                    if j > i {
                        let aj = entries[j].1;
                        let sgn = if ((target & z_mask).count_ones() & 1) != 0 {
                            -2.0
                        } else {
                            2.0
                        };
                        let p = ai.conj().mul(aj);
                        if same_pair_sign {
                            acc_re += sgn * p.re;
                        } else {
                            acc_im += sgn * p.im;
                        }
                    }
                }
            }
        }
        C64::new(acc_re, acc_im)
    }

    // ------------------------------------------------------------------------
    // Canonicalization & Measurement
    // ------------------------------------------------------------------------

    /// Re-select a minimal independent `free` basis in frame coordinates (tableau-only,
    /// matching C++ `framed_canonicalise`), pruning near-zero entries first.
    ///
    /// Uses stack-allocated 64-row GF(2) row-space RREF with O(chi) full-rank early exit,
    /// live-`dual` `apply_row_cnot` cleanup, and branchless `PextPlan` key compaction.
    pub fn canonicalise(&mut self) {
        self.entries.retain(|&(_, c)| c.norm_sqr() >= PRUNE_TOL2);
        let r = self.free.len();
        let x = self.entries.len();
        if r == 0 || x == 0 {
            return;
        }
        let base_key = self.entries[0].0;

        // Forward lowest-bit echelon on the row space of { key_i ^ base_key : i = 1..x }.
        let mut basis = [0u64; 64];
        let mut rank = 0usize;
        for &(k, _) in &self.entries[1..] {
            let mut row = k ^ base_key;
            while row != 0 {
                let p = row.trailing_zeros() as usize;
                let bp = basis[p];
                if bp != 0 {
                    row ^= bp;
                } else {
                    basis[p] = row;
                    rank += 1;
                    break;
                }
            }
            if rank == r {
                // All `r` free columns are linearly independent: frame, free, and keys unchanged.
                return;
            }
        }

        // Back-reduce `basis` into RREF so column `c` of `basis[p]` directly gives the coefficient
        // of pivot `p` in the linear expansion of non-pivot column `c`.
        for p in (0..r).rev() {
            let bp = basis[p];
            if bp == 0 {
                continue;
            }
            for q in 0..p {
                if basis[q] != 0 && ((basis[q] >> p) & 1) != 0 {
                    basis[q] ^= bp;
                }
            }
        }

        let mut pivot_mask = 0u64;
        for c in 0..r {
            if basis[c] != 0 {
                pivot_mask |= 1u64 << c;
                continue;
            }
            let fc = self.free[c];
            let mut k0_c = key_bit(base_key, c);
            for p in 0..c {
                if basis[p] != 0 && ((basis[p] >> c) & 1) != 0 {
                    let fp = self.free[p];
                    self.frame.apply_row_cnot(fp, fc);
                    self.eps[fc] ^= self.eps[fp];
                    k0_c ^= key_bit(base_key, p);
                }
            }
            if k0_c != 0 {
                self.eps[fc] ^= 1;
            }
        }

        // Compact `self.free` in place and pack entry keys to the pivot columns via `PextPlan`.
        let mut out_len = 0usize;
        for c in 0..r {
            if ((pivot_mask >> c) & 1) != 0 {
                self.free[out_len] = self.free[c];
                out_len += 1;
            }
        }
        self.free.truncate(out_len);

        if pivot_mask == 0 {
            for (key, _) in &mut self.entries {
                *key = 0;
            }
        } else {
            let plan = PextPlan::new(pivot_mask);
            for (key, _) in &mut self.entries {
                *key = plan.apply(*key);
            }
        }
    }

    /// Core projective measurement given lab Pauli `p` (optional if guaranteed Case (b)) and
    /// precomputed frame pullback `q = U^\dagger P U`, with optional pre-decided `forced` outcome.
    fn measure_pauli_with_q(&mut self, p: Option<&Pauli>, q: &Pauli, u: f64, forced: Option<i8>) -> i8 {
        let n = self.n();
        if let Some(j) = first_x_off_free(q, n, &self.free) {
            // Case (a): anticommuting with an active stabilizer S_j = (-1)^{eps[j]} Zrow[j].
            let p = p.expect("measure_pauli_with_q: lab Pauli required for active-pivot collapse");
            let eps_out: i8 = forced.unwrap_or_else(|| if u < 0.5 { 1 } else { -1 });
            let mut newpiv = p.clone();
            if eps_out == -1 {
                newpiv.phase = (newpiv.phase + 2) & 3;
            }
            self.frame
                .collapse_measurement_pivot(j, q, &newpiv, &mut self.eps);
            return eps_out;
        }

        // Case (b): Q commutes with all active stabilizers -> pure container projection.
        let y = free_x_bits(q, &self.free);
        let z_mask = free_z_bits(q, &self.free);
        let par = eps_z_parity(q, &self.eps);
        let mut c = IPOW4[(q.phase & 3) as usize];
        if par != 0 {
            c = c.scale(-1.0);
        }

        let eps_out: i8 = match forced {
            Some(v) => v,
            None => {
                let nrm2 = self.norm2();
                let exp_p = if nrm2 >= 1e-30 {
                    ((c.mul(self.inner_with_shift_diag(y, z_mask))).re / nrm2).clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                let pp = 0.5 * (1.0 + exp_p);
                if u < pp { 1 } else { -1 }
            }
        };

        // Project: alpha <- alpha + (eps_out * c) * shift_y(diag_z(alpha)), then normalize & canonicalise.
        let factor = c.scale(eps_out as f64);
        if y == 0 {
            let f_plus = C64::ONE.add(factor);
            let f_minus = C64::ONE.sub(factor);
            for (x, amp) in &mut self.entries {
                let mult = if ((*x & z_mask).count_ones() & 1) != 0 {
                    f_minus
                } else {
                    f_plus
                };
                *amp = mult.mul(*amp);
            }
            self.entries.retain(|&(_, amp)| amp.norm_sqr() >= PRUNE_TOL2);
        } else {
            let mut table = FastKeyTable::with_capacity_for(self.entries.len() * 2);
            let mut next: Vec<(u64, C64)> = Vec::with_capacity(self.entries.len() * 2);
            for &(x, amp) in &self.entries {
                table.add_term(x, amp, &mut next);
                let sgn = if ((x & z_mask).count_ones() & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                table.add_term(x ^ y, factor.scale(sgn).mul(amp), &mut next);
            }
            next.retain(|&(_, amp)| amp.norm_sqr() >= PRUNE_TOL2);
            self.entries = next;
        }
        self.normalize();
        self.canonicalise();
        eps_out
    }

    /// Projectively measure Hermitian Pauli `P` with uniform draw `u in [0, 1)`, returning
    /// outcome `+1` (iff `u < p_+`) or `-1`, mutating `self` to the exact normalized post-state.
    ///
    /// - Case (a) (`Q = U^\dagger P U` has an X-bit off `free`): exact Aaronson–Gottesman
    ///   direct active-pivot frame update, fair coin `pp = 0.5`, `entries`/`free` untouched.
    /// - Case (b) (`Q` has X-bits only on `free`): pure container projection `alpha <- (alpha + eps*c*beta)`,
    ///   normalize, and `canonicalise()`.
    pub fn measure_pauli(&mut self, p: &Pauli, u: f64) -> i8 {
        let q = self.frame.pullback(p);
        self.measure_pauli_with_q(Some(p), &q, u, None)
    }

    /// Reference single-qubit read biased toward `want` (`0` -> `+1`, `1` -> `-1`).
    pub fn reference_read_toward(&mut self, basis: PauliBasis, q: usize, want: u8) -> RefReadResult {
        let chi_pre = self.chi();
        let qf = self.frame.pullback_single(basis, q);
        let (pp, pm) = self.born_probabilities_frame(&qf);
        let is_coin = pp > 1e-12 && pm > 1e-12;
        let out: i8 = if (want & 1) == 0 {
            if pp > 1e-12 { 1 } else { -1 }
        } else if pm > 1e-12 {
            -1
        } else {
            1
        };
        let commuting = qf.x.iter().all(|&w| w == 0);
        if is_coin || !commuting {
            let p_opt = if first_x_off_free(&qf, self.n(), &self.free).is_some() {
                Some(Pauli::single(self.n(), basis, q))
            } else {
                None
            };
            let m = self.measure_pauli_with_q(p_opt.as_ref(), &qf, 0.0, Some(out));
            debug_assert_eq!(m, out);
        }
        RefReadResult {
            out,
            pp,
            pm,
            is_coin,
            commuting,
            chi_pre,
        }
    }

    /// Reference single-qubit read biased toward `+1` (`want = 0`).
    pub fn reference_read(&mut self, basis: PauliBasis, q: usize) -> RefReadResult {
        self.reference_read_toward(basis, q, 0)
    }

    /// Does single-qubit read `(basis, q)` couple to any `free` generator (O(|free|) column test)?
    pub fn read_couples_free(&self, basis: PauliBasis, q: usize) -> bool {
        self.frame.read_couples_free(basis, q, &self.free)
    }

    /// Fast joint measurement of commuting single-qubit reads on a `chi == 1` stabilizer state
    /// without mutating `self` (returns outcome bits `0` for `+1`, `1` for `-1`).
    pub fn batch_chi1(&self, reads: &[(PauliBasis, usize)], rng: &mut impl FnMut() -> f64) -> Vec<u8> {
        let n = self.n();
        let nw = words_for(n);
        let qpre = self.frame.batch_pullback_singles(reads);
        let mut eps_pk = vec![0u64; nw];
        for a in 0..n {
            if self.eps[a] != 0 {
                eps_pk[a >> 6] |= 1u64 << (a & 63);
            }
        }
        let mut coins: Vec<(Pauli, usize, u8)> = Vec::new();
        let mut out = vec![0u8; reads.len()];
        for (k, qk) in qpre.into_iter().enumerate() {
            let mut acc = qk;
            let mut sign = 0u8;
            for (qc, piv, o) in &coins {
                if acc.xbit(*piv) {
                    acc.mul_assign(qc);
                    sign ^= *o;
                }
            }
            let xnz = (0..nw).find_map(|w| {
                if acc.x[w] != 0 {
                    Some((w << 6) + acc.x[w].trailing_zeros() as usize)
                } else {
                    None
                }
            });
            if let Some(piv) = xnz {
                let o: u8 = if rng() < 0.5 { 0 } else { 1 };
                out[k] = o ^ sign;
                coins.push((acc, piv, o));
            } else {
                let mut zxor = 0u64;
                for w in 0..nw {
                    zxor ^= acc.z[w] & eps_pk[w];
                }
                let ph_bit = if (acc.phase & 3) == 2 { 1u8 } else { 0u8 };
                out[k] = ph_bit ^ ((zxor.count_ones() & 1) as u8) ^ sign;
            }
        }
        out
    }

    /// General-chi joint measurement of a batch of commuting single-qubit reads:
    /// Pass 1 collapses reads coupling `free` until `chi == 1` (or none couple `free`);
    /// Pass 2 samples the remaining branch-independent reads via `batch_chi1`.
    pub fn batch_measure(
        &mut self,
        reads: &[(PauliBasis, usize)],
        rng: &mut impl FnMut() -> f64,
    ) -> Vec<u8> {
        let mut out: Vec<i8> = vec![-1; reads.len()];
        while self.chi() > 1 {
            let pick = (0..reads.len())
                .find(|&k| out[k] == -1 && self.read_couples_free(reads[k].0, reads[k].1));
            let Some(k) = pick else {
                break;
            };
            let p = Pauli::single(self.n(), reads[k].0, reads[k].1);
            let m = self.measure_pauli(&p, rng());
            out[k] = if m == -1 { 1 } else { 0 };
        }
        let mut rem = Vec::new();
        let mut rem_idx = Vec::new();
        for (k, &rd) in reads.iter().enumerate() {
            if out[k] == -1 {
                rem.push(rd);
                rem_idx.push(k);
            }
        }
        if !rem.is_empty() {
            let ro = self.batch_chi1(&rem, rng);
            for (j, &idx) in rem_idx.iter().enumerate() {
                out[idx] = ro[j] as i8;
            }
        }
        out.into_iter().map(|b| b as u8).collect()
    }

    /// Compute noiseless reference records for a sequence of commuting single-qubit reads,
    /// biasing any random read `k` toward `want(k, &out_so_far) & 1`.
    pub fn reference_records(
        &mut self,
        reads: &[(PauliBasis, usize)],
        want: &mut impl FnMut(usize, &[u8]) -> u8,
    ) -> Vec<u8> {
        let m = reads.len();
        let mut out = vec![0u8; m];
        let mut k = 0usize;
        while k < m && self.chi() > 1 {
            let w = want(k, &out) & 1;
            let r = self.reference_read_toward(reads[k].0, reads[k].1, w);
            out[k] = if r.out == 1 { 0 } else { 1 };
            k += 1;
        }
        if k == m {
            return out;
        }
        // Remaining reads on chi == 1 state.
        let n = self.n();
        let nw = words_for(n);
        let qpre = self.frame.batch_pullback_singles(&reads[k..]);
        let mut eps_pk = vec![0u64; nw];
        for a in 0..n {
            if self.eps[a] != 0 {
                eps_pk[a >> 6] |= 1u64 << (a & 63);
            }
        }
        let mut coins: Vec<(Pauli, usize, u8)> = Vec::new();
        for (off, qk) in qpre.into_iter().enumerate() {
            let g = k + off;
            let mut acc = qk;
            let mut sign = 0u8;
            for (qc, piv, o) in &coins {
                if acc.xbit(*piv) {
                    acc.mul_assign(qc);
                    sign ^= *o;
                }
            }
            let xnz = (0..nw).find_map(|w| {
                if acc.x[w] != 0 {
                    Some((w << 6) + acc.x[w].trailing_zeros() as usize)
                } else {
                    None
                }
            });
            if let Some(piv) = xnz {
                let o = (want(g, &out) & 1) ^ sign;
                out[g] = o ^ sign;
                coins.push((acc, piv, o));
            } else {
                let mut zxor = 0u64;
                for w in 0..nw {
                    zxor ^= acc.z[w] & eps_pk[w];
                }
                let ph_bit = if (acc.phase & 3) == 2 { 1u8 } else { 0u8 };
                out[g] = ph_bit ^ ((zxor.count_ones() & 1) as u8) ^ sign;
            }
        }
        out
    }

    /// Expand `self` into a dense `2^n` computational-basis statevector (up to the global phase of
    /// `|ref>`). Intended for small `n <= 12` verification and exact oracle cross-checks.
    pub fn to_statevector(&self) -> Result<Vec<C64>> {
        let n = self.n();
        if n > 12 {
            return Err(XtimError::InvalidArg(format!(
                "to_statevector: n={n} exceeds safety cap 12"
            )));
        }
        let dim = 1usize << n;
        // Build signed stabilizers S_a = (-1)^{eps[a]} z_row[a] and X-RREF them.
        let mut g: Vec<Pauli> = (0..n)
            .map(|a| {
                let mut s = self.frame.z_row_pauli(a);
                if self.eps[a] != 0 {
                    s.phase = (s.phase + 2) & 3;
                }
                s
            })
            .collect();
        let mut rank = 0usize;
        for q in 0..n {
            if rank == n {
                break;
            }
            let Some(sel) = (rank..n).find(|&i| g[i].xbit(q)) else {
                continue;
            };
            g.swap(rank, sel);
            let piv = g[rank].clone();
            for i in 0..n {
                if i != rank && g[i].xbit(q) {
                    g[i].mul_assign(&piv);
                }
            }
            rank += 1;
        }
        // Solve pure-Z stabilizers g[rank..] for a base computational basis vector `b_idx`.
        let mut z_rows: Vec<(usize, u8)> = g[rank..]
            .iter()
            .map(|p| ((p.z.first().copied().unwrap_or(0) as usize) & (dim - 1), u8::from((p.phase & 3) == 2)))
            .collect();
        let mut z_pivs: Vec<(usize, usize)> = Vec::new();
        let mut zr = 0usize;
        for q in 0..n {
            if zr == z_rows.len() {
                break;
            }
            let Some(sel) = (zr..z_rows.len()).find(|&i| ((z_rows[i].0 >> q) & 1) != 0) else {
                continue;
            };
            z_rows.swap(zr, sel);
            let (pm, pr) = z_rows[zr];
            for i in 0..z_rows.len() {
                if i != zr && ((z_rows[i].0 >> q) & 1) != 0 {
                    z_rows[i].0 ^= pm;
                    z_rows[i].1 ^= pr;
                }
            }
            z_pivs.push((zr, q));
            zr += 1;
        }
        let mut b_idx = 0usize;
        for &(row, q) in &z_pivs {
            if z_rows[row].1 != 0 {
                b_idx |= 1usize << q;
            }
        }

        // Build |ref> = 2^{-rank/2} prod_{j=0}^{rank-1} (I + g_j) |b_idx>.
        let apply_pauli_basis = |p: &Pauli, idx: usize| -> (usize, C64) {
            let px = (p.x.first().copied().unwrap_or(0) as usize) & (dim - 1);
            let pz = (p.z.first().copied().unwrap_or(0) as usize) & (dim - 1);
            let sgn = if ((pz & idx).count_ones() & 1) != 0 {
                -1.0
            } else {
                1.0
            };
            (idx ^ px, IPOW4[(p.phase & 3) as usize].scale(sgn))
        };

        let mut ref_sv = vec![C64::ZERO; dim];
        let mut next = vec![C64::ZERO; dim];
        ref_sv[b_idx] = C64::ONE;
        let inv_sqrt2 = 2.0f64.sqrt().recip();
        for gj in &g[..rank] {
            next.fill(C64::ZERO);
            for (idx, &amp) in ref_sv.iter().enumerate() {
                if amp.norm_sqr() == 0.0 {
                    continue;
                }
                let s = amp.scale(inv_sqrt2);
                next[idx] = next[idx].add(s);
                let (jdx, ph) = apply_pauli_basis(gj, idx);
                next[jdx] = next[jdx].add(s.mul(ph));
            }
            std::mem::swap(&mut ref_sv, &mut next);
        }

        // Collect nonzero basis amplitudes of |ref> once, then sum branches over them.
        let ref_nz: Vec<(usize, C64)> = ref_sv
            .iter()
            .enumerate()
            .filter_map(|(idx, &amp)| if amp.norm_sqr() != 0.0 { Some((idx, amp)) } else { None })
            .collect();

        // Sum branches: |phi> = sum_{(key, coeff)} coeff * (prod_{d: key_d=1} x_row[free[d]]) |ref>.
        let free_x: Vec<Pauli> = self
            .free
            .iter()
            .map(|&f| self.frame.x_row_pauli(f))
            .collect();
        let mut out = vec![C64::ZERO; dim];
        for &(key, coeff) in &self.entries {
            let mut w = Pauli::identity(n);
            let mut bits = key;
            while bits != 0 {
                let d = bits.trailing_zeros() as usize;
                w.mul_assign(&free_x[d]);
                bits &= bits - 1;
            }
            for &(idx, amp) in &ref_nz {
                let (jdx, ph) = apply_pauli_basis(&w, idx);
                out[jdx] = out[jdx].add(coeff.mul(amp).mul(ph));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{next_u01_open0, next_word};

    /// Independent dense 2^n statevector simulator for exact oracle verification.
    struct DenseOracle {
        n: usize,
        sv: Vec<C64>,
    }

    impl DenseOracle {
        fn zero(n: usize) -> Self {
            let mut sv = vec![C64::ZERO; 1 << n];
            sv[0] = C64::ONE;
            Self { n, sv }
        }

        fn apply_1q(&mut self, q: usize, m: [[C64; 2]; 2]) {
            let step = 1usize << q;
            let dim = 1usize << self.n;
            let mut i = 0;
            while i < dim {
                for j in 0..step {
                    let a = self.sv[i + j];
                    let b = self.sv[i + j + step];
                    self.sv[i + j] = m[0][0].mul(a).add(m[0][1].mul(b));
                    self.sv[i + j + step] = m[1][0].mul(a).add(m[1][1].mul(b));
                }
                i += step << 1;
            }
        }

        fn apply_gate(&mut self, kind: GateKind, a: usize, b: usize, c: usize) {
            let s2 = 2.0f64.sqrt().recip();
            match kind {
                GateKind::H => self.apply_1q(
                    a,
                    [
                        [C64::new(s2, 0.0), C64::new(s2, 0.0)],
                        [C64::new(s2, 0.0), C64::new(-s2, 0.0)],
                    ],
                ),
                GateKind::S => self.apply_1q(
                    a,
                    [
                        [C64::ONE, C64::ZERO],
                        [C64::ZERO, C64::new(0.0, 1.0)],
                    ],
                ),
                GateKind::Sdg => self.apply_1q(
                    a,
                    [
                        [C64::ONE, C64::ZERO],
                        [C64::ZERO, C64::new(0.0, -1.0)],
                    ],
                ),
                GateKind::X => self.apply_1q(a, [[C64::ZERO, C64::ONE], [C64::ONE, C64::ZERO]]),
                GateKind::Y => self.apply_1q(
                    a,
                    [
                        [C64::ZERO, C64::new(0.0, -1.0)],
                        [C64::new(0.0, 1.0), C64::ZERO],
                    ],
                ),
                GateKind::Z => self.apply_1q(
                    a,
                    [
                        [C64::ONE, C64::ZERO],
                        [C64::ZERO, C64::new(-1.0, 0.0)],
                    ],
                ),
                GateKind::T => self.apply_1q(
                    a,
                    [
                        [C64::ONE, C64::ZERO],
                        [C64::ZERO, C64::polar(1.0, PI / 4.0)],
                    ],
                ),
                GateKind::TDag => self.apply_1q(
                    a,
                    [
                        [C64::ONE, C64::ZERO],
                        [C64::ZERO, C64::polar(1.0, -PI / 4.0)],
                    ],
                ),
                GateKind::CX => {
                    let dim = 1usize << self.n;
                    for idx in 0..dim {
                        if ((idx >> a) & 1) != 0 && ((idx >> b) & 1) == 0 {
                            self.sv.swap(idx, idx | (1 << b));
                        }
                    }
                }
                GateKind::CZ => {
                    let dim = 1usize << self.n;
                    for idx in 0..dim {
                        if ((idx >> a) & 1) != 0 && ((idx >> b) & 1) != 0 {
                            self.sv[idx] = self.sv[idx].scale(-1.0);
                        }
                    }
                }
                GateKind::CS => {
                    let dim = 1usize << self.n;
                    for idx in 0..dim {
                        if ((idx >> a) & 1) != 0 && ((idx >> b) & 1) != 0 {
                            self.sv[idx] = self.sv[idx].mul(C64::new(0.0, 1.0));
                        }
                    }
                }
                GateKind::CSDag => {
                    let dim = 1usize << self.n;
                    for idx in 0..dim {
                        if ((idx >> a) & 1) != 0 && ((idx >> b) & 1) != 0 {
                            self.sv[idx] = self.sv[idx].mul(C64::new(0.0, -1.0));
                        }
                    }
                }
                GateKind::CCZ => {
                    let dim = 1usize << self.n;
                    for idx in 0..dim {
                        if ((idx >> a) & 1) != 0
                            && ((idx >> b) & 1) != 0
                            && ((idx >> c) & 1) != 0
                        {
                            self.sv[idx] = self.sv[idx].scale(-1.0);
                        }
                    }
                }
                GateKind::CH => {
                    let dim = 1usize << self.n;
                    for idx in 0..dim {
                        if ((idx >> a) & 1) != 0 && ((idx >> b) & 1) == 0 {
                            let u = self.sv[idx];
                            let v = self.sv[idx | (1 << b)];
                            self.sv[idx] = u.add(v).scale(s2);
                            self.sv[idx | (1 << b)] = u.sub(v).scale(s2);
                        }
                    }
                }
            }
        }

        fn pauli_expectation(&self, p: &Pauli) -> C64 {
            let dim = 1usize << self.n;
            let px = (p.x.first().copied().unwrap_or(0) as usize) & (dim - 1);
            let pz = (p.z.first().copied().unwrap_or(0) as usize) & (dim - 1);
            let ph = IPOW4[(p.phase & 3) as usize];
            let mut acc = C64::ZERO;
            for idx in 0..dim {
                let sgn = if ((pz & idx).count_ones() & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                let jdx = idx ^ px;
                acc = acc.add(self.sv[jdx].conj().mul(self.sv[idx]).mul(ph).scale(sgn));
            }
            acc
        }

        fn measure_pauli(&mut self, p: &Pauli, u: f64) -> i8 {
            let exp_p = self.pauli_expectation(p).re.clamp(-1.0, 1.0);
            let pp = 0.5 * (1.0 + exp_p);
            let eps: i8 = if u < pp { 1 } else { -1 };
            let dim = 1usize << self.n;
            let px = (p.x.first().copied().unwrap_or(0) as usize) & (dim - 1);
            let pz = (p.z.first().copied().unwrap_or(0) as usize) & (dim - 1);
            let ph = IPOW4[(p.phase & 3) as usize].scale(eps as f64);
            let mut next = vec![C64::ZERO; dim];
            for idx in 0..dim {
                let sgn = if ((pz & idx).count_ones() & 1) != 0 {
                    -1.0
                } else {
                    1.0
                };
                next[idx] = next[idx].add(self.sv[idx]);
                next[idx ^ px] = next[idx ^ px].add(self.sv[idx].mul(ph).scale(sgn));
            }
            let n2: f64 = next.iter().map(|c| c.norm_sqr()).sum();
            let inv = 1.0 / n2.sqrt();
            for c in &mut next {
                *c = c.scale(inv);
            }
            self.sv = next;
            eps
        }
    }

    fn sv_fidelity(a: &[C64], b: &[C64]) -> f64 {
        let mut ov = C64::ZERO;
        for (&x, &y) in a.iter().zip(b.iter()) {
            ov = ov.add(x.conj().mul(y));
        }
        ov.norm_sqr()
    }

    #[test]
    fn framed_gates_expectations_and_measurements_match_dense_oracle() {
        let mut rng_pos = 0xF8A3_2026u64;
        let cliff_gates = [
            GateKind::H,
            GateKind::S,
            GateKind::Sdg,
            GateKind::X,
            GateKind::Y,
            GateKind::Z,
            GateKind::CX,
            GateKind::CZ,
        ];
        let magic_gates = [
            GateKind::T,
            GateKind::TDag,
            GateKind::CS,
            GateKind::CSDag,
            GateKind::CCZ,
            GateKind::CH,
        ];

        for trial in 0..25usize {
            let n = 3 + (trial % 4); // n in 3..=6
            let mut fs = FramedSuperposition::computational_zero(n);
            let mut ora = DenseOracle::zero(n);

            // Mix Cliffords and non-Clifford magic gates (T, TDag, CS, CSDag, CCZ, CH).
            for step in 0..18 {
                if step % 4 == 2 {
                    let g = magic_gates[(next_word(&mut rng_pos) as usize) % magic_gates.len()];
                    let a = (next_word(&mut rng_pos) as usize) % n;
                    let mut b = (next_word(&mut rng_pos) as usize) % n;
                    while b == a {
                        b = (b + 1) % n;
                    }
                    let mut c = (next_word(&mut rng_pos) as usize) % n;
                    while c == a || c == b {
                        c = (c + 1) % n;
                    }
                    match g {
                        GateKind::T => fs.apply_t(a, 1024).unwrap(),
                        GateKind::TDag => fs.apply_tdg(a, 1024).unwrap(),
                        GateKind::CS => fs.apply_cs(a, b, 1024).unwrap(),
                        GateKind::CSDag => fs.apply_csdg(a, b, 1024).unwrap(),
                        GateKind::CCZ => fs.apply_ccz(a, b, c, 1024).unwrap(),
                        GateKind::CH => fs.apply_ch(a, b, 1024).unwrap(),
                        _ => unreachable!(),
                    }
                    ora.apply_gate(g, a, b, c);
                } else {
                    let g = cliff_gates[(next_word(&mut rng_pos) as usize) % cliff_gates.len()];
                    let a = (next_word(&mut rng_pos) as usize) % n;
                    let mut b = (next_word(&mut rng_pos) as usize) % n;
                    while b == a {
                        b = (b + 1) % n;
                    }
                    fs.apply_clifford(g, a, b).unwrap();
                    ora.apply_gate(g, a, b, 0);
                }
            }

            // Statevector fidelity must be 1.0 up to global phase.
            let sv = fs.to_statevector().unwrap();
            let fid = sv_fidelity(&sv, &ora.sv);
            assert!(
                (fid - 1.0).abs() < 1e-10,
                "trial {trial}: statevector fidelity mismatch {fid}"
            );

            // Certified stabilizers must have exact +1 expectation on the oracle.
            for g in fs.certified_stabilizers() {
                let ev = ora.pauli_expectation(&g);
                assert!(
                    (ev.re - 1.0).abs() < 1e-10 && ev.im.abs() < 1e-10,
                    "certified stabilizer failed: {ev:?}"
                );
            }

            // Random Pauli expectations (including non-Hermitian) + born_p1 must match oracle.
            for _ in 0..10 {
                let mut p = Pauli::identity(n);
                for q in 0..n {
                    if (next_word(&mut rng_pos) % 3) == 0 {
                        p.set_x(q);
                    }
                    if (next_word(&mut rng_pos) % 3) == 0 {
                        p.set_z(q);
                    }
                }
                p.phase = (next_word(&mut rng_pos) & 3) as u8;
                let got = fs.pauli_expectation(&p);
                let exp = ora.pauli_expectation(&p);
                assert!(
                    (got.re - exp.re).abs() < 1e-10 && (got.im - exp.im).abs() < 1e-10,
                    "pauli_expectation mismatch: got={got:?} exp={exp:?}"
                );

                // Make Hermitian and check born_p1 + born_probabilities_frame_sparse.
                p.phase = ((p.xz_overlap() & 3) as u8 + 2 * ((next_word(&mut rng_pos) & 1) as u8)) & 3;
                let p1 = fs.born_p1(&p);
                let (bp, bm) = fs.born_probabilities(&p);
                let qf = fs.frame.pullback(&p);
                let (sp, sm) = fs.born_probabilities_frame_sparse(&SparsePauli::from_dense(&qf));
                assert!((p1 - bp).abs() < 1e-10);
                assert!((bp - sp).abs() < 1e-12 && (bm - sm).abs() < 1e-12);
                let exp_h = ora.pauli_expectation(&p).re;
                assert!((bp - bm - exp_h).abs() < 1e-10);
            }

            // Sequential projective Pauli measurements (both active-anticommuting & free-sector).
            for _ in 0..n {
                let mut p = Pauli::identity(n);
                let q0 = (next_word(&mut rng_pos) as usize) % n;
                let b0 = match next_word(&mut rng_pos) % 3 {
                    0 => PauliBasis::X,
                    1 => PauliBasis::Y,
                    _ => PauliBasis::Z,
                };
                p.mul_assign(&Pauli::single(n, b0, q0));
                if (next_word(&mut rng_pos) & 1) != 0 {
                    let q1 = (q0 + 1) % n;
                    p.mul_assign(&Pauli::single(n, PauliBasis::Z, q1));
                }
                p.phase = (p.xz_overlap() & 3) as u8;
                let u = next_u01_open0(&mut rng_pos);
                // Avoid boundary flips right on pp within 1e-11.
                let p1 = fs.born_p1(&p);
                let u = if (u - p1).abs() < 1e-9 {
                    (u + 0.13) % 1.0
                } else {
                    u
                };
                let m_fs = fs.measure_pauli(&p, u);
                let m_ora = ora.measure_pauli(&p, u);
                assert_eq!(m_fs, m_ora);
                let sv2 = fs.to_statevector().unwrap();
                let fid2 = sv_fidelity(&sv2, &ora.sv);
                assert!(
                    (fid2 - 1.0).abs() < 1e-10,
                    "post-measurement fidelity mismatch {fid2}"
                );
            }
        }
    }

    #[test]
    fn batch_measure_and_diag_clifford_match_direct() {
        let mut rng_pos = 0x1234_ABCDu64;
        let n = 6;
        let mut fs = FramedSuperposition::computational_zero(n);
        for q in 0..n {
            fs.apply_clifford(GateKind::H, q, 0).unwrap();
        }
        fs.apply_ccz(0, 1, 2, 64).unwrap();
        fs.apply_t(3, 64).unwrap();
        fs.apply_clifford(GateKind::CX, 2, 4).unwrap();
        fs.apply_clifford(GateKind::CX, 3, 5).unwrap();

        // Compare batched diagonal Clifford against sequential Clifford gates.
        let a = vec![1u8, 2, 3, 0, 1, 2];
        let cz = vec![(0, 1), (2, 5), (1, 4)];
        let v = vec![1u8, 0, 1, 1, 0, 0];
        let mut fs_seq = fs.clone();
        for (q, &aq) in a.iter().enumerate() {
            match aq & 3 {
                1 => fs_seq.apply_clifford(GateKind::S, q, 0).unwrap(),
                2 => fs_seq.apply_clifford(GateKind::Z, q, 0).unwrap(),
                3 => fs_seq.apply_clifford(GateKind::Sdg, q, 0).unwrap(),
                _ => {}
            }
        }
        for &(c, t) in &cz {
            fs_seq.apply_clifford(GateKind::CZ, c, t).unwrap();
        }
        for (q, &vq) in v.iter().enumerate() {
            if vq != 0 {
                fs_seq.apply_clifford(GateKind::X, q, 0).unwrap();
            }
        }
        fs.apply_diag_clifford(&a, &cz, &v);
        let sv1 = fs.to_statevector().unwrap();
        let sv2 = fs_seq.to_statevector().unwrap();
        assert!((sv_fidelity(&sv1, &sv2) - 1.0).abs() < 1e-12);

        // Batch measure commuting Z reads on all qubits; check outcome probability > 0 in sv1!
        let reads: Vec<(PauliBasis, usize)> = (0..n).map(|q| (PauliBasis::Z, q)).collect();
        for _ in 0..20 {
            let mut work = fs.clone();
            let out = work.batch_measure(&reads, &mut || next_u01_open0(&mut rng_pos));
            let mut idx = 0usize;
            for (q, &b) in out.iter().enumerate() {
                if b != 0 {
                    idx |= 1 << q;
                }
            }
            assert!(
                sv1[idx].norm_sqr() > 1e-12,
                "sampled impossible outcome {out:?}"
            );
        }

        // reference_records: check deterministic Bell stabilizer parity and want-biasing.
        let mut bell = FramedSuperposition::computational_zero(2);
        bell.apply_clifford(GateKind::H, 0, 0).unwrap();
        bell.apply_clifford(GateKind::CX, 0, 1).unwrap();
        let rec0 = bell
            .clone()
            .reference_records(&[(PauliBasis::Z, 0), (PauliBasis::Z, 1)], &mut |_, _| 0);
        assert_eq!(rec0, vec![0, 0]);
        let rec1 = bell
            .clone()
            .reference_records(&[(PauliBasis::Z, 0), (PauliBasis::Z, 1)], &mut |k, _| {
                if k == 0 { 1 } else { 0 }
            });
        // First read is random (biased to 1); second read is forced equal to first by Bell Z0*Z1!
        assert_eq!(rec1, vec![1, 1]);
    }

    #[test]
    fn from_circuit_tensor_and_wide_hash_path() {
        // Test from_circuit + tensor + grow_identity_qubits + from_rows validation.
        let text = "\
H 0 1
T 0
CS 0 1
CX 1 2
";
        let ps = crate::stim::parse_stim_circuit(text).unwrap();
        let st1 = FramedSuperposition::from_circuit(&ps.circuit, 64).unwrap();
        assert_eq!(st1.n(), 3);
        assert!(st1.chi() >= 2);
        let st2 = FramedSuperposition::from_rows(
            st1.frame.x_rows(),
            st1.frame.z_rows(),
            st1.eps.clone(),
            st1.free.clone(),
            st1.entries.clone(),
        )
        .unwrap();
        let sv1 = st1.to_statevector().unwrap();
        let sv2 = st2.to_statevector().unwrap();
        assert!((sv_fidelity(&sv1, &sv2) - 1.0).abs() < 1e-12);

        // Tensor product check against statevector.
        let mut t1 = FramedSuperposition::computational_zero(1);
        t1.apply_clifford(GateKind::H, 0, 0).unwrap();
        t1.apply_t(0, 16).unwrap();
        let mut t2 = FramedSuperposition::computational_zero(1);
        t2.apply_clifford(GateKind::H, 0, 0).unwrap();
        t2.apply_tdg(0, 16).unwrap();
        let prod = t1.tensor(&t2).unwrap();
        assert_eq!(prod.n(), 2);
        assert_eq!(prod.k(), 2);
        let ex0 = prod.expectation(&Pauli::single(2, PauliBasis::X, 0));
        let ex1 = prod.expectation(&Pauli::single(2, PauliBasis::X, 1));
        let s2 = 2.0f64.sqrt().recip();
        assert!((ex0 - s2).abs() < 1e-12);
        assert!((ex1 - s2).abs() < 1e-12);

        // Wide state (n = 70, chi = 128 > PARTNER_HASH_CHI_MIN) exercises hash path & >64q words!
        let mut wide = FramedSuperposition::computational_zero(70);
        for q in 0..7 {
            wide.apply_clifford(GateKind::H, q, 0).unwrap();
            wide.apply_t(q, 256).unwrap();
        }
        wide.apply_clifford(GateKind::CX, 6, 69).unwrap();
        assert_eq!(wide.chi(), 128);
        let ex_x0 = wide.expectation(&Pauli::single(70, PauliBasis::X, 0));
        assert!((ex_x0 - s2).abs() < 1e-10);
        let ex_z6z69 = {
            let mut p = Pauli::identity(70);
            p.set_z(6);
            p.set_z(69);
            wide.expectation(&p)
        };
        assert!((ex_z6z69 - 1.0).abs() < 1e-10);
    }
}
