//! Compact bit-packed n-qubit Pauli operators (`i^phase * X^x * Z^z`, `phase in 0..4`)
//! and O(1) single/two-qubit Clifford conjugation kernels.

use crate::bits::words_for;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PauliBasis {
    X = 0,
    Y = 1,
    Z = 2,
}

/// Pauli operator `i^phase * X^x * Z^z` on `n` qubits (`phase in 0..4`).
/// Note: `Y_q = i * X_q Z_q` has `x[q]=1, z[q]=1, phase=1`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pauli {
    pub n: usize,
    pub phase: u8,
    pub x: Vec<u64>,
    pub z: Vec<u64>,
}

impl Pauli {
    #[inline]
    pub fn identity(n: usize) -> Self {
        let w = words_for(n);
        Self {
            n,
            phase: 0,
            x: vec![0u64; w],
            z: vec![0u64; w],
        }
    }

    #[inline]
    pub fn single(n: usize, basis: PauliBasis, q: usize) -> Self {
        let mut p = Self::identity(n);
        match basis {
            PauliBasis::X => p.set_x(q),
            PauliBasis::Y => {
                p.set_x(q);
                p.set_z(q);
                p.phase = 1;
            }
            PauliBasis::Z => p.set_z(q),
        }
        p
    }

    #[inline]
    pub fn xbit(&self, q: usize) -> bool {
        ((self.x[q >> 6] >> (q & 63)) & 1) != 0
    }

    #[inline]
    pub fn zbit(&self, q: usize) -> bool {
        ((self.z[q >> 6] >> (q & 63)) & 1) != 0
    }

    #[inline]
    pub fn set_x(&mut self, q: usize) {
        self.x[q >> 6] |= 1u64 << (q & 63);
    }

    #[inline]
    pub fn set_z(&mut self, q: usize) {
        self.z[q >> 6] |= 1u64 << (q & 63);
    }

    #[inline]
    pub fn flip_x(&mut self, q: usize) {
        self.x[q >> 6] ^= 1u64 << (q & 63);
    }

    #[inline]
    pub fn flip_z(&mut self, q: usize) {
        self.z[q >> 6] ^= 1u64 << (q & 63);
    }

    #[inline]
    pub fn anticommute_bit(&self, other: &Pauli) -> u8 {
        let mut acc = 0u64;
        for i in 0..self.x.len() {
            // SAFETY: self and other have identical word counts.
            acc ^= (self.x[i] & other.z[i]) ^ (self.z[i] & other.x[i]);
        }
        (acc.count_ones() & 1) as u8
    }

    /// O(1) anticommutation check against a single-qubit Pauli on wire `q` (no allocation).
    #[inline(always)]
    pub fn anticommute_single(&self, basis: PauliBasis, q: usize) -> bool {
        let w = q >> 6;
        let b = q & 63;
        match basis {
            PauliBasis::X => ((self.z[w] >> b) & 1) != 0,
            PauliBasis::Z => ((self.x[w] >> b) & 1) != 0,
            PauliBasis::Y => (((self.x[w] ^ self.z[w]) >> b) & 1) != 0,
        }
    }

    #[inline]
    pub fn commutes_with(&self, other: &Pauli) -> bool {
        self.anticommute_bit(other) == 0
    }

    #[inline]
    pub fn xz_overlap(&self) -> usize {
        let mut c = 0usize;
        for i in 0..self.x.len() {
            c += (self.x[i] & self.z[i]).count_ones() as usize;
        }
        c
    }

    /// Returns `a * b` in the `i^phase * X^x * Z^z` representation.
    pub fn multiply(&self, other: &Pauli) -> Pauli {
        debug_assert_eq!(self.n, other.n);
        let w = self.x.len();
        let mut x = vec![0u64; w];
        let mut z = vec![0u64; w];
        let mut sign_acc = 0u64;
        for i in 0..w {
            x[i] = self.x[i] ^ other.x[i];
            z[i] = self.z[i] ^ other.z[i];
            sign_acc ^= self.z[i] & other.x[i];
        }
        let sign = (sign_acc.count_ones() & 1) as u8;
        let phase = (self.phase.wrapping_add(other.phase).wrapping_add(sign << 1)) & 3;
        Pauli { n: self.n, phase, x, z }
    }

    /// In-place `self = self * other`.
    pub fn mul_assign(&mut self, other: &Pauli) {
        assert_eq!(self.n, other.n, "Pauli::mul_assign: qubit count mismatch");
        let w = self.x.len();
        let mut sign_acc = 0u64;
        let sx = self.x.as_mut_ptr();
        let sz = self.z.as_mut_ptr();
        let ox = other.x.as_ptr();
        let oz = other.z.as_ptr();
        unsafe {
            for i in 0..w {
                let szi = *sz.add(i);
                let oxi = *ox.add(i);
                sign_acc ^= szi & oxi;
                *sx.add(i) ^= oxi;
                *sz.add(i) = szi ^ *oz.add(i);
            }
        }
        let sign = (sign_acc.count_ones() & 1) as u8;
        self.phase = (self.phase.wrapping_add(other.phase).wrapping_add(sign << 1)) & 3;
    }

    /// Hermitian sign of `self` relative to `+P = i^{#Y} X^x Z^z`:
    /// `0` for `+1`, `1` for `-1`, `-1` if anti-Hermitian (`±i P`).
    #[inline]
    pub fn herm_sign(&self) -> i8 {
        let ny = (self.xz_overlap() & 3) as u8;
        let d = self.phase.wrapping_sub(ny) & 3;
        if d == 0 {
            0
        } else if d == 2 {
            1
        } else {
            -1
        }
    }

    /// Sign of `self` on `|0>^n`: `-1` if `self` has any X support (not a stabilizer of `|0>^n`),
    /// otherwise `herm_sign()` (`0` for `+1`, `1` for `-1`).
    #[inline]
    pub fn pulled_sign(&self) -> i8 {
        if self.x.iter().any(|&w| w != 0) {
            return -1;
        }
        self.herm_sign()
    }

    /// Same Pauli modulo phase?
    #[inline]
    pub fn same_xz(&self, other: &Pauli) -> bool {
        self.x == other.x && self.z == other.z
    }

    #[inline]
    pub fn is_identity_xz(&self) -> bool {
        self.x.iter().all(|&w| w == 0) && self.z.iter().all(|&w| w == 0)
    }

    /// Hermitian representative of `self`'s bit pattern with positive sign (`phase = (#Y) mod 4`).
    #[inline]
    pub fn unsigned_hermitian(&self) -> Pauli {
        let mut p = self.clone();
        p.phase = (self.xz_overlap() & 3) as u8;
        p
    }

    /// Hermitian sign `+1` or `-1` relative to `i^{#Y} X^x Z^z`; `None` if anti-Hermitian.
    #[inline]
    pub fn signed_hermitian(&self) -> Option<i8> {
        match self.herm_sign() {
            0 => Some(1),
            1 => Some(-1),
            _ => None,
        }
    }

    /// Split a Hermitian Pauli into `(unsigned_rep with phase in {0, 1}, sign in {+1, -1})`.
    /// Note: `unsigned_rep` uses `phase = (#Y) & 1` (matching C++ `hermitian_rep`).
    #[inline]
    pub fn split_hermitian_sign(&self) -> Option<(Pauli, i8)> {
        let mut rep = self.clone();
        rep.phase = (self.xz_overlap() & 1) as u8;
        let d = self.phase.wrapping_sub(rep.phase) & 3;
        match d {
            0 => Some((rep, 1)),
            2 => Some((rep, -1)),
            _ => None,
        }
    }

    /// Human-readable Pauli string (e.g. `"+X0Z2"`, `"-Y1"`, `"I"`).
    pub fn to_label(&self, with_sign: bool) -> String {
        let mut s = String::new();
        if with_sign {
            match self.herm_sign() {
                0 => s.push('+'),
                1 => s.push('-'),
                _ => {
                    let ph = self.phase & 3;
                    s.push_str(match ph {
                        0 => "+",
                        1 => "+i",
                        2 => "-",
                        _ => "-i",
                    });
                }
            }
        }
        let mut any = false;
        for q in 0..self.n {
            let xb = self.xbit(q);
            let zb = self.zbit(q);
            if xb && zb {
                s.push('Y');
                s.push_str(&q.to_string());
                any = true;
            } else if xb {
                s.push('X');
                s.push_str(&q.to_string());
                any = true;
            } else if zb {
                s.push('Z');
                s.push_str(&q.to_string());
                any = true;
            }
        }
        if !any {
            s.push('I');
        }
        s
    }

    /// Apply forward conjugation `self <- G * self * G^\dagger` for any Clifford `GateKind`.
    #[inline]
    pub fn conj_clifford(&mut self, gate: crate::stim::GateKind, a: usize, b: usize) {
        use crate::stim::GateKind;
        match gate {
            GateKind::H => self.conj_h(a),
            GateKind::S => self.conj_s(a),
            GateKind::Sdg => self.conj_sdg(a),
            GateKind::X => self.conj_x(a),
            GateKind::Y => self.conj_y(a),
            GateKind::Z => self.conj_z(a),
            GateKind::CX => self.conj_cx(a, b),
            GateKind::CZ => self.conj_cz(a, b),
            _ => panic!("Pauli::conj_clifford called with non-Clifford gate {gate:?}"),
        }
    }

    // ---- Branchless O(1) forward single-Pauli Clifford conjugations: M <- G M G^\dagger ----

    #[inline(always)]
    pub fn conj_h(&mut self, q: usize) {
        let w = q >> 6;
        let sh = q & 63;
        let bit = 1u64 << sh;
        let xw = self.x[w];
        let zw = self.z[w];
        let diff = (xw ^ zw) & bit;
        self.x[w] = xw ^ diff;
        self.z[w] = zw ^ diff;
        let both = (((xw & zw) >> sh) & 1) as u8;
        self.phase = (self.phase + (both << 1)) & 3;
    }

    #[inline(always)]
    pub fn conj_s(&mut self, q: usize) {
        let w = q >> 6;
        let sh = q & 63;
        let xb = (self.x[w] >> sh) & 1;
        self.z[w] ^= xb << sh;
        self.phase = (self.phase + xb as u8) & 3;
    }

    #[inline(always)]
    pub fn conj_sdg(&mut self, q: usize) {
        let w = q >> 6;
        let sh = q & 63;
        let xb = (self.x[w] >> sh) & 1;
        self.z[w] ^= xb << sh;
        self.phase = (self.phase + ((xb as u8) * 3)) & 3;
    }

    #[inline(always)]
    pub fn conj_x(&mut self, q: usize) {
        let zb = ((self.z[q >> 6] >> (q & 63)) & 1) as u8;
        self.phase = (self.phase + (zb << 1)) & 3;
    }

    #[inline(always)]
    pub fn conj_z(&mut self, q: usize) {
        let xb = ((self.x[q >> 6] >> (q & 63)) & 1) as u8;
        self.phase = (self.phase + (xb << 1)) & 3;
    }

    #[inline(always)]
    pub fn conj_y(&mut self, q: usize) {
        let w = q >> 6;
        let sh = q & 63;
        let par = (((self.x[w] ^ self.z[w]) >> sh) & 1) as u8;
        self.phase = (self.phase + (par << 1)) & 3;
    }

    #[inline(always)]
    pub fn conj_cx(&mut self, c: usize, t: usize) {
        let xc = (self.x[c >> 6] >> (c & 63)) & 1;
        let zt = (self.z[t >> 6] >> (t & 63)) & 1;
        self.x[t >> 6] ^= xc << (t & 63);
        self.z[c >> 6] ^= zt << (c & 63);
    }

    #[inline(always)]
    pub fn conj_cz(&mut self, c: usize, t: usize) {
        let xc = (self.x[c >> 6] >> (c & 63)) & 1;
        let xt = (self.x[t >> 6] >> (t & 63)) & 1;
        self.z[t >> 6] ^= xc << (t & 63);
        self.z[c >> 6] ^= xt << (c & 63);
        self.phase = (self.phase + (((xc & xt) as u8) << 1)) & 3;
    }
}
