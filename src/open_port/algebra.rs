//! Core algebra for open-port `xdem 2`: complex scalars, stack-inline arbitrary-width bitmasks,
//! phase-exact logical Paulis, ideal logical circuits, GF(2) echelon, and exact `Z_4` Gauss sums.

use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::{Add, AddAssign, BitXor, BitXorAssign, Mul, MulAssign, Neg, Sub, SubAssign};

use crate::error::{Result, XtimError};

// ============================================================================
// Complex scalar
// ============================================================================

/// Complex scalar used by the open-port instrument and live logical state.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Cx {
    pub re: f64,
    pub im: f64,
}

impl Cx {
    pub const ZERO: Cx = Cx { re: 0.0, im: 0.0 };
    pub const ONE: Cx = Cx { re: 1.0, im: 0.0 };
    pub const I: Cx = Cx { re: 0.0, im: 1.0 };

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    #[inline]
    pub const fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    #[inline]
    pub fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    /// `i^k` for `k mod 4`.
    #[inline]
    pub const fn i_pow(k: u8) -> Self {
        match k & 3 {
            0 => Self::ONE,
            1 => Self::I,
            2 => Self::new(-1.0, 0.0),
            _ => Self::new(0.0, -1.0),
        }
    }

    /// `e^{i pi k / 4}` for `k mod 8` (exact table, no trigonometry).
    #[inline]
    pub fn omega_pow(k: u8) -> Self {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        match k & 7 {
            0 => Self::new(1.0, 0.0),
            1 => Self::new(h, h),
            2 => Self::new(0.0, 1.0),
            3 => Self::new(-h, h),
            4 => Self::new(-1.0, 0.0),
            5 => Self::new(-h, -h),
            6 => Self::new(0.0, -1.0),
            _ => Self::new(h, -h),
        }
    }

    /// Multiply by `i^k`.
    #[inline]
    pub const fn mul_i_pow(self, k: u8) -> Self {
        match k & 3 {
            0 => self,
            1 => Self::new(-self.im, self.re),
            2 => Self::new(-self.re, -self.im),
            _ => Self::new(self.im, -self.re),
        }
    }
}

impl Add for Cx {
    type Output = Cx;
    #[inline]
    fn add(self, o: Cx) -> Cx {
        Cx::new(self.re + o.re, self.im + o.im)
    }
}
impl Sub for Cx {
    type Output = Cx;
    #[inline]
    fn sub(self, o: Cx) -> Cx {
        Cx::new(self.re - o.re, self.im - o.im)
    }
}
impl Mul for Cx {
    type Output = Cx;
    #[inline]
    fn mul(self, o: Cx) -> Cx {
        Cx::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}
impl Mul<f64> for Cx {
    type Output = Cx;
    #[inline]
    fn mul(self, s: f64) -> Cx {
        self.scale(s)
    }
}
impl Neg for Cx {
    type Output = Cx;
    #[inline]
    fn neg(self) -> Cx {
        Cx::new(-self.re, -self.im)
    }
}
impl AddAssign for Cx {
    #[inline]
    fn add_assign(&mut self, o: Cx) {
        self.re += o.re;
        self.im += o.im;
    }
}
impl SubAssign for Cx {
    #[inline]
    fn sub_assign(&mut self, o: Cx) {
        self.re -= o.re;
        self.im -= o.im;
    }
}
impl MulAssign for Cx {
    #[inline]
    fn mul_assign(&mut self, o: Cx) {
        *self = *self * o;
    }
}

// ============================================================================
// Canonical stack-inline arbitrary-width bitmask (zero heap alloc up to 128 bits)
// ============================================================================

#[derive(Clone)]
enum BitMaskRepr {
    Inline([u64; 2]),
    Heap(Box<[u64]>),
}

/// Canonical arbitrary-width bitset for detector masks and Pauli-frame syndromes.
///
/// Stores up to 128 bits inline with zero heap allocation (covering all `d <= 5` blocks and
/// two-block `d = 7` syndromes), spilling to a trimmed `Box<[u64]>` only when bit `>= 128` is set.
/// The representation is sealed and canonical (no trailing zero words above 2), so `Eq`, `Hash`,
/// and `Ord` compare bit sets directly regardless of origin width.
#[derive(Clone)]
pub struct BitMask(BitMaskRepr);

impl PartialEq for BitMask {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (BitMaskRepr::Inline(a), BitMaskRepr::Inline(b)) => a == b,
            (BitMaskRepr::Heap(a), BitMaskRepr::Heap(b)) => {
                let n = a.len();
                n == b.len() && a[n - 1] == b[n - 1] && a[..n - 1] == b[..n - 1]
            }
            _ => false,
        }
    }
}

impl Eq for BitMask {}

impl Hash for BitMask {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match &self.0 {
            BitMaskRepr::Inline([w0, w1]) => {
                state.write_u8(0);
                state.write_u64(*w0);
                state.write_u64(*w1);
            }
            BitMaskRepr::Heap(w) => {
                state.write_u8(1);
                state.write_usize(w.len());
                for (wi, &word) in w.iter().enumerate() {
                    if word != 0 {
                        state.write_usize(wi);
                        state.write_u64(word);
                    }
                }
            }
        }
    }
}

impl Default for BitMask {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl BitMask {
    pub const ZERO: Self = Self(BitMaskRepr::Inline([0, 0]));

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self(BitMaskRepr::Inline([v, 0]))
    }

    #[inline]
    pub(crate) const fn from_inline(w: [u64; 2]) -> Self {
        Self(BitMaskRepr::Inline(w))
    }

    pub fn from_words(w: &[u64]) -> Self {
        let mut len = w.len();
        while len > 0 && w[len - 1] == 0 {
            len -= 1;
        }
        match len {
            0 => Self::ZERO,
            1 => Self(BitMaskRepr::Inline([w[0], 0])),
            2 => Self(BitMaskRepr::Inline([w[0], w[1]])),
            _ => Self(BitMaskRepr::Heap(w[..len].into())),
        }
    }

    /// Build a canonical `BitMask` from strictly ascending `u32` bit indices.
    pub(crate) fn from_sorted_u32(bits: &[u32]) -> Self {
        debug_assert!(bits.windows(2).all(|w| w[0] < w[1]));
        let Some(&hi) = bits.last() else {
            return Self::ZERO;
        };
        let hi = hi as usize;
        if hi < 128 {
            let mut w = [0u64; 2];
            for &b in bits {
                let bu = b as usize;
                w[bu >> 6] |= 1u64 << (bu & 63);
            }
            return Self(BitMaskRepr::Inline(w));
        }
        let mut v = vec![0u64; (hi >> 6) + 1].into_boxed_slice();
        for &b in bits {
            let bu = b as usize;
            v[bu >> 6] |= 1u64 << (bu & 63);
        }
        Self(BitMaskRepr::Heap(v))
    }

    #[inline]
    pub fn is_inline(&self) -> bool {
        matches!(self.0, BitMaskRepr::Inline(_))
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        matches!(self.0, BitMaskRepr::Inline([0, 0]))
    }

    #[inline]
    pub fn low_u64(&self) -> u64 {
        match &self.0 {
            BitMaskRepr::Inline([w0, _]) => *w0,
            BitMaskRepr::Heap(w) => w[0],
        }
    }

    /// Trimmed word slice (never has trailing zero words; empty iff zero).
    #[inline]
    pub fn as_words(&self) -> &[u64] {
        match &self.0 {
            BitMaskRepr::Inline(w) => {
                if w[1] != 0 {
                    w
                } else if w[0] != 0 {
                    &w[..1]
                } else {
                    &[]
                }
            }
            BitMaskRepr::Heap(w) => w,
        }
    }

    /// Copy into a `Vec<u64>` of length at least `min_words` (padded with zeros).
    pub fn to_padded_words(&self, min_words: usize) -> Vec<u64> {
        let src = self.as_words();
        let mut out = vec![0u64; min_words.max(src.len())];
        out[..src.len()].copy_from_slice(src);
        out
    }

    #[inline]
    pub fn bit(&self, i: usize) -> bool {
        let wi = i >> 6;
        match &self.0 {
            BitMaskRepr::Inline(w) => wi < 2 && ((w[wi] >> (i & 63)) & 1) != 0,
            BitMaskRepr::Heap(w) => wi < w.len() && ((w[wi] >> (i & 63)) & 1) != 0,
        }
    }

    #[inline]
    pub fn flip(&mut self, i: usize) {
        let wi = i >> 6;
        let bit = 1u64 << (i & 63);
        match &mut self.0 {
            BitMaskRepr::Inline(w) if wi < 2 => w[wi] ^= bit,
            BitMaskRepr::Inline(w) => {
                let mut v = vec![0u64; wi + 1];
                v[0] = w[0];
                v[1] = w[1];
                v[wi] = bit;
                self.0 = BitMaskRepr::Heap(v.into_boxed_slice());
            }
            BitMaskRepr::Heap(w) => {
                if wi < w.len() {
                    w[wi] ^= bit;
                    if wi == w.len() - 1 && w[wi] == 0 {
                        *self = Self::from_words(w);
                    }
                } else {
                    let mut v = Vec::with_capacity(wi + 1);
                    v.extend_from_slice(w);
                    v.resize(wi + 1, 0);
                    v[wi] = bit;
                    self.0 = BitMaskRepr::Heap(v.into_boxed_slice());
                }
            }
        }
    }

    #[inline]
    pub fn set(&mut self, i: usize) {
        if !self.bit(i) {
            self.flip(i);
        }
    }

    #[inline]
    pub fn clear(&mut self, i: usize) {
        if self.bit(i) {
            self.flip(i);
        }
    }

    #[inline]
    pub fn clear_all(&mut self) {
        *self = Self::ZERO;
    }

    /// XOR in a raw word slice without allocating when both sides fit in `<= 128` bits.
    #[inline]
    pub fn xor_slice(&mut self, rhs: &[u64]) {
        match &mut self.0 {
            BitMaskRepr::Inline(w) => {
                if rhs.len() <= 2 {
                    if let Some(&r0) = rhs.first() {
                        w[0] ^= r0;
                    }
                    if let Some(&r1) = rhs.get(1) {
                        w[1] ^= r1;
                    }
                    return;
                }
                let mut len = rhs.len();
                while len > 2 && rhs[len - 1] == 0 {
                    len -= 1;
                }
                if len <= 2 {
                    w[0] ^= rhs[0];
                    w[1] ^= rhs[1];
                    return;
                }
                let mut v = Vec::with_capacity(len);
                v.push(w[0] ^ rhs[0]);
                v.push(w[1] ^ rhs[1]);
                v.extend_from_slice(&rhs[2..len]);
                self.0 = BitMaskRepr::Heap(v.into_boxed_slice());
            }
            BitMaskRepr::Heap(w) => {
                let mut rlen = rhs.len();
                while rlen > 0 && rhs[rlen - 1] == 0 {
                    rlen -= 1;
                }
                if rlen == 0 {
                    return;
                }
                if rlen <= w.len() {
                    for (a, &b) in w.iter_mut().zip(&rhs[..rlen]) {
                        *a ^= b;
                    }
                    if w[w.len() - 1] == 0 {
                        *self = Self::from_words(w);
                    }
                } else {
                    let mut v = Vec::with_capacity(rlen);
                    for i in 0..w.len() {
                        v.push(w[i] ^ rhs[i]);
                    }
                    v.extend_from_slice(&rhs[w.len()..rlen]);
                    *self = Self::from_words(&v);
                }
            }
        }
    }

    #[inline]
    pub fn xor_assign(&mut self, rhs: &BitMask) {
        match (&mut self.0, &rhs.0) {
            (BitMaskRepr::Inline(a), BitMaskRepr::Inline(b)) => {
                a[0] ^= b[0];
                a[1] ^= b[1];
            }
            _ => self.xor_slice(rhs.as_words()),
        }
    }

    /// XOR `rhs` shifted left by `bit_offset` bits into `self` (word-aligned, at most one alloc).
    pub fn xor_shifted(&mut self, rhs: &BitMask, bit_offset: usize) {
        let rw = rhs.as_words();
        if rw.is_empty() {
            return;
        }
        if bit_offset == 0 {
            self.xor_assign(rhs);
            return;
        }
        let ws = bit_offset >> 6;
        let bs = bit_offset & 63;
        let carry = if bs == 0 {
            0
        } else {
            usize::from((rw[rw.len() - 1] >> (64 - bs)) != 0)
        };
        let need = ws + rw.len() + carry;
        if need <= 2 {
            if let BitMaskRepr::Inline(a) = &mut self.0 {
                if bs == 0 {
                    for (i, &w) in rw.iter().enumerate() {
                        a[ws + i] ^= w;
                    }
                } else {
                    for (i, &w) in rw.iter().enumerate() {
                        a[ws + i] ^= w << bs;
                        let hi = w >> (64 - bs);
                        if hi != 0 {
                            a[ws + i + 1] ^= hi;
                        }
                    }
                }
                return;
            }
        }
        let sw = self.as_words();
        let len = sw.len().max(need);
        let mut v = vec![0u64; len];
        v[..sw.len()].copy_from_slice(sw);
        if bs == 0 {
            for (i, &w) in rw.iter().enumerate() {
                v[ws + i] ^= w;
            }
        } else {
            for (i, &w) in rw.iter().enumerate() {
                v[ws + i] ^= w << bs;
                let hi = w >> (64 - bs);
                if hi != 0 {
                    v[ws + i + 1] ^= hi;
                }
            }
        }
        *self = Self::from_words(&v);
    }

    /// Extract bits `lo .. lo + len`, shifted down to `0 .. len` (zero heap allocation when
    /// `len <= 128`).
    pub fn slice_bits(&self, lo: usize, len: usize) -> Self {
        if len == 0 || self.is_zero() {
            return Self::ZERO;
        }
        let words = self.as_words();
        let first_w = lo >> 6;
        if first_w >= words.len() {
            return Self::ZERO;
        }
        let shift = lo & 63;
        let out_w = len.div_ceil(64);
        let last_mask = if len & 63 == 0 {
            u64::MAX
        } else {
            (1u64 << (len & 63)) - 1
        };
        let read_word = |i: usize| -> u64 {
            let wi = first_w + i;
            let lo_part = if wi < words.len() { words[wi] >> shift } else { 0 };
            let hi_part = if shift != 0 && wi + 1 < words.len() {
                words[wi + 1] << (64 - shift)
            } else {
                0
            };
            let mut v = lo_part | hi_part;
            if i + 1 == out_w {
                v &= last_mask;
            }
            v
        };
        if out_w == 1 {
            return Self::from_u64(read_word(0));
        }
        if out_w == 2 {
            return Self::from_inline([read_word(0), read_word(1)]);
        }
        let avail = (words.len() - first_w).min(out_w);
        let mut out = Vec::with_capacity(avail);
        for i in 0..avail {
            out.push(read_word(i));
        }
        Self::from_words(&out)
    }

    #[inline]
    pub fn highest_bit(&self) -> Option<usize> {
        let w = self.as_words();
        let last = *w.last()?;
        Some((w.len() - 1) * 64 + (63 - last.leading_zeros() as usize))
    }

    #[inline]
    pub fn parity_and(&self, rhs: &BitMask) -> bool {
        match (&self.0, &rhs.0) {
            (BitMaskRepr::Inline(a), BitMaskRepr::Inline(b)) => {
                (((a[0] & b[0]).count_ones() ^ (a[1] & b[1]).count_ones()) & 1) != 0
            }
            _ => wparity_and(self.as_words(), rhs.as_words()),
        }
    }

    /// Set bit indices in strictly ascending order.
    pub fn iter_ones(&self) -> impl Iterator<Item = usize> + '_ {
        self.as_words().iter().enumerate().flat_map(|(wi, &w)| {
            let mut x = w;
            std::iter::from_fn(move || {
                if x == 0 {
                    None
                } else {
                    let b = x.trailing_zeros() as usize;
                    x &= x - 1;
                    Some(wi * 64 + b)
                }
            })
        })
    }
}

impl From<u64> for BitMask {
    #[inline]
    fn from(v: u64) -> Self {
        Self::from_u64(v)
    }
}

impl PartialOrd for BitMask {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BitMask {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        let a = self.as_words();
        let b = other.as_words();
        a.len()
            .cmp(&b.len())
            .then_with(|| a.iter().rev().cmp(b.iter().rev()))
    }
}

impl BitXor for &BitMask {
    type Output = BitMask;
    #[inline]
    fn bitxor(self, rhs: &BitMask) -> BitMask {
        let mut out = self.clone();
        out.xor_assign(rhs);
        out
    }
}

impl BitXor for BitMask {
    type Output = BitMask;
    #[inline]
    fn bitxor(mut self, rhs: BitMask) -> BitMask {
        self.xor_assign(&rhs);
        self
    }
}

impl BitXorAssign<&BitMask> for BitMask {
    #[inline]
    fn bitxor_assign(&mut self, rhs: &BitMask) {
        self.xor_assign(rhs);
    }
}

impl BitXorAssign for BitMask {
    #[inline]
    fn bitxor_assign(&mut self, rhs: BitMask) {
        self.xor_assign(&rhs);
    }
}

impl fmt::Debug for BitMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let w = self.as_words();
        if w.is_empty() {
            return f.write_str("0x0");
        }
        write!(f, "0x{:x}", w[w.len() - 1])?;
        for &word in w[..w.len() - 1].iter().rev() {
            write!(f, "_{word:016x}")?;
        }
        Ok(())
    }
}

impl fmt::Display for BitMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

// ============================================================================
// Phase-exact logical Pauli (k <= 64 logical qubits)
// ============================================================================

/// Logical Pauli `i^phase X^x Z^z` on up to 64 logical qubits (bit `j` = logical qubit `j`),
/// with the crate-wide convention `Y = i X Z`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct LPauli {
    pub x: u64,
    pub z: u64,
    pub phase: u8,
}

impl LPauli {
    pub const IDENTITY: LPauli = LPauli {
        x: 0,
        z: 0,
        phase: 0,
    };

    /// Positive Hermitian Pauli with the given X/Z bit masks (`i^{#Y} X^x Z^z`).
    #[inline]
    pub fn hermitian(x: u64, z: u64) -> Self {
        Self {
            x,
            z,
            phase: ((x & z).count_ones() & 3) as u8,
        }
    }

    #[inline]
    pub fn is_identity_xz(&self) -> bool {
        self.x == 0 && self.z == 0
    }

    /// Exact product `self * o`.
    #[inline]
    pub fn mul(&self, o: &LPauli) -> LPauli {
        let sign = ((self.z & o.x).count_ones() & 1) as u8;
        LPauli {
            x: self.x ^ o.x,
            z: self.z ^ o.z,
            phase: (self.phase + o.phase + 2 * sign) & 3,
        }
    }

    #[inline]
    pub fn commutes(&self, o: &LPauli) -> bool {
        (((self.x & o.z).count_ones() + (self.z & o.x).count_ones()) & 1) == 0
    }

    /// Hermitian sign: `Some(+1)` / `Some(-1)` relative to `i^{#Y} X^x Z^z`, `None` if anti-Hermitian.
    #[inline]
    pub fn herm_sign(&self) -> Option<i8> {
        let ny = ((self.x & self.z).count_ones() & 3) as u8;
        match self.phase.wrapping_sub(ny) & 3 {
            0 => Some(1),
            2 => Some(-1),
            _ => None,
        }
    }

    #[inline]
    pub fn negated(&self) -> LPauli {
        LPauli {
            phase: (self.phase + 2) & 3,
            ..*self
        }
    }

    #[inline]
    pub fn signed(&self, b: bool) -> LPauli {
        if b {
            self.negated()
        } else {
            *self
        }
    }

    /// Bell-check flips: `(lx, lz)` where `lx` flips `X_j` (= `z`) and `lz` flips `Z_j` (= `x`).
    #[inline]
    pub fn bell_flips(&self) -> (u64, u64) {
        (self.z, self.x)
    }

    /// Positive Hermitian Pauli with the given Bell-check flips `(lx, lz)`.
    #[inline]
    pub fn from_bell_flips(lx: u64, lz: u64) -> LPauli {
        LPauli::hermitian(lz, lx)
    }

    /// Apply to a dense state on `n` qubits whose logical qubit `j` lives at state qubit `qubits[j]`.
    pub fn apply(&self, state: &mut [Cx], qubits: &[usize]) {
        #[inline(always)]
        fn flip_sign(c: Cx, sign_bit: u64) -> Cx {
            let mask = sign_bit << 63;
            Cx::new(
                f64::from_bits(c.re.to_bits() ^ mask),
                f64::from_bits(c.im.to_bits() ^ mask),
            )
        }
        if self.is_identity_xz() {
            match self.phase & 3 {
                0 => {}
                1 => {
                    for a in state.iter_mut() {
                        *a = Cx::new(-a.im, a.re);
                    }
                }
                2 => {
                    for a in state.iter_mut() {
                        *a = -*a;
                    }
                }
                _ => {
                    for a in state.iter_mut() {
                        *a = Cx::new(a.im, -a.re);
                    }
                }
            }
            return;
        }
        let (xm, zm) = self.masks(qubits);
        let ph = self.phase & 3;
        if xm == 0 {
            if zm.is_power_of_two() {
                let bit = zm as usize;
                let step = bit << 1;
                let n = state.len();
                match ph {
                    0 => {
                        let mut base = bit;
                        while base < n {
                            for a in &mut state[base..(base + bit)] {
                                *a = -*a;
                            }
                            base += step;
                        }
                    }
                    2 => {
                        let mut base = 0;
                        while base < n {
                            for a in &mut state[base..(base + bit)] {
                                *a = -*a;
                            }
                            base += step;
                        }
                    }
                    1 => {
                        let mut base = 0;
                        while base < n {
                            for a in &mut state[base..(base + bit)] {
                                *a = Cx::new(-a.im, a.re);
                            }
                            for a in &mut state[(base + bit)..(base + step)] {
                                *a = Cx::new(a.im, -a.re);
                            }
                            base += step;
                        }
                    }
                    _ => {
                        let mut base = 0;
                        while base < n {
                            for a in &mut state[base..(base + bit)] {
                                *a = Cx::new(a.im, -a.re);
                            }
                            for a in &mut state[(base + bit)..(base + step)] {
                                *a = Cx::new(-a.im, a.re);
                            }
                            base += step;
                        }
                    }
                }
                return;
            }
            match ph {
                0 => {
                    for (b, a) in state.iter_mut().enumerate() {
                        *a = flip_sign(*a, ((b as u64 & zm).count_ones() & 1) as u64);
                    }
                }
                2 => {
                    for (b, a) in state.iter_mut().enumerate() {
                        *a = flip_sign(*a, (((b as u64 & zm).count_ones() ^ 1) & 1) as u64);
                    }
                }
                1 => {
                    for (b, a) in state.iter_mut().enumerate() {
                        let s = ((b as u64 & zm).count_ones() & 1) as u64;
                        *a = flip_sign(Cx::new(-a.im, a.re), s);
                    }
                }
                _ => {
                    for (b, a) in state.iter_mut().enumerate() {
                        let s = ((b as u64 & zm).count_ones() & 1) as u64;
                        *a = flip_sign(Cx::new(a.im, -a.re), s);
                    }
                }
            }
            return;
        }
        let hbit = 1usize << (63 - xm.leading_zeros() as usize);
        let step = hbit << 1;
        let xm_u = xm as usize;
        let n = state.len();
        if zm == 0 {
            match ph {
                0 => {
                    let mut base = 0;
                    while base < n {
                        for b in base..(base + hbit) {
                            state.swap(b, b ^ xm_u);
                        }
                        base += step;
                    }
                }
                2 => {
                    let mut base = 0;
                    while base < n {
                        for b in base..(base + hbit) {
                            let b2 = b ^ xm_u;
                            let (a1, a2) = (state[b], state[b2]);
                            state[b2] = -a1;
                            state[b] = -a2;
                        }
                        base += step;
                    }
                }
                1 => {
                    let mut base = 0;
                    while base < n {
                        for b in base..(base + hbit) {
                            let b2 = b ^ xm_u;
                            let (a1, a2) = (state[b], state[b2]);
                            state[b2] = Cx::new(-a1.im, a1.re);
                            state[b] = Cx::new(-a2.im, a2.re);
                        }
                        base += step;
                    }
                }
                _ => {
                    let mut base = 0;
                    while base < n {
                        for b in base..(base + hbit) {
                            let b2 = b ^ xm_u;
                            let (a1, a2) = (state[b], state[b2]);
                            state[b2] = Cx::new(a1.im, -a1.re);
                            state[b] = Cx::new(a2.im, -a2.re);
                        }
                        base += step;
                    }
                }
            }
            return;
        }
        let xz_par = ((xm & zm).count_ones() & 1) as u64;
        match ph {
            0 => {
                let mut base = 0;
                while base < n {
                    for b in base..(base + hbit) {
                        let b2 = b ^ xm_u;
                        let (a1, a2) = (state[b], state[b2]);
                        let s1 = (((b as u64) & zm).count_ones() & 1) as u64;
                        state[b2] = flip_sign(a1, s1);
                        state[b] = flip_sign(a2, s1 ^ xz_par);
                    }
                    base += step;
                }
            }
            2 => {
                let mut base = 0;
                while base < n {
                    for b in base..(base + hbit) {
                        let b2 = b ^ xm_u;
                        let (a1, a2) = (state[b], state[b2]);
                        let s1 = ((((b as u64) & zm).count_ones() ^ 1) & 1) as u64;
                        state[b2] = flip_sign(a1, s1);
                        state[b] = flip_sign(a2, s1 ^ xz_par);
                    }
                    base += step;
                }
            }
            1 => {
                let mut base = 0;
                while base < n {
                    for b in base..(base + hbit) {
                        let b2 = b ^ xm_u;
                        let (a1, a2) = (state[b], state[b2]);
                        let s1 = (((b as u64) & zm).count_ones() & 1) as u64;
                        state[b2] = flip_sign(Cx::new(-a1.im, a1.re), s1);
                        state[b] = flip_sign(Cx::new(-a2.im, a2.re), s1 ^ xz_par);
                    }
                    base += step;
                }
            }
            _ => {
                let mut base = 0;
                while base < n {
                    for b in base..(base + hbit) {
                        let b2 = b ^ xm_u;
                        let (a1, a2) = (state[b], state[b2]);
                        let s1 = (((b as u64) & zm).count_ones() & 1) as u64;
                        state[b2] = flip_sign(Cx::new(a1.im, -a1.re), s1);
                        state[b] = flip_sign(Cx::new(a2.im, -a2.re), s1 ^ xz_par);
                    }
                    base += step;
                }
            }
        }
    }

    /// `(x_mask, z_mask)` of this Pauli lifted onto state qubits.
    #[inline]
    pub fn masks(&self, qubits: &[usize]) -> (u64, u64) {
        let mut xm = 0u64;
        let mut zm = 0u64;
        let mut xs = self.x;
        while xs != 0 {
            let j = xs.trailing_zeros() as usize;
            xs &= xs - 1;
            xm |= 1u64 << qubits[j];
        }
        let mut zs = self.z;
        while zs != 0 {
            let j = zs.trailing_zeros() as usize;
            zs &= zs - 1;
            zm |= 1u64 << qubits[j];
        }
        (xm, zm)
    }

    /// Canonical signed label, e.g. `+Z0`, `-X0*Z1`, `+Y0*Y1`.
    pub fn label(&self) -> String {
        let mut s = String::new();
        match self.herm_sign() {
            Some(1) => s.push('+'),
            Some(_) => s.push('-'),
            None => s.push_str(if self.phase & 2 == 0 { "+i" } else { "-i" }),
        }
        let all = self.x | self.z;
        if all == 0 {
            s.push('I');
            return s;
        }
        let mut first = true;
        let mut m = all;
        while m != 0 {
            let j = m.trailing_zeros();
            m &= m - 1;
            if !first {
                s.push('*');
            }
            first = false;
            let xb = (self.x >> j) & 1 != 0;
            let zb = (self.z >> j) & 1 != 0;
            s.push(match (xb, zb) {
                (true, true) => 'Y',
                (true, false) => 'X',
                _ => 'Z',
            });
            s.push_str(&j.to_string());
        }
        s
    }

    /// Parse a canonical signed Hermitian label (`+Z0`, `-X0*Y2`); qubits `< k`, strictly ascending.
    pub fn parse_label(tok: &str, k: usize) -> Option<LPauli> {
        let (neg, body) = if let Some(r) = tok.strip_prefix('+') {
            (false, r)
        } else if let Some(r) = tok.strip_prefix('-') {
            (true, r)
        } else {
            return None;
        };
        if body.is_empty() || body == "I" {
            return None;
        }
        let mut x = 0u64;
        let mut z = 0u64;
        let mut last: i64 = -1;
        for piece in body.split('*') {
            let mut ch = piece.chars();
            let letter = ch.next()?;
            let digits = ch.as_str();
            if digits.is_empty()
                || !digits.bytes().all(|b| b.is_ascii_digit())
                || (digits.len() > 1 && digits.starts_with('0'))
            {
                return None;
            }
            let j: usize = digits.parse().ok()?;
            if j >= k || j >= 64 || (j as i64) <= last {
                return None;
            }
            last = j as i64;
            match letter {
                'X' => x |= 1u64 << j,
                'Z' => z |= 1u64 << j,
                'Y' => {
                    x |= 1u64 << j;
                    z |= 1u64 << j;
                }
                _ => return None,
            }
        }
        Some(LPauli::hermitian(x, z).signed(neg))
    }

    /// Conjugate `self` by a single Clifford gate `G`: returns `G * self * G^dag`.
    #[inline]
    pub fn conj_clifford(&self, g: LGate, q: &[usize; 3]) -> Option<LPauli> {
        let mut x = self.x;
        let mut z = self.z;
        let mut ph = self.phase;
        let bit = |m: u64, j: usize| ((m >> j) & 1) as u8;
        let set_to = |m: &mut u64, j: usize, v: u8| {
            if v != 0 {
                *m |= 1u64 << j;
            } else {
                *m &= !(1u64 << j);
            }
        };
        match g {
            LGate::I => {}
            LGate::X => ph = (ph + 2 * bit(z, q[0])) & 3,
            LGate::Z => ph = (ph + 2 * bit(x, q[0])) & 3,
            LGate::Y => ph = (ph + 2 * (bit(x, q[0]) ^ bit(z, q[0]))) & 3,
            LGate::H => {
                let (xq, zq) = (bit(x, q[0]), bit(z, q[0]));
                set_to(&mut x, q[0], zq);
                set_to(&mut z, q[0], xq);
                ph = (ph + 2 * (xq & zq)) & 3;
            }
            LGate::S => {
                if bit(x, q[0]) != 0 {
                    z ^= 1u64 << q[0];
                    ph = (ph + 1) & 3;
                }
            }
            LGate::SDag => {
                if bit(x, q[0]) != 0 {
                    z ^= 1u64 << q[0];
                    ph = (ph + 3) & 3;
                }
            }
            LGate::SqrtX => {
                if bit(z, q[0]) != 0 {
                    x ^= 1u64 << q[0];
                    ph = (ph + 3) & 3;
                }
            }
            LGate::SqrtXDag => {
                if bit(z, q[0]) != 0 {
                    x ^= 1u64 << q[0];
                    ph = (ph + 1) & 3;
                }
            }
            LGate::CX => {
                let (xc, zt) = (bit(x, q[0]), bit(z, q[1]));
                if xc != 0 {
                    x ^= 1u64 << q[1];
                }
                if zt != 0 {
                    z ^= 1u64 << q[0];
                }
            }
            LGate::CZ => {
                let (xa, xb) = (bit(x, q[0]), bit(x, q[1]));
                if xb != 0 {
                    z ^= 1u64 << q[0];
                }
                if xa != 0 {
                    z ^= 1u64 << q[1];
                }
                ph = (ph + 2 * (xa & xb)) & 3;
            }
            LGate::Swap => {
                let (xa, xb) = (bit(x, q[0]), bit(x, q[1]));
                let (za, zb) = (bit(z, q[0]), bit(z, q[1]));
                set_to(&mut x, q[0], xb);
                set_to(&mut x, q[1], xa);
                set_to(&mut z, q[0], zb);
                set_to(&mut z, q[1], za);
            }
            _ => return None,
        }
        Some(LPauli { x, z, phase: ph })
    }
}

impl fmt::Display for LPauli {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.label())
    }
}

// ============================================================================
// Ideal logical circuits (the promised unitary V)
// ============================================================================

/// Gate of an ideal logical circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LGate {
    I,
    X,
    Y,
    Z,
    H,
    S,
    SDag,
    SqrtX,
    SqrtXDag,
    T,
    TDag,
    CX,
    CZ,
    Swap,
    CS,
    CSDag,
    CCZ,
    CCX,
    CH,
}

impl LGate {
    pub fn arity(self) -> usize {
        match self {
            LGate::CX | LGate::CZ | LGate::Swap | LGate::CS | LGate::CSDag | LGate::CH => 2,
            LGate::CCZ | LGate::CCX => 3,
            _ => 1,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            LGate::I => "I",
            LGate::X => "X",
            LGate::Y => "Y",
            LGate::Z => "Z",
            LGate::H => "H",
            LGate::S => "S",
            LGate::SDag => "S_DAG",
            LGate::SqrtX => "SQRT_X",
            LGate::SqrtXDag => "SQRT_X_DAG",
            LGate::T => "T",
            LGate::TDag => "T_DAG",
            LGate::CX => "CX",
            LGate::CZ => "CZ",
            LGate::Swap => "SWAP",
            LGate::CS => "CS",
            LGate::CSDag => "CS_DAG",
            LGate::CCZ => "CCZ",
            LGate::CCX => "CCX",
            LGate::CH => "CH",
        }
    }

    pub fn from_name(s: &str) -> Option<LGate> {
        Some(match s {
            "I" => LGate::I,
            "X" => LGate::X,
            "Y" => LGate::Y,
            "Z" => LGate::Z,
            "H" => LGate::H,
            "S" => LGate::S,
            "S_DAG" => LGate::SDag,
            "SQRT_X" => LGate::SqrtX,
            "SQRT_X_DAG" => LGate::SqrtXDag,
            "T" => LGate::T,
            "T_DAG" => LGate::TDag,
            "CX" | "CNOT" => LGate::CX,
            "CZ" => LGate::CZ,
            "SWAP" => LGate::Swap,
            "CS" => LGate::CS,
            "CS_DAG" => LGate::CSDag,
            "CCZ" => LGate::CCZ,
            "CCX" => LGate::CCX,
            "CH" => LGate::CH,
            _ => return None,
        })
    }

    /// Complex conjugate gate `G^*` (up to global phase).
    pub fn conjugate(self) -> LGate {
        match self {
            LGate::S => LGate::SDag,
            LGate::SDag => LGate::S,
            LGate::SqrtX => LGate::SqrtXDag,
            LGate::SqrtXDag => LGate::SqrtX,
            LGate::T => LGate::TDag,
            LGate::TDag => LGate::T,
            LGate::CS => LGate::CSDag,
            LGate::CSDag => LGate::CS,
            g => g,
        }
    }

    pub fn is_clifford(self) -> bool {
        !matches!(
            self,
            LGate::T | LGate::TDag | LGate::CS | LGate::CSDag | LGate::CCZ | LGate::CCX | LGate::CH
        )
    }
}

/// An ideal logical circuit on `k` logical qubits (the promised unitary `V`), applied in list order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LogicalCircuit {
    pub gates: Vec<(LGate, [usize; 3])>,
}

impl LogicalCircuit {
    pub fn identity() -> Self {
        Self { gates: Vec::new() }
    }

    /// Parse `"T 0"`, `"H 0 S 0"`, `"CCZ 0 1 2"`, `"I"`.
    pub fn parse(text: &str, k: usize) -> Result<Self> {
        let toks: Vec<&str> = text.split_whitespace().collect();
        let mut gates = Vec::new();
        let mut i = 0usize;
        while i < toks.len() {
            let g = LGate::from_name(toks[i]).ok_or_else(|| {
                XtimError::InvalidArg(format!("logical circuit: unknown gate '{}'", toks[i]))
            })?;
            i += 1;
            if g == LGate::I {
                continue;
            }
            let a = g.arity();
            if i + a > toks.len() {
                return Err(XtimError::InvalidArg(format!(
                    "logical circuit: gate {} needs {a} qubit(s)",
                    g.name()
                )));
            }
            let mut q = [0usize; 3];
            for t in 0..a {
                let tok = toks[i + t];
                if tok.is_empty()
                    || !tok.bytes().all(|b| b.is_ascii_digit())
                    || (tok.len() > 1 && tok.starts_with('0'))
                {
                    return Err(XtimError::InvalidArg(format!(
                        "logical circuit: bad qubit index '{tok}'"
                    )));
                }
                let v: usize = tok.parse().map_err(|_| {
                    XtimError::InvalidArg(format!("logical circuit: bad qubit index '{tok}'"))
                })?;
                if v >= k {
                    return Err(XtimError::InvalidArg(format!(
                        "logical circuit: qubit {v} out of range (k = {k})"
                    )));
                }
                q[t] = v;
            }
            for t1 in 0..a {
                for t2 in (t1 + 1)..a {
                    if q[t1] == q[t2] {
                        return Err(XtimError::InvalidArg(format!(
                            "logical circuit: gate {} repeats qubit {}",
                            g.name(),
                            q[t1]
                        )));
                    }
                }
            }
            gates.push((g, q));
            i += a;
        }
        Ok(Self { gates })
    }

    /// Canonical text (`"I"` for the identity).
    pub fn to_text(&self) -> String {
        if self.gates.is_empty() {
            return "I".to_string();
        }
        let mut s = String::new();
        for (i, (g, q)) in self.gates.iter().enumerate() {
            if i > 0 {
                s.push(' ');
            }
            s.push_str(g.name());
            for t in 0..g.arity() {
                s.push(' ');
                s.push_str(&q[t].to_string());
            }
        }
        s
    }

    pub fn is_clifford(&self) -> bool {
        self.gates.iter().all(|(g, _)| g.is_clifford())
    }

    /// Max logical qubit index used + 1.
    pub fn width(&self) -> usize {
        self.gates
            .iter()
            .flat_map(|(g, q)| q[..g.arity()].iter().copied())
            .max()
            .map_or(0, |m| m + 1)
    }

    pub fn then(&self, other: &LogicalCircuit) -> LogicalCircuit {
        let mut g = self.gates.clone();
        g.extend_from_slice(&other.gates);
        LogicalCircuit { gates: g }
    }

    pub fn inverse(&self) -> LogicalCircuit {
        let mut gates = Vec::with_capacity(self.gates.len());
        for &(g, q) in self.gates.iter().rev() {
            gates.push((g.conjugate(), q));
        }
        LogicalCircuit { gates }
    }

    /// Stim text of `V^*` on the given physical qubits (`qubit_of[j]` = physical qubit of logical `j`).
    pub fn conjugate_stim(&self, qubit_of: &[usize]) -> String {
        let mut s = String::new();
        for &(g, q) in &self.gates {
            let gc = g.conjugate();
            let p: Vec<usize> = q[..g.arity()].iter().map(|&j| qubit_of[j]).collect();
            match gc {
                LGate::I => {}
                LGate::CCX => {
                    s.push_str(&format!("H {}\nCCZ {} {} {}\nH {}\n", p[2], p[0], p[1], p[2], p[2]));
                }
                _ => {
                    s.push_str(gc.name());
                    for x in &p {
                        s.push(' ');
                        s.push_str(&x.to_string());
                    }
                    s.push('\n');
                }
            }
        }
        s
    }

    /// Apply to a dense state; logical qubit `j` lives at state qubit `qubits[j]`.
    pub fn apply(&self, state: &mut [Cx], qubits: &[usize]) {
        for &(g, q) in &self.gates {
            apply_gate(state, g, &[qubits[q[0]], qubits[q[1]], qubits[q[2]]]);
        }
    }

    /// Conjugate a Pauli `P` by this circuit: returns `Some(Q)` when `V P V^dag = Q` is a signed
    /// Pauli (exact phase), or `None` if `V P V^dag` is not a Pauli.
    ///
    /// Uses an `O(gates)` symbolic Clifford pass whenever possible (including diagonal non-Clifford
    /// gates that commute with `P` along the way), falling back to a matrix-free `O(gates * 4^s)`
    /// check on the circuit's support (`s` qubits; Pauli factors off the support are fixed) only when
    /// a non-Clifford gate is hit non-commutingly (e.g. cancelling `T T = S`).
    pub fn conjugate_pauli(&self, p: LPauli) -> Option<LPauli> {
        let mut cur = p;
        for &(g, q) in &self.gates {
            if let Some(next) = cur.conj_clifford(g, &q) {
                cur = next;
                continue;
            }
            // Commuting diagonal non-Clifford fast path (T/TDag/CS/CSDag/CCZ leave diagonal Paulis fixed).
            let commutes_diag = match g {
                LGate::T | LGate::TDag => (cur.x >> q[0]) & 1 == 0,
                LGate::CS | LGate::CSDag => ((cur.x >> q[0]) | (cur.x >> q[1])) & 1 == 0,
                LGate::CCZ => ((cur.x >> q[0]) | (cur.x >> q[1]) | (cur.x >> q[2])) & 1 == 0,
                _ => false,
            };
            if !commutes_diag {
                return self.conjugate_pauli_on_support(p);
            }
        }
        Some(cur)
    }

    /// Exact matrix-free check `V P V^dag = Q  <=>  (V P V^dag)|c> = Q|c>` for all `c`, on the
    /// circuit's support compressed to local qubits `0..s` (`P = P_sup * P_off`, `P_off` fixed).
    fn conjugate_pauli_on_support(&self, p: LPauli) -> Option<LPauli> {
        let mut sup: Vec<usize> = self
            .gates
            .iter()
            .flat_map(|(g, q)| q[..g.arity()].iter().copied())
            .collect();
        sup.sort_unstable();
        sup.dedup();
        let k = sup.len();
        let gates = self
            .gates
            .iter()
            .map(|&(g, q)| {
                let mut lq = [0usize; 3];
                for t in 0..g.arity() {
                    lq[t] = sup.binary_search(&q[t]).expect("gate qubit in support");
                }
                (g, lq)
            })
            .collect();
        let circ = LogicalCircuit { gates };
        let to_local = |m: u64| (0..k).fold(0u64, |a, i| a | ((m >> sup[i]) & 1) << i);
        let to_global = |m: u64| (0..k).fold(0u64, |a, i| a | ((m >> i) & 1) << sup[i]);
        let off = !to_global(u64::MAX);
        // P = i^ph (X^x Z^z)_sup (X^x Z^z)_off: V acts on the first factor only.
        let pl = LPauli {
            x: to_local(p.x),
            z: to_local(p.z),
            phase: p.phase,
        };
        let dim = 1usize << k;
        let qubits: Vec<usize> = (0..k).collect();
        let v_inv = circ.inverse();
        let mut buf = vec![Cx::ZERO; dim];
        let eval_col = |c: usize, out: &mut [Cx]| {
            out.fill(Cx::ZERO);
            out[c] = Cx::ONE;
            v_inv.apply(out, &qubits);
            pl.apply(out, &qubits);
            circ.apply(out, &qubits);
        };
        let tol = 1e-9;
        eval_col(0, &mut buf);
        let mut xm: Option<u64> = None;
        for (r, &amp) in buf.iter().enumerate() {
            if amp.abs() > tol {
                if xm.is_some() {
                    return None;
                }
                xm = Some(r as u64);
            }
        }
        let x = xm?;
        let c0 = buf[x as usize];
        let mut z = 0u64;
        for j in 0..k {
            let col = 1usize << j;
            eval_col(col, &mut buf);
            let v = buf[(x as usize) ^ col];
            if (v * c0.conj()).re < 0.0 {
                z |= 1u64 << j;
            }
        }
        // Identify phase i^ph such that (i^ph X^x Z^z)|0> = c0 |x>.
        let ph = (0u8..4).find(|&ph| (Cx::i_pow(ph) - c0).abs() < tol)?;
        let cand = LPauli { x, z, phase: ph };
        let mut exp = vec![Cx::ZERO; dim];
        for c in 0..dim {
            eval_col(c, &mut buf);
            exp.fill(Cx::ZERO);
            exp[c] = Cx::ONE;
            cand.apply(&mut exp, &qubits);
            for (&a, &b) in buf.iter().zip(exp.iter()) {
                if (a - b).abs() > tol {
                    return None;
                }
            }
        }
        // Q_sup P_off = i^ph X^x_sup X^x_off Z^z_sup Z^z_off (disjoint supports commute): no extra phase.
        Some(LPauli {
            x: to_global(cand.x) | (p.x & off),
            z: to_global(cand.z) | (p.z & off),
            phase: cand.phase,
        })
    }
}

/// Apply one logical gate to a dense state (state qubits `p[..arity]`, which must be distinct, as
/// [`LogicalCircuit::parse`] enforces: the strided kernels assume one distinct bit per operand).
#[inline]
pub fn apply_gate(state: &mut [Cx], g: LGate, p: &[usize; 3]) {
    debug_assert!(
        (0..g.arity()).all(|i| (i + 1..g.arity()).all(|j| p[i] != p[j])),
        "apply_gate: {} repeats a qubit in {p:?}",
        g.name()
    );
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let n = state.len();
    match g {
        LGate::I => {}
        LGate::X => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = 0;
            while base < n {
                for i in base..(base + bit) {
                    state.swap(i, i + bit);
                }
                base += step;
            }
        }
        LGate::Y => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = 0;
            while base < n {
                for i in base..(base + bit) {
                    let v0 = state[i];
                    let v1 = state[i + bit];
                    state[i] = v1.mul_i_pow(3);
                    state[i + bit] = v0.mul_i_pow(1);
                }
                base += step;
            }
        }
        LGate::Z => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = bit;
            while base < n {
                for a in &mut state[base..(base + bit)] {
                    *a = -*a;
                }
                base += step;
            }
        }
        LGate::H => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = 0;
            while base < n {
                for i in base..(base + bit) {
                    let v0 = state[i];
                    let v1 = state[i + bit];
                    state[i] = (v0 + v1) * h;
                    state[i + bit] = (v0 - v1) * h;
                }
                base += step;
            }
        }
        LGate::SqrtX => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = 0;
            while base < n {
                for i in base..(base + bit) {
                    let v0 = state[i];
                    let v1 = state[i + bit];
                    let sum = v0 + v1;
                    let idiff = (v0 - v1).mul_i_pow(1);
                    state[i] = (sum + idiff) * 0.5;
                    state[i + bit] = (sum - idiff) * 0.5;
                }
                base += step;
            }
        }
        LGate::SqrtXDag => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = 0;
            while base < n {
                for i in base..(base + bit) {
                    let v0 = state[i];
                    let v1 = state[i + bit];
                    let sum = v0 + v1;
                    let idiff = (v0 - v1).mul_i_pow(1);
                    state[i] = (sum - idiff) * 0.5;
                    state[i + bit] = (sum + idiff) * 0.5;
                }
                base += step;
            }
        }
        LGate::S => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = bit;
            while base < n {
                for a in &mut state[base..(base + bit)] {
                    *a = a.mul_i_pow(1);
                }
                base += step;
            }
        }
        LGate::SDag => {
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = bit;
            while base < n {
                for a in &mut state[base..(base + bit)] {
                    *a = a.mul_i_pow(3);
                }
                base += step;
            }
        }
        LGate::T | LGate::TDag => {
            let ph = if g == LGate::T { Cx::omega_pow(1) } else { Cx::omega_pow(7) };
            let bit = 1usize << p[0];
            let step = bit << 1;
            let mut base = bit;
            while base < n {
                for a in &mut state[base..(base + bit)] {
                    *a = *a * ph;
                }
                base += step;
            }
        }
        LGate::CZ => {
            let (b0, b1) = if p[0] < p[1] {
                (1usize << p[0], 1usize << p[1])
            } else {
                (1usize << p[1], 1usize << p[0])
            };
            let (s0, s1) = (b0 << 1, b1 << 1);
            let mut i1 = b1;
            while i1 < n {
                let end1 = i1 + b1;
                let mut i0 = i1 + b0;
                while i0 < end1 {
                    for a in &mut state[i0..(i0 + b0)] {
                        *a = -*a;
                    }
                    i0 += s0;
                }
                i1 += s1;
            }
        }
        LGate::CS | LGate::CSDag => {
            let (b0, b1) = if p[0] < p[1] {
                (1usize << p[0], 1usize << p[1])
            } else {
                (1usize << p[1], 1usize << p[0])
            };
            let (s0, s1) = (b0 << 1, b1 << 1);
            let mut i1 = b1;
            if g == LGate::CS {
                while i1 < n {
                    let end1 = i1 + b1;
                    let mut i0 = i1 + b0;
                    while i0 < end1 {
                        for a in &mut state[i0..(i0 + b0)] {
                            *a = Cx::new(-a.im, a.re);
                        }
                        i0 += s0;
                    }
                    i1 += s1;
                }
            } else {
                while i1 < n {
                    let end1 = i1 + b1;
                    let mut i0 = i1 + b0;
                    while i0 < end1 {
                        for a in &mut state[i0..(i0 + b0)] {
                            *a = Cx::new(a.im, -a.re);
                        }
                        i0 += s0;
                    }
                    i1 += s1;
                }
            }
        }
        LGate::CCZ => {
            let (mut b0, mut b1, mut b2) = (1usize << p[0], 1usize << p[1], 1usize << p[2]);
            if b0 > b1 {
                std::mem::swap(&mut b0, &mut b1);
            }
            if b1 > b2 {
                std::mem::swap(&mut b1, &mut b2);
            }
            if b0 > b1 {
                std::mem::swap(&mut b0, &mut b1);
            }
            let (s0, s1, s2) = (b0 << 1, b1 << 1, b2 << 1);
            let mut i2 = b2;
            while i2 < n {
                let end2 = i2 + b2;
                let mut i1 = i2 + b1;
                while i1 < end2 {
                    let end1 = i1 + b1;
                    let mut i0 = i1 + b0;
                    while i0 < end1 {
                        for a in &mut state[i0..(i0 + b0)] {
                            *a = -*a;
                        }
                        i0 += s0;
                    }
                    i1 += s1;
                }
                i2 += s2;
            }
        }
        LGate::CX => {
            let cb = 1usize << p[0];
            let tb = 1usize << p[1];
            let (b0, o0, b1, o1) = if cb < tb {
                (cb, cb, tb, 0)
            } else {
                (tb, 0, cb, cb)
            };
            let (s0, s1) = (b0 << 1, b1 << 1);
            let mut i1 = o1;
            while i1 < n {
                let end1 = i1 + b1;
                let mut i0 = i1 + o0;
                while i0 < end1 {
                    for i in i0..(i0 + b0) {
                        state.swap(i, i + tb);
                    }
                    i0 += s0;
                }
                i1 += s1;
            }
        }
        LGate::Swap => {
            let (b0, b1) = if p[0] < p[1] {
                (1usize << p[0], 1usize << p[1])
            } else {
                (1usize << p[1], 1usize << p[0])
            };
            let (s0, s1) = (b0 << 1, b1 << 1);
            let diff = b1 - b0;
            let mut i1 = b1;
            while i1 < n {
                let end1 = i1 + b1;
                let mut i0 = i1;
                while i0 < end1 {
                    for i in i0..(i0 + b0) {
                        state.swap(i, i - diff);
                    }
                    i0 += s0;
                }
                i1 += s1;
            }
        }
        LGate::CCX => {
            let tb = 1usize << p[2];
            let mut bits = [(1usize << p[0], true), (1usize << p[1], true), (tb, false)];
            if bits[0].0 > bits[1].0 {
                bits.swap(0, 1);
            }
            if bits[1].0 > bits[2].0 {
                bits.swap(1, 2);
            }
            if bits[0].0 > bits[1].0 {
                bits.swap(0, 1);
            }
            let [(b0, c0), (b1, c1), (b2, c2)] = bits;
            let (o0, o1, o2) = (if c0 { b0 } else { 0 }, if c1 { b1 } else { 0 }, if c2 { b2 } else { 0 });
            let (s0, s1, s2) = (b0 << 1, b1 << 1, b2 << 1);
            let mut i2 = o2;
            while i2 < n {
                let end2 = i2 + b2;
                let mut i1 = i2 + o1;
                while i1 < end2 {
                    let end1 = i1 + b1;
                    let mut i0 = i1 + o0;
                    while i0 < end1 {
                        for i in i0..(i0 + b0) {
                            state.swap(i, i + tb);
                        }
                        i0 += s0;
                    }
                    i1 += s1;
                }
                i2 += s2;
            }
        }
        LGate::CH => {
            let cb = 1usize << p[0];
            let tb = 1usize << p[1];
            let (b0, o0, b1, o1) = if cb < tb {
                (cb, cb, tb, 0)
            } else {
                (tb, 0, cb, cb)
            };
            let (s0, s1) = (b0 << 1, b1 << 1);
            let mut i1 = o1;
            while i1 < n {
                let end1 = i1 + b1;
                let mut i0 = i1 + o0;
                while i0 < end1 {
                    for i in i0..(i0 + b0) {
                        let v0 = state[i];
                        let v1 = state[i + tb];
                        state[i] = (v0 + v1) * h;
                        state[i + tb] = (v0 - v1) * h;
                    }
                    i0 += s0;
                }
                i1 += s1;
            }
        }
    }
}

// ============================================================================
// GF(2) helpers on word slices
// ============================================================================

#[inline]
pub(crate) fn wbit(w: &[u64], i: usize) -> bool {
    (w[i >> 6] >> (i & 63)) & 1 != 0
}

#[inline]
pub(crate) fn wflip(w: &mut [u64], i: usize) {
    w[i >> 6] ^= 1u64 << (i & 63);
}

#[inline]
pub(crate) fn wxor(a: &mut [u64], b: &[u64]) {
    for (x, &y) in a.iter_mut().zip(b.iter()) {
        *x ^= y;
    }
}

#[inline]
pub(crate) fn wzero(a: &[u64]) -> bool {
    a.iter().all(|&w| w == 0)
}

#[inline]
pub(crate) fn wlowest(a: &[u64]) -> Option<usize> {
    for (i, &w) in a.iter().enumerate() {
        if w != 0 {
            return Some(i * 64 + w.trailing_zeros() as usize);
        }
    }
    None
}

#[inline]
pub(crate) fn wparity_and(a: &[u64], b: &[u64]) -> bool {
    let mut acc = 0u32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc ^= (x & y).count_ones();
    }
    acc & 1 != 0
}

#[inline]
pub(crate) fn words(n: usize) -> usize {
    n.div_ceil(64).max(1)
}

/// Lowest-bit-pivot echelon over word vectors with combination tracking.
#[derive(Debug, Clone, Default)]
pub(crate) struct Echelon {
    pub rows: Vec<Vec<u64>>,
    pub combos: Vec<Vec<u64>>,
    pub pivots: Vec<usize>,
}

impl Echelon {
    pub fn reduce(&self, v: &mut [u64], c: &mut [u64]) -> bool {
        for i in 0..self.rows.len() {
            if wbit(v, self.pivots[i]) {
                wxor(v, &self.rows[i]);
                wxor(c, &self.combos[i]);
            }
        }
        !wzero(v)
    }

    pub fn insert(&mut self, v: Vec<u64>, c: Vec<u64>) {
        let p = wlowest(&v).expect("Echelon::insert of zero vector");
        for i in 0..self.rows.len() {
            if wbit(&self.rows[i], p) {
                wxor(&mut self.rows[i], &v);
                wxor(&mut self.combos[i], &c);
            }
        }
        self.rows.push(v);
        self.combos.push(c);
        self.pivots.push(p);
    }
}

// ============================================================================
// Exact Z_4 quadratic Gauss sums
// ============================================================================

#[inline]
fn adj_toggle(adj: &mut [Vec<u64>], u: usize, v: usize) {
    if u != v {
        wflip(&mut adj[u], v);
        wflip(&mut adj[v], u);
    }
}

fn adj_neighbors(adj: &[Vec<u64>], alive: &[bool], j: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for (wi, &w) in adj[j].iter().enumerate() {
        let mut x = w;
        while x != 0 {
            let m = wi * 64 + x.trailing_zeros() as usize;
            x &= x - 1;
            if m != j && alive[m] {
                out.push(m);
            }
        }
    }
    out
}

/// Stack-only exact `Z_4` Gauss sum for `n <= 64` (zero heap allocation, `O(n * degree)` bitwise).
pub(crate) fn gauss_z4_u64(lin_in: &[u8], adj_in: &[u64]) -> Option<(u32, u8)> {
    let n = lin_in.len();
    debug_assert!(n <= 64 && adj_in.len() == n);
    if n == 0 {
        return Some((0, 0));
    }
    let mut lin = [0u8; 64];
    let mut adj = [0u64; 64];
    lin[..n].copy_from_slice(lin_in);
    for i in 0..n {
        adj[i] = adj_in[i] & !(1u64 << i);
    }
    let mut alive: u64 = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let mut a = 0u32;
    let mut b = 0u8;
    while alive != 0 {
        let j = alive.trailing_zeros() as usize;
        alive &= alive - 1;
        let c = adj[j] & alive;
        let lj = lin[j] & 3;
        if lj & 1 == 1 {
            a += 1;
            b = b.wrapping_add(if lj == 1 { 1 } else { 7 });
            let kappa = if lj == 1 { 3u8 } else { 1u8 };
            let mut t = c;
            while t != 0 {
                let m = t.trailing_zeros() as usize;
                t &= t - 1;
                lin[m] = (lin[m] + kappa) & 3;
                adj[m] ^= c ^ (1u64 << m);
            }
        } else {
            if c == 0 {
                if lj == 0 {
                    a += 2;
                    continue;
                }
                return None;
            }
            a += 2;
            let cval = (lj >> 1) & 1;
            let k = c.trailing_zeros() as usize;
            let cp = c & (c - 1);
            alive &= !(1u64 << k);
            let nk = adj[k] & alive;
            let lk = lin[k] & 3;
            b = b.wrapping_add(2 * lk * cval);
            let coef = if cval == 0 { lk } else { (4 - lk) & 3 };
            let mut t = cp;
            while t != 0 {
                let m = t.trailing_zeros() as usize;
                t &= t - 1;
                lin[m] = (lin[m] + coef) & 3;
                if lk & 1 == 1 {
                    adj[m] ^= cp ^ (1u64 << m);
                }
            }
            if cval == 1 {
                let mut t = nk;
                while t != 0 {
                    let m = t.trailing_zeros() as usize;
                    t &= t - 1;
                    lin[m] = (lin[m] + 2) & 3;
                }
            }
            let mut both = nk & cp;
            while both != 0 {
                let m = both.trailing_zeros() as usize;
                both &= both - 1;
                lin[m] = (lin[m] + 2) & 3;
            }
            // Cross-edges between nk and cp (pairs in nk & cp are toggled twice -> unchanged).
            if nk != 0 && cp != 0 {
                let mut t = nk;
                while t != 0 {
                    let m = t.trailing_zeros() as usize;
                    t &= t - 1;
                    adj[m] ^= cp & !(1u64 << m);
                }
                let mut t = cp;
                while t != 0 {
                    let jp = t.trailing_zeros() as usize;
                    t &= t - 1;
                    adj[jp] ^= nk & !(1u64 << jp);
                }
            }
        }
    }
    Some((a, b & 7))
}

/// Exact value of `S = sum_{y in F_2^n} i^{q(y)}` with `q(y) = sum_j L_j y_j + 2 sum_{j<j'} Q_{jj'} y_j y_j'`
/// (mod 4): `None` if `S = 0`, else `Some((a, b))` with `S = sqrt(2)^a * e^{i pi b / 4}`.
pub fn gauss_z4(mut lin: Vec<u8>, mut adj: Vec<Vec<u64>>) -> Option<(u32, u8)> {
    let n = lin.len();
    if n <= 64 {
        let mut adj_u = [0u64; 64];
        for (i, row) in adj.iter().enumerate() {
            adj_u[i] = row.first().copied().unwrap_or(0);
        }
        return gauss_z4_u64(&lin, &adj_u[..n]);
    }
    let mut alive = vec![true; n];
    let mut a = 0u32;
    let mut b = 0u8;
    for j in 0..n {
        if !alive[j] {
            continue;
        }
        alive[j] = false;
        let c = adj_neighbors(&adj, &alive, j);
        for &m in &c {
            adj_toggle(&mut adj, j, m);
        }
        let lj = lin[j] & 3;
        if lj & 1 == 1 {
            a += 1;
            b = b.wrapping_add(if lj == 1 { 1 } else { 7 });
            let kappa = if lj == 1 { 3u8 } else { 1u8 };
            for &m in &c {
                lin[m] = (lin[m] + kappa) & 3;
            }
            for x in 0..c.len() {
                for y in (x + 1)..c.len() {
                    adj_toggle(&mut adj, c[x], c[y]);
                }
            }
        } else {
            if c.is_empty() {
                if lj == 0 {
                    a += 2;
                    continue;
                }
                return None;
            }
            a += 2;
            let cval = (lj >> 1) & 1;
            let k = c[0];
            let cp = &c[1..];
            alive[k] = false;
            let nk = adj_neighbors(&adj, &alive, k);
            for &m in &nk {
                adj_toggle(&mut adj, k, m);
            }
            let lk = lin[k] & 3;
            b = b.wrapping_add(2 * lk * cval);
            let coef = if cval == 0 { lk } else { (4 - lk) & 3 };
            for &m in cp {
                lin[m] = (lin[m] + coef) & 3;
            }
            if lk & 1 == 1 {
                for x in 0..cp.len() {
                    for y in (x + 1)..cp.len() {
                        adj_toggle(&mut adj, cp[x], cp[y]);
                    }
                }
            }
            for &m in &nk {
                if cval == 1 {
                    lin[m] = (lin[m] + 2) & 3;
                }
                for &jp in cp {
                    if jp == m {
                        lin[m] = (lin[m] + 2) & 3;
                    } else {
                        adj_toggle(&mut adj, jp, m);
                    }
                }
            }
        }
    }
    Some((a, b & 7))
}

/// Flat stride-packed closed-form parametric evaluation of the Gauss sum family
/// `S(z) = sum_y i^{sum_j (base_j + 2 <w_j, z>) y_j + 2 sum_{j<j'} A_{jj'} y_j y_{j'}}`.
///
/// On the support `{z : <row, z> = rhs for all rows in cons}`,
/// `S(z) = sqrt(2)^a * omega^{b(z) mod 8}` where
/// `b(z) = b_const + 4 <lin4, z> + sum (delta * <v, z>) + 4 sum (<u, z> * <v, z>) (mod 8)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GaussZ4FormFlat {
    pub a: u32,
    pub b_const: u8,
    pub zw: usize,
    pub lin4: Vec<u64>,
    pub lin2_z: Vec<u64>,
    pub lin2_delta: Vec<u8>,
    pub quad4_u: Vec<u64>,
    pub quad4_v: Vec<u64>,
    pub cons_z: Vec<u64>,
    pub cons_rhs: Vec<bool>,
}

/// Const-generic stack-register fast path for [`gauss_z4_form_flat`] with compile-time unrolled
/// `AW`-word adjacency and `ZW`-word parameter XORs (diagonal bits of `adj` are dead and skipped).
fn gauss_z4_form_const<const AW: usize, const ZW: usize>(
    base: &mut [u8],
    w_flat: &mut [u64],
    adj_flat: &mut [u64],
) -> Option<GaussZ4FormFlat> {
    let n = base.len();
    let (adj_rows, adj_rem) = adj_flat.as_chunks_mut::<AW>();
    let (w_rows, w_rem) = w_flat.as_chunks_mut::<ZW>();
    debug_assert!(adj_rem.is_empty() && adj_rows.len() == n);
    debug_assert!(w_rem.is_empty() && w_rows.len() == n);

    let mut alive = [0u64; AW];
    for i in 0..n {
        alive[i >> 6] |= 1u64 << (i & 63);
    }

    let mut a = 0u32;
    let mut b_const = 0u8;
    let mut lin4 = [0u64; ZW];
    let mut lin2_z: Vec<u64> = Vec::with_capacity(n * ZW);
    let mut lin2_delta: Vec<u8> = Vec::with_capacity(n);
    let mut quad4_u: Vec<u64> = Vec::with_capacity((n / 2) * ZW);
    let mut quad4_v: Vec<u64> = Vec::with_capacity((n / 2) * ZW);
    let mut cons_z: Vec<u64> = Vec::new();
    let mut cons_rhs: Vec<bool> = Vec::new();

    let mut w0 = 0usize;
    loop {
        while w0 < AW && alive[w0] == 0 {
            w0 += 1;
        }
        if w0 == AW {
            break;
        }
        let j = w0 * 64 + alive[w0].trailing_zeros() as usize;
        alive[w0] &= alive[w0] - 1;
        let mut c_mask = [0u64; AW];
        let mut c_or = 0u64;
        let adj_j = adj_rows[j];
        for wi in 0..AW {
            let v = adj_j[wi] & alive[wi];
            c_mask[wi] = v;
            c_or |= v;
        }
        let wj = w_rows[j];
        let mut wj_or = 0u64;
        for z in 0..ZW {
            wj_or |= wj[z];
        }
        let wj_zero = wj_or == 0;
        let bj = base[j] & 3;
        if bj & 1 == 1 {
            a += 1;
            if bj == 1 {
                b_const = b_const.wrapping_add(1) & 7;
                if !wj_zero {
                    lin2_z.extend_from_slice(&wj);
                    lin2_delta.push(6);
                }
            } else {
                b_const = b_const.wrapping_add(7) & 7;
                if !wj_zero {
                    lin2_z.extend_from_slice(&wj);
                    lin2_delta.push(2);
                }
            }
            if c_or != 0 {
                let delta_b = 4 - bj;
                for wi in w0..AW {
                    let mut x = c_mask[wi];
                    while x != 0 {
                        let m = wi * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        base[m] = (base[m] + delta_b) & 3;
                        let wm = &mut w_rows[m];
                        for z in 0..ZW {
                            wm[z] ^= wj[z];
                        }
                        let am = &mut adj_rows[m];
                        for w_i in 0..AW {
                            am[w_i] ^= c_mask[w_i];
                        }
                    }
                }
            }
        } else {
            let c0 = (bj >> 1) & 1;
            if c_or == 0 {
                if wj_zero {
                    if c0 == 0 {
                        a += 2;
                        continue;
                    }
                    return None;
                }
                a += 2;
                cons_z.extend_from_slice(&wj);
                cons_rhs.push(c0 == 1);
                continue;
            }
            a += 2;
            let mut kw = w0;
            while c_mask[kw] == 0 {
                kw += 1;
            }
            let k = kw * 64 + c_mask[kw].trailing_zeros() as usize;
            c_mask[kw] &= c_mask[kw] - 1;
            alive[kw] ^= 1u64 << (k & 63);
            let mut nk_mask = [0u64; AW];
            let mut nk_or = 0u64;
            let mut cp_or = 0u64;
            let adj_k = adj_rows[k];
            for wi in 0..AW {
                let v = adj_k[wi] & alive[wi];
                nk_mask[wi] = v;
                nk_or |= v;
                cp_or |= c_mask[wi];
            }
            let bk = base[k] & 3;
            let wk = w_rows[k];
            let mut wk_or = 0u64;
            for z in 0..ZW {
                wk_or |= wk[z];
            }
            let wk_zero = wk_or == 0;

            let wj_eff = if c0 == 0 {
                (2 * bk) & 7
            } else {
                b_const = b_const.wrapping_add(2 * bk) & 7;
                if !wk_zero {
                    for z in 0..ZW {
                        lin4[z] ^= wk[z];
                    }
                }
                (8 - 2 * bk) & 7
            };
            if !wj_zero {
                match wj_eff {
                    0 => {}
                    4 => {
                        for z in 0..ZW {
                            lin4[z] ^= wj[z];
                        }
                    }
                    2 | 6 => {
                        lin2_z.extend_from_slice(&wj);
                        lin2_delta.push(wj_eff);
                    }
                    _ => unreachable!(),
                }
                if !wk_zero {
                    quad4_u.extend_from_slice(&wj);
                    quad4_v.extend_from_slice(&wk);
                }
            }

            if cp_or != 0 {
                let bk_odd = (bk & 1) == 1;
                let add_cp = if bk_odd { (bk + 2 * c0) & 3 } else { bk };
                let mut w_src = wk;
                if bk_odd {
                    for z in 0..ZW {
                        w_src[z] ^= wj[z];
                    }
                }
                let mut cp_adj_xor = nk_mask;
                if bk_odd {
                    for w_i in 0..AW {
                        cp_adj_xor[w_i] ^= c_mask[w_i];
                    }
                }
                for wi in w0..AW {
                    let mut x = c_mask[wi];
                    while x != 0 {
                        let m = wi * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        base[m] = (base[m] + add_cp) & 3;
                        let wm = &mut w_rows[m];
                        for z in 0..ZW {
                            wm[z] ^= w_src[z];
                        }
                        let am = &mut adj_rows[m];
                        for w_i in 0..AW {
                            am[w_i] ^= cp_adj_xor[w_i];
                        }
                    }
                }
            }
            if nk_or != 0 {
                let add_nk = 2 * c0;
                for wi in w0..AW {
                    let mut x = nk_mask[wi];
                    while x != 0 {
                        let m = wi * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let bump = (((c_mask[wi] >> (m & 63)) & 1) as u8) << 1;
                        base[m] = (base[m] + add_nk + bump) & 3;
                        let wm = &mut w_rows[m];
                        for z in 0..ZW {
                            wm[z] ^= wj[z];
                        }
                        if cp_or != 0 {
                            let am = &mut adj_rows[m];
                            for w_i in 0..AW {
                                am[w_i] ^= c_mask[w_i];
                            }
                        }
                    }
                }
            }
        }
    }
    Some(GaussZ4FormFlat {
        a,
        b_const,
        zw: ZW,
        lin4: lin4.to_vec(),
        lin2_z,
        lin2_delta,
        quad4_u,
        quad4_v,
        cons_z,
        cons_rhs,
    })
}

/// Eliminate flat row-major `adj_flat` (`n * words(n)`) and `w_flat` (`n * words(nz)`) in place,
/// returning both the affine support constraints and the exact mod-8 phase polynomial for every `z`.
/// Diagonal bits of `adj_flat` are ignored (`n = 0` yields the empty form `a = 0`, `b = 0`).
pub(crate) fn gauss_z4_form_flat(
    base: &mut [u8],
    w_flat: &mut [u64],
    adj_flat: &mut [u64],
    nz: usize,
) -> Option<GaussZ4FormFlat> {
    let n = base.len();
    let zw = words(nz);
    let aw = words(n);
    debug_assert_eq!(w_flat.len(), n * zw);
    debug_assert_eq!(adj_flat.len(), n * aw);
    match (aw, zw) {
        (1, 1) => gauss_z4_form_const::<1, 1>(base, w_flat, adj_flat),
        (1, 2) => gauss_z4_form_const::<1, 2>(base, w_flat, adj_flat),
        (2, 1) => gauss_z4_form_const::<2, 1>(base, w_flat, adj_flat),
        (2, 2) => gauss_z4_form_const::<2, 2>(base, w_flat, adj_flat),
        (3, 2) => gauss_z4_form_const::<3, 2>(base, w_flat, adj_flat),
        (4, 2) => gauss_z4_form_const::<4, 2>(base, w_flat, adj_flat),
        (5, 2) => gauss_z4_form_const::<5, 2>(base, w_flat, adj_flat),
        (6, 2) => gauss_z4_form_const::<6, 2>(base, w_flat, adj_flat),
        _ => gauss_z4_form_dyn(base, w_flat, adj_flat, zw),
    }
}

/// Runtime-width eliminator behind [`gauss_z4_form_flat`] for shapes without a const-generic arm.
/// Words below the lowest alive word `w0` are dead (never read again) and are skipped throughout.
fn gauss_z4_form_dyn(
    base: &mut [u8],
    w_flat: &mut [u64],
    adj_flat: &mut [u64],
    zw: usize,
) -> Option<GaussZ4FormFlat> {
    let n = base.len();
    let aw = words(n);
    let mut alive = vec![0u64; aw];
    for i in 0..n {
        alive[i >> 6] |= 1u64 << (i & 63);
    }

    let mut a = 0u32;
    let mut b_const = 0u8;
    let mut lin4 = vec![0u64; zw];
    let mut lin2_z: Vec<u64> = Vec::with_capacity(n * zw);
    let mut lin2_delta: Vec<u8> = Vec::with_capacity(n);
    let mut quad4_u: Vec<u64> = Vec::with_capacity((n / 2) * zw);
    let mut quad4_v: Vec<u64> = Vec::with_capacity((n / 2) * zw);
    let mut cons_z: Vec<u64> = Vec::new();
    let mut cons_rhs: Vec<bool> = Vec::new();

    let mut c_mask = vec![0u64; aw];
    let mut nk_mask = vec![0u64; aw];
    let mut cp_adj_xor = vec![0u64; aw];
    let mut wj = vec![0u64; zw];
    let mut wk = vec![0u64; zw];
    let mut w_both = vec![0u64; zw];

    let mut w0 = 0usize;
    loop {
        while w0 < aw && alive[w0] == 0 {
            w0 += 1;
        }
        if w0 == aw {
            break;
        }
        let j = w0 * 64 + alive[w0].trailing_zeros() as usize;
        alive[w0] &= alive[w0] - 1;
        let mut c_empty = true;
        for wi in w0..aw {
            let v = adj_flat[j * aw + wi] & alive[wi];
            c_mask[wi] = v;
            c_empty &= v == 0;
        }
        wj.copy_from_slice(&w_flat[j * zw..(j + 1) * zw]);
        let wj_zero = wzero(&wj);
        let bj = base[j] & 3;
        if bj & 1 == 1 {
            a += 1;
            if bj == 1 {
                b_const = b_const.wrapping_add(1) & 7;
                if !wj_zero {
                    lin2_z.extend_from_slice(&wj);
                    lin2_delta.push(6);
                }
            } else {
                b_const = b_const.wrapping_add(7) & 7;
                if !wj_zero {
                    lin2_z.extend_from_slice(&wj);
                    lin2_delta.push(2);
                }
            }
            if !c_empty {
                let delta_b = 4 - bj;
                for wi in w0..aw {
                    let mut x = c_mask[wi];
                    while x != 0 {
                        let m = wi * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        base[m] = (base[m] + delta_b) & 3;
                        wxor(&mut w_flat[m * zw..(m + 1) * zw], &wj);
                        let row = &mut adj_flat[m * aw..(m + 1) * aw];
                        for w_i in w0..aw {
                            row[w_i] ^= c_mask[w_i];
                        }
                    }
                }
            }
        } else {
            let c0 = (bj >> 1) & 1;
            if c_empty {
                if wj_zero {
                    if c0 == 0 {
                        a += 2;
                        continue;
                    }
                    return None;
                }
                a += 2;
                cons_z.extend_from_slice(&wj);
                cons_rhs.push(c0 == 1);
                continue;
            }
            a += 2;
            let mut kw = w0;
            while c_mask[kw] == 0 {
                kw += 1;
            }
            let k = kw * 64 + c_mask[kw].trailing_zeros() as usize;
            c_mask[kw] &= c_mask[kw] - 1;
            alive[kw] ^= 1u64 << (k & 63);
            let mut nk_empty = true;
            let mut cp_empty = true;
            for wi in w0..aw {
                let v = adj_flat[k * aw + wi] & alive[wi];
                nk_mask[wi] = v;
                nk_empty &= v == 0;
                cp_empty &= c_mask[wi] == 0;
            }
            let bk = base[k] & 3;
            wk.copy_from_slice(&w_flat[k * zw..(k + 1) * zw]);
            let wk_zero = wzero(&wk);

            let wj_eff = if c0 == 0 {
                (2 * bk) & 7
            } else {
                b_const = b_const.wrapping_add(2 * bk) & 7;
                if !wk_zero {
                    wxor(&mut lin4, &wk);
                }
                (8 - 2 * bk) & 7
            };
            if !wj_zero {
                match wj_eff {
                    0 => {}
                    4 => wxor(&mut lin4, &wj),
                    2 | 6 => {
                        lin2_z.extend_from_slice(&wj);
                        lin2_delta.push(wj_eff);
                    }
                    _ => unreachable!(),
                }
                if !wk_zero {
                    quad4_u.extend_from_slice(&wj);
                    quad4_v.extend_from_slice(&wk);
                }
            }

            if !cp_empty {
                let bk_odd = (bk & 1) == 1;
                let add_cp = if bk_odd { (bk + 2 * c0) & 3 } else { bk };
                let w_src: &[u64] = if bk_odd {
                    for z_i in 0..zw {
                        w_both[z_i] = wk[z_i] ^ wj[z_i];
                    }
                    &w_both
                } else {
                    &wk
                };
                for w_i in w0..aw {
                    cp_adj_xor[w_i] = if bk_odd {
                        c_mask[w_i] ^ nk_mask[w_i]
                    } else {
                        nk_mask[w_i]
                    };
                }
                for wi in w0..aw {
                    let mut x = c_mask[wi];
                    while x != 0 {
                        let m = wi * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        base[m] = (base[m] + add_cp) & 3;
                        wxor(&mut w_flat[m * zw..(m + 1) * zw], w_src);
                        let row = &mut adj_flat[m * aw..(m + 1) * aw];
                        for w_i in w0..aw {
                            row[w_i] ^= cp_adj_xor[w_i];
                        }
                    }
                }
            }
            if !nk_empty {
                let add_nk = 2 * c0;
                for wi in w0..aw {
                    let mut x = nk_mask[wi];
                    while x != 0 {
                        let m = wi * 64 + x.trailing_zeros() as usize;
                        x &= x - 1;
                        let bump = if !cp_empty {
                            (((c_mask[wi] >> (m & 63)) & 1) as u8) << 1
                        } else {
                            0
                        };
                        base[m] = (base[m] + add_nk + bump) & 3;
                        wxor(&mut w_flat[m * zw..(m + 1) * zw], &wj);
                        if !cp_empty {
                            let row = &mut adj_flat[m * aw..(m + 1) * aw];
                            for w_i in w0..aw {
                                row[w_i] ^= c_mask[w_i];
                            }
                        }
                    }
                }
            }
        }
    }
    Some(GaussZ4FormFlat {
        a,
        b_const,
        zw,
        lin4,
        lin2_z,
        lin2_delta,
        quad4_u,
        quad4_v,
        cons_z,
        cons_rhs,
    })
}

#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct GaussZ4Form {
    pub a: u32,
    pub b_const: u8,
    pub lin4: Vec<u64>,
    pub lin2: Vec<(Vec<u64>, u8)>,
    pub quad4: Vec<(Vec<u64>, Vec<u64>)>,
    pub cons: Vec<(Vec<u64>, bool)>,
}

/// Row-major `n * width` copy of `rows` (each truncated / zero-padded to `width` words).
fn flatten_rows(rows: &[Vec<u64>], n: usize, width: usize) -> Vec<u64> {
    debug_assert!(rows.len() <= n, "{} rows for {n} variables", rows.len());
    let mut flat = vec![0u64; n * width];
    for (dst, row) in flat.chunks_exact_mut(width).zip(rows) {
        let len = row.len().min(width);
        dst[..len].copy_from_slice(&row[..len]);
    }
    flat
}

#[cfg(test)]
pub(crate) fn gauss_z4_form(
    mut base: Vec<u8>,
    w_in: &[Vec<u64>],
    adj_in: &[Vec<u64>],
    nz: usize,
) -> Option<GaussZ4Form> {
    let n = base.len();
    let mut w_flat = flatten_rows(w_in, n, words(nz));
    let mut adj_flat = flatten_rows(adj_in, n, words(n));
    let f = gauss_z4_form_flat(&mut base, &mut w_flat, &mut adj_flat, nz)?;
    Some(GaussZ4Form {
        a: f.a,
        b_const: f.b_const,
        lin4: f.lin4,
        lin2: f
            .lin2_z
            .chunks_exact(f.zw)
            .zip(f.lin2_delta)
            .map(|(v, d)| (v.to_vec(), d))
            .collect(),
        quad4: f
            .quad4_u
            .chunks_exact(f.zw)
            .zip(f.quad4_v.chunks_exact(f.zw))
            .map(|(u, v)| (u.to_vec(), v.to_vec()))
            .collect(),
        cons: f
            .cons_z
            .chunks_exact(f.zw)
            .zip(f.cons_rhs)
            .map(|(r, rhs)| (r.to_vec(), rhs))
            .collect(),
    })
}

/// Support of the Gauss sum family `S(z) = sum_y i^{q_z(y)}` whose linear coefficients depend
/// affinely on parameters `z in F_2^nz`: `L_j(z) = base_j + 2 (w_j . z)`.
/// Returns `(a, constraints)`: `S(z) != 0` iff every `(row . z) = rhs` holds, with `|S(z)| = sqrt(2)^a`.
pub fn gauss_z4_support(
    mut base: Vec<u8>,
    w: Vec<Vec<u64>>,
    adj: Vec<Vec<u64>>,
    nz: usize,
) -> Option<(u32, Vec<(Vec<u64>, bool)>)> {
    let n = base.len();
    // Only `base mod 4` matters; reducing up front keeps the eliminator's `u8` sums overflow-free.
    base.iter_mut().for_each(|b| *b &= 3);
    let mut w_flat = flatten_rows(&w, n, words(nz));
    let mut adj_flat = flatten_rows(&adj, n, words(n));
    let f = gauss_z4_form_flat(&mut base, &mut w_flat, &mut adj_flat, nz)?;
    let cons = f
        .cons_z
        .chunks_exact(f.zw)
        .zip(f.cons_rhs)
        .map(|(r, rhs)| (r.to_vec(), rhs))
        .collect();
    Some((f.a, cons))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::open_port::verify::{circuit_matrix, lpauli_matrix, pauli_decompose, CMatrix};

    fn brute(lin: &[u8], adj: &[Vec<u64>]) -> Cx {
        let n = lin.len();
        let mut s = Cx::ZERO;
        for y in 0u64..(1u64 << n) {
            let mut q = 0u32;
            for j in 0..n {
                if (y >> j) & 1 == 1 {
                    q += lin[j] as u32;
                    for jp in (j + 1)..n {
                        if (y >> jp) & 1 == 1 && wbit(&adj[j], jp) {
                            q += 2;
                        }
                    }
                }
            }
            s += Cx::i_pow((q & 3) as u8);
        }
        s
    }

    fn rng(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        crate::rng::mix(*state)
    }

    #[test]
    fn bitmask_canonical_inline_and_wide() {
        let mut m = BitMask::ZERO;
        assert!(m.is_zero());
        assert_eq!(m.highest_bit(), None);
        m.set(0);
        m.set(127);
        assert!(m.is_inline());
        assert_eq!(m.highest_bit(), Some(127));
        m.set(200);
        assert!(!m.is_inline());
        assert_eq!(m.highest_bit(), Some(200));
        assert_eq!(m.iter_ones().collect::<Vec<_>>(), vec![0, 127, 200]);
        m.flip(200);
        assert!(m.is_inline());
        let mut a = BitMask::from_words(&[0xab, 0xcd, 0xef, 0x0]);
        let b = BitMask::from_words(&[0x01, 0x02, 0xef]);
        a ^= &b;
        assert!(a.is_inline() && a.as_words() == [0xaa, 0xcf]);
        assert_eq!(a.parity_and(&BitMask::from_u64(0x01)), false);
        assert_eq!(a.parity_and(&BitMask::from_u64(0x02)), true);

        // Word-aligned xor_shifted vs bit-by-bit flip across inline/wide boundaries and cancellation.
        let mut st = 0x51a7_c0deu64;
        let offsets = [0usize, 1, 7, 63, 64, 65, 127, 128, 129, 192, 255];
        for trial in 0..200 {
            let mut mk = |words_n: usize| -> BitMask {
                let w: Vec<u64> = (0..words_n).map(|_| rng(&mut st)).collect();
                BitMask::from_words(&w)
            };
            let base = mk(trial % 5);
            let rhs = mk((trial / 5) % 4);
            let off = offsets[trial % offsets.len()];
            let mut got = base.clone();
            got.xor_shifted(&rhs, off);
            let mut want = base.clone();
            for b in rhs.iter_ones() {
                want.flip(b + off);
            }
            assert_eq!(got, want, "xor_shifted mismatch trial={trial} off={off}");
            assert_eq!(got.is_inline(), want.is_inline(), "canonical inline mismatch");
            // Self-cancellation back to base (including Heap -> Inline demotion).
            got.xor_shifted(&rhs, off);
            assert_eq!(got, base);
            assert_eq!(got.is_inline(), base.is_inline());
        }
        // Numeric big-endian Ord consistency on inline & wide masks.
        assert!(BitMask::ZERO < BitMask::from_u64(1));
        assert!(BitMask::from_words(&[u64::MAX, 0]) < BitMask::from_words(&[0, 1]));
        assert!(BitMask::from_words(&[u64::MAX, u64::MAX]) < BitMask::from_words(&[0, 0, 1]));
    }

    #[test]
    fn gauss_z4_matches_brute_force() {
        let mut st = 7u64;
        for trial in 0..3000 {
            let n = 1 + (trial % 9);
            let lin: Vec<u8> = (0..n).map(|_| (rng(&mut st) & 3) as u8).collect();
            let mut adj = vec![vec![0u64; 1]; n];
            for u in 0..n {
                for v in (u + 1)..n {
                    if rng(&mut st) & 1 == 1 {
                        wflip(&mut adj[u], v);
                        wflip(&mut adj[v], u);
                    }
                }
            }
            let bf = brute(&lin, &adj);
            match gauss_z4(lin.clone(), adj.clone()) {
                None => assert!(bf.abs() < 1e-9, "trial {trial}: expected zero, brute {bf:?}"),
                Some((a, b)) => {
                    let v = Cx::omega_pow(b).scale(2f64.sqrt().powi(a as i32));
                    assert!((v - bf).abs() < 1e-9, "trial {trial}: {v:?} vs {bf:?}");
                }
            }
        }
    }

    #[test]
    fn gauss_z4_support_matches_brute_force() {
        let mut st = 11u64;
        for trial in 0..1500 {
            let n = 1 + (trial % 7);
            let nz = 1 + (trial % 4);
            let base: Vec<u8> = (0..n).map(|_| (rng(&mut st) & 3) as u8).collect();
            let w: Vec<Vec<u64>> = (0..n)
                .map(|_| vec![rng(&mut st) & ((1u64 << nz) - 1)])
                .collect();
            let mut adj = vec![vec![0u64; 1]; n];
            for u in 0..n {
                for v in (u + 1)..n {
                    if rng(&mut st) & 1 == 1 {
                        wflip(&mut adj[u], v);
                        wflip(&mut adj[v], u);
                    }
                }
            }
            let sup = gauss_z4_support(base.clone(), w.clone(), adj.clone(), nz);
            for z in 0u64..(1u64 << nz) {
                let lin: Vec<u8> = (0..n)
                    .map(|j| (base[j] + 2 * (((w[j][0] & z).count_ones() & 1) as u8)) & 3)
                    .collect();
                let bf = brute(&lin, &adj);
                match &sup {
                    None => assert!(bf.abs() < 1e-9),
                    Some((a, cons)) => {
                        let ok = cons
                            .iter()
                            .all(|(row, rhs)| (((row[0] & z).count_ones() & 1) == 1) == *rhs);
                        if ok {
                            let mag = 2f64.sqrt().powi(*a as i32);
                            assert!((bf.abs() - mag).abs() < 1e-9, "trial {trial} z {z}");
                        } else {
                            assert!(bf.abs() < 1e-9, "trial {trial} z {z}: expected zero");
                        }
                    }
                }
            }
        }
    }

    /// Direct evaluation of a [`GaussZ4Form`] at `z`: `None` off the support, else `(a, b mod 8)`.
    fn eval_form(f: &GaussZ4Form, z: &[u64]) -> Option<(u32, u8)> {
        for (row, rhs) in &f.cons {
            if wparity_and(row, z) != *rhs {
                return None;
            }
        }
        let mut b = f.b_const;
        if wparity_and(&f.lin4, z) {
            b = b.wrapping_add(4);
        }
        for (v, delta) in &f.lin2 {
            if wparity_and(v, z) {
                b = b.wrapping_add(*delta);
            }
        }
        for (u, v) in &f.quad4 {
            if wparity_and(u, z) && wparity_and(v, z) {
                b = b.wrapping_add(4);
            }
        }
        Some((f.a, b & 7))
    }

    /// Exhaustive exact `S(z) = sum_y i^{q_z(y)}` for EVERY `z` against the closed form (support, `|S|`
    /// and mod-8 phase) on sparse / dense graphs (heavy `nk & cp` overlap), all-even / all-odd / mixed
    /// bases, stray diagonal bits and identically-zero sums, independently of `gauss_z4`.
    #[test]
    fn gauss_z4_form_exhaustive_brute_force() {
        let mut st = 0x6a55_f0e1u64;
        let (mut n_none, mut n_cons, mut n_quad, mut n_lin2) = (0, 0, 0, 0);
        for trial in 0..1500usize {
            let n = trial % 9;
            let nz = (trial / 9) % 6;
            let parity = (trial / 54) % 3;
            let base: Vec<u8> = (0..n)
                .map(|_| {
                    let r = (rng(&mut st) & 3) as u8;
                    match parity {
                        0 => r,
                        1 => r & 2,
                        _ => r | 1,
                    }
                })
                .collect();
            let zmask = (1u64 << nz) - 1;
            let w: Vec<Vec<u64>> = (0..n).map(|_| vec![rng(&mut st) & zmask]).collect();
            let dens = 1 + trial % 3;
            let mut adj = vec![vec![0u64; 1]; n];
            for u in 0..n {
                if trial % 7 == 0 {
                    wflip(&mut adj[u], u);
                }
                for v in (u + 1)..n {
                    if (rng(&mut st) & 3) < dens as u64 {
                        wflip(&mut adj[u], v);
                        wflip(&mut adj[v], u);
                    }
                }
            }
            let form = gauss_z4_form(base.clone(), &w, &adj, nz);
            match &form {
                None => n_none += 1,
                Some(f) => {
                    n_cons += usize::from(!f.cons.is_empty());
                    n_quad += usize::from(!f.quad4.is_empty());
                    n_lin2 += usize::from(f.lin2.iter().any(|l| l.1 == 2) && f.lin2.iter().any(|l| l.1 == 6));
                }
            }
            for z in 0u64..=zmask {
                let lin: Vec<u8> = (0..n)
                    .map(|j| (base[j] + 2 * (((w[j][0] & z).count_ones() & 1) as u8)) & 3)
                    .collect();
                let bf = brute(&lin, &adj);
                let got = form
                    .as_ref()
                    .and_then(|f| eval_form(f, &[z]))
                    .map_or(Cx::ZERO, |(a, b)| Cx::omega_pow(b).scale(2f64.sqrt().powi(a as i32)));
                assert!((got - bf).abs() < 1e-9, "trial {trial} n {n} nz {nz} z {z}: {got:?} vs {bf:?}");
            }
        }
        assert!(n_none > 0 && n_cons > 0 && n_quad > 0 && n_lin2 > 0, "{n_none} {n_cons} {n_quad} {n_lin2}");
    }

    /// `BitMask::Ord` is the numeric order of the bit set (inline and heap), consistent with `Eq`.
    #[test]
    fn bitmask_ord_is_numeric_and_consistent_with_eq() {
        let mut st = 0x0bd3_77a1u64;
        let mk = |st: &mut u64, nw: usize| -> BitMask {
            let w: Vec<u64> = (0..nw).map(|i| if rng(st) & 3 == 0 { 0 } else { rng(st) >> (i * 13 % 64) }).collect();
            BitMask::from_words(&w)
        };
        let mut all: Vec<BitMask> = (0..300).map(|i| mk(&mut st, i % 5)).collect();
        all.push(BitMask::ZERO);
        all.push(BitMask::from_words(&[0, 0, 0, 1]));
        for a in &all {
            for b in &all {
                let num = |m: &BitMask| m.as_words().iter().rev().copied().collect::<Vec<_>>();
                let (wa, wb) = (num(a), num(b));
                let want = wa.len().cmp(&wb.len()).then_with(|| wa.cmp(&wb));
                assert_eq!(a.cmp(b), want);
                assert_eq!(a.partial_cmp(b), Some(want));
                assert_eq!(a.cmp(b) == Ordering::Equal, a == b);
                if wa.len() <= 2 && wb.len() <= 2 {
                    let u = |m: &BitMask| m.as_words().iter().rev().fold(0u128, |acc, &x| (acc << 64) | x as u128);
                    assert_eq!(a.cmp(b), u(a).cmp(&u(b)));
                }
            }
        }
    }

    /// The hand-written `Eq` / `Hash` agree (`a == b => hash(a) == hash(b)`) for the same bit set
    /// built along every mutation path, including sparse heap masks with interior zero words and
    /// heap -> inline demotion; every heap mask keeps `len >= 3` with a nonzero top word.
    #[test]
    fn bitmask_eq_hash_consistent_across_construction_paths() {
        use std::collections::hash_map::DefaultHasher;
        use std::collections::HashSet;
        let h = |m: &BitMask| {
            let mut s = DefaultHasher::new();
            m.hash(&mut s);
            s.finish()
        };
        let sets: [&[usize]; 9] = [&[], &[0], &[63, 64], &[127], &[128], &[0, 300], &[5, 64 * 7 + 1], &[129, 700], &[1, 2, 3, 191, 192]];
        let mut uniq = HashSet::new();
        for bits in sets {
            let mut v: Vec<BitMask> = Vec::new();
            let mut a = BitMask::ZERO;
            bits.iter().rev().for_each(|&b| a.flip(b));
            v.push(a);
            let mut w = vec![0u64; 16];
            bits.iter().for_each(|&b| w[b >> 6] |= 1 << (b & 63));
            v.push(BitMask::from_words(&w)); // trailing zero words trimmed
            let mut x = BitMask::ZERO;
            x.xor_slice(&w);
            v.push(x);
            let mut y = BitMask::from_words(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1]); // heap; demotes on cancel
            y.xor_slice(&w);
            y.flip(64 * 11);
            v.push(y);
            let mut z = BitMask::from_u64(1);
            z.xor_shifted(&BitMask::from_words(&w), 0);
            z.flip(0);
            v.push(z);
            for m in &v {
                assert_eq!(m.iter_ones().collect::<Vec<_>>(), bits);
                assert_eq!(m, &v[0]);
                assert_eq!(h(m), h(&v[0]), "{bits:?}");
                assert_eq!(m.is_inline(), bits.iter().all(|&b| b < 128));
                if !m.is_inline() {
                    let ws = m.as_words();
                    assert!(ws.len() >= 3 && ws[ws.len() - 1] != 0, "{bits:?}: non-canonical heap");
                }
            }
            assert!(uniq.insert(v[0].clone()) && !uniq.insert(v[v.len() - 1].clone()));
        }
        assert_ne!(BitMask::from_words(&[0, 0, 1]), BitMask::from_words(&[0, 0, 0, 1]));
    }

    #[test]
    fn gauss_z4_form_matches_gauss_z4_exact_phase_and_wide() {
        let mut st = 0x9a05_5f01u64;
        for &(n, nz) in &[
            (0usize, 0usize),
            (0, 5),
            (1, 0),
            (4, 3),
            (8, 6),
            (17, 12),
            (32, 64),
            (64, 65),
            (65, 10),
            (78, 80),
        ] {
            let aw = words(n);
            let zw = words(nz);
            for rep in 0..8 {
                let base: Vec<u8> = (0..n).map(|_| (rng(&mut st) & 3) as u8).collect();
                let w: Vec<Vec<u64>> = (0..n)
                    .map(|_| {
                        let mut v = vec![0u64; zw];
                        for b in 0..nz {
                            if rng(&mut st) & 3 == 0 {
                                wflip(&mut v, b);
                            }
                        }
                        v
                    })
                    .collect();
                let mut adj = vec![vec![0u64; aw]; n];
                for u in 0..n {
                    if rep == 0 {
                        // Also inject stray diagonal bits to ensure gauss_z4_form masks them.
                        wflip(&mut adj[u], u);
                    }
                    for v in (u + 1)..n {
                        if rng(&mut st) & 3 == 0 {
                            wflip(&mut adj[u], v);
                            wflip(&mut adj[v], u);
                        }
                    }
                }
                let form = gauss_z4_form(base.clone(), &w, &adj, nz);
                for _ in 0..16 {
                    let mut z = vec![0u64; zw];
                    for b in 0..nz {
                        if rng(&mut st) & 1 == 1 {
                            wflip(&mut z, b);
                        }
                    }
                    let lin: Vec<u8> = (0..n)
                        .map(|j| (base[j] + 2 * (wparity_and(&w[j], &z) as u8)) & 3)
                        .collect();
                    let mut adj_clean = adj.clone();
                    for u in 0..n {
                        adj_clean[u][u >> 6] &= !(1u64 << (u & 63));
                    }
                    let want = gauss_z4(lin, adj_clean);
                    let got = form.as_ref().and_then(|f| eval_form(f, &z));
                    assert_eq!(got, want, "gauss_z4_form mismatch n={n} nz={nz} rep={rep}");
                }
            }
        }
    }

    /// Every const-generic `(AW, ZW)` arm of `gauss_z4_form_flat` equals the runtime-width eliminator
    /// bit for bit (identical pivot order, so identical rows), and both match `gauss_z4` at sampled
    /// `z`, across the `words(n)` / `words(nz)` boundaries: all eight const arms plus the `aw >= 7`,
    /// `zw >= 3` and `(aw >= 3, zw == 1)` fallbacks, with random (dead) diagonal bits everywhere.
    #[test]
    fn gauss_z4_form_const_arms_match_dynamic_at_word_boundaries() {
        fn eval_flat(f: &GaussZ4FormFlat, z: &[u64]) -> Option<(u32, u8)> {
            let zw = f.zw;
            if f.cons_z.chunks_exact(zw).zip(&f.cons_rhs).any(|(r, &rhs)| wparity_and(r, z) != rhs) {
                return None;
            }
            let mut b = u32::from(f.b_const) + 4 * u32::from(wparity_and(&f.lin4, z));
            for (v, &d) in f.lin2_z.chunks_exact(zw).zip(&f.lin2_delta) {
                b += u32::from(d) * u32::from(wparity_and(v, z));
            }
            for (u, v) in f.quad4_u.chunks_exact(zw).zip(f.quad4_v.chunks_exact(zw)) {
                b += 4 * u32::from(wparity_and(u, z) && wparity_and(v, z));
            }
            Some((f.a, (b & 7) as u8))
        }
        let mut st = 0x5eed_c0de_u64;
        let (mut arms, mut n_some, mut n_cons) = (std::collections::BTreeSet::new(), 0, 0);
        for &(n, nz) in &[
            (0usize, 0usize),
            (0, 200),
            (1, 0),
            (1, 1),
            (63, 1),
            (64, 63),
            (64, 64),
            (65, 64),
            (64, 65),
            (65, 65),
            (128, 128),
            (129, 65),
            (129, 10),
            (200, 128),
            (256, 100),
            (300, 128),
            (320, 129),
            (384, 128),
            (385, 100),
            (64, 129),
            (129, 129),
        ] {
            let (aw, zw) = (words(n), words(nz));
            arms.insert((aw, zw));
            for rep in 0..3 {
                // Mixed / all-even / all-odd bases on sparse to dense graphs (heavy `nk & cp` overlap).
                let base: Vec<u8> = (0..n)
                    .map(|_| {
                        let r = (rng(&mut st) & 3) as u8;
                        [r, r & 2, r | 1][rep]
                    })
                    .collect();
                let deg = [3u64, 8, 24][rep];
                let mut adj = vec![vec![0u64; aw]; n];
                for u in 0..n {
                    if rng(&mut st) & 1 == 1 {
                        wflip(&mut adj[u], u);
                    }
                    for v in (u + 1)..n {
                        if rng(&mut st) % n as u64 <= deg {
                            wflip(&mut adj[u], v);
                            wflip(&mut adj[v], u);
                        }
                    }
                }
                let w: Vec<Vec<u64>> = (0..n)
                    .map(|_| {
                        let mut v = vec![0u64; zw];
                        for b in 0..nz {
                            if rng(&mut st) % 6 == 0 {
                                wflip(&mut v, b);
                            }
                        }
                        v
                    })
                    .collect();
                let (w_flat, adj_flat) = (flatten_rows(&w, n, zw), flatten_rows(&adj, n, aw));
                let run = |dynamic: bool| {
                    let (mut b, mut wf, mut af) = (base.clone(), w_flat.clone(), adj_flat.clone());
                    if dynamic {
                        gauss_z4_form_dyn(&mut b, &mut wf, &mut af, zw)
                    } else {
                        gauss_z4_form_flat(&mut b, &mut wf, &mut af, nz)
                    }
                };
                let form = run(false);
                assert_eq!(form, run(true), "const arm vs dynamic: n={n} nz={nz} rep={rep}");
                if let Some(f) = &form {
                    assert_eq!((f.zw, f.lin4.len()), (zw, zw));
                    assert!(f.lin2_z.len() == f.lin2_delta.len() * zw && f.cons_z.len() == f.cons_rhs.len() * zw);
                    assert!(f.quad4_u.len() == f.quad4_v.len() && f.quad4_u.len() % zw == 0);
                    n_cons += usize::from(!f.cons_rhs.is_empty());
                }
                let mut adj_clean = adj.clone();
                for (u, row) in adj_clean.iter_mut().enumerate() {
                    row[u >> 6] &= !(1u64 << (u & 63));
                }
                for zi in 0..3 {
                    let mut z = vec![0u64; zw];
                    for b in 0..nz {
                        if zi > 0 && rng(&mut st) & 1 == 1 {
                            wflip(&mut z, b);
                        }
                    }
                    let lin: Vec<u8> = (0..n)
                        .map(|j| (base[j] + 2 * u8::from(wparity_and(&w[j], &z))) & 3)
                        .collect();
                    let want = gauss_z4(lin, adj_clean.clone());
                    assert_eq!(
                        form.as_ref().and_then(|f| eval_flat(f, &z)),
                        want,
                        "form vs gauss_z4: n={n} nz={nz} rep={rep} z#{zi}"
                    );
                    n_some += usize::from(want.is_some());
                }
            }
        }
        let const_arms = [(1, 1), (1, 2), (2, 1), (2, 2), (3, 2), (4, 2), (5, 2), (6, 2)];
        assert!(const_arms.iter().all(|a| arms.contains(a)), "every const arm exercised: {arms:?}");
        assert!(arms.contains(&(7, 2)) && arms.contains(&(1, 3)) && arms.contains(&(3, 1)) && arms.contains(&(3, 3)));
        assert!(n_some > 20 && n_cons > 5, "nontrivial coverage: {n_some} on-support, {n_cons} with cons");
    }

    #[test]
    fn lpauli_exact_products() {
        let xx = LPauli::hermitian(0b11, 0);
        let zz = LPauli::hermitian(0, 0b11);
        let p = xx.mul(&zz);
        assert_eq!(p, LPauli::hermitian(0b11, 0b11).negated());
        assert_eq!(p.label(), "-Y0*Y1");
        assert_eq!(LPauli::parse_label("-Y0*Y1", 2), Some(p));
        let m = lpauli_matrix(&xx, 2).mul(&lpauli_matrix(&zz, 2));
        assert!(m.max_abs_diff(&lpauli_matrix(&p, 2)) < 1e-15);
        let (c, q) = pauli_decompose(&m, 2, 1e-12).unwrap();
        assert_eq!(q, LPauli::hermitian(0b11, 0b11));
        assert!((c - Cx::real(-1.0)).abs() < 1e-15);
    }

    #[test]
    fn logical_circuit_roundtrip_and_conjugate_pauli() {
        let c = LogicalCircuit::parse("H 0 T 1 CCZ 0 1 2 CS 2 0", 3).unwrap();
        assert_eq!(c.to_text(), "H 0 T 1 CCZ 0 1 2 CS 2 0");
        let m = circuit_matrix(&c, 3);
        let mi = circuit_matrix(&c.inverse(), 3);
        assert!(m.mul(&mi).max_abs_diff(&CMatrix::identity(8)) < 1e-12);
        assert_eq!(LogicalCircuit::parse("I", 1).unwrap().to_text(), "I");

        // Verify symbolic Clifford conjugation for every Clifford gate and every 2-qubit Pauli.
        let cliff_texts = [
            "I", "X 0", "Y 0", "Z 0", "H 0", "S 0", "S_DAG 0", "SQRT_X 0", "SQRT_X_DAG 0",
            "CX 0 1", "CX 1 0", "CZ 0 1", "SWAP 0 1",
            "H 0 S 0 CX 0 1 SQRT_X 1 CZ 0 1 S_DAG 0 H 1",
        ];
        for txt in cliff_texts {
            let circ = LogicalCircuit::parse(txt, 2).unwrap();
            let vm = circuit_matrix(&circ, 2);
            let vmd = vm.adjoint();
            for x in 0u64..4 {
                for z in 0u64..4 {
                    for neg in [false, true] {
                        let p = LPauli::hermitian(x, z).signed(neg);
                        let got = circ.conjugate_pauli(p).unwrap();
                        let want = vm.mul(&lpauli_matrix(&p, 2)).mul(&vmd);
                        assert!(
                            lpauli_matrix(&got, 2).max_abs_diff(&want) < 1e-12,
                            "mismatch on {txt} with {}",
                            p.label()
                        );
                    }
                }
            }
        }
        // Non-Clifford: T commutes with Z, does not preserve X; T T = S preserves X -> Y.
        let t = LogicalCircuit::parse("T 0", 1).unwrap();
        assert_eq!(t.conjugate_pauli(LPauli::hermitian(0, 1)), Some(LPauli::hermitian(0, 1)));
        assert_eq!(t.conjugate_pauli(LPauli::hermitian(1, 0)), None);
        let tt = LogicalCircuit::parse("T 0 T 0", 1).unwrap();
        assert_eq!(
            tt.conjugate_pauli(LPauli::hermitian(1, 0)),
            Some(LPauli::hermitian(1, 1))
        );
    }

    /// The wide (`n > 64`) `gauss_z4` path on an `n <= 64` instance: pad with isolated `L = 0` vertices,
    /// each an exact factor `2 = sqrt(2)^2`.
    fn gauss_wide(lin: &[u8], adj: &[u64]) -> Option<(u32, u8)> {
        let pad = 65 - lin.len();
        let mut l = lin.to_vec();
        l.resize(65, 0);
        let mut a = vec![vec![0u64; 2]; 65];
        for (row, &r) in a.iter_mut().zip(adj) {
            row[0] = r;
        }
        gauss_z4(l, a).map(|(x, b)| (x - 2 * pad as u32, b))
    }

    #[test]
    fn gauss_z4_u64_matches_wide_and_brute_force_up_to_64() {
        let mut st = 0x6a55_u64;
        for n in 0..=64usize {
            for trial in 0..(if n <= 10 { 48 } else { 16 }) {
                // Empty / sparse / half / complete graphs (heavy `nk & cp` overlap), diagonal bits set on
                // odd trials (must be ignored), all-odd / all-even / random linear terms.
                let dens = [0u64, 6, 32, 64][trial % 4];
                let lin: Vec<u8> = (0..n)
                    .map(|_| match (trial / 4) % 3 {
                        0 => (rng(&mut st) & 3) as u8,
                        1 => 1 + 2 * (rng(&mut st) & 1) as u8,
                        _ => 2 * (rng(&mut st) & 1) as u8,
                    })
                    .collect();
                let mut adj = vec![0u64; n];
                for u in 0..n {
                    for v in (u + 1)..n {
                        if rng(&mut st) % 64 < dens {
                            adj[u] ^= 1 << v;
                            adj[v] ^= 1 << u;
                        }
                    }
                    if trial % 2 == 1 {
                        adj[u] |= 1 << u;
                    }
                }
                let fast = gauss_z4_u64(&lin, &adj);
                assert_eq!(fast, gauss_wide(&lin, &adj), "n {n} trial {trial}");
                let rows: Vec<Vec<u64>> = adj.iter().map(|&r| vec![r]).collect();
                assert_eq!(gauss_z4(lin.clone(), rows.clone()), fast, "dispatcher n {n}");
                if n <= 10 {
                    let bf = brute(&lin, &rows);
                    match fast {
                        None => assert!(bf.abs() < 1e-9, "n {n} trial {trial}: brute {bf:?}"),
                        Some((a, b)) => {
                            let v = Cx::omega_pow(b).scale(2f64.sqrt().powi(a as i32));
                            assert!((v - bf).abs() < 1e-9, "n {n} trial {trial}: {v:?} vs {bf:?}");
                        }
                    }
                }
            }
        }
    }

    /// Local `2^arity` matrix (row-major; local bit `i` = state qubit `p[i]`) written out independently.
    fn gate_local(g: LGate) -> (usize, Vec<Cx>) {
        let (o, l, i, h) = (Cx::ZERO, Cx::ONE, Cx::I, std::f64::consts::FRAC_1_SQRT_2);
        let (mi, r, w) = (Cx::new(0.0, -1.0), Cx::real(h), Cx::new(h, h));
        let (pp, pm) = (Cx::new(0.5, 0.5), Cx::new(0.5, -0.5));
        let diag = |d: &[Cx]| {
            let n = d.len();
            let mut m = vec![o; n * n];
            for (k, &x) in d.iter().enumerate() {
                m[k * n + k] = x;
            }
            m
        };
        let perm = |n: usize, a: usize, b: usize| {
            let mut m = diag(&vec![l; n]);
            m[a * n + a] = o;
            m[b * n + b] = o;
            m[a * n + b] = l;
            m[b * n + a] = l;
            m
        };
        match g {
            LGate::I => (1, diag(&[l, l])),
            LGate::X => (1, vec![o, l, l, o]),
            LGate::Y => (1, vec![o, mi, i, o]),
            LGate::Z => (1, diag(&[l, -l])),
            LGate::H => (1, vec![r, r, r, -r]),
            LGate::S => (1, diag(&[l, i])),
            LGate::SDag => (1, diag(&[l, mi])),
            LGate::SqrtX => (1, vec![pp, pm, pm, pp]),
            LGate::SqrtXDag => (1, vec![pm, pp, pp, pm]),
            LGate::T => (1, diag(&[l, w])),
            LGate::TDag => (1, diag(&[l, w.conj()])),
            LGate::CX => (2, perm(4, 1, 3)),
            LGate::CZ => (2, diag(&[l, l, l, -l])),
            LGate::Swap => (2, perm(4, 1, 2)),
            LGate::CS => (2, diag(&[l, l, l, i])),
            LGate::CSDag => (2, diag(&[l, l, l, mi])),
            LGate::CCZ => (3, diag(&[l, l, l, l, l, l, l, -l])),
            LGate::CCX => (3, perm(8, 3, 7)),
            LGate::CH => {
                let mut m = diag(&[l, l, l, l]);
                (m[5], m[7], m[13], m[15]) = (r, r, r, -r);
                (2, m)
            }
        }
    }

    /// Dense reference: `out[x] = sum_y U[loc(x), loc(y)] v[y]` over `y` agreeing with `x` off `p`.
    fn apply_local(v: &[Cx], u: &[Cx], p: &[usize]) -> Vec<Cx> {
        let dim = 1usize << p.len();
        let loc = |x: usize| (0..p.len()).fold(0, |a, i| a | ((x >> p[i]) & 1) << i);
        let mask = p.iter().fold(0usize, |a, &q| a | 1 << q);
        let put = |x: usize, l2: usize| (0..p.len()).fold(x & !mask, |a, i| a | ((l2 >> i) & 1) << p[i]);
        (0..v.len())
            .map(|x| (0..dim).fold(Cx::ZERO, |acc, l2| acc + u[loc(x) * dim + l2] * v[put(x, l2)]))
            .collect()
    }

    fn rand_state(st: &mut u64, n: usize) -> Vec<Cx> {
        (0..1usize << n)
            .map(|_| Cx::new((rng(st) >> 11) as f64 / 9e15 - 0.5, (rng(st) >> 11) as f64 / 9e15 - 0.5))
            .collect()
    }

    fn max_diff(a: &[Cx], b: &[Cx]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (*x - *y).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn strided_gates_match_dense_matrices_on_every_qubit_order() {
        let gates = [
            LGate::I, LGate::X, LGate::Y, LGate::Z, LGate::H, LGate::S, LGate::SDag, LGate::SqrtX,
            LGate::SqrtXDag, LGate::T, LGate::TDag, LGate::CX, LGate::CZ, LGate::Swap, LGate::CS,
            LGate::CSDag, LGate::CCZ, LGate::CCX, LGate::CH,
        ];
        let mut st = 0x9a7e_u64;
        let mut checked = 0;
        for g in gates {
            let (ar, u) = gate_local(g);
            assert_eq!(ar, g.arity(), "{}", g.name());
            for n in ar.max(1)..=4 {
                let qs = 0..n;
                let orders: Vec<Vec<usize>> = match ar {
                    1 => qs.map(|a| vec![a]).collect(),
                    2 => qs.clone().flat_map(|a| (0..n).filter(move |&b| b != a).map(move |b| vec![a, b])).collect(),
                    _ => qs
                        .flat_map(|a| (0..n).flat_map(move |b| (0..n).map(move |c| vec![a, b, c])))
                        .filter(|o| o[0] != o[1] && o[1] != o[2] && o[0] != o[2])
                        .collect(),
                };
                for o in orders {
                    let v = rand_state(&mut st, n);
                    let mut p = [0usize; 3];
                    p[..ar].copy_from_slice(&o);
                    let mut got = v.clone();
                    apply_gate(&mut got, g, &p);
                    let want = apply_local(&v, &u, &o);
                    assert!(max_diff(&got, &want) < 1e-14, "{} on {o:?} of n = {n}", g.name());
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 11 * 10 + 6 * 20 + 2 * 30, "every gate x every distinct qubit order");
    }

    #[test]
    fn lpauli_apply_matches_tensor_product_on_every_branch() {
        let (o, l) = (Cx::ZERO, Cx::ONE);
        let xm = [o, l, l, o];
        let zm = [l, o, o, -l];
        let mul2 = |a: &[Cx; 4], b: &[Cx; 4]| {
            [a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]]
        };
        let mut st = 0x1a0b_u64;
        let mut branches = std::collections::BTreeSet::new();
        for k in 1..=4usize {
            // Logical qubits placed on a (k + 1)-qubit state in a scrambled order.
            let ns = k + 1;
            let mut qubits: Vec<usize> = (0..ns).collect();
            qubits.rotate_left(k % ns);
            qubits.truncate(k);
            qubits.reverse();
            for x in 0u64..1 << k {
                for z in 0u64..1 << k {
                    for phase in 0u8..4 {
                        let p = LPauli { x, z, phase };
                        let v = rand_state(&mut st, ns);
                        let mut want = v.iter().map(|a| a.mul_i_pow(phase)).collect::<Vec<_>>();
                        for (j, &q) in qubits.iter().enumerate() {
                            let mut m = [l, o, o, l];
                            if (x >> j) & 1 == 1 {
                                m = mul2(&m, &xm);
                            }
                            if (z >> j) & 1 == 1 {
                                m = mul2(&m, &zm);
                            }
                            want = apply_local(&want, &m, &[q]);
                        }
                        let mut got = v.clone();
                        p.apply(&mut got, &qubits);
                        assert!(max_diff(&got, &want) < 1e-15, "{} (phase {phase}) on {qubits:?}", p.label());
                        branches.insert((x != 0, z != 0, phase));
                    }
                }
            }
        }
        assert_eq!(branches.len(), 16, "all (x, z, phase) branches exercised");
        // `hermitian` is `i^{#Y} X^x Z^z`: Y = [[0, -i], [i, 0]].
        let mut y = vec![l, o];
        LPauli::hermitian(1, 1).apply(&mut y, &[0]);
        assert_eq!(y, vec![o, Cx::I]);
    }

    #[test]
    fn bitmask_slice_bits_inline_cross_word_and_wide() {
        let mut m = BitMask::ZERO;
        let bits = [0usize, 1, 63, 64, 65, 119, 120, 127, 128, 189, 239, 240, 310];
        for &b in &bits {
            m.set(b);
        }
        for lo in [0usize, 1, 60, 64, 120, 127, 128, 240, 300, 400, usize::MAX - 5] {
            for len in [0usize, 1, 24, 64, 120, 128, 130, 200, 350] {
                let got = m.slice_bits(lo, len);
                let mut want = BitMask::ZERO;
                for &b in &bits {
                    if b >= lo && (b - lo) < len {
                        want.set(b - lo);
                    }
                }
                assert_eq!(got, want, "lo={lo} len={len}");
                if len <= 128 {
                    assert!(got.is_inline(), "lo={lo} len={len} should stay inline");
                }
            }
        }
        assert_eq!(BitMask::ZERO.slice_bits(0, 120), BitMask::ZERO);
        assert_eq!(m.slice_bits(0, usize::MAX), m);
    }
}
