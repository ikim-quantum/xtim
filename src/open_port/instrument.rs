//! Exact open-port instrument of an `xdem 2` file (hot runtime core).
//!
//! A fired line set composes via the `xdem` cocycle to `(f, tau, eta)`. Even-2 axes (`eta == 2`)
//! fold directly into the affine Pauli/readout base `(base_d, base_s, base_lx, base_lz)`. If no
//! odd-rotation axis remains (`Od = empty`), the shot is a single Pauli branch with zero heap
//! allocation. Otherwise the structural instrument [`InstrumentCore`] depends solely on the
//! odd-axis pattern `(Od, sigma)` and is memoized across shots in [`InstrumentCache`].

use std::collections::HashMap;
use std::hash::BuildHasherDefault;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::Arc;

use crate::error::{Result, XtimError};
use crate::rng::{mix, MixHasher};

use super::algebra::{
    gauss_z4_form_flat, wbit, wflip, wlowest, wparity_and, words, BitMask, Cx, LGate, LPauli,
    LogicalCircuit,
};
use super::format::{bits_iter, split_readout, ObsRole, XdemFile2};

/// Classical outcome of one gadget application: detector flips (relative to noiseless values) and
/// output syndrome bits. Both use canonical inline bitmasks (zero heap allocation up to 128 bits).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct OutcomeKey {
    pub detectors: BitMask,
    pub syndrome: BitMask,
}

impl OutcomeKey {
    #[inline]
    pub fn detector(&self, i: usize) -> bool {
        self.detectors.bit(i)
    }

    #[inline]
    pub fn syndrome_bit(&self, i: usize) -> bool {
        self.syndrome.bit(i)
    }
}

/// Cocycle composite of a line set (flip images split by role, `tau`, `eta mod 4`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Composite {
    pub d: BitMask,
    pub s: BitMask,
    pub lx: u64,
    pub lz: u64,
    pub tau: Vec<u64>,
    pub eta: Vec<u8>,
}

impl Composite {
    #[inline]
    pub fn reset(&mut self) {
        self.d.clear_all();
        self.s.clear_all();
        self.lx = 0;
        self.lz = 0;
        if !self.tau.is_empty() {
            self.tau.fill(0);
        }
        if !self.eta.is_empty() {
            self.eta.fill(0);
        }
    }
}

/// Compact inline per-line readout image when `d <= 128 && n_s <= 128` (48 bytes, one cache line).
#[derive(Debug, Clone, Copy)]
struct LineInline {
    d: [u64; 2],
    s: [u64; 2],
    lx: u64,
    lz: u64,
}

static NEXT_MODEL_UID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn next_model_uid() -> u64 {
    NEXT_MODEL_UID.fetch_add(1, AtomicOrdering::Relaxed)
}

/// Borrowed per-axis table shared by [`OpenPortModel`] and [`super::factored::FactoredPortModel`]
/// to construct [`InstrumentCore`] without duplicating Gauss-sum / diagonalizer logic.
pub(crate) struct AxisTableRef<'a> {
    pub d: usize,
    pub n_s: usize,
    pub d_words: usize,
    pub s_words: usize,
    pub g_words: usize,
    pub ax_beta: &'a [u64],
    pub ax_w: &'a [LPauli],
    pub ax_d: &'a [u64],
    pub ax_s: &'a [u64],
    pub ax_lx: &'a [u64],
    pub ax_lz: &'a [u64],
}

impl<'a> AxisTableRef<'a> {
    #[inline]
    fn ax_d(&self, a: usize) -> &'a [u64] {
        &self.ax_d[a * self.d_words..(a + 1) * self.d_words]
    }
    #[inline]
    fn ax_s(&self, a: usize) -> &'a [u64] {
        &self.ax_s[a * self.s_words..(a + 1) * self.s_words]
    }
}

/// Apply a precomputed structural [`InstrumentCore`] + affine base offsets directly to `state`.
pub(crate) fn apply_core_on_state(
    core: &InstrumentCore,
    base_d: BitMask,
    base_s: BitMask,
    base_lx: u64,
    base_lz: u64,
    state: &mut [Cx],
    qubits: &[usize],
    rng: &mut ShotRng,
    scratch: &mut ShotScratch,
) -> Result<OutcomeKey> {
    let t = core.gens.len();
    if !core.diag_fwd.gates.is_empty() {
        core.diag_fwd.apply(state, qubits);
    }
    let (delta, sign_mask) = lam_steps(&core.diag_z, qubits, state.len().trailing_zeros() as usize);
    if core.state_independent || t == 0 {
        core.sample_nu_from_probs(&[], rng, &mut scratch.nu_buf);
    } else {
        let n_lam = 1usize << t;
        scratch.prob_buf.clear();
        scratch.prob_buf.resize(n_lam, 0.0);
        let mut lam = sign_mask;
        for (idx, a) in state.iter().enumerate() {
            scratch.prob_buf[lam] += a.norm_sqr();
            lam ^= delta[idx.trailing_ones() as usize];
        }
        core.sample_nu_from_probs(&scratch.prob_buf, rng, &mut scratch.nu_buf);
    }
    core.g_all_into_scratch(
        &scratch.nu_buf,
        &mut scratch.g_buf,
        &mut scratch.g_lam_cons,
        &mut scratch.g_lam_lin2,
    );
    let mut norm2 = 0.0f64;
    if t == 0 {
        if let Some(gc) = scratch.g_buf[0] {
            for a in state.iter_mut() {
                let v = gc * *a;
                *a = v;
                norm2 += v.norm_sqr();
            }
        } else {
            state.fill(Cx::ZERO);
        }
    } else {
        let mut lam = sign_mask;
        for (idx, a) in state.iter_mut().enumerate() {
            if let Some(gc) = scratch.g_buf[lam] {
                let v = gc * *a;
                *a = v;
                norm2 += v.norm_sqr();
            } else {
                *a = Cx::ZERO;
            }
            lam ^= delta[idx.trailing_ones() as usize];
        }
    }
    let nrm = norm2.sqrt();
    if !(nrm > 1e-300) {
        return Err(XtimError::Internal("open-port branch of zero probability sampled".into()));
    }
    let inv = 1.0 / nrm;
    for a in state.iter_mut() {
        *a = *a * inv;
    }
    if !core.diag_inv.gates.is_empty() {
        core.diag_inv.apply(state, qubits);
    }
    let (key, post) = core.outcome_with_base(base_d, base_s, base_lx, base_lz, &scratch.nu_buf);
    post.apply(state, qubits);
    Ok(key)
}

/// Precomputed per-axis and (for `d, n_s <= 128`) inline per-line tables of an `xdem 2` file.
/// When `d > 128 || n_s > 128`, lines are read directly from `file.core.flip_cols` in `O(nnz)`
/// with zero dense line memory.
#[derive(Debug, Clone)]
pub struct OpenPortModel {
    pub file: XdemFile2,
    /// Process-unique id of the tables built by [`Self::new`] (shared by clones), binding an
    /// [`InstrumentCache`] to the model whose cores it holds.
    uid: u64,
    pub k: usize,
    pub d: usize,
    pub n_s: usize,
    pub(crate) d_words: usize,
    pub(crate) s_words: usize,
    g_words: usize,
    pub(crate) obs_roles: Vec<ObsRole>,
    ax_beta: Vec<u64>,
    ax_w: Vec<LPauli>,
    ax_d: Vec<u64>,
    ax_s: Vec<u64>,
    ax_lx: Vec<u64>,
    ax_lz: Vec<u64>,
    ln_inline: Vec<LineInline>,
}

impl OpenPortModel {
    pub fn new(file: XdemFile2) -> Result<Self> {
        let k = file.port.k;
        let core = &file.core;
        let d = core.d;
        let n_s = file.port.syndrome.len();
        let d_words = words(d);
        let s_words = words(n_s);
        let g_words = words(core.r);
        let roles = file.port.obs_roles();

        let na = core.axes.len();
        let mut ax_beta = vec![0u64; na * g_words];
        let mut ax_w = Vec::with_capacity(na);
        let mut ax_d = vec![0u64; na * d_words];
        let mut ax_s = vec![0u64; na * s_words];
        let mut ax_lx = Vec::with_capacity(na);
        let mut ax_lz = Vec::with_capacity(na);

        for (a, ax) in core.axes.iter().enumerate() {
            let mut g = ax.k.clone();
            g.resize(g_words, 0);
            let (alpha, beta) = file.port.split_gauge(&g);
            ax_beta[a * g_words..(a + 1) * g_words].copy_from_slice(&beta);
            ax_w.push(file.port.w_of_alpha(alpha).signed(ax.b != 0));
            let (dm, sm, lx, lz) = split_readout(bits_iter(&ax.img), d, &roles);
            let dw = dm.as_words();
            ax_d[a * d_words..a * d_words + dw.len()].copy_from_slice(dw);
            let sw = sm.as_words();
            ax_s[a * s_words..a * s_words + sw.len()].copy_from_slice(sw);
            ax_lx.push(lx);
            ax_lz.push(lz);
        }

        let ln_inline = if d <= 128 && n_s <= 128 {
            let nl = core.num_lines();
            let mut v = Vec::with_capacity(nl);
            for i in 0..nl {
                let mut ld = [0u64; 2];
                let mut ls = [0u64; 2];
                let mut lx = 0u64;
                let mut lz = 0u64;
                for &col in &core.flip_cols[core.flip_off[i] as usize..core.flip_off[i + 1] as usize] {
                    let cu = col as usize;
                    if cu < d {
                        ld[cu >> 6] ^= 1u64 << (cu & 63);
                    } else {
                        match roles[cu - d] {
                            ObsRole::Lx(j) => lx ^= 1u64 << j,
                            ObsRole::Lz(j) => lz ^= 1u64 << j,
                            ObsRole::Syn(si) => ls[si >> 6] ^= 1u64 << (si & 63),
                        }
                    }
                }
                v.push(LineInline { d: ld, s: ls, lx, lz });
            }
            v
        } else {
            Vec::new()
        };

        Ok(Self {
            file,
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
            ln_inline,
        })
    }

    #[inline]
    pub fn num_axes(&self) -> usize {
        self.ax_w.len()
    }

    #[inline]
    fn ax_d(&self, a: usize) -> &[u64] {
        &self.ax_d[a * self.d_words..(a + 1) * self.d_words]
    }

    #[inline]
    fn ax_s(&self, a: usize) -> &[u64] {
        &self.ax_s[a * self.s_words..(a + 1) * self.s_words]
    }

    /// Identity composite sized for this model.
    pub fn identity_composite(&self) -> Composite {
        let na = self.num_axes();
        Composite {
            d: BitMask::ZERO,
            s: BitMask::ZERO,
            lx: 0,
            lz: 0,
            tau: if na == 0 { Vec::new() } else { vec![0u64; words(na)] },
            eta: vec![0u8; na],
        }
    }

    #[inline]
    fn push_axes_only(&self, tau: &mut [u64], eta: &mut [u8], i: usize) {
        let f = &self.file.core;
        for r in &f.rot[f.rot_off[i] as usize..f.rot_off[i + 1] as usize] {
            let a = r.axis as usize;
            let e = if wbit(tau, a) { 4 - r.e } else { r.e };
            eta[a] = (eta[a] + e) & 3;
        }
        for r in &f.late[f.late_off[i] as usize..f.late_off[i + 1] as usize] {
            let a = r.axis as usize;
            let e = if wbit(tau, a) { 4 - r.e } else { r.e };
            eta[a] = (eta[a] + e) & 3;
        }
        for &a in &f.tau_ax[f.tau_off[i] as usize..f.tau_off[i + 1] as usize] {
            wflip(tau, a as usize);
        }
    }

    /// Append core line `i` (it acts after every line already composed).
    #[inline]
    pub fn push_line(&self, c: &mut Composite, i: usize) {
        if !c.eta.is_empty() {
            self.push_axes_only(&mut c.tau, &mut c.eta, i);
        }
        if !self.ln_inline.is_empty() {
            let ln = &self.ln_inline[i];
            c.d.xor_slice(&ln.d);
            if self.n_s > 0 {
                c.s.xor_slice(&ln.s);
            }
            c.lx ^= ln.lx;
            c.lz ^= ln.lz;
            return;
        }
        let f = &self.file.core;
        for &col in &f.flip_cols[f.flip_off[i] as usize..f.flip_off[i + 1] as usize] {
            let cu = col as usize;
            if cu < self.d {
                c.d.flip(cu);
            } else {
                match self.obs_roles[cu - self.d] {
                    ObsRole::Lx(j) => c.lx ^= 1u64 << j,
                    ObsRole::Lz(j) => c.lz ^= 1u64 << j,
                    ObsRole::Syn(si) => c.s.flip(si),
                }
            }
        }
    }

    /// Compose strictly ascending, duplicate-free core line ids into `c` without dense reallocs.
    #[inline]
    pub fn compose_ordered_into(&self, ids: &[usize], c: &mut Composite) {
        c.reset();
        if !self.ln_inline.is_empty() {
            let mut d = [0u64; 2];
            let mut s = [0u64; 2];
            let mut lx = 0u64;
            let mut lz = 0u64;
            let has_axes = !c.eta.is_empty();
            for &id in ids {
                if has_axes {
                    self.push_axes_only(&mut c.tau, &mut c.eta, id);
                }
                let ln = &self.ln_inline[id];
                d[0] ^= ln.d[0];
                d[1] ^= ln.d[1];
                s[0] ^= ln.s[0];
                s[1] ^= ln.s[1];
                lx ^= ln.lx;
                lz ^= ln.lz;
            }
            c.d = BitMask::from_inline(d);
            c.s = BitMask::from_inline(s);
            c.lx = lx;
            c.lz = lz;
            return;
        }
        for &id in ids {
            self.push_line(c, id);
        }
    }

    /// Hot-path composition of strictly ascending core line ids using `scratch`'s flat zeroed word
    /// buffers: zero intermediate `BitMask` reallocations even for `d, n_s >> 128`.
    #[inline]
    pub(crate) fn compose_ordered_into_scratch(&self, ids: &[usize], scratch: &mut ShotScratch) {
        let na = self.num_axes();
        let c = &mut scratch.composite;
        if c.eta.len() != na {
            c.tau.resize(if na == 0 { 0 } else { words(na) }, 0);
            c.eta.resize(na, 0);
        }
        if !self.ln_inline.is_empty() {
            self.compose_ordered_into(ids, c);
            return;
        }
        c.d = BitMask::ZERO;
        c.s = BitMask::ZERO;
        if na > 0 {
            c.tau.fill(0);
            c.eta.fill(0);
        }
        if scratch.d_buf.len() < self.d_words {
            scratch.d_buf.resize(self.d_words, 0);
        }
        if scratch.s_buf.len() < self.s_words {
            scratch.s_buf.resize(self.s_words, 0);
        }
        let d_buf = &mut scratch.d_buf;
        let s_buf = &mut scratch.s_buf;
        let mut max_dw = 0usize;
        let mut max_sw = 0usize;
        let mut lx = 0u64;
        let mut lz = 0u64;
        let f = &self.file.core;
        let d_lim = self.d;
        for &id in ids {
            if na > 0 {
                self.push_axes_only(&mut c.tau, &mut c.eta, id);
            }
            for &col in &f.flip_cols[f.flip_off[id] as usize..f.flip_off[id + 1] as usize] {
                let cu = col as usize;
                if cu < d_lim {
                    let wi = cu >> 6;
                    d_buf[wi] ^= 1u64 << (cu & 63);
                    if wi + 1 > max_dw {
                        max_dw = wi + 1;
                    }
                } else {
                    match self.obs_roles[cu - d_lim] {
                        ObsRole::Lx(j) => lx ^= 1u64 << j,
                        ObsRole::Lz(j) => lz ^= 1u64 << j,
                        ObsRole::Syn(si) => {
                            let wi = si >> 6;
                            s_buf[wi] ^= 1u64 << (si & 63);
                            if wi + 1 > max_sw {
                                max_sw = wi + 1;
                            }
                        }
                    }
                }
            }
        }
        c.d = BitMask::from_words(&d_buf[..max_dw]);
        c.s = BitMask::from_words(&s_buf[..max_sw]);
        d_buf[..max_dw].fill(0);
        s_buf[..max_sw].fill(0);
        c.lx = lx;
        c.lz = lz;
    }

    /// Compose `scratch.ids` (strictly ascending) into `scratch.composite` without borrow conflict.
    #[inline]
    pub(crate) fn compose_scratch_ids(&self, scratch: &mut ShotScratch) {
        let ids = std::mem::take(&mut scratch.ids);
        self.compose_ordered_into_scratch(&ids, scratch);
        scratch.ids = ids;
    }

    /// Compose arbitrary core line ids (any order, repeats cancel) into `scratch.composite`.
    pub(crate) fn compose_into_scratch(&self, ids: &[usize], scratch: &mut ShotScratch) {
        if ids.windows(2).all(|w| w[0] < w[1]) {
            self.compose_ordered_into_scratch(ids, scratch);
            return;
        }
        scratch.sort_buf.clear();
        scratch.sort_buf.extend_from_slice(ids);
        scratch.sort_buf.sort_unstable();
        // Deduplicate pairs (repeats cancel mod 2) in-place into `sort_buf[..write]`.
        let mut read = 0usize;
        let mut write = 0usize;
        let len = scratch.sort_buf.len();
        while read < len {
            if read + 1 < len && scratch.sort_buf[read] == scratch.sort_buf[read + 1] {
                read += 2;
            } else {
                scratch.sort_buf[write] = scratch.sort_buf[read];
                write += 1;
                read += 1;
            }
        }
        scratch.sort_buf.truncate(write);
        let dedup = std::mem::take(&mut scratch.sort_buf);
        self.compose_ordered_into_scratch(&dedup, scratch);
        scratch.sort_buf = dedup;
    }

    /// Compose arbitrary core line ids (any order, repeats cancel) into `c` reusing `sort_buf`.
    pub fn compose_into(&self, ids: &[usize], c: &mut Composite, sort_buf: &mut Vec<usize>) {
        // Fast check: already strictly increasing?
        if ids.windows(2).all(|w| w[0] < w[1]) {
            self.compose_ordered_into(ids, c);
            return;
        }
        sort_buf.clear();
        sort_buf.extend_from_slice(ids);
        sort_buf.sort_unstable();
        c.reset();
        let mut i = 0;
        while i < sort_buf.len() {
            if i + 1 < sort_buf.len() && sort_buf[i] == sort_buf[i + 1] {
                i += 2;
            } else {
                self.push_line(c, sort_buf[i]);
                i += 1;
            }
        }
    }

    /// Compose core line ids (any order, repeats cancel) in file order.
    pub fn compose(&self, ids: &[usize]) -> Composite {
        let mut c = self.identity_composite();
        let mut buf = Vec::new();
        self.compose_into(ids, &mut c, &mut buf);
        c
    }

    /// Append core line ids of the activated input lines (`frame`) into `out` without allocating.
    pub fn input_ids_into(&self, frame: &BitMask, out: &mut Vec<usize>) -> Result<()> {
        if let Some(hi) = frame.highest_bit() {
            if hi >= self.file.n_in {
                return Err(XtimError::InvalidArg(format!(
                    "input frame {frame} activates line {hi} beyond the file's {} input lines",
                    self.file.n_in
                )));
            }
        }
        out.extend(frame.iter_ones());
        Ok(())
    }

    /// Core line ids of the activated input lines.
    pub fn input_ids(&self, frame: &BitMask) -> Result<Vec<usize>> {
        let mut out = Vec::new();
        self.input_ids_into(frame, &mut out)?;
        Ok(out)
    }

    /// Fold all `eta == 2` axes into the affine base `(base_d, base_s, base_lx, base_lz)` and
    /// return the odd-axis count `|Od|`.
    #[inline]
    pub(crate) fn fold_even_axes(&self, c: &Composite) -> (BitMask, BitMask, u64, u64, usize) {
        self.fold_even_axes_from(c.d.clone(), c.s.clone(), c.lx, c.lz, &c.eta)
    }

    /// Same as [`Self::fold_even_axes`], moving `c.d` and `c.s` out (zero clone for wide masks).
    #[inline]
    pub(crate) fn fold_even_axes_take(&self, c: &mut Composite) -> (BitMask, BitMask, u64, u64, usize) {
        let d = std::mem::take(&mut c.d);
        let s = std::mem::take(&mut c.s);
        self.fold_even_axes_from(d, s, c.lx, c.lz, &c.eta)
    }

    #[inline]
    fn fold_even_axes_from(
        &self,
        mut base_d: BitMask,
        mut base_s: BitMask,
        mut base_lx: u64,
        mut base_lz: u64,
        eta: &[u8],
    ) -> (BitMask, BitMask, u64, u64, usize) {
        let mut odd = 0usize;
        for (a, &e) in eta.iter().enumerate() {
            match e {
                0 => {}
                2 => {
                    base_d.xor_slice(self.ax_d(a));
                    if self.n_s > 0 {
                        base_s.xor_slice(self.ax_s(a));
                    }
                    base_lx ^= self.ax_lx[a];
                    base_lz ^= self.ax_lz[a];
                }
                _ => odd += 1,
            }
        }
        (base_d, base_s, base_lx, base_lz, odd)
    }

    /// Build the shot instrument of a composite (uncached).
    pub fn instrument(&self, c: &Composite) -> Result<ShotInstrument> {
        let (base_d, base_s, base_lx, base_lz, _) = self.fold_even_axes(c);
        let core = Arc::new(InstrumentCore::build(self, &c.eta)?);
        Ok(ShotInstrument {
            core,
            base_d,
            base_s,
            base_lx,
            base_lz,
        })
    }

    /// Build the shot instrument using `cache` to memoize the structural [`InstrumentCore`].
    pub fn instrument_cached(
        &self,
        c: &Composite,
        cache: &mut InstrumentCache,
        eta_key: &mut Vec<u8>,
    ) -> Result<ShotInstrument> {
        let (base_d, base_s, base_lx, base_lz, _) = self.fold_even_axes(c);
        let core = cache.get_or_build(self, &c.eta, eta_key)?;
        Ok(ShotInstrument {
            core,
            base_d,
            base_s,
            base_lx,
            base_lz,
        })
    }

    /// Apply a composite to `state` on `qubits` using `scratch` (Pauli fast path covers all
    /// `eta in {0, 2}`; rotating composites reuse cached structural instruments).
    #[inline]
    pub(crate) fn apply_composite_with_scratch(
        &self,
        state: &mut [Cx],
        qubits: &[usize],
        rng: &mut ShotRng,
        scratch: &mut ShotScratch,
    ) -> Result<(OutcomeKey, usize)> {
        self.file.port.ideal.apply(state, qubits);
        if self.num_axes() == 0 {
            let lx = scratch.composite.lx;
            let lz = scratch.composite.lz;
            if (lx | lz) != 0 {
                LPauli::from_bell_flips(lx, lz).apply(state, qubits);
            }
            return Ok((
                OutcomeKey {
                    detectors: std::mem::take(&mut scratch.composite.d),
                    syndrome: std::mem::take(&mut scratch.composite.s),
                },
                0,
            ));
        }
        let (base_d, base_s, base_lx, base_lz, odd) = self.fold_even_axes_take(&mut scratch.composite);
        if odd == 0 {
            if (base_lx | base_lz) != 0 {
                LPauli::from_bell_flips(base_lx, base_lz).apply(state, qubits);
            }
            return Ok((
                OutcomeKey {
                    detectors: base_d,
                    syndrome: base_s,
                },
                0,
            ));
        }
        let core = scratch
            .cache
            .get_or_build_ref(self, &scratch.composite.eta, &mut scratch.eta_key)?;
        let t = core.gens.len();
        // Diagonalize the commuting logical generators `H_0..H_{t-1}` in place (`O(t*k * 2^k)`,
        // zero extra state buffers; empty circuit for pure-Z generators like T/CS/CCZ/BT27/BT81).
        if !core.diag_fwd.gates.is_empty() {
            core.diag_fwd.apply(state, qubits);
        }
        let (delta, sign_mask) = lam_steps(&core.diag_z, qubits, state.len().trailing_zeros() as usize);
        if core.state_independent || t == 0 {
            core.sample_nu_from_probs(&[], rng, &mut scratch.nu_buf);
        } else {
            let n_lam = 1usize << t;
            scratch.prob_buf.clear();
            scratch.prob_buf.resize(n_lam, 0.0);
            let mut lam = sign_mask;
            for (idx, a) in state.iter().enumerate() {
                scratch.prob_buf[lam] += a.norm_sqr();
                lam ^= delta[idx.trailing_ones() as usize];
            }
            core.sample_nu_from_probs(&scratch.prob_buf, rng, &mut scratch.nu_buf);
        }
        core.g_all_into_scratch(
            &scratch.nu_buf,
            &mut scratch.g_buf,
            &mut scratch.g_lam_cons,
            &mut scratch.g_lam_lin2,
        );
        let mut norm2 = 0.0f64;
        if t == 0 {
            if let Some(gc) = scratch.g_buf[0] {
                for a in state.iter_mut() {
                    let v = gc * *a;
                    *a = v;
                    norm2 += v.norm_sqr();
                }
            } else {
                state.fill(Cx::ZERO);
            }
        } else {
            let mut lam = sign_mask;
            for (idx, a) in state.iter_mut().enumerate() {
                if let Some(gc) = scratch.g_buf[lam] {
                    let v = gc * *a;
                    *a = v;
                    norm2 += v.norm_sqr();
                } else {
                    *a = Cx::ZERO;
                }
                lam ^= delta[idx.trailing_ones() as usize];
            }
        }
        let nrm = norm2.sqrt();
        if !(nrm > 1e-300) {
            return Err(XtimError::Internal("open-port branch of zero probability sampled".into()));
        }
        let inv = 1.0 / nrm;
        for a in state.iter_mut() {
            *a = *a * inv;
        }
        if !core.diag_inv.gates.is_empty() {
            core.diag_inv.apply(state, qubits);
        }
        let (key, post) = core.outcome_with_base(base_d, base_s, base_lx, base_lz, &scratch.nu_buf);
        // `from_bell_flips` is Hermitian (phase 0 on the identity); `apply` returns early on it.
        post.apply(state, qubits);
        Ok((key, odd))
    }
}

/// Exact `2^{exp / 2}` for integer `exp` without calling `f64::powf`.
#[inline]
fn pow_sqrt2(exp: i32) -> f64 {
    let half = exp.div_euclid(2);
    if !(-1022..=1023).contains(&half) {
        return 2f64.powf(exp as f64 * 0.5);
    }
    let p2 = f64::from_bits(((1023 + half) as u64) << 52);
    if (exp & 1) != 0 {
        p2 * std::f64::consts::SQRT_2
    } else {
        p2
    }
}

// ============================================================================
// Structural InstrumentCore + Cache + Affine ShotInstrument
// ============================================================================

/// Split a `(rho + t)`-bit parameter vector `z = (nu, lam)` into `nu_out[..rw]` and returned `lam: u64`
/// (`rw = words(rho)`; a short `z` reads as zero-padded).
#[inline]
fn split_z_into(z: &[u64], rho: usize, rw: usize, t: usize, nu_out: &mut [u64]) -> u64 {
    let copy = if rho > 0 { rw.min(z.len()) } else { 0 };
    nu_out[..copy].copy_from_slice(&z[..copy]);
    nu_out[copy..rw].fill(0);
    let rem = rho & 63;
    if rem != 0 {
        nu_out[rw - 1] &= (1u64 << rem) - 1;
    }
    if t == 0 {
        return 0;
    }
    let lo_w = rho >> 6;
    let sh = rho & 63;
    let mut lv = if lo_w < z.len() { z[lo_w] >> sh } else { 0 };
    if sh != 0 && lo_w + 1 < z.len() {
        lv |= z[lo_w + 1] << (64 - sh);
    }
    if t < 64 {
        lv &= (1u64 << t) - 1;
    }
    lv
}

/// Inverse of [`split_z_into`]: OR `nu` (bits `< rho`) and `lam` (at bit offset `rho`) into `z`,
/// which must span `words(rho + t)` words.
#[inline]
fn pack_z_into(nu: &[u64], lam: u64, rho: usize, z: &mut [u64]) {
    for (d, &s) in z.iter_mut().zip(nu) {
        *d |= s;
    }
    if lam != 0 {
        let (lw, sh) = (rho >> 6, rho & 63);
        z[lw] |= lam << sh;
        if sh != 0 && lw + 1 < z.len() {
            z[lw + 1] |= lam >> (64 - sh);
        }
    }
}

#[cfg(test)]
fn split_z_vec(v: &[u64], rho: usize, t: usize) -> (Vec<u64>, u64) {
    let rw = words(rho);
    let mut nv = vec![0u64; rw];
    let lv = split_z_into(v, rho, rw, t, &mut nv);
    (nv, lv)
}

/// Build an in-place Clifford diagonalizer `U` (and its inverse `U^dag`) mapping commuting
/// Hermitian Paulis `gens` to pure-Z Paulis `U H_r U^dag = (-1)^{sign_r} Z(z_r)`.
/// Returns empty circuits when `gens` are already pure-Z.
fn diagonalize_commuting_paulis(gens: &[LPauli]) -> (LogicalCircuit, LogicalCircuit, Vec<(u64, u32)>) {
    let mut cur: Vec<LPauli> = gens.to_vec();
    let mut fwd_gates: Vec<(LGate, [usize; 3])> = Vec::new();
    let mut apply_clif = |g: LGate, q: [usize; 3], cur: &mut [LPauli]| {
        for p in cur.iter_mut() {
            *p = p.conj_clifford(g, &q).expect("diagonalizer gate is Clifford");
        }
        fwd_gates.push((g, q));
    };
    for r in 0..cur.len() {
        let xm = cur[r].x;
        if xm == 0 {
            continue;
        }
        let piv = xm.trailing_zeros() as usize;
        // Clear X on every other qubit `q != piv` in `cur[r]` via `CX(piv, q)`.
        let mut rest = xm & !(1u64 << piv);
        while rest != 0 {
            let q = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            apply_clif(LGate::CX, [piv, q, 0], &mut cur);
        }
        // Now `cur[r]` has X solely on `piv`. Commutation with already pure-Z `cur[..r]` guarantees
        // every earlier generator is I on `piv`, so S/H on `piv` preserves pure-Z on `cur[..r]`.
        if (cur[r].z >> piv) & 1 != 0 {
            apply_clif(LGate::S, [piv, 0, 0], &mut cur);
        }
        apply_clif(LGate::H, [piv, 0, 0], &mut cur);
        debug_assert_eq!(cur[r].x, 0);
    }
    let inv_gates: Vec<(LGate, [usize; 3])> = fwd_gates
        .iter()
        .rev()
        .map(|&(g, q)| {
            let ig = match g {
                LGate::S => LGate::SDag,
                LGate::SDag => LGate::S,
                other => other,
            };
            (ig, q)
        })
        .collect();
    let diag_z: Vec<(u64, u32)> = cur
        .iter()
        .map(|p| {
            debug_assert!(p.x == 0 && (p.phase == 0 || p.phase == 2));
            (p.z, ((p.phase >> 1) & 1) as u32)
        })
        .collect();
    (
        LogicalCircuit { gates: fwd_gates },
        LogicalCircuit { gates: inv_gates },
        diag_z,
    )
}

/// `A = M M^T (mod 2)` with zero diagonal as row-major `nr * words(nr)` words, where row `j` of `M` is
/// nonpivot `j`'s decomposition `nonpiv_cmbs[j * cw..][..rw]`: column bitsets `cols[p]` give branchless
/// `O(nnz(M) * words(nr))` XORs with sequential writes, const-generic for `words(nr) <= 6`.
fn build_adj(nonpiv_cmbs: &[u64], cw: usize, rw: usize, rho: usize, nr: usize) -> Vec<u64> {
    let mut adj_flat = vec![0u64; nr * words(nr)];
    if rho > 0 && nr > 1 {
        match words(nr) {
            1 => build_adj_const::<1>(nonpiv_cmbs, cw, rw, rho, nr, &mut adj_flat),
            2 => build_adj_const::<2>(nonpiv_cmbs, cw, rw, rho, nr, &mut adj_flat),
            3 => build_adj_const::<3>(nonpiv_cmbs, cw, rw, rho, nr, &mut adj_flat),
            4 => build_adj_const::<4>(nonpiv_cmbs, cw, rw, rho, nr, &mut adj_flat),
            5 => build_adj_const::<5>(nonpiv_cmbs, cw, rw, rho, nr, &mut adj_flat),
            6 => build_adj_const::<6>(nonpiv_cmbs, cw, rw, rho, nr, &mut adj_flat),
            _ => build_adj_dyn(nonpiv_cmbs, cw, rw, rho, nr, &mut adj_flat),
        }
    }
    adj_flat
}

/// Runtime-width [`build_adj_const`] for `words(nr) >= 7`.
fn build_adj_dyn(nonpiv_cmbs: &[u64], cw: usize, rw: usize, rho: usize, nr: usize, adj_flat: &mut [u64]) {
    let aw = words(nr);
    let mut cols = vec![0u64; rho * aw];
    for j in 0..nr {
        let (jw, jbit) = (j >> 6, 1u64 << (j & 63));
        for (wi, &word) in nonpiv_cmbs[j * cw..j * cw + rw].iter().enumerate() {
            let mut x = word;
            while x != 0 {
                cols[(wi * 64 + x.trailing_zeros() as usize) * aw + jw] |= jbit;
                x &= x - 1;
            }
        }
    }
    for (j, dst) in adj_flat.chunks_exact_mut(aw).enumerate() {
        for (wi, &word) in nonpiv_cmbs[j * cw..j * cw + rw].iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let p = wi * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                for (d, &s) in dst.iter_mut().zip(&cols[p * aw..(p + 1) * aw]) {
                    *d ^= s;
                }
            }
        }
        dst[j >> 6] &= !(1u64 << (j & 63));
    }
}

/// Compute `A = M M^T (mod 2)` (zero diagonal) into row-major `adj_flat` (`nr * AW` words)
/// via column bitsets `cols[p]` (`rho * AW` words), with compile-time unrolled `AW`-word XORs.
fn build_adj_const<const AW: usize>(
    nonpiv_cmbs: &[u64],
    cw: usize,
    rw: usize,
    rho: usize,
    nr: usize,
    adj_flat: &mut [u64],
) {
    let mut cols = vec![[0u64; AW]; rho];
    for j in 0..nr {
        let jw = j >> 6;
        let jbit = 1u64 << (j & 63);
        let row = &nonpiv_cmbs[j * cw..j * cw + rw];
        for (wi, &word) in row.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let p = wi * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                cols[p][jw] |= jbit;
            }
        }
    }
    let (adj_rows, adj_rem) = adj_flat.as_chunks_mut::<AW>();
    debug_assert!(adj_rem.is_empty() && adj_rows.len() == nr);
    for j in 0..nr {
        let mut acc = [0u64; AW];
        let row = &nonpiv_cmbs[j * cw..j * cw + rw];
        for (wi, &word) in row.iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let p = wi * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                let src = cols[p];
                for k in 0..AW {
                    acc[k] ^= src[k];
                }
            }
        }
        acc[j >> 6] &= !(1u64 << (j & 63));
        adj_rows[j] = acc;
    }
}

/// Greedy pivot split of the odd axes `od` by their gauge residues `beta` (`gw` words per axis in
/// row-major `ax_beta`): `od[j]` is a pivot iff its `beta` is independent of every earlier one, and
/// each nonpivot's unique decomposition over the pivots is a `cw`-word row of `nonpiv_cmbs`
/// (bit `p` = pivot `p`, zero at and above `rho`).
struct BetaSplit {
    piv_axes: Vec<usize>,
    nonpiv_axes: Vec<usize>,
    nonpiv_cmbs: Vec<u64>,
    cw: usize,
}

impl BetaSplit {
    /// Pivot-outer forward elimination: each new pivot is eliminated across all remaining rows with
    /// branchless masks (no loop-carried chain), giving the same greedy pivots and decompositions as
    /// row-by-row reduction against an `Echelon`. Register paths for `gw, cw <= 2`.
    fn new(ax_beta: &[u64], gw: usize, od: &[usize]) -> Self {
        let m = od.len();
        let max_rho = m.min(gw * 64);
        let cw = words(max_rho);
        let beta = |a: usize| &ax_beta[a * gw..(a + 1) * gw];
        let mut piv_axes: Vec<usize> = Vec::with_capacity(max_rho);
        let mut nonpiv_axes: Vec<usize> = Vec::with_capacity(m);
        let mut nonpiv_cmbs: Vec<u64> = Vec::with_capacity(m * cw);
        if gw == 1 && cw == 1 {
            let mut vc: Vec<[u64; 2]> = od.iter().map(|&a| [ax_beta[a], 0]).collect();
            for j in 0..m {
                let v0 = vc[j][0];
                if v0 == 0 {
                    nonpiv_axes.push(od[j]);
                    nonpiv_cmbs.push(vc[j][1]);
                    continue;
                }
                let pmask = v0 & v0.wrapping_neg();
                // `idx < rho <= 64`.
                let idx = piv_axes.len();
                let k0 = vc[j][1] ^ (1u64 << idx);
                piv_axes.push(od[j]);
                for row in &mut vc[(j + 1)..m] {
                    let mask = 0u64.wrapping_sub(((row[0] & pmask) != 0) as u64);
                    row[0] ^= v0 & mask;
                    row[1] ^= k0 & mask;
                }
            }
        } else if gw <= 2 && cw <= 2 {
            let mut vc: Vec<[u64; 4]> = od
                .iter()
                .map(|&a| {
                    let src = beta(a);
                    [src[0], if gw == 2 { src[1] } else { 0 }, 0, 0]
                })
                .collect();
            for j in 0..m {
                let [v0, v1, mut k0, mut k1] = vc[j];
                if (v0 | v1) == 0 {
                    nonpiv_axes.push(od[j]);
                    nonpiv_cmbs.push(k0);
                    if cw == 2 {
                        nonpiv_cmbs.push(k1);
                    }
                    continue;
                }
                // `idx < rho <= 128`.
                let idx = piv_axes.len();
                if idx < 64 {
                    k0 ^= 1u64 << idx;
                } else {
                    k1 ^= 1u64 << (idx - 64);
                }
                piv_axes.push(od[j]);
                if v0 != 0 {
                    let pmask = v0 & v0.wrapping_neg();
                    for row in &mut vc[(j + 1)..m] {
                        let mask = 0u64.wrapping_sub(((row[0] & pmask) != 0) as u64);
                        row[0] ^= v0 & mask;
                        row[1] ^= v1 & mask;
                        row[2] ^= k0 & mask;
                        row[3] ^= k1 & mask;
                    }
                } else {
                    let pmask = v1 & v1.wrapping_neg();
                    for row in &mut vc[(j + 1)..m] {
                        let mask = 0u64.wrapping_sub(((row[1] & pmask) != 0) as u64);
                        row[1] ^= v1 & mask;
                        row[2] ^= k0 & mask;
                        row[3] ^= k1 & mask;
                    }
                }
            }
        } else {
            let mut v_all: Vec<u64> = Vec::with_capacity(m * gw);
            for &a in od {
                v_all.extend_from_slice(beta(a));
            }
            let mut c_all: Vec<u64> = vec![0u64; m * cw];
            for j in 0..m {
                let (v_head, v_tail) = v_all.split_at_mut((j + 1) * gw);
                let (c_head, c_tail) = c_all.split_at_mut((j + 1) * cw);
                let vj = &v_head[j * gw..];
                let cj = &mut c_head[j * cw..];
                let Some(p) = wlowest(vj) else {
                    nonpiv_axes.push(od[j]);
                    nonpiv_cmbs.extend_from_slice(cj);
                    continue;
                };
                let idx = piv_axes.len();
                wflip(cj, idx);
                piv_axes.push(od[j]);
                // `vj` is zero below word `pw`, and every combination so far lies below bit `idx + 1`.
                let pw = p >> 6;
                let pmask = 1u64 << (p & 63);
                let c_lim = (idx >> 6) + 1;
                for (vr, cr) in v_tail.chunks_exact_mut(gw).zip(c_tail.chunks_exact_mut(cw)) {
                    if (vr[pw] & pmask) != 0 {
                        for wi in pw..gw {
                            vr[wi] ^= vj[wi];
                        }
                        for wi in 0..c_lim {
                            cr[wi] ^= cj[wi];
                        }
                    }
                }
            }
        }
        Self {
            piv_axes,
            nonpiv_axes,
            nonpiv_cmbs,
            cw,
        }
    }
}

/// Pivot tables folding a nonpivot's decomposition `cmb` (bit `p` = pivot `p`) into its kernel
/// Pauli: `sigma_p` and `w_p != +I` bitmasks plus the pivots' logical actions `w_p`.
struct PivotFold {
    sig: Vec<u64>,
    nontriv: Vec<u64>,
    w: Vec<LPauli>,
}

impl PivotFold {
    fn new(piv: impl ExactSizeIterator<Item = (LPauli, bool)>, rw: usize) -> Self {
        let mut f = Self {
            sig: vec![0u64; rw],
            nontriv: vec![0u64; rw],
            w: Vec::with_capacity(piv.len()),
        };
        for (p, (w, sig)) in piv.enumerate() {
            let bit = 1u64 << (p & 63);
            if sig {
                f.sig[p >> 6] |= bit;
            }
            // Only the exact `+I` is a no-op factor: `-I`, `+iI` and `-iI` carry phase.
            if w != LPauli::IDENTITY {
                f.nontriv[p >> 6] |= bit;
            }
            f.w.push(w);
        }
        f
    }

    /// `(g * prod_{p in cmb} w_p, |cmb|, #{p in cmb : sigma_p})`, multiplying in ascending `p`.
    fn fold(&self, mut g: LPauli, cmb: &[u64]) -> (LPauli, u32, u32) {
        let (mut n_piv, mut n_sig) = (0u32, 0u32);
        for (wi, &word) in cmb.iter().enumerate() {
            n_piv += word.count_ones();
            n_sig += (word & self.sig[wi]).count_ones();
            let mut x = word & self.nontriv[wi];
            while x != 0 {
                g = g.mul(&self.w[wi * 64 + x.trailing_zeros() as usize]);
                x &= x - 1;
            }
        }
        (g, n_piv, n_sig)
    }
}

/// Support constraints `<nu_i, nu> ^ <lam_i, lam> = rhs_i` in RREF over `nu`: row `i` has its lowest
/// `nu` bit at `piv[i]` and no other row has that bit, so `sample_nu_from_probs` can solve each pivot
/// bit directly. `nu` rows are `words(rho)`-word stride-packed.
struct ConsRref {
    nu: Vec<u64>,
    lam: Vec<u64>,
    rhs: Vec<bool>,
    piv: Vec<usize>,
}

impl ConsRref {
    /// Reduce the eliminator's `(rho + t)`-bit rows (`zw` words each) to RREF over `nu`, with
    /// branchless register paths for `words(rho) <= 2`. A row reducing to a nonzero `lam`-only (or
    /// contradictory) remainder means the instrument is not trace preserving.
    fn new(cons_z: &[u64], cons_rhs: &[bool], zw: usize, rho: usize, t: usize) -> Result<Self> {
        let rw = words(rho);
        let n_in = cons_rhs.len();
        let mut out = Self {
            nu: Vec::with_capacity(n_in * rw),
            lam: Vec::with_capacity(n_in),
            rhs: Vec::with_capacity(n_in),
            piv: Vec::with_capacity(n_in),
        };
        let lam_only = || {
            XtimError::Internal(
                "open-port instrument is not trace preserving (lambda-only support constraint)".into(),
            )
        };
        if rw == 1 {
            let mut c_rows: Vec<(u64, u64, u64, u64)> = Vec::with_capacity(n_in);
            for (row, &rhs_in) in cons_z.chunks_exact(zw).zip(cons_rhs) {
                let mut nv = [0u64; 1];
                let mut lv = split_z_into(row, rho, 1, t, &mut nv);
                let mut v0 = nv[0];
                let mut rhs = rhs_in as u64;
                for &(cn0, cl, cr, pm) in &c_rows {
                    let mask = 0u64.wrapping_sub(((v0 & pm) != 0) as u64);
                    v0 ^= cn0 & mask;
                    lv ^= cl & mask;
                    rhs ^= cr & (mask & 1);
                }
                if v0 == 0 {
                    if lv != 0 || rhs != 0 {
                        return Err(lam_only());
                    }
                    continue;
                }
                let p = v0.trailing_zeros() as usize;
                let pm = 1u64 << p;
                for (cn0, cl, cr, _) in &mut c_rows {
                    let mask = 0u64.wrapping_sub(((*cn0 & pm) != 0) as u64);
                    *cn0 ^= v0 & mask;
                    *cl ^= lv & mask;
                    *cr ^= rhs & (mask & 1);
                }
                c_rows.push((v0, lv, rhs, pm));
                out.piv.push(p);
            }
            for (cn0, cl, cr, _) in c_rows {
                out.nu.push(cn0);
                out.lam.push(cl);
                out.rhs.push(cr != 0);
            }
        } else if rw == 2 {
            let mut c_rows: Vec<[u64; 6]> = Vec::with_capacity(n_in);
            for (row, &rhs_in) in cons_z.chunks_exact(zw).zip(cons_rhs) {
                let mut nv = [0u64; 2];
                let mut lv = split_z_into(row, rho, 2, t, &mut nv);
                let [mut v0, mut v1] = nv;
                let mut rhs = rhs_in as u64;
                for &[cn0, cn1, cl, cr, pm0, pm1] in &c_rows {
                    let mask = 0u64.wrapping_sub((((v0 & pm0) | (v1 & pm1)) != 0) as u64);
                    v0 ^= cn0 & mask;
                    v1 ^= cn1 & mask;
                    lv ^= cl & mask;
                    rhs ^= cr & (mask & 1);
                }
                if (v0 | v1) == 0 {
                    if lv != 0 || rhs != 0 {
                        return Err(lam_only());
                    }
                    continue;
                }
                let (p, pm0, pm1) = if v0 != 0 {
                    let p = v0.trailing_zeros() as usize;
                    (p, 1u64 << p, 0u64)
                } else {
                    let q = v1.trailing_zeros() as usize;
                    (64 + q, 0u64, 1u64 << q)
                };
                if pm0 != 0 {
                    for r in &mut c_rows {
                        let mask = 0u64.wrapping_sub(((r[0] & pm0) != 0) as u64);
                        r[0] ^= v0 & mask;
                        r[1] ^= v1 & mask;
                        r[2] ^= lv & mask;
                        r[3] ^= rhs & (mask & 1);
                    }
                } else {
                    // `v0 == 0`: the low word of every touched row is unchanged.
                    for r in &mut c_rows {
                        let mask = 0u64.wrapping_sub(((r[1] & pm1) != 0) as u64);
                        r[1] ^= v1 & mask;
                        r[2] ^= lv & mask;
                        r[3] ^= rhs & (mask & 1);
                    }
                }
                c_rows.push([v0, v1, lv, rhs, pm0, pm1]);
                out.piv.push(p);
            }
            for [cn0, cn1, cl, cr, _, _] in c_rows {
                out.nu.extend_from_slice(&[cn0, cn1]);
                out.lam.push(cl);
                out.rhs.push(cr != 0);
            }
        } else {
            let mut nv = vec![0u64; rw];
            for (row, &rhs_in) in cons_z.chunks_exact(zw).zip(cons_rhs) {
                let mut lv = split_z_into(row, rho, rw, t, &mut nv);
                let mut rhs = rhs_in;
                for (i, &cp) in out.piv.iter().enumerate() {
                    if (nv[cp >> 6] >> (cp & 63)) & 1 != 0 {
                        for (x, &y) in nv.iter_mut().zip(&out.nu[i * rw..(i + 1) * rw]) {
                            *x ^= y;
                        }
                        lv ^= out.lam[i];
                        rhs ^= out.rhs[i];
                    }
                }
                let Some(p) = wlowest(&nv) else {
                    if lv != 0 || rhs {
                        return Err(lam_only());
                    }
                    continue;
                };
                // Back-substitute so `p` appears only in the new row.
                for i in 0..out.piv.len() {
                    if (out.nu[i * rw + (p >> 6)] >> (p & 63)) & 1 != 0 {
                        for (x, &y) in out.nu[i * rw..(i + 1) * rw].iter_mut().zip(&nv) {
                            *x ^= y;
                        }
                        out.lam[i] ^= lv;
                        out.rhs[i] ^= rhs;
                    }
                }
                out.nu.extend_from_slice(&nv);
                out.lam.push(lv);
                out.rhs.push(rhs);
                out.piv.push(p);
            }
        }
        Ok(out)
    }
}

/// Gray-step table for the eigenvalue label `lam(idx)` of basis state `idx` under the diagonalized
/// generators `(-1)^{sign_r} Z(z_r)` lifted through `qubits` (bit `r` = `<z_r, idx> ^ sign_r`). `lam` is
/// affine in `idx`, so `lam(0) = sign_mask` and `lam(idx + 1) = lam(idx) ^ delta[idx.trailing_ones()]`
/// (`delta[q]` = XOR of the lifted columns of state qubits `0..=q`; `delta[n_reg] = 0` is only read
/// after the last index).
#[inline]
fn lam_steps(diag_z: &[(u64, u32)], qubits: &[usize], n_reg: usize) -> ([usize; 65], usize) {
    let mut delta = [0usize; 65];
    if diag_z.is_empty() {
        return (delta, 0);
    }
    let mut col = [0usize; 64];
    let mut sign_mask = 0usize;
    for (r, &(zm, sign)) in diag_z.iter().enumerate() {
        sign_mask |= (sign as usize & 1) << r;
        let mut m = zm;
        while m != 0 {
            col[qubits[m.trailing_zeros() as usize]] |= 1usize << r;
            m &= m - 1;
        }
    }
    let mut acc = 0usize;
    for q in 0..n_reg {
        acc ^= col[q];
        delta[q] = acc;
    }
    (delta, sign_mask)
}

/// Structural part of a shot instrument, depending solely on the odd-axis pattern `(Od, sigma)`.
#[derive(Debug, Clone)]
pub struct InstrumentCore {
    /// `|Od|`.
    pub m: usize,
    /// Number of environment pivots `rho` (Kraus labels `nu in F_2^rho`).
    pub rho: usize,
    rw: usize,
    piv_d_words: usize,
    piv_s_words: usize,
    piv_d_flat: Vec<u64>,
    piv_s_flat: Vec<u64>,
    piv_lx: Vec<u64>,
    piv_lz: Vec<u64>,
    /// Independent commuting Hermitian logical generators `H_t`.
    pub gens: Vec<LPauli>,
    /// In-place Clifford diagonalizer `U` / `U^dag` and diagonalized `(-1)^{sign} Z(mask)` targets.
    diag_fwd: LogicalCircuit,
    diag_inv: LogicalCircuit,
    diag_z: Vec<(u64, u32)>,
    /// `|g_lam(nu)| = 2^{sup_a / 2}` on the support.
    pub sup_a: u32,
    /// Closed-form mod-8 phase polynomial `b(nu, lam)` extracted once from [`gauss_z4_form_flat`].
    phase_b0: u8,
    phase_lin4_nu: Vec<u64>,
    phase_lin4_lam: u64,
    phase_lin2_nu: Vec<u64>,
    phase_lin2_lam: Vec<u64>,
    phase_lin2_delta: Vec<u8>,
    phase_quad4_u_nu: Vec<u64>,
    phase_quad4_u_lam: Vec<u64>,
    phase_quad4_v_nu: Vec<u64>,
    phase_quad4_v_lam: Vec<u64>,
    cons_nu: Vec<u64>,
    cons_lam: Vec<u64>,
    cons_rhs: Vec<bool>,
    cons_piv: Vec<usize>,
    free_pivs: Vec<usize>,
    /// `true` iff the `nu`-distribution does not depend on the logical state.
    pub state_independent: bool,
}

impl InstrumentCore {
    pub fn build(model: &OpenPortModel, eta: &[u8]) -> Result<Self> {
        let mut odd: Vec<(usize, bool)> = Vec::new();
        for (a, &e) in eta.iter().enumerate() {
            if e & 1 == 1 {
                odd.push((a, e == 3));
            }
        }
        let tbl = AxisTableRef {
            d: model.d,
            n_s: model.n_s,
            d_words: model.d_words,
            s_words: model.s_words,
            g_words: model.g_words,
            ax_beta: &model.ax_beta,
            ax_w: &model.ax_w,
            ax_d: &model.ax_d,
            ax_s: &model.ax_s,
            ax_lx: &model.ax_lx,
            ax_lz: &model.ax_lz,
        };
        Self::build_from_axes(&tbl, &odd)
    }

    pub(crate) fn build_from_axes(tbl: &AxisTableRef<'_>, odd: &[(usize, bool)]) -> Result<Self> {
        let m = odd.len();
        if m == 0 {
            return Ok(Self {
                m: 0,
                rho: 0,
                rw: 1,
                piv_d_words: 0,
                piv_s_words: 0,
                piv_d_flat: Vec::new(),
                piv_s_flat: Vec::new(),
                piv_lx: Vec::new(),
                piv_lz: Vec::new(),
                gens: Vec::new(),
                diag_fwd: LogicalCircuit::identity(),
                diag_inv: LogicalCircuit::identity(),
                diag_z: Vec::new(),
                sup_a: 0,
                phase_b0: 0,
                phase_lin4_nu: vec![0u64],
                phase_lin4_lam: 0,
                phase_lin2_nu: Vec::new(),
                phase_lin2_lam: Vec::new(),
                phase_lin2_delta: Vec::new(),
                phase_quad4_u_nu: Vec::new(),
                phase_quad4_u_lam: Vec::new(),
                phase_quad4_v_nu: Vec::new(),
                phase_quad4_v_lam: Vec::new(),
                cons_nu: Vec::new(),
                cons_lam: Vec::new(),
                cons_rhs: Vec::new(),
                cons_piv: Vec::new(),
                free_pivs: Vec::new(),
                state_independent: true,
            });
        }
        let od: Vec<usize> = odd.iter().map(|&(a, _)| a).collect();
        let BetaSplit {
            piv_axes,
            nonpiv_axes,
            nonpiv_cmbs,
            cw,
        } = BetaSplit::new(tbl.ax_beta, tbl.g_words, &od);
        let rho = piv_axes.len();
        let rw = words(rho);
        let nr = nonpiv_axes.len();
        let sigma = |a: usize| -> bool {
            let i = odd.binary_search_by_key(&a, |&(ax, _)| ax).expect("odd axis present");
            odd[i].1
        };
        let pivots = PivotFold::new(piv_axes.iter().map(|&pa| (tbl.ax_w[pa], sigma(pa))), rw);

        let mut gens: Vec<LPauli> = Vec::new();
        let mut gech: Vec<(u64, u64, u64, usize)> = Vec::new();
        let mut base: Vec<u8> = Vec::with_capacity(nr);
        let mut w_lam: Vec<u64> = Vec::with_capacity(nr);
        for j in 0..nr {
            let a = nonpiv_axes[j];
            let (g, n_piv, n_sig) = pivots.fold(tbl.ax_w[a], &nonpiv_cmbs[j * cw..j * cw + rw]);
            let size = 1 + n_piv;
            let sg = sigma(a) as u32 + n_sig;
            let (mut x, mut z, mut cmb_g) = (g.x, g.z, 0u64);
            for &(rx, rz, rc, pb) in &gech {
                let hit = if pb < 64 { (x >> pb) & 1 } else { (z >> (pb - 64)) & 1 };
                if hit == 1 {
                    x ^= rx;
                    z ^= rz;
                    cmb_g ^= rc;
                }
            }
            let e: u8;
            let cj: u64;
            if x != 0 || z != 0 {
                let t = gens.len();
                if t >= 64 {
                    return Err(XtimError::Capacity("more than 64 instrument generators".into()));
                }
                gens.push(g);
                let pb = if x != 0 {
                    x.trailing_zeros() as usize
                } else {
                    64 + z.trailing_zeros() as usize
                };
                let rc = cmb_g ^ (1u64 << t);
                for row in gech.iter_mut() {
                    let hit = if pb < 64 { (row.0 >> pb) & 1 } else { (row.1 >> (pb - 64)) & 1 };
                    if hit == 1 {
                        row.0 ^= x;
                        row.1 ^= z;
                        row.2 ^= rc;
                    }
                }
                gech.push((x, z, rc, pb));
                cj = 1u64 << t;
                e = 0;
            } else {
                cj = cmb_g;
                let mut prod = LPauli::IDENTITY;
                let mut cc = cmb_g;
                while cc != 0 {
                    let t = cc.trailing_zeros() as usize;
                    cc &= cc - 1;
                    prod = prod.mul(&gens[t]);
                }
                debug_assert!(prod.x == g.x && prod.z == g.z);
                e = match (g.phase + 4 - prod.phase) & 3 {
                    0 => 0,
                    2 => 1,
                    _ => {
                        return Err(XtimError::Internal(
                            "open-port instrument: non-Hermitian kernel Pauli".into(),
                        ))
                    }
                };
            }
            base.push(((size + 2 * sg + 2 * e as u32) & 3) as u8);
            w_lam.push(cj);
        }

        let mut adj_flat = build_adj(&nonpiv_cmbs, cw, rw, rho, nr);
        let t = gens.len();
        let nz = rho + t;
        let zw = words(nz);
        let mut w_flat = vec![0u64; nr * zw];
        for (j, dst) in w_flat.chunks_exact_mut(zw).enumerate() {
            pack_z_into(&nonpiv_cmbs[j * cw..j * cw + rw], w_lam[j], rho, dst);
        }
        let form = gauss_z4_form_flat(&mut base, &mut w_flat, &mut adj_flat, nz).ok_or_else(|| {
            XtimError::Internal("open-port instrument: identically zero branch amplitudes".into())
        })?;
        let sup_a = form.a;
        let ConsRref {
            nu: cons_nu,
            lam: cons_lam,
            rhs: cons_rhs,
            piv: cons_piv,
        } = ConsRref::new(&form.cons_z, &form.cons_rhs, zw, rho, t)?;
        if sup_a as usize + rho - cons_piv.len() != m {
            return Err(XtimError::Internal(format!(
                "open-port instrument is not trace preserving (a = {sup_a}, rho = {rho}, rank = {}, m = {m})",
                cons_piv.len()
            )));
        }

        let mut phase_lin4_nu = vec![0u64; rw];
        let phase_lin4_lam = split_z_into(&form.lin4, rho, rw, t, &mut phase_lin4_nu);

        let n_lin2 = form.lin2_delta.len();
        let mut phase_lin2_nu = vec![0u64; n_lin2 * rw];
        let mut phase_lin2_lam = Vec::with_capacity(n_lin2);
        for i in 0..n_lin2 {
            let lv = split_z_into(
                &form.lin2_z[i * zw..(i + 1) * zw],
                rho,
                rw,
                t,
                &mut phase_lin2_nu[i * rw..(i + 1) * rw],
            );
            phase_lin2_lam.push(lv);
        }
        let phase_lin2_delta = form.lin2_delta;

        let n_quad4 = form.quad4_u.len() / zw;
        let mut phase_quad4_u_nu = vec![0u64; n_quad4 * rw];
        let mut phase_quad4_u_lam = Vec::with_capacity(n_quad4);
        let mut phase_quad4_v_nu = vec![0u64; n_quad4 * rw];
        let mut phase_quad4_v_lam = Vec::with_capacity(n_quad4);
        for i in 0..n_quad4 {
            let ul = split_z_into(
                &form.quad4_u[i * zw..(i + 1) * zw],
                rho,
                rw,
                t,
                &mut phase_quad4_u_nu[i * rw..(i + 1) * rw],
            );
            let vl = split_z_into(
                &form.quad4_v[i * zw..(i + 1) * zw],
                rho,
                rw,
                t,
                &mut phase_quad4_v_nu[i * rw..(i + 1) * rw],
            );
            phase_quad4_u_lam.push(ul);
            phase_quad4_v_lam.push(vl);
        }

        let state_independent = cons_lam.iter().all(|&cl| cl == 0);
        let mut is_piv = vec![false; rho];
        for &p in &cons_piv {
            is_piv[p] = true;
        }
        let free_pivs: Vec<usize> = (0..rho).filter(|&p| !is_piv[p]).collect();

        let piv_d_words = if tbl.d == 0 || rho == 0 { 0 } else { tbl.d_words };
        let piv_s_words = if tbl.n_s == 0 || rho == 0 { 0 } else { tbl.s_words };
        let mut piv_d_flat = Vec::with_capacity(rho * piv_d_words);
        let mut piv_s_flat = Vec::with_capacity(rho * piv_s_words);
        let mut piv_lx = Vec::with_capacity(rho);
        let mut piv_lz = Vec::with_capacity(rho);
        for &a in &piv_axes {
            if piv_d_words > 0 {
                piv_d_flat.extend_from_slice(tbl.ax_d(a));
            }
            if piv_s_words > 0 {
                piv_s_flat.extend_from_slice(tbl.ax_s(a));
            }
            piv_lx.push(tbl.ax_lx[a]);
            piv_lz.push(tbl.ax_lz[a]);
        }
        let (diag_fwd, diag_inv, diag_z) = diagonalize_commuting_paulis(&gens);
        Ok(Self {
            m,
            rho,
            rw,
            piv_d_words,
            piv_s_words,
            piv_d_flat,
            piv_s_flat,
            piv_lx,
            piv_lz,
            gens,
            diag_fwd,
            diag_inv,
            diag_z,
            sup_a,
            phase_b0: form.b_const,
            phase_lin4_nu,
            phase_lin4_lam,
            phase_lin2_nu,
            phase_lin2_lam,
            phase_lin2_delta,
            phase_quad4_u_nu,
            phase_quad4_u_lam,
            phase_quad4_v_nu,
            phase_quad4_v_lam,
            cons_nu,
            cons_lam,
            cons_rhs,
            cons_piv,
            free_pivs,
            state_independent,
        })
    }

    #[inline]
    pub(crate) fn outcome_with_base(
        &self,
        d: BitMask,
        s: BitMask,
        mut lx: u64,
        mut lz: u64,
        nu: &[u64],
    ) -> (OutcomeKey, LPauli) {
        if self.rho == 0 || nu.is_empty() {
            return (
                OutcomeKey {
                    detectors: d,
                    syndrome: s,
                },
                LPauli::from_bell_flips(lx, lz),
            );
        }
        let d_src = d.as_words();
        let dw = d_src.len().max(self.piv_d_words);
        let s_src = s.as_words();
        let sw = s_src.len().max(self.piv_s_words);
        let n_words = nu.len().min(self.rw);
        let pdw = self.piv_d_words;
        let psw = self.piv_s_words;
        if dw <= 2 && sw <= 2 {
            let mut d_acc = [0u64; 2];
            for (i, &w) in d_src.iter().enumerate() {
                d_acc[i] = w;
            }
            let mut s_acc = [0u64; 2];
            for (i, &w) in s_src.iter().enumerate() {
                s_acc[i] = w;
            }
            for (wi, &word) in nu[..n_words].iter().enumerate() {
                let mut x = word;
                while x != 0 {
                    let p = wi * 64 + x.trailing_zeros() as usize;
                    x &= x - 1;
                    if p >= self.rho {
                        break;
                    }
                    for k in 0..pdw {
                        d_acc[k] ^= self.piv_d_flat[p * pdw + k];
                    }
                    for k in 0..psw {
                        s_acc[k] ^= self.piv_s_flat[p * psw + k];
                    }
                    lx ^= self.piv_lx[p];
                    lz ^= self.piv_lz[p];
                }
            }
            return (
                OutcomeKey {
                    detectors: BitMask::from_inline(d_acc),
                    syndrome: BitMask::from_inline(s_acc),
                },
                LPauli::from_bell_flips(lx, lz),
            );
        }
        let mut d_acc = vec![0u64; dw];
        d_acc[..d_src.len()].copy_from_slice(d_src);
        let mut s_acc = vec![0u64; sw];
        s_acc[..s_src.len()].copy_from_slice(s_src);
        for (wi, &word) in nu[..n_words].iter().enumerate() {
            let mut x = word;
            while x != 0 {
                let p = wi * 64 + x.trailing_zeros() as usize;
                x &= x - 1;
                if p >= self.rho {
                    break;
                }
                if pdw > 0 {
                    let row = &self.piv_d_flat[p * pdw..(p + 1) * pdw];
                    for k in 0..pdw {
                        d_acc[k] ^= row[k];
                    }
                }
                if psw > 0 {
                    let row = &self.piv_s_flat[p * psw..(p + 1) * psw];
                    for k in 0..psw {
                        s_acc[k] ^= row[k];
                    }
                }
                lx ^= self.piv_lx[p];
                lz ^= self.piv_lz[p];
            }
        }
        (
            OutcomeKey {
                detectors: BitMask::from_words(&d_acc),
                syndrome: BitMask::from_words(&s_acc),
            },
            LPauli::from_bell_flips(lx, lz),
        )
    }

    /// Allocation-free `g_all_into` reusing `lam_cons` and `lam_lin2` scratch buffers.
    pub(crate) fn g_all_into_scratch(
        &self,
        nu: &[u64],
        out: &mut Vec<Option<Cx>>,
        lam_cons: &mut Vec<(u64, bool)>,
        lam_lin2: &mut Vec<(u32, u64)>,
    ) {
        let t = self.gens.len();
        let n_lam = 1usize << t;
        let rw = self.rw;
        out.clear();
        out.reserve(n_lam);

        // 1. Check support constraints for this fixed `nu`.
        lam_cons.clear();
        for i in 0..self.cons_rhs.len() {
            let cn = &self.cons_nu[i * rw..(i + 1) * rw];
            let cl = self.cons_lam[i];
            let rhs = self.cons_rhs[i] ^ wparity_and(cn, nu);
            if cl == 0 {
                if rhs {
                    out.resize(n_lam, None);
                    return;
                }
            } else {
                lam_cons.push((cl, rhs));
            }
        }

        // 2. Fold all `nu`-dependent parts once outside the `lam` loop.
        let mut b_base = self.phase_b0;
        if wparity_and(&self.phase_lin4_nu, nu) {
            b_base = b_base.wrapping_add(4);
        }
        let mut lam_lin4 = self.phase_lin4_lam;
        lam_lin2.clear();
        for i in 0..self.phase_lin2_delta.len() {
            let nv = &self.phase_lin2_nu[i * rw..(i + 1) * rw];
            let lv = self.phase_lin2_lam[i];
            let delta = self.phase_lin2_delta[i];
            let c = wparity_and(nv, nu) as u32;
            if lv == 0 {
                if c != 0 {
                    b_base = b_base.wrapping_add(delta);
                }
            } else if delta == 2 {
                lam_lin2.push((c, lv));
            } else {
                // `6 * x == 6 + 2 * (x ^ 1) (mod 8)` turns every weight-6 term into weight-2.
                b_base = b_base.wrapping_add(6);
                lam_lin2.push((c ^ 1, lv));
            }
        }
        let mut q_lam = [0u64; 64];
        let mut has_q_lam = false;
        for i in 0..self.phase_quad4_u_lam.len() {
            let un = &self.phase_quad4_u_nu[i * rw..(i + 1) * rw];
            let ul = self.phase_quad4_u_lam[i];
            let vn = &self.phase_quad4_v_nu[i * rw..(i + 1) * rw];
            let vl = self.phase_quad4_v_lam[i];
            let cu = wparity_and(un, nu);
            let cv = wparity_and(vn, nu);
            if cu && cv {
                b_base = b_base.wrapping_add(4);
            }
            if cu {
                lam_lin4 ^= vl;
            }
            if cv {
                lam_lin4 ^= ul;
            }
            if ul != 0 && vl != 0 {
                lam_lin4 ^= ul & vl; // diagonal `a == b`
                let mut ua = ul;
                while ua != 0 {
                    let a = ua.trailing_zeros() as usize;
                    ua &= ua - 1;
                    let mask = u64::MAX.checked_shl((a + 1) as u32).unwrap_or(0);
                    let upper = vl & mask;
                    if upper != 0 {
                        q_lam[a] ^= upper;
                        has_q_lam = true;
                    }
                }
                let mut va = vl;
                while va != 0 {
                    let a = va.trailing_zeros() as usize;
                    va &= va - 1;
                    let mask = u64::MAX.checked_shl((a + 1) as u32).unwrap_or(0);
                    let upper = ul & mask;
                    if upper != 0 {
                        q_lam[a] ^= upper;
                        has_q_lam = true;
                    }
                }
            }
        }

        // 3. Evaluate every `lam in 0..2^t` in O(t + |lam_lin2|) bitwise ops.
        let scale = pow_sqrt2(self.sup_a as i32 - self.m as i32);
        for lam in 0u64..(n_lam as u64) {
            let mut ok = true;
            for &(cl, rhs) in lam_cons.iter() {
                if ((cl & lam).count_ones() & 1 == 1) != rhs {
                    ok = false;
                    break;
                }
            }
            if !ok {
                out.push(None);
                continue;
            }
            let mut qpar = (lam_lin4 & lam).count_ones();
            if has_q_lam {
                let mut tmp = lam;
                while tmp != 0 {
                    let a = tmp.trailing_zeros() as usize;
                    tmp &= tmp - 1;
                    qpar ^= (q_lam[a] & lam).count_ones();
                }
            }
            let mut cnt2 = 0u32;
            for &(c, lv) in lam_lin2.iter() {
                cnt2 += ((lv & lam).count_ones() ^ c) & 1;
            }
            let b = b_base
                .wrapping_add(((qpar & 1) as u8) << 2)
                .wrapping_add(((cnt2 & 3) as u8) << 1)
                & 7;
            out.push(Some(Cx::omega_pow(b).scale(scale)));
        }
    }

    /// Exact `2^{-m/2} g_lam(nu)` for every `lam in F_2^t` (`None` = 0), using the closed-form
    /// mod-8 phase polynomial extracted once in [`Self::build`] (zero per-`lam` `gauss_z4` calls).
    pub fn g_all_into(&self, nu: &[u64], out: &mut Vec<Option<Cx>>) {
        let mut lam_cons = Vec::new();
        let mut lam_lin2 = Vec::new();
        self.g_all_into_scratch(nu, out, &mut lam_cons, &mut lam_lin2);
    }

    /// Exact `2^{-m/2} g_lam(nu)` for every `lam in F_2^t` (`None` = 0).
    pub fn g_all(&self, nu: &[u64]) -> Vec<Option<Cx>> {
        let mut out = Vec::with_capacity(1 << self.gens.len());
        self.g_all_into(nu, &mut out);
        out
    }

    /// Flat allocation-free `[Pi_lam v for lam in 0..2^t]`, laid out in contiguous `v.len()` chunks.
    pub fn project_all_into(&self, v: &[Cx], qubits: &[usize], buf: &mut Vec<Cx>) {
        let slen = v.len();
        let total = slen << self.gens.len();
        buf.resize(total, Cx::ZERO);
        buf[..slen].copy_from_slice(v);
        for (ti, h) in self.gens.iter().enumerate() {
            let half = 1usize << ti;
            for lam in 0..half {
                let src = lam * slen;
                let dst = (lam | half) * slen;
                buf.copy_within(src..src + slen, dst);
                h.apply(&mut buf[dst..dst + slen], qubits);
                let (left, right) = buf.split_at_mut(dst);
                let u = &mut left[src..src + slen];
                let hu = &mut right[..slen];
                for (a, b) in u.iter_mut().zip(hu.iter_mut()) {
                    let av = *a;
                    let bv = *b;
                    *a = (av + bv) * 0.5;
                    *b = (av - bv) * 0.5;
                }
            }
        }
    }

    /// `[Pi_lam v for lam in 0..2^t]`.
    pub fn project_all(&self, v: &[Cx], qubits: &[usize]) -> Vec<Vec<Cx>> {
        let mut flat = Vec::new();
        self.project_all_into(v, qubits, &mut flat);
        flat.chunks_exact(v.len()).map(|c| c.to_vec()).collect()
    }

    /// Sample a Kraus label `nu` given precomputed eigenspace weights `probs[0..2^t]` (may be empty
    /// when `state_independent || gens.is_empty()`).
    pub(crate) fn sample_nu_from_probs(&self, probs: &[f64], rng: &mut ShotRng, nu: &mut Vec<u64>) {
        let lam = if self.state_independent || self.gens.is_empty() {
            0u64
        } else {
            let mut tot = 0.0;
            let mut pick = 0usize;
            for (i, &p) in probs.iter().enumerate() {
                tot += p;
                if p > 0.0 {
                    pick = i;
                }
            }
            let mut u = rng.next_f64() * tot;
            for (i, &p) in probs.iter().enumerate() {
                if u < p {
                    pick = i;
                    break;
                }
                u -= p;
            }
            pick as u64
        };
        let rw = self.rw;
        nu.clear();
        nu.resize(rw, 0);
        for &p in &self.free_pivs {
            if rng.next_u64() & 1 == 1 {
                wflip(nu, p);
            }
        }
        for i in 0..self.cons_piv.len() {
            let p = self.cons_piv[i];
            let cn = &self.cons_nu[i * rw..(i + 1) * rw];
            let cur = wparity_and(cn, nu) ^ wbit(nu, p);
            let want = self.cons_rhs[i] ^ ((self.cons_lam[i] & lam).count_ones() & 1 == 1);
            if cur != want {
                wflip(nu, p);
            }
        }
    }

    /// Allocation-free branch sampling into `nu` given flat projected chunks (`proj_flat`).
    pub fn sample_nu_into(
        &self,
        proj_flat: &[Cx],
        slen: usize,
        rng: &mut ShotRng,
        nu: &mut Vec<u64>,
        probs: &mut Vec<f64>,
    ) {
        if self.state_independent || self.gens.is_empty() {
            self.sample_nu_from_probs(&[], rng, nu);
            return;
        }
        probs.clear();
        for chunk in proj_flat.chunks_exact(slen) {
            probs.push(chunk.iter().map(|a| a.norm_sqr()).sum());
        }
        self.sample_nu_from_probs(probs, rng, nu);
    }

    /// Sample a branch `nu` given the projected components `Pi_lam psi`.
    pub fn sample_nu(&self, proj: &[Vec<Cx>], rng: &mut ShotRng) -> Vec<u64> {
        let slen = proj.first().map_or(0, Vec::len);
        let mut flat = Vec::with_capacity(proj.len() * slen);
        for v in proj {
            flat.extend_from_slice(v);
        }
        let mut nu = Vec::new();
        let mut probs = Vec::new();
        self.sample_nu_into(&flat, slen, rng, &mut nu, &mut probs);
        nu
    }
}

/// Bounded memoization table for structural [`InstrumentCore`]s keyed by odd-axis pattern `(Od, sigma)`.
/// Bound to one model at a time: a lookup with a different model drops every cached core first.
#[derive(Debug, Clone)]
pub struct InstrumentCache {
    map: HashMap<Vec<u8>, Arc<InstrumentCore>, BuildHasherDefault<MixHasher>>,
    uncached: Option<InstrumentCore>,
    cap: usize,
    model_uid: u64,
}

impl Default for InstrumentCache {
    fn default() -> Self {
        Self::new(256)
    }
}

impl InstrumentCache {
    pub fn new(cap: usize) -> Self {
        Self {
            map: HashMap::with_hasher(BuildHasherDefault::default()),
            uncached: None,
            cap,
            model_uid: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Keys only encode `(Od, sigma)`, so cores of another model must never be served.
    #[inline]
    fn bind(&mut self, model: &OpenPortModel) {
        if self.model_uid != model.uid {
            self.map.clear();
            self.model_uid = model.uid;
        }
    }

    pub(crate) fn get_or_build_ref<'a>(
        &'a mut self,
        model: &OpenPortModel,
        eta: &[u8],
        key_buf: &mut Vec<u8>,
    ) -> Result<&'a InstrumentCore> {
        self.bind(model);
        key_buf.clear();
        key_buf.extend(eta.iter().map(|&e| if e & 1 == 1 { e } else { 0 }));
        if self.cap == 0 {
            self.uncached = Some(InstrumentCore::build(model, key_buf)?);
            return Ok(self.uncached.as_ref().unwrap());
        }
        if !self.map.contains_key(key_buf.as_slice()) {
            let core = Arc::new(InstrumentCore::build(model, key_buf)?);
            if self.map.len() >= self.cap {
                self.map.clear();
            }
            self.map.insert(key_buf.clone(), core);
        }
        Ok(self.map.get(key_buf.as_slice()).unwrap().as_ref())
    }

    pub fn get_or_build(
        &mut self,
        model: &OpenPortModel,
        eta: &[u8],
        key_buf: &mut Vec<u8>,
    ) -> Result<Arc<InstrumentCore>> {
        self.bind(model);
        key_buf.clear();
        key_buf.extend(eta.iter().map(|&e| if e & 1 == 1 { e } else { 0 }));
        if let Some(hit) = self.map.get(key_buf.as_slice()) {
            return Ok(Arc::clone(hit));
        }
        let core = Arc::new(InstrumentCore::build(model, key_buf)?);
        if self.cap > 0 {
            if self.map.len() >= self.cap {
                self.map.clear();
            }
            self.map.insert(key_buf.clone(), Arc::clone(&core));
        }
        Ok(core)
    }

    pub(crate) fn get_or_build_sparse(
        &mut self,
        uid: u64,
        tbl: &AxisTableRef<'_>,
        odd: &[(usize, bool)],
        key_buf: &mut Vec<u8>,
    ) -> Result<Arc<InstrumentCore>> {
        if self.model_uid != uid {
            self.map.clear();
            self.model_uid = uid;
        }
        key_buf.clear();
        key_buf.reserve(odd.len() * 4);
        for &(a, sig) in odd {
            let code = ((a as u32) << 1) | u32::from(sig);
            key_buf.extend_from_slice(&code.to_le_bytes());
        }
        if let Some(hit) = self.map.get(key_buf.as_slice()) {
            return Ok(Arc::clone(hit));
        }
        let core = Arc::new(InstrumentCore::build_from_axes(tbl, odd)?);
        if self.cap > 0 {
            if self.map.len() >= self.cap {
                self.map.clear();
            }
            self.map.insert(key_buf.clone(), Arc::clone(&core));
        }
        Ok(core)
    }
}

/// Per-composite open-port instrument: cached structural [`InstrumentCore`] plus affine base offset.
#[derive(Debug, Clone)]
pub struct ShotInstrument {
    pub core: Arc<InstrumentCore>,
    pub base_d: BitMask,
    pub base_s: BitMask,
    pub base_lx: u64,
    pub base_lz: u64,
}

impl ShotInstrument {
    #[inline]
    pub fn is_pauli(&self) -> bool {
        self.core.m == 0
    }

    #[inline]
    pub fn m(&self) -> usize {
        self.core.m
    }

    #[inline]
    pub fn rho(&self) -> usize {
        self.core.rho
    }

    /// Outcome key and post-Pauli (`P^L` of the total Bell flips) of branch `nu`.
    pub fn outcome(&self, nu: &[u64]) -> (OutcomeKey, LPauli) {
        self.core.outcome_with_base(
            self.base_d.clone(),
            self.base_s.clone(),
            self.base_lx,
            self.base_lz,
            nu,
        )
    }

    pub fn g_all(&self, nu: &[u64]) -> Vec<Option<Cx>> {
        self.core.g_all(nu)
    }

    pub fn project_all(&self, v: &[Cx], qubits: &[usize]) -> Vec<Vec<Cx>> {
        self.core.project_all(v, qubits)
    }

    pub fn sample_nu(&self, proj: &[Vec<Cx>], rng: &mut ShotRng) -> Vec<u64> {
        self.core.sample_nu(proj, rng)
    }

    /// Apply branch `nu` to the state (given its projections) and renormalize; returns the outcome.
    pub fn apply_branch(
        &self,
        nu: &[u64],
        proj: &[Vec<Cx>],
        state: &mut [Cx],
        qubits: &[usize],
    ) -> Result<OutcomeKey> {
        let g = self.core.g_all(nu);
        state.fill(Cx::ZERO);
        for (lam, gv) in g.iter().enumerate() {
            if let Some(gc) = gv {
                for (o, &a) in state.iter_mut().zip(proj[lam].iter()) {
                    *o += *gc * a;
                }
            }
        }
        let nrm: f64 = state.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
        if !(nrm > 1e-300) {
            return Err(XtimError::Internal("open-port branch of zero probability sampled".into()));
        }
        let inv = 1.0 / nrm;
        for a in state.iter_mut() {
            *a = *a * inv;
        }
        let (key, post) = self.outcome(nu);
        post.apply(state, qubits);
        Ok(key)
    }
}

/// Reusable per-gadget scratch buffers + structural instrument cache for allocation-free sampling.
#[derive(Debug, Clone)]
pub struct ShotScratch {
    pub composite: Composite,
    pub ids: Vec<usize>,
    pub sort_buf: Vec<usize>,
    pub eta_key: Vec<u8>,
    pub cache: InstrumentCache,
    g_buf: Vec<Option<Cx>>,
    g_lam_cons: Vec<(u64, bool)>,
    g_lam_lin2: Vec<(u32, u64)>,
    nu_buf: Vec<u64>,
    prob_buf: Vec<f64>,
    /// Flat zeroed accumulators for sparse wide (`d > 128 || n_s > 128`) composition.
    d_buf: Vec<u64>,
    s_buf: Vec<u64>,
}

impl ShotScratch {
    pub fn for_model(model: &OpenPortModel) -> Self {
        let wide = model.d > 128 || model.n_s > 128;
        Self {
            composite: model.identity_composite(),
            ids: Vec::with_capacity(16),
            sort_buf: Vec::new(),
            eta_key: Vec::with_capacity(model.num_axes()),
            cache: InstrumentCache::default(),
            g_buf: Vec::new(),
            g_lam_cons: Vec::new(),
            g_lam_lin2: Vec::new(),
            nu_buf: Vec::new(),
            prob_buf: Vec::new(),
            d_buf: if wide { vec![0u64; model.d_words] } else { Vec::new() },
            s_buf: if wide { vec![0u64; model.s_words] } else { Vec::new() },
        }
    }

    pub(crate) fn for_dims(d: usize, n_s: usize) -> Self {
        let wide = d > 128 || n_s > 128;
        Self {
            composite: Composite {
                d: BitMask::ZERO,
                s: BitMask::ZERO,
                lx: 0,
                lz: 0,
                tau: Vec::new(),
                eta: Vec::new(),
            },
            ids: Vec::with_capacity(16),
            sort_buf: Vec::new(),
            eta_key: Vec::with_capacity(64),
            cache: InstrumentCache::default(),
            g_buf: Vec::new(),
            g_lam_cons: Vec::new(),
            g_lam_lin2: Vec::new(),
            nu_buf: Vec::new(),
            prob_buf: Vec::new(),
            d_buf: if wide { vec![0u64; words(d)] } else { Vec::new() },
            s_buf: if wide { vec![0u64; words(n_s)] } else { Vec::new() },
        }
    }
}

/// Small deterministic RNG (SplitMix64 over the crate's mixer) for branch sampling.
#[derive(Debug, Clone)]
pub struct ShotRng {
    state: u64,
}

impl ShotRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: mix(seed ^ 0x6F70_656E_706F_7274),
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.state)
    }

    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[cfg(test)]
mod tests {
    use super::{diagonalize_commuting_paulis, pow_sqrt2, split_z_vec};
    use crate::open_port::algebra::{Cx, LGate, LPauli, LogicalCircuit};

    fn rnd(st: &mut u64) -> u64 {
        *st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
        crate::rng::mix(*st)
    }

    fn shuffle<T>(st: &mut u64, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            v.swap(i, (rnd(st) % (i as u64 + 1)) as usize);
        }
    }

    /// `pack_z_into` and `split_z_into` are exact inverses at every `rho` / `t` word boundary
    /// (including `t = 64` with `rho & 63 == 0` and `!= 0`); `split_z_into` fully overwrites a dirty
    /// `nu_out` and reads a short `z` as zero-padded.
    #[test]
    fn pack_and_split_z_roundtrip_at_word_boundaries() {
        use super::{pack_z_into, split_z_into, wbit, words};
        let mut st = 0x9ac4_e7d1u64;
        for &rho in &[0usize, 1, 63, 64, 65, 127, 128, 129] {
            for &t in &[0usize, 1, 63, 64] {
                let (rw, zw) = (words(rho), words(rho + t));
                for _ in 0..6 {
                    let mut nu: Vec<u64> = (0..rw).map(|_| rnd(&mut st)).collect();
                    if rho == 0 {
                        nu[0] = 0;
                    } else if rho & 63 != 0 {
                        nu[rw - 1] &= (1u64 << (rho & 63)) - 1;
                    }
                    let lam = if t == 0 { 0 } else { rnd(&mut st) & (u64::MAX >> (64 - t)) };
                    let mut z = vec![0u64; zw];
                    pack_z_into(&nu, lam, rho, &mut z);
                    for b in 0..zw * 64 {
                        let want = if b < rho {
                            wbit(&nu, b)
                        } else {
                            b < rho + t && (lam >> (b - rho)) & 1 == 1
                        };
                        assert_eq!(wbit(&z, b), want, "pack rho={rho} t={t} bit {b}");
                    }
                    for len in 0..=zw {
                        let mut nu_out = vec![u64::MAX; rw];
                        let lv = split_z_into(&z[..len], rho, rw, t, &mut nu_out);
                        let mut padded = z[..len].to_vec();
                        padded.resize(zw, 0);
                        for b in 0..rw * 64 {
                            assert_eq!(wbit(&nu_out, b), b < rho && wbit(&padded, b), "rho={rho} t={t} len={len}");
                        }
                        let want_lam = (0..t).fold(0u64, |acc, tt| acc | u64::from(wbit(&padded, rho + tt)) << tt);
                        assert_eq!(lv, want_lam, "rho={rho} t={t} len={len}");
                        if len == zw {
                            assert_eq!((&nu_out, lv), (&nu, lam), "roundtrip rho={rho} t={t}");
                        }
                    }
                }
            }
        }
    }

    /// The Gray-step recurrence of [`super::lam_steps`] equals the direct `<z_r, idx> ^ sign_r` labels
    /// at every basis index, for ports placed reversed / scattered inside larger registers, every
    /// `t in 0..=k` (including `t = k`), and the one-amplitude register (`n_reg = 0`).
    #[test]
    fn lam_steps_match_direct_labels_on_scrambled_registers() {
        use super::lam_steps;
        let mut st = 0x1a35_7e9bu64;
        let mut n_full_t = 0;
        for k in 0..=6usize {
            for extra in 0..=3usize {
                let n_reg = k + extra;
                for trial in 0..4usize {
                    let mut slots: Vec<usize> = (0..n_reg).collect();
                    shuffle(&mut st, &mut slots);
                    let qubits: Vec<usize> = if trial == 0 {
                        (0..k).rev().map(|j| j + extra).collect()
                    } else {
                        slots[..k].to_vec()
                    };
                    let t = if trial == 3 { k } else { (rnd(&mut st) as usize) % (k + 1) };
                    n_full_t += usize::from(t == k && k > 0);
                    let diag_z: Vec<(u64, u32)> = (0..t)
                        .map(|_| (rnd(&mut st) & ((1u64 << k) - 1), (rnd(&mut st) & 1) as u32))
                        .collect();
                    let reg: Vec<u64> = diag_z
                        .iter()
                        .map(|&(zm, _)| (0..k).filter(|&j| (zm >> j) & 1 == 1).fold(0, |m, j| m | 1u64 << qubits[j]))
                        .collect();
                    let (delta, sign_mask) = lam_steps(&diag_z, &qubits, n_reg);
                    let mut lam = sign_mask;
                    for idx in 0..(1usize << n_reg) {
                        let want = (0..t).fold(0usize, |acc, r| {
                            acc | ((((idx as u64 & reg[r]).count_ones() ^ diag_z[r].1) & 1) as usize) << r
                        });
                        assert_eq!(lam, want, "k={k} n_reg={n_reg} t={t} qubits={qubits:?} idx={idx}");
                        lam ^= delta[idx.trailing_ones() as usize];
                    }
                }
            }
        }
        assert!(n_full_t > 10);
    }

    /// [`super::BetaSplit`] (pivot-outer forward elimination) picks the same greedy pivots and unique
    /// nonpivot decompositions as row-by-row `Echelon` reduction (the pre-Round-1 algorithm) on every
    /// path: `(gw, cw) = (1, 1)`, `(2, 1)`, `(2, 2)` (incl. `rho > 64` and full rank 64 / 128) and the
    /// general `gw >= 3` path with `cw = 1, 2, 3, 4`; reps confine pivot bits to high words.
    #[test]
    fn beta_split_matches_echelon_reference_across_word_widths() {
        use super::{wbit, wflip, words, BetaSplit};
        use crate::open_port::algebra::{wxor, wzero, Echelon};
        let mut st = 0xbe7a_5911u64;
        let mut shapes = std::collections::BTreeSet::new();
        for &(gw, rank, m) in &[
            (1usize, 0usize, 6usize),
            (1, 13, 40),
            (1, 64, 64),
            (1, 64, 100),
            (2, 20, 50),
            (2, 64, 64),
            (2, 100, 150),
            (2, 128, 160),
            (3, 30, 50),
            (3, 100, 120),
            (3, 170, 200),
            (4, 200, 260),
        ] {
            let nbits = gw * 64;
            for rep in 0..4usize {
                // Independent basis `e_pos + (random bits above pos)`; rep 1 keeps pivot bits off word 0.
                let lo = if rep == 1 && rank + 64 <= nbits { 64 } else { 0 };
                let mut pos: Vec<usize> = (lo..nbits).collect();
                shuffle(&mut st, &mut pos);
                let mut slots: Vec<usize> = (0..m).collect();
                shuffle(&mut st, &mut slots);
                let mut fresh = vec![false; m];
                for &s in &slots[..rank] {
                    fresh[s] = true;
                }
                let (mut rows, mut next_basis): (Vec<Vec<u64>>, usize) = (Vec::with_capacity(m), 0);
                for &is_fresh in &fresh {
                    let mut v = vec![0u64; gw];
                    if is_fresh {
                        let p = pos[next_basis];
                        next_basis += 1;
                        for b in (p + 1)..nbits {
                            if rnd(&mut st) & 1 == 1 {
                                wflip(&mut v, b);
                            }
                        }
                        wflip(&mut v, p);
                    }
                    for r in &rows {
                        if rnd(&mut st) % [8, 8, 2, 64][rep] == 0 {
                            wxor(&mut v, r);
                        }
                    }
                    rows.push(v);
                }
                // `od` = odd axes; even axes hold garbage that must never be read.
                let mut ax_beta: Vec<u64> = (0..(2 * m + 1) * gw).map(|_| rnd(&mut st)).collect();
                let od: Vec<usize> = (0..m).map(|j| 2 * j + 1).collect();
                for (&a, r) in od.iter().zip(&rows) {
                    ax_beta[a * gw..(a + 1) * gw].copy_from_slice(r);
                }

                let split = BetaSplit::new(&ax_beta, gw, &od);
                shapes.insert((gw.min(3), split.cw));
                let (ow, mut ech) = (words(m), Echelon::default());
                let (mut piv, mut nonpiv, mut cmbs) = (Vec::new(), Vec::new(), Vec::new());
                for &a in &od {
                    let mut v = ax_beta[a * gw..(a + 1) * gw].to_vec();
                    let mut c = vec![0u64; ow];
                    if ech.reduce(&mut v, &mut c) {
                        wflip(&mut c, piv.len());
                        piv.push(a);
                        ech.insert(v, c);
                    } else {
                        nonpiv.push(a);
                        cmbs.push(c);
                    }
                }
                let ctx = format!("gw={gw} rank={rank} m={m} rep={rep}");
                assert_eq!(piv.len(), rank, "{ctx}");
                assert_eq!(split.piv_axes, piv, "{ctx}");
                assert_eq!(split.nonpiv_axes, nonpiv, "{ctx}");
                assert_eq!(split.nonpiv_cmbs.len(), nonpiv.len() * split.cw, "{ctx}");
                for (j, (c, &a)) in cmbs.iter().zip(&nonpiv).enumerate() {
                    let got = &split.nonpiv_cmbs[j * split.cw..(j + 1) * split.cw];
                    for b in 0..split.cw.max(ow) * 64 {
                        let (g, w) = (b < split.cw * 64 && wbit(got, b), b < ow * 64 && wbit(c, b));
                        assert_eq!(g, w, "{ctx} nonpiv {j} bit {b}");
                    }
                    let mut acc = ax_beta[a * gw..(a + 1) * gw].to_vec();
                    for (_, &pa) in piv.iter().enumerate().filter(|&(p, _)| wbit(got, p)) {
                        wxor(&mut acc, &ax_beta[pa * gw..(pa + 1) * gw]);
                    }
                    assert!(wzero(&acc), "{ctx} nonpiv {j}: beta != sum of its pivot betas");
                }
            }
        }
        for s in [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (3, 3), (3, 4)] {
            assert!(shapes.contains(&s), "path {s:?} not exercised: {shapes:?}");
        }
    }

    /// [`super::build_adj`] (const arms `words(nr) = 1..=6` and the runtime-width fallback) equals the
    /// naive pairwise `<m_j, m_j'> mod 2` adjacency with zero diagonal at every `nr` / `rho` word
    /// boundary, with `cw > rw` padding words; the fallback agrees with every const arm bit for bit.
    #[test]
    fn build_adj_matches_pairwise_parity_at_word_boundaries() {
        use super::{build_adj, build_adj_dyn, wbit, words};
        let mut st = 0xad1a_cee5u64;
        let mut arms = std::collections::BTreeSet::new();
        for &nr in &[0usize, 1, 2, 63, 64, 65, 128, 129, 200, 300, 384, 385, 450] {
            for &rho in &[0usize, 1, 63, 64, 65, 128, 129] {
                let (rw, aw) = (words(rho), words(nr));
                let cw = rw + nr % 2;
                let mut cmbs = vec![0u64; nr * cw];
                for j in 0..nr {
                    for p in 0..rho {
                        if rnd(&mut st) % 6 == 0 {
                            cmbs[j * cw + (p >> 6)] |= 1u64 << (p & 63);
                        }
                    }
                }
                let adj = build_adj(&cmbs, cw, rw, rho, nr);
                assert_eq!(adj.len(), nr * aw);
                if rho > 0 && nr > 1 {
                    arms.insert(aw.min(7));
                    let mut dynamic = vec![0u64; nr * aw];
                    build_adj_dyn(&cmbs, cw, rw, rho, nr, &mut dynamic);
                    assert_eq!(adj, dynamic, "nr={nr} rho={rho}: const arm vs runtime width");
                }
                for j in 0..nr {
                    let row = &adj[j * aw..(j + 1) * aw];
                    for j2 in 0..nr {
                        let par = cmbs[j * cw..(j + 1) * cw]
                            .iter()
                            .zip(&cmbs[j2 * cw..(j2 + 1) * cw])
                            .fold(0, |acc, (a, b)| acc ^ (a & b).count_ones())
                            & 1;
                        assert_eq!(wbit(row, j2), j != j2 && par == 1, "nr={nr} rho={rho} ({j}, {j2})");
                    }
                }
            }
        }
        assert_eq!(arms.len(), 7, "every const arm and the fallback: {arms:?}");
    }

    /// [`super::PivotFold`] multiplies in every pivot action except the exact `+I` (so `-I`, `+iI` and
    /// `-iI` pivots are never skipped) in ascending order, and counts `|cmb|` / `sigma` hits exactly.
    #[test]
    fn pivot_fold_skips_only_exact_identity_pivots() {
        use super::{wbit, wflip, words, PivotFold};
        let scalar = |phase: u8| LPauli { x: 0, z: 0, phase };
        for ph in 1u8..4 {
            let f = PivotFold::new([(scalar(ph), ph == 2)].into_iter(), 1);
            assert_eq!(f.fold(LPauli::IDENTITY, &[1]), (scalar(ph), 1, u32::from(ph == 2)));
            assert_eq!(f.fold(LPauli::IDENTITY, &[0]), (LPauli::IDENTITY, 0, 0));
        }
        let mut st = 0xf01d_ab1eu64;
        for &rho in &[1usize, 2, 63, 64, 65, 130] {
            let rw = words(rho);
            for _ in 0..10 {
                let piv: Vec<(LPauli, bool)> = (0..rho)
                    .map(|_| {
                        let r = rnd(&mut st);
                        let w = if r & 1 == 0 {
                            scalar(((r >> 1) & 3) as u8)
                        } else {
                            LPauli { x: (r >> 3) & 7, z: (r >> 6) & 7, phase: ((r >> 9) & 3) as u8 }
                        };
                        (w, (r >> 11) & 1 == 1)
                    })
                    .collect();
                let f = PivotFold::new(piv.iter().copied(), rw);
                for (p, (w, _)) in piv.iter().enumerate() {
                    assert_eq!(wbit(&f.nontriv, p), *w != LPauli::IDENTITY, "rho={rho} pivot {p}");
                }
                for _ in 0..8 {
                    let mut cmb = vec![0u64; rw];
                    for p in 0..rho {
                        if rnd(&mut st) & 1 == 1 {
                            wflip(&mut cmb, p);
                        }
                    }
                    let r = rnd(&mut st);
                    let g0 = LPauli { x: r & 7, z: (r >> 3) & 7, phase: ((r >> 6) & 3) as u8 };
                    let (mut want, mut n_piv, mut n_sig) = (g0, 0u32, 0u32);
                    for p in (0..rho).filter(|&p| wbit(&cmb, p)) {
                        want = want.mul(&piv[p].0);
                        n_piv += 1;
                        n_sig += u32::from(piv[p].1);
                    }
                    assert_eq!(f.fold(g0, &cmb), (want, n_piv, n_sig), "rho={rho}");
                }
            }
        }
    }

    /// [`super::ConsRref`] (register paths for `words(rho) = 1, 2`, general path for `>= 3`) matches
    /// the reference row-by-row RREF bit for bit (rows, `lam`, `rhs`, pivots), keeps each pivot unique
    /// to its row, and rejects `lam`-only / contradictory remainders exactly when the reference does.
    #[test]
    fn cons_rref_matches_reference_on_every_width() {
        use super::{wbit, wflip, words, ConsRref};
        use crate::open_port::algebra::{wxor, wzero};
        type Rows = Vec<(Vec<u64>, u64, bool)>;
        fn reference(rows: &[(Vec<u64>, bool)], rho: usize, t: usize) -> Option<(Rows, Vec<usize>)> {
            let (mut cons, mut piv): (Rows, Vec<usize>) = (Vec::new(), Vec::new());
            for (row, rhs) in rows {
                let (mut nv, mut lv) = split_z_vec(row, rho, t);
                let mut rhs = *rhs;
                for (i, (cn, cl, cr)) in cons.iter().enumerate() {
                    if wbit(&nv, piv[i]) {
                        wxor(&mut nv, cn);
                        lv ^= cl;
                        rhs ^= cr;
                    }
                }
                if wzero(&nv) {
                    if lv != 0 || rhs {
                        return None;
                    }
                    continue;
                }
                let p = (0..rho).find(|&p| wbit(&nv, p)).unwrap();
                for (cn, cl, cr) in cons.iter_mut() {
                    if wbit(cn, p) {
                        wxor(cn, &nv);
                        *cl ^= lv;
                        *cr ^= rhs;
                    }
                }
                cons.push((nv, lv, rhs));
                piv.push(p);
            }
            Some((cons, piv))
        }
        let mut st = 0xc05e_7711u64;
        let (mut n_ok, mut n_err, mut widths) = (0, 0, std::collections::BTreeSet::new());
        for &rho in &[0usize, 1, 63, 64, 65, 127, 128, 129, 200] {
            for &t in &[0usize, 1, 5, 64] {
                let (nz, zw, rw) = (rho + t, words(rho + t), words(rho));
                widths.insert(rw.min(3));
                let rand_row = |st: &mut u64, lo: usize, hi: usize| {
                    let mut v = vec![0u64; zw];
                    for b in lo..hi {
                        if rnd(st) % 3 == 0 {
                            wflip(&mut v, b);
                        }
                    }
                    v
                };
                for rep in 0..6usize {
                    let mut rows: Vec<(Vec<u64>, bool)> = Vec::new();
                    for i in 0..1 + (rnd(&mut st) as usize) % (rho.min(12) + 1) {
                        // `nu` confined to the high word on some rows (the `rw == 2` high-pivot path).
                        let mut r = rand_row(&mut st, if i % 3 == 2 && rho > 64 { 64 } else { 0 }, rho);
                        wxor(&mut r, &rand_row(&mut st, rho, nz));
                        rows.push((r, rnd(&mut st) & 1 == 1));
                    }
                    for _ in 0..3 {
                        // Consistent dependent rows: reduce to zero and are dropped.
                        let (mut r, mut rhs) = (vec![0u64; zw], false);
                        for (rr, rh) in &rows {
                            if rnd(&mut st) & 1 == 1 {
                                wxor(&mut r, rr);
                                rhs ^= rh;
                            }
                        }
                        rows.push((r, rhs));
                    }
                    if rep == 3 {
                        let (r, rhs) = rows[0].clone();
                        rows.push((r, !rhs));
                    } else if rep == 4 && t > 0 {
                        rows.push((rand_row(&mut st, rho, nz), rnd(&mut st) & 1 == 1));
                    }
                    shuffle(&mut st, &mut rows);
                    let cons_z: Vec<u64> = rows.iter().flat_map(|(r, _)| r.iter().copied()).collect();
                    let cons_rhs: Vec<bool> = rows.iter().map(|r| r.1).collect();
                    let ctx = format!("rho={rho} t={t} rep={rep}");
                    match (ConsRref::new(&cons_z, &cons_rhs, zw, rho, t), reference(&rows, rho, t)) {
                        (Err(_), None) => n_err += 1,
                        (Ok(c), Some((want, want_piv))) => {
                            n_ok += 1;
                            assert_eq!(c.piv, want_piv, "{ctx}");
                            assert_eq!((c.nu.len(), c.lam.len(), c.rhs.len()), (want.len() * rw, want.len(), want.len()));
                            for (i, (cn, cl, cr)) in want.iter().enumerate() {
                                let row = &c.nu[i * rw..(i + 1) * rw];
                                assert_eq!((row, c.lam[i], c.rhs[i]), (&cn[..], *cl, *cr), "{ctx} row {i}");
                                for (i2, &p) in c.piv.iter().enumerate() {
                                    assert_eq!(wbit(row, p), i == i2, "{ctx}: pivot {p} not unique to row {i2}");
                                }
                            }
                        }
                        (got, want) => panic!("{ctx}: ok = {} but reference ok = {}", got.is_ok(), want.is_some()),
                    }
                }
            }
        }
        assert!(widths.len() == 3 && n_ok > 50 && n_err > 10, "{widths:?} ok={n_ok} err={n_err}");
    }

    /// `outcome_with_base` (inline `<= 128`-bit and wide accumulators) equals a per-pivot `BitMask` XOR
    /// reference with canonical (`Eq`-comparable) results, ignoring `nu` bits `>= rho` and extra words
    /// and reading short / empty `nu` as zero-padded, for widths straddling the inline / wide split.
    #[test]
    fn outcome_with_base_matches_reference_inline_and_wide() {
        use super::{wbit, words, BitMask, InstrumentCore};
        let mut st = 0x0c70_e55au64;
        let rand_words = |st: &mut u64, n: usize| -> Vec<u64> {
            (0..n).map(|_| if rnd(st) & 3 == 0 { 0 } else { rnd(st) }).collect()
        };
        let (mut n_inline, mut n_wide) = (0, 0);
        for &rho in &[0usize, 1, 63, 64, 65, 130] {
            let rw = words(rho);
            for pdw in 0..=3usize {
                for psw in 0..=3usize {
                    let core = InstrumentCore {
                        m: rho,
                        rho,
                        rw,
                        piv_d_words: pdw,
                        piv_s_words: psw,
                        piv_d_flat: rand_words(&mut st, rho * pdw),
                        piv_s_flat: rand_words(&mut st, rho * psw),
                        piv_lx: rand_words(&mut st, rho),
                        piv_lz: rand_words(&mut st, rho),
                        gens: Vec::new(),
                        diag_fwd: LogicalCircuit::identity(),
                        diag_inv: LogicalCircuit::identity(),
                        diag_z: Vec::new(),
                        sup_a: 0,
                        phase_b0: 0,
                        phase_lin4_nu: vec![0u64; rw],
                        phase_lin4_lam: 0,
                        phase_lin2_nu: Vec::new(),
                        phase_lin2_lam: Vec::new(),
                        phase_lin2_delta: Vec::new(),
                        phase_quad4_u_nu: Vec::new(),
                        phase_quad4_u_lam: Vec::new(),
                        phase_quad4_v_nu: Vec::new(),
                        phase_quad4_v_lam: Vec::new(),
                        cons_nu: Vec::new(),
                        cons_lam: Vec::new(),
                        cons_rhs: Vec::new(),
                        cons_piv: Vec::new(),
                        free_pivs: Vec::new(),
                        state_independent: true,
                    };
                    for trial in 0..8usize {
                        let base_d = BitMask::from_words(&rand_words(&mut st, trial % 4));
                        let base_s = BitMask::from_words(&rand_words(&mut st, (trial / 2) % 4));
                        let (blx, blz) = (rnd(&mut st), rnd(&mut st));
                        // Full width (stray bits >= rho), extra trailing words, short, empty.
                        let nu_len = [rw, rw + 2, rw - 1, 0][trial % 4];
                        let nu: Vec<u64> = (0..nu_len).map(|_| rnd(&mut st)).collect();
                        if rho > 0 && !nu.is_empty() {
                            let inline = base_d.as_words().len().max(pdw) <= 2 && base_s.as_words().len().max(psw) <= 2;
                            n_inline += usize::from(inline);
                            n_wide += usize::from(!inline);
                        }
                        let (key, post) = core.outcome_with_base(base_d.clone(), base_s.clone(), blx, blz, &nu);
                        let (mut d, mut s, mut lx, mut lz) = (base_d, base_s, blx, blz);
                        for p in (0..rho).filter(|&p| (p >> 6) < nu.len() && wbit(&nu, p)) {
                            d ^= &BitMask::from_words(&core.piv_d_flat[p * pdw..(p + 1) * pdw]);
                            s ^= &BitMask::from_words(&core.piv_s_flat[p * psw..(p + 1) * psw]);
                            lx ^= core.piv_lx[p];
                            lz ^= core.piv_lz[p];
                        }
                        let ctx = format!("rho={rho} pdw={pdw} psw={psw} trial={trial}");
                        assert_eq!((key.detectors, key.syndrome), (d, s), "{ctx}");
                        assert_eq!(post, LPauli::from_bell_flips(lx, lz), "{ctx}");
                    }
                }
            }
        }
        assert!(n_inline > 20 && n_wide > 20, "inline {n_inline} wide {n_wide}");
    }

    #[test]
    fn diagonalize_commuting_paulis_and_split_z_exact() {
        // Test split_z_vec at boundary rho values (0, 1, 63, 64, 65, 128, 129) and t in {0, .., 24}.
        for &(rho, t) in &[
            (0usize, 4usize),
            (0, 0),
            (0, 64),
            (1, 5),
            (1, 64),
            (63, 4),
            (63, 64),
            (64, 9),
            (64, 0),
            (64, 64),
            (65, 7),
            (128, 3),
            (129, 24),
            (5, 24),
        ] {
            let mut z = vec![0u64; super::words(rho + t)];
            for b in 0..(rho + t) {
                if (b * 7 + 3) % 3 == 0 {
                    super::wflip(&mut z, b);
                }
            }
            let (nv, lv) = split_z_vec(&z, rho, t);
            for b in 0..rho {
                assert_eq!(super::wbit(&nv, b), super::wbit(&z, b), "rho={rho} bit {b}");
            }
            for b in rho..(nv.len() * 64) {
                assert!(!super::wbit(&nv, b), "rho={rho} stray high bit {b}");
            }
            for tt in 0..t {
                assert_eq!(((lv >> tt) & 1) == 1, super::wbit(&z, rho + tt), "rho={rho} lam {tt}");
            }
        }

        // Generate random commuting Hermitian Pauli sets via random Clifford conjugation of +/-Z_r.
        let mut st = 0xd1a9_c11fu64;
        let mut next = || {
            st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
            crate::rng::mix(st)
        };
        // `t = 0` and already pure-Z (signed) generators need no Clifford at all.
        let (f0, i0, z0) = diagonalize_commuting_paulis(&[]);
        assert!(f0.gates.is_empty() && i0.gates.is_empty() && z0.is_empty());
        let pz = [LPauli::hermitian(0, 0b011).signed(true), LPauli::hermitian(0, 0b100)];
        let (fz, iz, zz) = diagonalize_commuting_paulis(&pz);
        assert!(fz.gates.is_empty() && iz.gates.is_empty());
        assert_eq!(zz, vec![(0b011, 1), (0b100, 0)]);

        for k in 1..=6usize {
            for trial in 0..20 {
                // Odd trials: reversed, non-contiguous ports inside a larger `k + 2` qubit register.
                let n_reg = if trial % 2 == 0 { k } else { k + 2 };
                let qs: Vec<usize> = (0..k).map(|j| if trial % 2 == 0 { j } else { k + 1 - j }).collect();
                let t = (trial % (k + 1)).max(1);
                let mut gens: Vec<LPauli> = (0..t)
                    .map(|r| LPauli::hermitian(0, 1u64 << r).signed((next() & 1) == 1))
                    .collect();
                let mut gates = Vec::new();
                for _ in 0..(4 * k) {
                    let g = match next() % 4 {
                        0 => LGate::H,
                        1 => LGate::S,
                        2 => LGate::SDag,
                        _ if k >= 2 => LGate::CX,
                        _ => LGate::H,
                    };
                    let a = (next() as usize) % k;
                    let mut b = (next() as usize) % k;
                    if g == LGate::CX && b == a {
                        b = (a + 1) % k;
                    }
                    let q = [a, b, 0];
                    for p in &mut gens {
                        *p = p.conj_clifford(g, &q).unwrap();
                    }
                    gates.push((g, q));
                }
                let _ = gates;
                let (fwd, inv, diag_z) = diagonalize_commuting_paulis(&gens);
                assert_eq!(diag_z.len(), t);
                // Check U H_r U^dag == (-1)^{sign_r} Z(mask_r) algebraically.
                for (r, &h) in gens.iter().enumerate() {
                    let mut cur = h;
                    for &(g, q) in &fwd.gates {
                        cur = cur.conj_clifford(g, &q).unwrap();
                    }
                    assert_eq!(cur.x, 0);
                    assert_eq!(cur.z, diag_z[r].0);
                    assert_eq!(((cur.phase >> 1) & 1) as u32, diag_z[r].1);
                }
                // Check U^dag * diag(g_lam) * U == sum_lam g_lam Pi_lam on a random statevector.
                let slen = 1usize << n_reg;
                let reg_z: Vec<u64> = diag_z
                    .iter()
                    .map(|&(zm, _)| (0..k).filter(|&j| (zm >> j) & 1 == 1).fold(0u64, |m, j| m | (1u64 << qs[j])))
                    .collect();
                let v0: Vec<Cx> = (0..slen)
                    .map(|_| Cx::new(((next() >> 11) as f64) * 1e-16 - 0.5, ((next() >> 11) as f64) * 1e-16 - 0.5))
                    .collect();
                let g_vals: Vec<Cx> = (0..(1usize << t))
                    .map(|i| Cx::omega_pow((i as u8 * 3 + 1) & 7))
                    .collect();
                // Direct projector expansion:
                let mut proj = vec![Cx::ZERO; slen << t];
                proj[..slen].copy_from_slice(&v0);
                for (ti, h) in gens.iter().enumerate() {
                    let half = 1usize << ti;
                    for lam in 0..half {
                        let s = lam * slen;
                        let d = (lam | half) * slen;
                        proj.copy_within(s..s + slen, d);
                        h.apply(&mut proj[d..d + slen], &qs);
                        let (l, r) = proj.split_at_mut(d);
                        for (a, b) in l[s..s + slen].iter_mut().zip(&mut r[..slen]) {
                            let (av, bv) = (*a, *b);
                            *a = (av + bv) * 0.5;
                            *b = (av - bv) * 0.5;
                        }
                    }
                }
                let mut want = vec![Cx::ZERO; slen];
                for (lam, &gv) in g_vals.iter().enumerate() {
                    for (o, &a) in want.iter_mut().zip(&proj[lam * slen..(lam + 1) * slen]) {
                        *o += gv * a;
                    }
                }
                // Diagonalizer path:
                let mut got = v0.clone();
                fwd.apply(&mut got, &qs);
                for (idx, a) in got.iter_mut().enumerate() {
                    let mut lam = 0usize;
                    for r in 0..t {
                        let bit = (((idx as u64) & reg_z[r]).count_ones() ^ diag_z[r].1) & 1;
                        lam |= (bit as usize) << r;
                    }
                    *a = g_vals[lam] * *a;
                }
                inv.apply(&mut got, &qs);
                let max_err = got.iter().zip(&want).map(|(a, b)| (*a - *b).abs()).fold(0.0f64, f64::max);
                assert!(max_err < 1e-11, "k={k} t={t} trial={trial}: max_err={max_err:e}");
                // Also verify U^dag U == I.
                let mut rt = v0.clone();
                fwd.apply(&mut rt, &qs);
                inv.apply(&mut rt, &qs);
                let rt_err = rt.iter().zip(&v0).map(|(a, b)| (*a - *b).abs()).fold(0.0f64, f64::max);
                assert!(rt_err < 1e-12);
                let _ = LogicalCircuit::identity();
            }
        }
    }

    /// `g_all_into`'s `nu`-folding (lin4 split, `delta == 6 -> 2`, upper-triangular `q_lam` with the
    /// `u & v` diagonal, `cl == 0` and contradictory `lam` constraints, short `nu` slices) equals direct
    /// evaluation of the full mod-8 phase polynomial over `z = (nu, lam)` at `rho` word boundaries;
    /// `g_all_into_scratch` with dirty scratch carried across every core and `nu` agrees exactly.
    #[test]
    fn g_all_into_matches_direct_phase_polynomial() {
        use super::{wbit, wflip, words, wparity_and, InstrumentCore};
        // Deliberately dirty scratch, carried across every core / `nu` below.
        let mut lam_cons = vec![(u64::MAX, true); 3];
        let mut lam_lin2 = vec![(1u32, u64::MAX); 5];
        let mut out_s = vec![None; 7];
        fn rvec(st: &mut u64, nbits: usize, lo: usize, hi: usize) -> Vec<u64> {
            let mut v = vec![0u64; words(nbits)];
            for b in lo..hi {
                if rnd(st) & 1 == 1 {
                    wflip(&mut v, b);
                }
            }
            v
        }
        let mut st = 0x7c1e_55a3u64;
        let (mut n_none_all, mut n_some) = (0, 0);
        for &rho in &[0usize, 1, 63, 64, 65, 128, 129] {
            for &t in &[0usize, 1, 2, 5, 8] {
                for trial in 0..6usize {
                    let nz = rho + t;
                    let full = |st: &mut u64| rvec(st, nz, 0, nz);
                    let lin4 = full(&mut st);
                    let mut lin2: Vec<(Vec<u64>, u8)> = Vec::new();
                    for i in 0..6 {
                        // Pure-nu, pure-lam and mixed rows; both weights.
                        let (lo, hi) = [(0, rho), (rho, nz), (0, nz)][i % 3];
                        lin2.push((rvec(&mut st, nz, lo, hi), if rnd(&mut st) & 1 == 1 { 2 } else { 6 }));
                    }
                    let mut quad4: Vec<(Vec<u64>, Vec<u64>)> = Vec::new();
                    for i in 0..5 {
                        let u = full(&mut st);
                        let mut v = full(&mut st);
                        if i % 2 == 0 {
                            // Force shared lam bits (the `a == b` diagonal).
                            for tt in 0..t {
                                if wbit(&u, rho + tt) && !wbit(&v, rho + tt) {
                                    wflip(&mut v, rho + tt);
                                }
                            }
                        }
                        quad4.push((u, v));
                    }
                    let mut cons: Vec<(Vec<u64>, bool)> = Vec::new();
                    for _ in 0..(trial % 3) {
                        cons.push((full(&mut st), rnd(&mut st) & 1 == 1));
                    }
                    if trial == 3 && rho > 0 {
                        // `cl == 0`: a pure-nu constraint, satisfied by half of the nu draws.
                        cons.push((rvec(&mut st, nz, 0, rho), rnd(&mut st) & 1 == 1));
                    }
                    if trial == 4 && t > 0 {
                        // Contradictory pure-lam pair: every amplitude vanishes.
                        let r = rvec(&mut st, nz, rho, nz);
                        cons.push((r.clone(), false));
                        cons.push((r, true));
                    }
                    let (b0, sup_a, m) = ((rnd(&mut st) & 7) as u8, (rnd(&mut st) % 9) as u32, 1 + trial);
                    let rw = words(rho);
                    let split = |v: &[u64]| split_z_vec(v, rho, t);
                    let (lin4_nu, lin4_lam) = split(&lin4);
                    let mut phase_lin2_nu = Vec::new();
                    let mut phase_lin2_lam = Vec::new();
                    let mut phase_lin2_delta = Vec::new();
                    for (v, dl) in &lin2 {
                        let (nv, lv) = split(v);
                        phase_lin2_nu.extend_from_slice(&nv);
                        phase_lin2_lam.push(lv);
                        phase_lin2_delta.push(*dl);
                    }
                    let mut phase_quad4_u_nu = Vec::new();
                    let mut phase_quad4_u_lam = Vec::new();
                    let mut phase_quad4_v_nu = Vec::new();
                    let mut phase_quad4_v_lam = Vec::new();
                    for (u, v) in &quad4 {
                        let (un, ul) = split(u);
                        let (vn, vl) = split(v);
                        phase_quad4_u_nu.extend_from_slice(&un);
                        phase_quad4_u_lam.push(ul);
                        phase_quad4_v_nu.extend_from_slice(&vn);
                        phase_quad4_v_lam.push(vl);
                    }
                    let mut cons_nu = Vec::new();
                    let mut cons_lam = Vec::new();
                    let mut cons_rhs = Vec::new();
                    for (r, rhs) in &cons {
                        let (cn, cl) = split(r);
                        cons_nu.extend_from_slice(&cn);
                        cons_lam.push(cl);
                        cons_rhs.push(*rhs);
                    }
                    let core = InstrumentCore {
                        m,
                        rho,
                        rw,
                        piv_d_words: 0,
                        piv_s_words: 0,
                        piv_d_flat: Vec::new(),
                        piv_s_flat: Vec::new(),
                        piv_lx: Vec::new(),
                        piv_lz: Vec::new(),
                        gens: vec![LPauli::IDENTITY; t],
                        diag_fwd: LogicalCircuit::identity(),
                        diag_inv: LogicalCircuit::identity(),
                        diag_z: Vec::new(),
                        sup_a,
                        phase_b0: b0,
                        phase_lin4_nu: lin4_nu,
                        phase_lin4_lam: lin4_lam,
                        phase_lin2_nu,
                        phase_lin2_lam,
                        phase_lin2_delta,
                        phase_quad4_u_nu,
                        phase_quad4_u_lam,
                        phase_quad4_v_nu,
                        phase_quad4_v_lam,
                        cons_nu,
                        cons_lam,
                        cons_rhs,
                        cons_piv: Vec::new(),
                        free_pivs: Vec::new(),
                        state_independent: false,
                    };
                    let scale = super::pow_sqrt2(sup_a as i32 - m as i32);
                    let mut out = Vec::new();
                    for nu_i in 0..4 {
                        let nu = if nu_i == 0 { vec![0u64; words(rho)] } else { rvec(&mut st, rho, 0, rho) };
                        core.g_all_into(&nu, &mut out);
                        assert_eq!(out.len(), 1 << t);
                        core.g_all_into_scratch(&nu, &mut out_s, &mut lam_cons, &mut lam_lin2);
                        assert_eq!(out_s, out, "rho {rho} t {t} trial {trial}: reused scratch");
                        for (lam, got) in out.iter().enumerate() {
                            let mut z = vec![0u64; words(nz)];
                            for p in (0..rho).filter(|&p| wbit(&nu, p)) {
                                wflip(&mut z, p);
                            }
                            for tt in (0..t).filter(|&tt| (lam >> tt) & 1 == 1) {
                                wflip(&mut z, rho + tt);
                            }
                            let want = cons.iter().all(|(r, rhs)| wparity_and(r, &z) == *rhs).then(|| {
                                let mut b = b0 as u32 + 4 * wparity_and(&lin4, &z) as u32;
                                b += lin2.iter().map(|(v, dl)| *dl as u32 * wparity_and(v, &z) as u32).sum::<u32>();
                                b += 4 * quad4.iter().filter(|(u, v)| wparity_and(u, &z) && wparity_and(v, &z)).count() as u32;
                                Cx::omega_pow((b & 7) as u8).scale(scale)
                            });
                            assert_eq!(*got, want, "rho {rho} t {t} trial {trial} nu {nu_i} lam {lam}");
                        }
                        n_none_all += usize::from(out.iter().all(Option::is_none));
                        n_some += out.iter().filter(|g| g.is_some()).count();
                        if nu_i == 0 {
                            // An empty / short `nu` slice reads as `nu = 0`.
                            let mut short = Vec::new();
                            core.g_all_into(&[], &mut short);
                            assert_eq!(short, out, "rho {rho} t {t}: empty nu slice");
                        }
                    }
                }
            }
        }
        assert!(n_none_all > 0 && n_some > 0);
    }

    #[test]
    fn pow_sqrt2_matches_powf_across_the_exponent_range() {
        for e in -2200..=2200i32 {
            let (got, want) = (pow_sqrt2(e), 2f64.powf(e as f64 * 0.5));
            if e % 2 == 0 || !(-2044..=2047).contains(&e) {
                // Exact powers of two, and the subnormal / zero / infinite `powf` fallback.
                assert_eq!(got.to_bits(), want.to_bits(), "2^({e}/2)");
            } else {
                // Correctly rounded sqrt(2) times an exact power of two: within 1 ulp of `powf`.
                assert!(got.is_normal() && got.to_bits().abs_diff(want.to_bits()) <= 1, "2^({e}/2): {got:e} vs {want:e}");
            }
            if (-2044..=2045).contains(&e) {
                assert_eq!(pow_sqrt2(e + 2), 2.0 * got, "exact doubling at {e}");
            }
        }
        assert_eq!((pow_sqrt2(-1), pow_sqrt2(1)), (std::f64::consts::FRAC_1_SQRT_2, std::f64::consts::SQRT_2));
        assert!(pow_sqrt2(2047).is_finite() && pow_sqrt2(2048).is_infinite());
        assert!(pow_sqrt2(-2148) == f64::from_bits(1) && pow_sqrt2(-2151) == 0.0);
    }
}
