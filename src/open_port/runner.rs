//! Sequential open-port composition: live `2^n` logical statevector, dedicated geometric-skip
//! Bernoulli line streaming, arbitrary-width Pauli-frame carry across `pauli_frame` seams, and
//! decoder hook.

use std::collections::BTreeMap;

use crate::error::{Result, XtimError};
use crate::rng::{block_pos, fast_geom_skip_raw, geom_thresholds, next_word, TAG_NOISE};

use super::algebra::{apply_gate, BitMask, Cx, LGate, LPauli, LogicalCircuit};
use super::format::{Contract, XdemFile2};
use super::instrument::{OpenPortModel, OutcomeKey, ShotRng, ShotScratch};

/// Measurement basis for logical measurements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    X,
    Y,
    Z,
}

/// Live logical statevector on `n` qubits (qubit `q` = bit `q` of the amplitude index).
#[derive(Debug, Clone, PartialEq)]
pub struct LogicalState {
    pub n: usize,
    pub amps: Vec<Cx>,
}

impl LogicalState {
    pub fn zero(n: usize) -> Self {
        let mut amps = vec![Cx::ZERO; 1usize << n];
        amps[0] = Cx::ONE;
        Self { n, amps }
    }

    pub fn from_amps(amps: Vec<Cx>) -> Result<Self> {
        let n = amps.len().trailing_zeros() as usize;
        if amps.len() != 1usize << n {
            return Err(XtimError::InvalidArg("state length must be a power of two".into()));
        }
        Ok(Self { n, amps })
    }

    pub fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(|a| a.norm_sqr()).sum()
    }

    pub fn apply_circuit(&mut self, c: &LogicalCircuit, qubits: &[usize]) {
        c.apply(&mut self.amps, qubits);
    }

    pub fn apply_pauli(&mut self, p: &LPauli, qubits: &[usize]) {
        p.apply(&mut self.amps, qubits);
    }

    /// Probability of outcome `1` (eigenvalue `-1`) when measuring `basis` on qubit `q`.
    pub fn prob_one(&self, q: usize, basis: Basis) -> f64 {
        let mut tmp = self.clone();
        tmp.rotate_to_z(q, basis);
        let bit = 1usize << q;
        tmp.amps
            .iter()
            .enumerate()
            .filter(|(i, _)| i & bit != 0)
            .map(|(_, a)| a.norm_sqr())
            .sum::<f64>()
            / tmp.norm_sqr()
    }

    fn rotate_to_z(&mut self, q: usize, basis: Basis) {
        let p = [q, 0, 0];
        match basis {
            Basis::Z => {}
            Basis::X => apply_gate(&mut self.amps, LGate::H, &p),
            Basis::Y => {
                apply_gate(&mut self.amps, LGate::SDag, &p);
                apply_gate(&mut self.amps, LGate::H, &p);
            }
        }
    }

    fn rotate_from_z(&mut self, q: usize, basis: Basis) {
        let p = [q, 0, 0];
        match basis {
            Basis::Z => {}
            Basis::X => apply_gate(&mut self.amps, LGate::H, &p),
            Basis::Y => {
                apply_gate(&mut self.amps, LGate::H, &p);
                apply_gate(&mut self.amps, LGate::S, &p);
            }
        }
    }

    /// Projective measurement (`true` = `-1` eigenvalue) and renormalization.
    pub fn measure(&mut self, q: usize, basis: Basis, rng: &mut ShotRng) -> bool {
        let p1 = self.prob_one(q, basis);
        let out = rng.next_f64() < p1;
        self.project(q, basis, out);
        out
    }

    /// Project onto the given outcome and renormalize (returns its prior probability).
    pub fn project(&mut self, q: usize, basis: Basis, one: bool) -> f64 {
        self.rotate_to_z(q, basis);
        let bit = 1usize << q;
        let mut nrm = 0.0;
        for (i, a) in self.amps.iter_mut().enumerate() {
            if ((i & bit) != 0) != one {
                *a = Cx::ZERO;
            } else {
                nrm += a.norm_sqr();
            }
        }
        if nrm > 0.0 {
            let inv = 1.0 / nrm.sqrt();
            for a in &mut self.amps {
                *a = *a * inv;
            }
        }
        self.rotate_from_z(q, basis);
        nrm
    }

    /// Reset qubit `q` to `|0>`.
    pub fn reset(&mut self, q: usize, rng: &mut ShotRng) {
        if self.measure(q, Basis::Z, rng) {
            apply_gate(&mut self.amps, LGate::X, &[q, 0, 0]);
        }
    }

    /// `|<other|self>|^2`.
    pub fn fidelity(&self, other: &[Cx]) -> f64 {
        let mut ip = Cx::ZERO;
        for (a, b) in self.amps.iter().zip(other.iter()) {
            ip += b.conj() * *a;
        }
        ip.norm_sqr()
    }
}

// ============================================================================
// Dedicated geometric-skip Bernoulli line sampler (zero XdemSampler overhead)
// ============================================================================

const BATCH_SHIFT: usize = 10;
const BATCH_SHOTS: usize = 1 << BATCH_SHIFT; // 1024
const BATCH_MASK: usize = BATCH_SHOTS - 1;
const TWO_M53: f64 = f64::from_bits(0x3CA0_0000_0000_0000);

struct SparseGroup {
    lines: Vec<usize>,
    s_total: u64,
    lp: f64,
    inv_lp: f64,
    w_skip: u64,
    w_zero: u64,
}

/// Batched independent Bernoulli sampler over an `xdem 2` file's error lines (`n_in..nl`), emitting
/// strictly ascending, duplicate-free core line ids per shot with zero steady-state heap allocations.
pub struct LineSampler {
    sparse: Vec<SparseGroup>,
    dense: Vec<(f64, usize)>,
    always: Vec<usize>,
    empty: bool,
    seed: u64,
    block: u64,
    pos: usize,
    counts: Vec<u32>,
    pairs: Vec<u64>,
    off: Vec<u32>,
    ids: Vec<usize>,
}

impl LineSampler {
    pub fn new(file: &XdemFile2, seed: u64) -> Result<Self> {
        Self::from_probs(&file.core.p, file.n_in, seed)
    }

    /// Build a geometric-skip line sampler over `probs[skip..]`, emitting core line ids in `skip..probs.len()`.
    pub fn from_probs(probs: &[f64], skip: usize, seed: u64) -> Result<Self> {
        let mut groups: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        let mut dense = Vec::new();
        let mut always = Vec::new();
        for (idx, &p) in probs.iter().enumerate().skip(skip) {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(XtimError::InvalidArg(format!(
                    "open port: invalid error probability {p} on line {idx}"
                )));
            }
            if p == 0.0 {
                continue;
            }
            if p == 1.0 {
                always.push(idx);
            } else if p < 0.25 {
                groups.entry(p.to_bits()).or_default().push(idx);
            } else {
                dense.push((p, idx));
            }
        }
        let mut sparse = Vec::with_capacity(groups.len());
        for (bits, lines) in groups {
            let p = f64::from_bits(bits);
            let lp = (-p).ln_1p();
            let inv_lp = 1.0 / lp;
            if !inv_lp.is_finite() {
                // p < ~2^-1024 (`1 / lp` overflows): a rate below any 53-bit uniform's resolution, so
                // the lines never fire (a coin `u < p` would fire them at 2^-53 per shot instead).
                continue;
            }
            let s_total = (lines.len() as u64) * (BATCH_SHOTS as u64);
            let (w_skip, w_zero) = geom_thresholds(p, lp, s_total);
            sparse.push(SparseGroup {
                lines,
                s_total,
                lp,
                inv_lp,
                w_skip,
                w_zero,
            });
        }
        let empty = sparse.is_empty() && dense.is_empty() && always.is_empty();
        Ok(Self {
            sparse,
            dense,
            always,
            empty,
            seed,
            block: 0,
            pos: BATCH_SHOTS,
            counts: if empty { Vec::new() } else { vec![0u32; BATCH_SHOTS] },
            pairs: Vec::new(),
            off: if empty { Vec::new() } else { vec![0u32; BATCH_SHOTS + 1] },
            ids: Vec::new(),
        })
    }

    #[inline(never)]
    fn refill(&mut self) {
        let mut rng = block_pos(self.seed, TAG_NOISE, self.block);
        self.block += 1;
        self.counts.fill(0);
        self.pairs.clear();

        if !self.always.is_empty() {
            let na = self.always.len() as u32;
            for c in &mut self.counts {
                *c += na;
            }
            for s in 0..BATCH_SHOTS {
                let sh = (s as u64) << 32;
                for &line in &self.always {
                    self.pairs.push(sh | (line as u64));
                }
            }
        }

        for &(p, line) in &self.dense {
            let ln = line as u64;
            for s in 0..BATCH_SHOTS {
                let u = ((next_word(&mut rng) >> 11) as f64) * TWO_M53;
                if u < p {
                    self.counts[s] += 1;
                    self.pairs.push(((s as u64) << 32) | ln);
                }
            }
        }

        for g in &self.sparse {
            let mut w = (next_word(&mut rng) >> 11) + 1;
            if w <= g.w_skip {
                continue;
            }
            let mut pos_idx: u64 = 0;
            loop {
                let rem = g.s_total - pos_idx;
                let skip = fast_geom_skip_raw(w, g.inv_lp, g.lp, rem as f64, g.w_zero) as u64;
                if skip >= rem {
                    break;
                }
                pos_idx += skip;
                let k = (pos_idx >> BATCH_SHIFT) as usize;
                let s = (pos_idx as usize) & BATCH_MASK;
                self.counts[s] += 1;
                self.pairs.push(((s as u64) << 32) | (g.lines[k] as u64));
                pos_idx += 1;
                if pos_idx >= g.s_total {
                    break;
                }
                w = (next_word(&mut rng) >> 11) + 1;
            }
        }

        // Prefix sum into `off` and scatter `pairs` into per-shot slices of `ids`.
        let mut acc = 0u32;
        for s in 0..BATCH_SHOTS {
            self.off[s] = acc;
            acc += self.counts[s];
            self.counts[s] = self.off[s];
        }
        self.off[BATCH_SHOTS] = acc;
        self.ids.resize(acc as usize, 0);
        for &pr in &self.pairs {
            let s = (pr >> 32) as usize;
            let dst = self.counts[s] as usize;
            self.counts[s] += 1;
            self.ids[dst] = pr as u32 as usize;
        }
        // Keep every multi-line shot strictly ascending (required by the xdem cocycle).
        // A single active source (one sparse group, dense-only, or always-only) emits lines in
        // strictly ascending order per shot already; multi-source shots switch to O(n log n) above 16.
        let multi_source = self.sparse.len()
            + usize::from(!self.dense.is_empty())
            + usize::from(!self.always.is_empty())
            > 1;
        if multi_source {
            for s in 0..BATCH_SHOTS {
                let a = self.off[s] as usize;
                let b = self.off[s + 1] as usize;
                let len = b - a;
                if len > 16 {
                    self.ids[a..b].sort_unstable();
                } else if len > 1 {
                    let slice = &mut self.ids[a..b];
                    for i in 1..len {
                        let key = slice[i];
                        let mut j = i;
                        while j > 0 && slice[j - 1] > key {
                            slice[j] = slice[j - 1];
                            j -= 1;
                        }
                        slice[j] = key;
                    }
                }
            }
        } else {
            #[cfg(debug_assertions)]
            for s in 0..BATCH_SHOTS {
                let a = self.off[s] as usize;
                let b = self.off[s + 1] as usize;
                debug_assert!(self.ids[a..b].windows(2).all(|w| w[0] < w[1]));
            }
        }
        self.pos = 0;
    }

    /// Reset the sampler stream to `seed` from block 0 without re-parsing or reallocating.
    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        self.seed = seed;
        self.block = 0;
        self.pos = BATCH_SHOTS;
    }

    #[inline]
    pub fn next_shot(&mut self) -> &[usize] {
        if self.empty {
            return &[];
        }
        if self.pos >= BATCH_SHOTS {
            self.refill();
        }
        let p = self.pos;
        self.pos = p + 1;
        &self.ids[self.off[p] as usize..self.off[p + 1] as usize]
    }

    #[inline]
    fn last_shot(&self) -> &[usize] {
        if self.empty || self.pos == 0 {
            return &[];
        }
        let p = self.pos - 1;
        &self.ids[self.off[p] as usize..self.off[p + 1] as usize]
    }
}

/// Result of one gadget application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GadgetOutcome {
    pub key: OutcomeKey,
    /// Core line ids that acted.
    pub fired: Vec<usize>,
    /// Number of odd-rotation axes of the shot composite (`0` = pure Pauli-frame shot).
    pub odd_axes: usize,
}

/// An `xdem 2` gadget with its geometric-skip mechanism stream, reusable scratch, and instrument cache.
pub struct OpenPortGadget {
    pub model: OpenPortModel,
    sampler: LineSampler,
    scratch: ShotScratch,
    last_from_scratch: bool,
}

impl OpenPortGadget {
    pub fn new(file: XdemFile2, seed: u64) -> Result<Self> {
        let sampler = LineSampler::new(&file, seed)?;
        let model = OpenPortModel::new(file)?;
        let scratch = ShotScratch::for_model(&model);
        Ok(Self {
            model,
            sampler,
            scratch,
            last_from_scratch: false,
        })
    }

    /// Reset this gadget's Bernoulli error sampler to `seed` without cloning or rebuilding the model.
    #[inline]
    pub fn reseed(&mut self, seed: u64) {
        self.sampler.reseed(seed);
        self.last_from_scratch = false;
    }

    pub fn file(&self) -> &XdemFile2 {
        &self.model.file
    }

    pub fn k(&self) -> usize {
        self.model.k
    }

    /// Advance the stream outside `apply*`: first move the last zero-frame shot's ids (still borrowed
    /// from the sampler) into scratch so [`Self::last_fired`] keeps reporting them (off the hot path).
    #[inline]
    fn draw(&mut self) -> &[usize] {
        if !self.last_from_scratch {
            self.scratch.ids.clear();
            self.scratch.ids.extend_from_slice(self.sampler.last_shot());
            self.last_from_scratch = true;
        }
        self.sampler.next_shot()
    }

    /// Borrow the next shot's fired error lines (strictly ascending core ids) with zero allocation.
    #[inline]
    pub fn next_fired_slice(&mut self) -> &[usize] {
        self.draw()
    }

    /// Append the next shot's fired error lines (core ids) into `out` without allocating.
    #[inline]
    pub fn next_fired_into(&mut self, out: &mut Vec<usize>) -> Result<()> {
        out.extend_from_slice(self.draw());
        Ok(())
    }

    /// Next shot's fired error lines (core ids).
    pub fn next_fired(&mut self) -> Result<Vec<usize>> {
        Ok(self.draw().to_vec())
    }

    /// Apply the gadget to `qubits` with explicit core line ids, reusing `scratch` (and its cache).
    pub fn apply_lines_with_scratch(
        &self,
        state: &mut LogicalState,
        qubits: &[usize],
        ids: &[usize],
        rng: &mut ShotRng,
        scratch: &mut ShotScratch,
    ) -> Result<(OutcomeKey, usize)> {
        if qubits.len() != self.model.k {
            return Err(XtimError::InvalidArg(format!(
                "gadget has {} ports, {} qubits given",
                self.model.k,
                qubits.len()
            )));
        }
        self.model.compose_into_scratch(ids, scratch);
        self.model
            .apply_composite_with_scratch(&mut state.amps, qubits, rng, scratch)
    }

    /// Apply the gadget with explicit core line ids (convenience wrapper).
    pub fn apply_lines(
        &self,
        state: &mut LogicalState,
        qubits: &[usize],
        ids: &[usize],
        rng: &mut ShotRng,
    ) -> Result<GadgetOutcome> {
        let mut scratch = ShotScratch::for_model(&self.model);
        let (key, odd_axes) = self.apply_lines_with_scratch(state, qubits, ids, rng, &mut scratch)?;
        Ok(GadgetOutcome {
            key,
            fired: ids.to_vec(),
            odd_axes,
        })
    }

    /// Hot-path shot: draw mechanisms and apply with zero per-shot heap allocations on Pauli shots
    /// (for `d, n_s <= 128`) and memoized structural instruments on rotating shots. Does not copy
    /// the fired line list (read [`Self::last_fired`] if needed).
    pub fn apply_fast(
        &mut self,
        state: &mut LogicalState,
        qubits: &[usize],
        input_frame: &BitMask,
        rng: &mut ShotRng,
    ) -> Result<(OutcomeKey, usize)> {
        if qubits.len() != self.model.k {
            return Err(XtimError::InvalidArg(format!(
                "gadget has {} ports, {} qubits given",
                self.model.k,
                qubits.len()
            )));
        }
        if input_frame.is_zero() {
            self.last_from_scratch = false;
            let fired = self.sampler.next_shot();
            if fired.is_empty() {
                self.model.file.port.ideal.apply(&mut state.amps, qubits);
                return Ok((OutcomeKey::default(), 0));
            }
            self.model
                .compose_ordered_into_scratch(fired, &mut self.scratch);
            return self
                .model
                .apply_composite_with_scratch(&mut state.amps, qubits, rng, &mut self.scratch);
        }
        self.last_from_scratch = true;
        self.scratch.ids.clear();
        self.model.input_ids_into(input_frame, &mut self.scratch.ids)?;
        self.scratch.ids.extend_from_slice(self.sampler.next_shot());
        // Input ids (< n_in) followed by LineSampler ids (>= n_in) are strictly ascending.
        self.model.compose_scratch_ids(&mut self.scratch);
        self.model
            .apply_composite_with_scratch(&mut state.amps, qubits, rng, &mut self.scratch)
    }

    /// Slice of core line ids that acted on the most recent [`Self::apply_fast`] or [`Self::apply`]
    /// (unaffected by `next_fired*` draws in between).
    #[inline]
    pub fn last_fired(&self) -> &[usize] {
        if self.last_from_scratch {
            &self.scratch.ids
        } else {
            self.sampler.last_shot()
        }
    }

    /// Draw the next shot's mechanisms and apply (returns full [`GadgetOutcome`]).
    pub fn apply(
        &mut self,
        state: &mut LogicalState,
        qubits: &[usize],
        input_frame: &BitMask,
        rng: &mut ShotRng,
    ) -> Result<GadgetOutcome> {
        let (key, odd_axes) = self.apply_fast(state, qubits, input_frame, rng)?;
        Ok(GadgetOutcome {
            key,
            fired: self.last_fired().to_vec(),
            odd_axes,
        })
    }
}

/// Decoder response: logical correction and flip of the carried physical Pauli frame.
#[derive(Debug, Clone, Default)]
pub struct Correction {
    pub logical: LogicalCircuit,
    pub frame_flip: BitMask,
}

/// Sequential composition runner.
pub struct Runner {
    pub state: LogicalState,
    pub rng: ShotRng,
    /// Carried physical Pauli frame (syndrome bits of the last `pauli_frame` seam).
    pub frame: BitMask,
}

impl Runner {
    pub fn new(state: LogicalState, seed: u64) -> Self {
        Self {
            state,
            rng: ShotRng::new(seed),
            frame: BitMask::ZERO,
        }
    }

    /// Run one gadget: draw mechanisms, apply the sampled branch, call the decoder, apply its
    /// correction, and carry the output frame (under `pauli_frame`).
    pub fn run(
        &mut self,
        g: &mut OpenPortGadget,
        qubits: &[usize],
        decoder: &mut dyn FnMut(&GadgetOutcome) -> Correction,
    ) -> Result<GadgetOutcome> {
        if g.model.file.n_in == 0 && !self.frame.is_zero() {
            return Err(XtimError::InvalidArg(
                "a carried Pauli frame reaches a gadget without input lines".into(),
            ));
        }
        let out = g.apply(&mut self.state, qubits, &self.frame, &mut self.rng)?;
        let corr = decoder(&out);
        self.state.apply_circuit(&corr.logical, qubits);
        self.frame = if g.model.file.port.contract == Contract::PauliFrame {
            &out.key.syndrome ^ &corr.frame_flip
        } else {
            BitMask::ZERO
        };
        Ok(out)
    }

    /// Allocation-free step for streaming/windowed decoders that only inspect `&OutcomeKey`.
    pub fn run_fast(
        &mut self,
        g: &mut OpenPortGadget,
        qubits: &[usize],
        decoder: &mut dyn FnMut(&OutcomeKey) -> Correction,
    ) -> Result<OutcomeKey> {
        if g.model.file.n_in == 0 && !self.frame.is_zero() {
            return Err(XtimError::InvalidArg(
                "a carried Pauli frame reaches a gadget without input lines".into(),
            ));
        }
        let (key, _) = g.apply_fast(&mut self.state, qubits, &self.frame, &mut self.rng)?;
        let corr = decoder(&key);
        self.state.apply_circuit(&corr.logical, qubits);
        self.frame = if g.model.file.port.contract == Contract::PauliFrame {
            &key.syndrome ^ &corr.frame_flip
        } else {
            BitMask::ZERO
        };
        Ok(key)
    }

    pub fn apply(&mut self, c: &LogicalCircuit, qubits: &[usize]) {
        self.state.apply_circuit(c, qubits);
    }

    pub fn measure(&mut self, q: usize, basis: Basis) -> bool {
        self.state.measure(q, basis, &mut self.rng)
    }

    pub fn reset(&mut self, q: usize) {
        self.state.reset(q, &mut self.rng);
    }
}

/// Multi-block Pauli-frame register for composing `k`-block open-port gadgets over an arbitrary
/// number of logical code blocks (potentially with distinct stabilizer counts `n_s` per block).
#[derive(Debug, Clone, Default)]
pub struct FrameRegister {
    frames: Vec<BitMask>,
    widths: Vec<usize>,
}

/// Maximum combined stabilizer width supported by [`FrameRegister`] (guarantees overflow-free
/// bit-shift concatenation and bounded `BitMask` allocation).
const MAX_REGISTER_BITS: usize = u32::MAX as usize;

impl FrameRegister {
    /// Create a register with one zeroed frame per block, with stabilizer widths `widths`.
    pub fn new(widths: Vec<usize>) -> Result<Self> {
        let total = widths.iter().try_fold(0usize, |acc, &w| acc.checked_add(w));
        match total {
            Some(t) if t <= MAX_REGISTER_BITS => {
                let frames = vec![BitMask::ZERO; widths.len()];
                Ok(Self { frames, widths })
            }
            _ => Err(XtimError::Capacity(
                "frame register: combined stabilizer width exceeds u32::MAX".into(),
            )),
        }
    }

    /// Create a register of `num_blocks` homogeneous code blocks, each with `n_s` stabilizers.
    pub fn uniform(num_blocks: usize, n_s: usize) -> Result<Self> {
        let total = num_blocks.checked_mul(n_s);
        match total {
            Some(t) if t <= MAX_REGISTER_BITS => Self::new(vec![n_s; num_blocks]),
            _ => Err(XtimError::Capacity(
                "frame register: combined stabilizer width exceeds u32::MAX".into(),
            )),
        }
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    pub fn width(&self, block: usize) -> usize {
        self.widths[block]
    }

    #[inline]
    pub fn frame(&self, block: usize) -> &BitMask {
        &self.frames[block]
    }

    #[inline]
    pub fn frame_mut(&mut self, block: usize) -> &mut BitMask {
        &mut self.frames[block]
    }

    #[inline]
    pub fn set_frame(&mut self, block: usize, frame: BitMask) {
        self.frames[block] = frame;
    }

    #[inline]
    pub fn clear_block(&mut self, block: usize) {
        self.frames[block] = BitMask::ZERO;
    }

    #[inline]
    pub fn clear_all(&mut self) {
        for f in &mut self.frames {
            *f = BitMask::ZERO;
        }
    }

    fn validate_blocks(&self, blocks: &[usize]) -> Result<()> {
        let n = self.frames.len();
        for (i, &b) in blocks.iter().enumerate() {
            if b >= n {
                return Err(XtimError::InvalidArg(format!(
                    "frame register: block {b} out of range (num_blocks = {n})"
                )));
            }
            if blocks[..i].contains(&b) {
                return Err(XtimError::InvalidArg(format!(
                    "frame register: duplicate block {b}"
                )));
            }
        }
        Ok(())
    }

    /// Concatenate the carried Pauli frames of `blocks` in port order (`blocks[0]` at bit `0`,
    /// `blocks[1]` at bit `widths[blocks[0]]`, etc.).
    pub fn gather(&self, blocks: &[usize]) -> Result<BitMask> {
        self.validate_blocks(blocks)?;
        for &b in blocks {
            if let Some(hi) = self.frames[b].highest_bit() {
                if hi >= self.widths[b] {
                    return Err(XtimError::InvalidArg(format!(
                        "frame register: block {b} frame bit {hi} >= width {}",
                        self.widths[b]
                    )));
                }
            }
        }
        if blocks.len() == 1 {
            return Ok(self.frames[blocks[0]].clone());
        }
        let mut out = BitMask::ZERO;
        let mut off = 0usize;
        for &b in blocks {
            if !self.frames[b].is_zero() {
                out.xor_shifted(&self.frames[b], off);
            }
            // Sum of all distinct block widths was verified `<= MAX_REGISTER_BITS` in `new`.
            off += self.widths[b];
        }
        Ok(out)
    }

    /// Split a multi-block gadget output `syndrome` back into `blocks` in port order (ignoring any
    /// trailing syndrome bits beyond `sum_{b in blocks} widths[b]`, e.g. a discarded ancilla block).
    pub fn scatter(&mut self, blocks: &[usize], syndrome: &BitMask) -> Result<()> {
        self.validate_blocks(blocks)?;
        let mut off = 0usize;
        for &b in blocks {
            let w = self.widths[b];
            self.frames[b] = syndrome.slice_bits(off, w);
            off += w;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::open_port::format::parse_v2;

    /// `n_in` input lines then one error line per `ps` entry (set after parsing); line `i` flips `D_i`.
    fn file(ps: &[f64], n_in: usize) -> XdemFile2 {
        let nl = n_in + ps.len();
        let mut t = format!(
            "xdem 2 detectors {} observables 2 gauge 0 hidden 0 tc 0\nport qubits 1 contract clean_logical\n\
             bell 0 lx L0 lz L1\nideal I\n",
            nl.max(1)
        );
        for i in 0..n_in {
            t += &format!("input {i} D{i}\n");
        }
        for j in 0..ps.len() {
            t += &format!("error(0.125) D{}\n", n_in + j);
        }
        let mut f = parse_v2(&t).unwrap();
        f.core.p[n_in..].copy_from_slice(ps);
        f
    }

    /// Straightforward refill of one block: per-cell coins for dense lines and exact
    /// `floor(ln(u) / lp)` geometric skips over each sparse group's `(line, shot)` grid.
    fn naive_block(s: &LineSampler, block: u64) -> Vec<Vec<usize>> {
        let mut rng = block_pos(s.seed, TAG_NOISE, block);
        let mut shots: Vec<Vec<usize>> = (0..BATCH_SHOTS).map(|_| s.always.clone()).collect();
        for &(p, line) in &s.dense {
            for shot in shots.iter_mut() {
                if ((next_word(&mut rng) >> 11) as f64) * TWO_M53 < p {
                    shot.push(line);
                }
            }
        }
        for g in &s.sparse {
            let total = (g.lines.len() * BATCH_SHOTS) as u64;
            let mut pos = 0u64;
            loop {
                let u = ((next_word(&mut rng) >> 11) + 1) as f64 * TWO_M53;
                let skip = (u.ln() / g.lp).floor();
                if skip >= (total - pos) as f64 {
                    break;
                }
                pos += skip as u64;
                shots[(pos as usize) & BATCH_MASK].push(g.lines[(pos >> BATCH_SHIFT) as usize]);
                pos += 1;
                if pos >= total {
                    break;
                }
            }
        }
        for sh in &mut shots {
            sh.sort_unstable();
        }
        shots
    }

    #[test]
    fn line_sampler_classifies_edge_and_rejects_invalid_probabilities() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1e-300, -0.1, 1.0 + f64::EPSILON, 1.5] {
            assert!(LineSampler::new(&file(&[0.1, bad], 1), 1).is_err(), "p = {bad} accepted");
        }
        // Lines 0..2 are inputs; error lines 2..: 0, -0, 1, 1e-320, 5e-324, 1e-300, 1e-12, 0.249999,
        // 0.25, 0.5, 0.999999, 1e-12.
        let ps = [0.0, -0.0, 1.0, 1e-320, 5e-324, 1e-300, 1e-12, 0.249999, 0.25, 0.5, 0.999999, 1e-12];
        let s = LineSampler::new(&file(&ps, 2), 1).unwrap();
        assert_eq!(s.always, vec![4]);
        assert_eq!(s.dense.iter().map(|d| d.1).collect::<Vec<_>>(), vec![10, 11, 12]);
        let groups: Vec<Vec<usize>> = s.sparse.iter().map(|g| g.lines.clone()).collect();
        assert_eq!(groups, vec![vec![7], vec![8, 13], vec![9]], "sparse groups by ascending p");
        assert!(s.sparse.iter().all(|g| g.lp < 0.0 && g.inv_lp.is_finite()));
        // p = 0 and p < 2^-1024 (lp underflows to a subnormal) never fire.
        let mut s = LineSampler::new(&file(&[0.0, 1e-320, 5e-324], 0), 1).unwrap();
        assert!(s.empty && s.next_shot().is_empty() && s.last_shot().is_empty());
    }

    #[test]
    fn line_sampler_matches_naive_reference_bit_for_bit() {
        let ps = [0.03, 1.0, 0.2, 0.03, 0.7, 0.249999, 0.0, 0.25, 0.03, 1e-3, 0.999999, 1e-300, 0.2, 0.11];
        for seed in [1u64, 0xdead_beef] {
            let mut s = LineSampler::new(&file(&ps, 3), seed).unwrap();
            assert!(s.last_shot().is_empty(), "before any shot");
            for block in 0..24 {
                let want = naive_block(&s, block);
                for (shot, w) in want.iter().enumerate() {
                    assert_eq!(s.next_shot(), &w[..], "seed {seed} block {block} shot {shot}");
                    assert_eq!(s.last_shot(), &w[..]);
                }
            }
        }
    }

    #[test]
    fn line_sampler_long_shots_single_and_multi_source_match_naive() {
        // A lone source (always-only, dense-only, one sparse group) skips the per-shot sort; mixed
        // sources insertion-sort <= 16 ids and `sort_unstable` above. Every config fires > 16 lines per
        // shot (two-group: both regimes); p = 0 and p = 1e-320 lines never fire and are not a source.
        let rep = |pat: &[f64], n: usize| (0..n).map(|i| pat[i % pat.len()]).collect::<Vec<f64>>();
        let cases = [
            ("always-only", rep(&[1.0, 0.0], 48), (0, false, true)),
            ("dense-only", rep(&[0.9, 0.6, 1e-320, 0.75, 0.0, 0.5], 72), (0, true, false)),
            ("one sparse group", rep(&[0.2, 0.0, 0.2, 1e-320], 320), (1, false, false)),
            ("two sparse groups", rep(&[0.2, 0.1], 120), (2, false, false)),
            ("always+dense+sparse", rep(&[1.0, 0.2, 0.6, 0.1, 0.2, 0.15, 0.0, 0.9], 120), (3, true, true)),
        ];
        let n_in = 2;
        for (name, ps, sources) in cases {
            let mut s = LineSampler::new(&file(&ps, n_in), 0xc0ffee).unwrap();
            let got_sources = (s.sparse.len(), !s.dense.is_empty(), !s.always.is_empty());
            assert_eq!(got_sources, sources, "{name}: source classification");
            let multi = sources.0 + usize::from(sources.1) + usize::from(sources.2) > 1;
            // Pre-sort emission order: always, dense, then sparse groups in order (each ascending).
            let mut rank = vec![usize::MAX; n_in + ps.len()];
            s.always.iter().for_each(|&l| rank[l] = 0);
            s.dense.iter().for_each(|&(_, l)| rank[l] = 1);
            for (gi, g) in s.sparse.iter().enumerate() {
                g.lines.iter().for_each(|&l| rank[l] = 2 + gi);
            }
            let (mut long, mut short, mut reordered_long) = (0usize, 0usize, 0usize);
            for block in 0..4 {
                // `naive_block` uses exact skips and always `sort_unstable`s every shot.
                let want = naive_block(&s, block);
                for (shot, w) in want.iter().enumerate() {
                    let got = s.next_shot().to_vec();
                    assert_eq!(got, *w, "{name}: block {block} shot {shot}");
                    assert_eq!(s.last_shot(), &w[..], "{name}: block {block} shot {shot}");
                    assert!(got.windows(2).all(|p| p[0] < p[1]), "{name}: not strictly ascending");
                    let mut raw = got.clone();
                    raw.sort_by_key(|&l| (rank[l], l));
                    if got.len() > 16 {
                        long += 1;
                        reordered_long += usize::from(raw != got);
                    } else if got.len() > 1 {
                        short += 1;
                    }
                }
            }
            let shots = 4 * BATCH_SHOTS;
            assert!(long * 100 >= 99 * shots || (multi && long * 4 >= shots), "{name}: {long} long shots");
            if multi {
                // The > 16 sort did real work: the pre-sort order was not ascending on most long shots.
                assert!(reordered_long * 2 >= long, "{name}: {reordered_long}/{long} reordered");
            }
            if name == "two sparse groups" {
                assert!(short * 4 >= shots, "{name}: {short} insertion-sorted shots");
            }
        }
    }

    #[test]
    fn line_sampler_marginals_and_pairwise_independence() {
        // Mixed always / dense / several sparse groups (shared p across lines) / zero / tiny lines.
        let ps = [0.3, 0.05, 1.0, 0.05, 0.2, 0.0, 0.05, 0.01, 0.75, 0.249999, 0.2, 0.25, 1e-12, 0.5];
        let n_in = 2;
        let nl = n_in + ps.len();
        let p = |l: usize| ps[l - n_in];
        let mut s = LineSampler::new(&file(&ps, n_in), 0x5eed).unwrap();
        let n = 200 * BATCH_SHOTS + 17; // 201 refills
        let mut c1 = vec![0u64; nl];
        let mut c2 = vec![vec![0u64; nl]; nl];
        let mut lag = vec![0u64; nl];
        let mut prev = vec![false; nl];
        for _ in 0..n {
            let shot = s.next_shot().to_vec();
            assert!(shot.windows(2).all(|w| w[0] < w[1]), "not strictly ascending: {shot:?}");
            assert!(shot.iter().all(|&l| l >= n_in && l < nl && p(l) > 0.0), "{shot:?}");
            let mut cur = vec![false; nl];
            for (i, &a) in shot.iter().enumerate() {
                c1[a] += 1;
                cur[a] = true;
                lag[a] += prev[a] as u64;
                for &b in &shot[i + 1..] {
                    c2[a][b] += 1;
                }
            }
            prev = cur;
        }
        let nf = n as f64;
        let z = |count: u64, q: f64| (count as f64 - nf * q).abs() / (nf * q * (1.0 - q)).sqrt().max(1e-300);
        let mut checks = 0;
        for a in n_in..nl {
            match p(a) {
                q if q == 0.0 => assert_eq!(c1[a], 0),
                q if q == 1.0 => assert_eq!(c1[a], n as u64),
                q => {
                    assert!(z(c1[a], q) < 5.0, "line {a}: {} fires, p = {q}", c1[a]);
                    assert!(z(lag[a], q * q) < 5.0, "line {a}: consecutive-shot correlation");
                    for b in (a + 1)..nl {
                        let qb = p(b);
                        if qb > 0.0 && qb < 1.0 {
                            assert!(z(c2[a][b], q * qb) < 5.0, "lines {a},{b}: {} joint", c2[a][b]);
                            checks += 1;
                        }
                    }
                }
            }
        }
        assert!(checks >= 50, "{checks} pair checks");
        assert_eq!(c1[n_in + 12], 0, "p = 1e-12 over 2e5 shots");
    }

    fn twin(ps: &[f64], n_in: usize, seed: u64) -> (OpenPortGadget, LineSampler) {
        let f = file(ps, n_in);
        (OpenPortGadget::new(f.clone(), seed).unwrap(), LineSampler::new(&f, seed).unwrap())
    }

    #[test]
    fn last_fired_tracks_apply_fast_apply_frames_and_errors() {
        let q = [0usize];
        let mut rng = ShotRng::new(3);
        let frame = |bits: &[usize]| {
            let mut m = BitMask::ZERO;
            for &b in bits {
                m.flip(b);
            }
            m
        };
        // Noiseless gadget (every error line p = 0): only input ids ever act.
        let (mut g, _) = twin(&[0.0, 0.0], 2, 1);
        let mut st = LogicalState::zero(1);
        assert!(g.last_fired().is_empty(), "before any shot");
        g.apply_fast(&mut st, &q, &BitMask::ZERO, &mut rng).unwrap();
        assert!(g.last_fired().is_empty());
        let (key, _) = g.apply_fast(&mut st, &q, &frame(&[1]), &mut rng).unwrap();
        assert_eq!((g.last_fired(), key.detectors), (&[1usize][..], frame(&[1])));
        assert_eq!(g.apply(&mut st, &q, &frame(&[0, 1]), &mut rng).unwrap().fired, vec![0, 1]);
        g.apply_fast(&mut st, &q, &BitMask::ZERO, &mut rng).unwrap();
        assert!(g.last_fired().is_empty());

        // Noisy: every shot's acting ids = input ids ++ the twin sampler's next shot, across refills,
        // alternating zero / nonzero frames, fast and full paths.
        let ps = [0.02, 0.3, 1e-3, 0.02, 0.6, 0.02];
        let (mut g, mut tw) = twin(&ps, 2, 77);
        assert_eq!(g.next_fired().unwrap(), tw.next_shot(), "peek before any apply");
        assert!(g.last_fired().is_empty(), "a peek is not an applied shot");
        let frames = [frame(&[]), frame(&[0]), frame(&[]), frame(&[]), frame(&[1]), frame(&[0, 1])];
        let mut fired = 0;
        for shot in 0..3 * BATCH_SHOTS + 5 {
            let fr = &frames[shot % frames.len()];
            let mut want: Vec<usize> = fr.iter_ones().collect();
            want.extend_from_slice(tw.next_shot());
            let mut st = LogicalState::zero(1);
            let (key, odd) = if shot % 3 == 0 {
                let out = g.apply(&mut st, &q, fr, &mut rng).unwrap();
                assert_eq!(out.fired, want);
                (out.key, out.odd_axes)
            } else {
                g.apply_fast(&mut st, &q, fr, &mut rng).unwrap()
            };
            assert_eq!(g.last_fired(), &want[..], "shot {shot}");
            assert_eq!((key.detectors, odd), (frame(&want), 0), "shot {shot}");
            fired += want.len();

            if shot % 97 == 1 {
                // A frame beyond n_in and a port-count mismatch fail without drawing a shot or touching
                // the state; the mechanism stream continues exactly where it was (never coincides with
                // the `% 101` peek below in this range: a refused frame reports nothing acted).
                let before = st.clone();
                assert!(g.apply_fast(&mut st, &q, &frame(&[2]), &mut rng).is_err());
                assert!(g.apply_fast(&mut st, &[0, 1], &BitMask::ZERO, &mut rng).is_err());
                assert_eq!(st, before);
            }
            if shot % 101 == 0 {
                // Peeking the stream between shots (twice, all three entry points) must not rewrite
                // the last shot's ids.
                assert_eq!(g.next_fired().unwrap(), tw.next_shot());
                assert_eq!(g.next_fired_slice(), tw.next_shot());
                let mut buf = vec![usize::MAX];
                g.next_fired_into(&mut buf).unwrap();
                assert_eq!(buf[1..], *tw.next_shot());
                assert_eq!(g.last_fired(), &want[..], "last_fired after next_fired*, shot {shot}");
            }
        }
        assert!(fired > 3000, "{fired}");
    }

    #[test]
    fn frame_register_heterogeneous_gather_scatter_and_errors() {
        // Heterogeneous widths crossing 64- and 128-bit boundaries: 24, 120, 168.
        let mut reg = FrameRegister::new(vec![24, 120, 168]).unwrap();
        assert_eq!(reg.num_blocks(), 3);
        reg.frame_mut(0).set(0);
        reg.frame_mut(0).set(23);
        reg.frame_mut(1).set(63);
        reg.frame_mut(1).set(119);
        reg.frame_mut(2).set(128);
        reg.frame_mut(2).set(167);

        let g = reg.gather(&[2, 0, 1]).unwrap();
        let mut reg2 = FrameRegister::new(vec![24, 120, 168]).unwrap();
        // Append trailing discarded ancilla bit beyond gathered width; scatter must ignore it.
        let mut with_tail = g.clone();
        with_tail.set(168 + 24 + 120 + 5);
        reg2.scatter(&[2, 0, 1], &with_tail).unwrap();
        for b in 0..3 {
            assert_eq!(reg2.frame(b), reg.frame(b), "block {b}");
        }

        // Combined width > u32::MAX refused upfront before any allocation/gather.
        assert!(FrameRegister::new(vec![usize::MAX / 2, 1]).is_err());
        assert!(FrameRegister::uniform(2, u32::MAX as usize).is_err());

        // Duplicate block, out-of-range block, and over-width frame bit all return Err cleanly.
        assert!(reg.gather(&[0, 0]).is_err());
        assert!(reg.gather(&[3]).is_err());
        assert!(reg.scatter(&[0, 0], &BitMask::ZERO).is_err());
        assert!(reg.scatter(&[3], &BitMask::ZERO).is_err());
        reg.frame_mut(0).set(24);
        assert!(reg.gather(&[0]).is_err());
        reg.clear_block(0);
        assert!(reg.gather(&[0]).unwrap().is_zero());
    }
}
