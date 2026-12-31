//! `CausalShotV3`: causal (step-by-step) sampling with decoder-fired handles, built directly on
//! `FactoredXdem`.
//!
//! State is the forward node values (`node_val`) plus additive per-axis exponents. Toggling a
//! line XORs its flips, propagates its forward toggles through a dirty bitmap in topological
//! order (every node settles once, no linked lists), accumulates the net `delta_eta` of the
//! affected rots and commits only nonzero net deltas. Outcome bits are revealed in order from
//! their exact conditional law by [`SparseElim`] (packed nonzero row windows). A fired line that
//! touches the revealed prefix triggers a rebuild, which re-checks the revealed bits against the
//! new law (causal order check).

use std::sync::OnceLock;

use super::compile::{compile_stim_to_xdem3, CompileV3Options, GateRec, TracedFaultV3};
use super::elim::{AxisIndex, Coins, SparseElim};
use super::fast_fwd::{FastFwd, FastShort};
use super::query::{QueryRef, QueryScratch, RawFwdGraph, SparseComposed, SparseLaw};
use super::sampler::NoisePlan;
use super::{FactoredXdem, NONE};
use crate::bits::words_for;
use crate::error::{Result, XtimError};

/// A factored model prepared for causal sampling and sparse decoder queries.
#[derive(Clone)]
pub struct CausalModelV3 {
    pub f: FactoredXdem,
    pub ix: AxisIndex,
    fast: FastFwd,
    raw_fwd: OnceLock<RawFwdGraph>,
    short_fwd: OnceLock<FastShort>,
    /// `ext_id -> line id` (`NONE` when the id is unused).
    pub handles: Vec<u32>,
    /// Optional single-fault provenance (populated by [`Self::compile_traced`] or when
    /// `opts.trace == true`).
    pub faults: Vec<TracedFaultV3>,
    pub noise: NoisePlan,
    /// One record per `CCZ` gate in circuit order (empty unless compiled from a circuit).
    pub gates: Vec<GateRec>,
    pure_ccz: bool,
}

impl CausalModelV3 {
    pub fn new(f: FactoredXdem) -> Self {
        Self::from_parts(f, Vec::new(), Vec::new(), false)
    }

    /// Build from a [`FactoredXdem`] together with `CCZ` [`GateRec`] records and `pure_ccz` flag.
    pub fn with_gates_pure(f: FactoredXdem, gates: Vec<GateRec>, pure_ccz: bool) -> Self {
        Self::from_parts(f, Vec::new(), gates, pure_ccz)
    }

    fn from_parts(f: FactoredXdem, faults: Vec<TracedFaultV3>, gates: Vec<GateRec>, pure_ccz: bool) -> Self {
        let fast = FastFwd::build(&f);
        let ix = AxisIndex::build(&f);
        let handles = f.input_lines();
        let noise = NoisePlan::build(&f.line_p);
        CausalModelV3 {
            f,
            ix,
            fast,
            raw_fwd: OnceLock::new(),
            short_fwd: OnceLock::new(),
            handles,
            faults,
            noise,
            gates,
            pure_ccz,
        }
    }

    /// Compile a Stim circuit with `HANDLE_P` handles as `input` lines.
    pub fn compile(stim_text: &str) -> Result<Self> {
        Self::compile_with_options(stim_text, CompileV3Options { handles: true, ..Default::default() })
    }

    /// Compile a Stim circuit with `HANDLE_P` handles and single-fault provenance ([`Self::faults`]).
    pub fn compile_traced(stim_text: &str) -> Result<Self> {
        Self::compile_with_options(stim_text, CompileV3Options { handles: true, trace: true, ..Default::default() })
    }

    /// Compile with explicit [`CompileV3Options`].
    pub fn compile_with_options(stim_text: &str, opts: CompileV3Options) -> Result<Self> {
        let c = compile_stim_to_xdem3(stim_text, opts)?;
        Ok(Self::from_parts(c.model, c.trace, c.gates, c.pure_ccz))
    }

    #[inline]
    pub fn num_detectors(&self) -> usize {
        self.f.d
    }
    #[inline]
    pub fn num_observables(&self) -> usize {
        self.f.o
    }
    #[inline]
    pub fn num_lines(&self) -> usize {
        self.f.num_lines()
    }
    #[inline]
    pub fn num_axes(&self) -> usize {
        self.f.num_axes()
    }
    #[inline]
    pub fn num_handles(&self) -> usize {
        self.handles.len()
    }
    #[inline]
    pub fn is_pure_ccz(&self) -> bool {
        self.pure_ccz
    }

    /// Zero-copy borrowed sparse decoder-query view ([`QueryRef`]).
    #[inline]
    pub fn query(&self) -> QueryRef<'_> {
        QueryRef {
            f: &self.f,
            ix: &self.ix,
            fast: &self.fast,
            raw_fwd: &self.raw_fwd,
            gates: &self.gates,
            pure_ccz: self.pure_ccz,
            short_fwd: &self.short_fwd,
        }
    }

    /// Convenience shortcut to [`QueryRef::scratch`].
    #[inline]
    pub fn query_scratch(&self) -> QueryScratch {
        self.query().scratch()
    }

    /// Convenience shortcut to [`QueryRef::compose_sparse`].
    #[inline]
    pub fn compose_sparse(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseComposed> {
        self.query().compose_sparse(lines, sc)
    }

    /// Convenience shortcut to [`QueryRef::compose_short_into`].
    #[inline]
    pub fn compose_short_into(&self, lines: &[u32], sc: &mut QueryScratch, out: &mut SparseComposed) -> Result<()> {
        self.query().compose_short_into(lines, sc, out)
    }

    /// Convenience shortcut to [`QueryRef::compose_short`].
    #[inline]
    pub fn compose_short(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseComposed> {
        self.query().compose_short(lines, sc)
    }

    /// Convenience shortcut to [`QueryRef::law_sparse`].
    #[inline]
    pub fn law_sparse(&self, lines: &[u32], sc: &mut QueryScratch) -> Result<SparseLaw> {
        self.query().law_sparse(lines, sc)
    }

    /// Earliest outcome column a line can affect: its lowest flip column or the lowest image
    /// column of any axis it can rotate (`NONE` when it affects nothing observable).
    pub fn earliest_cols(&self, lines: &[u32]) -> Vec<u32> {
        let f = &self.f;
        let mut dv = vec![0u64; self.fast.num_words()];
        lines
            .iter()
            .map(|&l| {
                if l == NONE {
                    return NONE;
                }
                let l = l as usize;
                let e_flip = f.l_flip.row(l).first().copied().unwrap_or(NONE);
                let e_rot = self.fast.earliest_rot_col(l, &self.ix.min_col, &mut dv);
                e_flip.min(e_rot)
            })
            .collect()
    }

    /// Draw the noise lines of one shot.
    pub fn sample_noise(&self, pos: &mut u64, out: &mut Vec<u32>) {
        self.noise.draw_one(pos, out);
    }

    /// Start a shot with the given noise lines.
    pub fn shot(&self, noise_lines: &[u32], seed: u64) -> CausalShotV3<'_> {
        let f = &self.f;
        let n = f.d + f.o;
        let nw_f = self.fast.num_words();
        let mut s = CausalShotV3 {
            model: self,
            fired: Vec::new(),
            node_val: vec![0; nw_f],
            dv: vec![0; nw_f],
            eacc: vec![0; f.num_axes()],
            etouch: Vec::new(),
            base: vec![0; words_for(n).max(1)],
            revealed: vec![0; words_for(n).max(1)],
            cur: 0,
            log2_prob: 0,
            prefix_dirty: false,
            spent: false,
            rebuilds: 0,
            elim: SparseElim::new_causal(&self.ix),
            coins: Coins::new(seed),
        };
        s.load_noise_fresh(noise_lines);
        s
    }
}

/// One shot in progress.
pub struct CausalShotV3<'a> {
    model: &'a CausalModelV3,
    /// Every line toggled so far (repeats cancel).
    fired: Vec<u32>,
    node_val: Vec<u64>,
    dv: Vec<u64>,
    eacc: Vec<u8>,
    etouch: Vec<u32>,
    base: Vec<u64>,
    revealed: Vec<u64>,
    cur: usize,
    log2_prob: u32,
    prefix_dirty: bool,
    spent: bool,
    rebuilds: u32,
    elim: SparseElim,
    coins: Coins,
}

impl<'a> CausalShotV3<'a> {
    /// Start another shot in the same buffers.
    pub fn restart(&mut self, noise_lines: &[u32], seed: u64) {
        let nl = self.model.f.num_lines();
        for &l in noise_lines {
            assert!((l as usize) < nl, "causal: line id {l} out of range");
        }
        self.fired.clear();
        self.node_val.fill(0);
        self.dv.fill(0);
        self.eacc.fill(0);
        self.etouch.clear();
        self.base.fill(0);
        self.revealed.fill(0);
        self.elim.reset();
        self.cur = 0;
        self.log2_prob = 0;
        self.prefix_dirty = false;
        self.spent = false;
        self.rebuilds = 0;
        self.coins = Coins::new(seed);
        self.load_noise_fresh(noise_lines);
    }

    /// Number of outcome bits revealed so far.
    pub fn revealed_len(&self) -> usize {
        self.cur
    }
    /// Revealed outcome bits as packed words (bit `j` = detector `j`; observables follow).
    pub fn revealed(&self) -> &[u64] {
        &self.revealed
    }
    #[inline]
    pub fn bit(&self, j: usize) -> bool {
        debug_assert!(j < self.cur);
        (self.revealed[j >> 6] >> (j & 63)) & 1 != 0
    }
    /// Number of fair coins drawn so far: the revealed outcomes had probability `2^-coins`.
    pub fn coins(&self) -> u32 {
        self.log2_prob
    }
    /// How often a fired line touched the revealed part and forced a rebuild.
    pub fn rebuilds(&self) -> u32 {
        self.rebuilds
    }
    /// Lines currently present (toggled an odd number of times), ascending.
    pub fn present_lines(&self) -> Vec<u32> {
        let mut v = self.fired.clone();
        super::xor_reduce(&mut v);
        v
    }
    /// Current exponent of an axis.
    pub fn eta(&self, a: usize) -> u8 {
        self.elim.eta(a)
    }

    /// Apply handles by `ext_id`. They act at their circuit locations, which must lie after
    /// every detector revealed so far.
    pub fn fire(&mut self, handle_ids: &[u32]) -> Result<()> {
        let mut lines: Vec<u32> = Vec::with_capacity(handle_ids.len());
        for &h in handle_ids {
            let l = self.model.handles.get(h as usize).copied().unwrap_or(NONE);
            if l == NONE {
                return Err(XtimError::InvalidArg(format!(
                    "causal: handle {h} out of range ({} handles)",
                    self.model.handles.len()
                )));
            }
            lines.push(l);
        }
        self.toggle_lines(&lines);
        Ok(())
    }

    /// Fire raw lines (add, or remove when present: `M^2 = I`).
    pub fn fire_lines(&mut self, line_ids: &[u32]) {
        self.toggle_lines(line_ids);
    }

    /// Toggle one line.
    pub fn toggle_line(&mut self, l: u32) {
        self.toggle_lines(&[l]);
    }

    /// Fresh-shot batch load (`cur == 0`, `node_val == 0`, `elim` reset): propagates through the
    /// contracted forward graph in one pass, folds `eta == 2` directly into `base`, and buckets
    /// only odd axes. Duplicates in `lines` cancel modulo 2 identically to [`Self::toggle_lines`].
    fn load_noise_fresh(&mut self, lines: &[u32]) {
        let model = self.model;
        let f = &model.f;
        let nl = f.num_lines();
        for &l in lines {
            assert!((l as usize) < nl, "causal: line id {l} out of range");
        }
        let fast = &model.fast;
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &l in lines {
            let lu = l as usize;
            self.fired.push(l);
            for &j in f.l_flip.row(lu) {
                let ju = j as usize;
                self.base[ju >> 6] ^= 1u64 << (ju & 63);
            }
            fast.seed_line(lu, &mut self.dv, &mut lo, &mut hi);
        }
        if lo == usize::MAX {
            return;
        }
        fast.propagate_fresh(
            &mut self.dv,
            Some(&mut self.node_val),
            lo,
            hi,
            &mut self.eacc,
            &mut self.etouch,
        );
        let ix = &model.ix;
        for i in 0..self.etouch.len() {
            let a = self.etouch[i] as usize;
            let e = self.eacc[a] & 3;
            self.eacc[a] = 0;
            if e != 0 {
                self.elim.set_eta_fresh_causal(ix, a, e, &mut self.base);
            }
        }
        self.etouch.clear();
    }

    /// Toggle a batch of lines with one coalesced propagation.
    pub fn toggle_lines(&mut self, lines: &[u32]) {
        let model = self.model;
        let f = &model.f;
        let nl = f.num_lines();
        for &l in lines {
            assert!((l as usize) < nl, "causal: line id {l} out of range");
        }
        let fast = &model.fast;
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        for &l in lines {
            let lu = l as usize;
            self.fired.push(l);
            for &j in f.l_flip.row(lu) {
                let ju = j as usize;
                self.base[ju >> 6] ^= 1u64 << (ju & 63);
                self.prefix_dirty |= ju < self.cur;
            }
            fast.seed_line(lu, &mut self.dv, &mut lo, &mut hi);
        }
        if lo == usize::MAX {
            return;
        }
        fast.propagate_toggle(
            &mut self.dv,
            &mut self.node_val,
            lo,
            hi,
            &mut self.eacc,
            &mut self.etouch,
        );
        // Commit only nonzero net deltas.
        let ix = &model.ix;
        for i in 0..self.etouch.len() {
            let a = self.etouch[i] as usize;
            let e = self.eacc[a] & 3;
            self.eacc[a] = 0;
            if e != 0 {
                let new = (self.elim.eta(a) + e) & 3;
                self.elim.set_eta_causal(ix, a, new, &mut self.base);
                self.prefix_dirty |= (ix.min_col[a] as usize) < self.cur;
            }
        }
        self.etouch.clear();
    }

    /// Rebuild the elimination from the revealed bits under the current lines, checking that
    /// every revealed bit the current law determines has the revealed value.
    fn rebuild(&mut self) -> Result<()> {
        self.elim.clear_rows();
        self.rebuilds += 1;
        // The revealed prefix is re-derived under the current lines: its probability is 2^-k
        // with k the number of prefix bits the current law leaves free.
        self.log2_prob = 0;
        let ix = &self.model.ix;
        for j in 0..self.cur {
            let want = (self.revealed[j >> 6] >> (j & 63)) & 1 != 0;
            let v = (self.base[j >> 6] >> (j & 63)) & 1 != 0;
            let (free, got) = self.elim.step(ix, j, v, Some(want), &mut self.coins)?;
            self.log2_prob += u32::from(free);
            if !free && got != want {
                return Err(XtimError::InvalidArg(format!(
                    "causal: outcome bit {j}, already revealed, is changed by a line fired later; \
                     a fired handle acts before a revealed detector (detector order is not causal \
                     order, or the handle was fired too late)"
                )));
            }
        }
        self.prefix_dirty = false;
        Ok(())
    }

    fn clear_revealed_from(&mut self, from: usize, to: usize) {
        for j in from..to {
            self.revealed[j >> 6] &= !(1u64 << (j & 63));
        }
    }

    /// Reveal outcome bits `cur..upto` from their conditional law given the revealed prefix.
    /// `upto` may run past the detectors into the observables (`d + o` reveals everything).
    pub fn advance(&mut self, upto: usize) -> Result<()> {
        let n = self.model.f.d + self.model.f.o;
        if upto > n || upto < self.cur || self.spent {
            return Err(XtimError::InvalidArg(format!(
                "causal: advance({upto}) with {} revealed of {n}{}",
                self.cur,
                if self.spent { " (shot already scored)" } else { "" }
            )));
        }
        if self.prefix_dirty {
            self.rebuild()?;
        }
        let ix = &self.model.ix;
        let start = self.cur;
        let rank0 = self.elim.rank();
        let log2_0 = self.log2_prob;
        for j in start..upto {
            let v = (self.base[j >> 6] >> (j & 63)) & 1 != 0;
            let y = if self.elim.col_is_plain_dynamic(j) {
                v
            } else {
                match self.elim.step(ix, j, v, None, &mut self.coins) {
                    Ok((free, y)) => {
                        self.log2_prob += u32::from(free);
                        y
                    }
                    Err(e) => {
                        self.elim.truncate_rows(rank0);
                        self.clear_revealed_from(start, j);
                        self.log2_prob = log2_0;
                        self.prefix_dirty = true;
                        return Err(e);
                    }
                }
            };
            self.revealed[j >> 6] |= u64::from(y) << (j & 63);
        }
        self.cur = upto;
        Ok(())
    }

    /// Reveal outcome bits `cur..upto` with prescribed outcomes (for lockstep testing). A free
    /// bit takes `want(j)`; a determined bit must equal `want(j)`, returning an error otherwise.
    pub fn advance_forced(&mut self, upto: usize, mut want: impl FnMut(usize) -> bool) -> Result<()> {
        let n = self.model.f.d + self.model.f.o;
        if upto > n || upto < self.cur || self.spent {
            return Err(XtimError::InvalidArg(format!(
                "causal: advance_forced({upto}) with {} revealed of {n}{}",
                self.cur,
                if self.spent { " (shot already scored)" } else { "" }
            )));
        }
        if self.prefix_dirty {
            self.rebuild()?;
        }
        let ix = &self.model.ix;
        let start = self.cur;
        let rank0 = self.elim.rank();
        let log2_0 = self.log2_prob;
        for j in start..upto {
            let w = want(j);
            let v = (self.base[j >> 6] >> (j & 63)) & 1 != 0;
            let (free, y) = if self.elim.col_is_plain_dynamic(j) {
                (false, v)
            } else {
                match self.elim.step(ix, j, v, Some(w), &mut self.coins) {
                    Ok(res) => res,
                    Err(e) => {
                        self.elim.truncate_rows(rank0);
                        self.clear_revealed_from(start, j);
                        self.log2_prob = log2_0;
                        self.prefix_dirty = true;
                        return Err(e);
                    }
                }
            };
            self.log2_prob += u32::from(free);
            if y != w {
                self.elim.truncate_rows(rank0);
                self.clear_revealed_from(start, j);
                self.log2_prob = log2_0;
                return Err(XtimError::InvalidArg(format!(
                    "causal: outcome bit {j} is determined ({y}) and differs from forced ({w})"
                )));
            }
            self.revealed[j >> 6] |= u64::from(y) << (j & 63);
        }
        self.cur = upto;
        Ok(())
    }

    /// Like [`Self::advance`], but reads the coin for free column `j` from bit `j` of `tape`:
    /// each free outcome takes its deterministic base bit XOR bit `j` of `tape`, enabling
    /// reproducible reruns of a shot under modified handles or decoder passes.
    pub fn advance_tape(&mut self, upto: usize, tape: &[u64]) -> Result<()> {
        let n = self.model.f.d + self.model.f.o;
        if upto > n || upto < self.cur || self.spent {
            return Err(XtimError::InvalidArg(format!(
                "causal: advance_tape({upto}) with {} revealed of {n}{}",
                self.cur,
                if self.spent { " (shot already scored)" } else { "" }
            )));
        }
        if upto > self.cur && tape.len() < words_for(upto) {
            return Err(XtimError::InvalidArg(format!(
                "causal: advance_tape({upto}) needs at least {} tape words, got {}",
                words_for(upto),
                tape.len()
            )));
        }
        if self.prefix_dirty {
            self.rebuild()?;
        }
        let ix = &self.model.ix;
        let start = self.cur;
        let rank0 = self.elim.rank();
        let log2_0 = self.log2_prob;
        for j in start..upto {
            let v = (self.base[j >> 6] >> (j & 63)) & 1 != 0;
            let y = if self.elim.col_is_plain_dynamic(j) {
                v
            } else {
                let want = v ^ ((tape[j >> 6] >> (j & 63)) & 1 != 0);
                match self.elim.step(ix, j, v, Some(want), &mut self.coins) {
                    Ok((free, y)) => {
                        self.log2_prob += u32::from(free);
                        y
                    }
                    Err(e) => {
                        self.elim.truncate_rows(rank0);
                        self.clear_revealed_from(start, j);
                        self.log2_prob = log2_0;
                        self.prefix_dirty = true;
                        return Err(e);
                    }
                }
            };
            self.revealed[j >> 6] |= u64::from(y) << (j & 63);
        }
        self.cur = upto;
        Ok(())
    }

    /// Reveal everything that is left (remaining detectors and all observables).
    pub fn finish(&mut self) -> Result<()> {
        let n = self.model.f.d + self.model.f.o;
        self.advance(n)
    }

    /// Exact probability that every observable reads 0 given the (fully revealed) detectors, the
    /// noise and the fired handles: `0` or `2^-k`. Ends the shot.
    pub fn observables_zero_probability(&mut self) -> Result<f64> {
        let f = &self.model.f;
        let (d, n) = (f.d, f.d + f.o);
        if self.cur != d || self.spent {
            return Err(XtimError::InvalidArg(format!(
                "causal: observables_zero_probability needs exactly the {d} detectors revealed, found {}",
                self.cur
            )));
        }
        if self.prefix_dirty {
            self.rebuild()?;
        }
        self.spent = true;
        let ix = &self.model.ix;
        let mut k = 0i32;
        for j in d..n {
            let v = (self.base[j >> 6] >> (j & 63)) & 1 != 0;
            let (free, y) = self.elim.step(ix, j, v, Some(false), &mut self.coins)?;
            if y {
                return Ok(0.0);
            }
            k += i32::from(free);
        }
        Ok(0.5f64.powi(k))
    }

    /// Exact conditional probability that the observables equal each target bit vector (one `bool`
    /// per observable), given the revealed detectors, noise, and fired handles.
    ///
    /// Requires exactly the `d` detectors to have been revealed (`self.revealed_len() == d`).
    /// Copies the elimination state per target and does not end the shot.
    pub fn observables_target_probabilities(&mut self, targets: &[Vec<bool>]) -> Result<Vec<f64>> {
        let f = &self.model.f;
        let (d, n) = (f.d, f.d + f.o);
        if self.cur != d || self.spent {
            return Err(XtimError::InvalidArg(format!(
                "causal: observables_target_probabilities needs exactly the {d} detectors revealed, found {}",
                self.cur
            )));
        }
        for (ti, t) in targets.iter().enumerate() {
            if t.len() != f.o {
                return Err(XtimError::InvalidArg(format!(
                    "causal: target {ti} has length {}, expected {} observables",
                    t.len(),
                    f.o
                )));
            }
        }
        if self.prefix_dirty {
            self.rebuild()?;
        }
        let ix = &self.model.ix;
        let rank0 = self.elim.rank();
        let mut co = self.coins;
        let mut out = Vec::with_capacity(targets.len());
        for t in targets {
            let mut k = 0i32;
            let mut ok = true;
            for j in d..n {
                let v = (self.base[j >> 6] >> (j & 63)) & 1 != 0;
                let want = t[j - d];
                match self.elim.step(ix, j, v, Some(want), &mut co) {
                    Ok((free, y)) => {
                        if y != want {
                            ok = false;
                            break;
                        }
                        k += i32::from(free);
                    }
                    Err(e) => {
                        self.elim.truncate_rows(rank0);
                        return Err(e);
                    }
                }
            }
            self.elim.truncate_rows(rank0);
            out.push(if ok { 0.5f64.powi(k) } else { 0.0 });
        }
        Ok(out)
    }

    /// Slow cross-check of a finished shot against the reference law of all fired lines: the
    /// revealed outcome must lie in its support and the number of coins must equal its rank.
    pub fn check_against_law(&self) -> Result<()> {
        let f = &self.model.f;
        let n = f.d + f.o;
        if self.cur != n {
            return Err(XtimError::InvalidArg("causal: check_against_law needs a finished shot".into()));
        }
        let law = f.law_ref(&self.fired)?;
        let nw = words_for(n);
        let mut t: Vec<u64> = (0..nw).map(|w| self.revealed[w] ^ law.offset.w[w]).collect();
        // Coins are in reduced echelon form with distinct highest bits.
        for coin in &law.coins {
            let p = (0..nw)
                .rev()
                .find(|&w| coin.w[w] != 0)
                .map(|w| w * 64 + 63 - coin.w[w].leading_zeros() as usize);
            if let Some(p) = p {
                if (t[p >> 6] >> (p & 63)) & 1 != 0 {
                    for w in 0..nw {
                        t[w] ^= coin.w[w];
                    }
                }
            }
        }
        if t.iter().any(|&w| w != 0) {
            return Err(XtimError::Internal("causal: sampled outcome outside the reference law's support".into()));
        }
        if law.coins.len() as u32 != self.log2_prob {
            return Err(XtimError::Internal(format!(
                "causal: {} coins drawn, reference law has rank {}",
                self.log2_prob,
                law.coins.len()
            )));
        }
        Ok(())
    }
}
