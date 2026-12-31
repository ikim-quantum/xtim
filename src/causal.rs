//! Causal (step-by-step) xdem sampling with decoder-fired lines.
//!
//! The plain [`crate::sampler::XdemSampler`] fires every line and then reads every detector at
//! once. A protocol with mid-circuit, decoder-dependent Pauli feedback (just-in-time decoding)
//! needs the detectors revealed in time order, with corrections chosen from the revealed prefix
//! and applied before the later detectors are drawn.
//!
//! This module does that on the xdem model itself:
//!
//! * A correction site is written in the circuit as an ordinary single-qubit Pauli noise
//!   instruction (`X_ERROR`, `Y_ERROR`, `Z_ERROR`) whose probability is the reserved value
//!   [`HANDLE_P`]. The compiler turns it into a file line like any other fault, so its action,
//!   including the diagonal-Clifford part it picks up crossing later non-Clifford gates, is exact.
//!   [`CausalModel`] traces each such *handle* to its line and removes the handle's probability
//!   from the line, so handles never fire as noise.
//! * A shot draws its noise lines up front, then alternates [`CausalShot::advance`] (reveal the
//!   next detectors from their exact conditional law given everything revealed so far) with
//!   [`CausalShot::fire`] (the decoder applies handles).
//!
//! Exactness. The xdem model reproduces the joint outcome law for every fault set, and a fired
//! handle is a fault. A fault cannot change the marginal law of detectors that precede it in the
//! circuit, so `P(s_k | s_<k)` under the lines fired so far is the physical conditional law, and
//! the chain rule gives the joint law of the adaptive protocol.
//!
//! Premise (checked per shot, not assumed): detector indices are in causal order, i.e. a handle
//! fired after `advance(upto)` acts after detectors `0..upto` in the circuit. A violation shows up
//! as a revealed prefix outside the support of the new law and is reported as an error.

use crate::bits::{bit_at, set_bit, words_for};
use crate::compiler::{compile_stim_to_xdem_traced, CompileOptions, TracedSite};
use crate::error::{Result, XtimError};
use crate::pauli::PauliBasis;
use crate::rng;
use crate::stim::{parse_stim_circuit, InstrKind, NoiseChannel};
use crate::xdem::{compose, law_into, AxisView, LawScratch, XdemFile};

/// Reserved probability marking a single-qubit Pauli noise instruction as a correction handle.
pub const HANDLE_P: f64 = 0.25;

/// Where a physical fault sits in the user circuit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FaultSite {
    /// Target slot `slot` of the `site`-th noise instruction (in circuit order, handles included).
    Noise { site: usize, slot: usize },
    /// Classical flip of measurement record `record`.
    Readout { record: usize },
}

/// One physical single fault and the file line whose firing is exactly that fault.
#[derive(Debug, Clone)]
pub struct FaultLine {
    pub site: FaultSite,
    /// `(qubit, basis)` factors; empty for a readout flip.
    pub pauli: Vec<(usize, PauliBasis)>,
    /// `None`: the fault acts trivially on every detector and observable.
    pub line: Option<usize>,
    pub is_handle: bool,
}

/// A correction handle: a Pauli the decoder may apply at a fixed circuit location.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Handle {
    pub qubit: usize,
    pub basis: PauliBasis,
    /// `None`: applying it changes nothing observable.
    pub line: Option<usize>,
}

/// A compiled circuit with its handles separated from its noise.
#[derive(Debug, Clone)]
pub struct CausalModel {
    /// The xdem model. `file.p` holds the *noise* probability of every line (handles removed).
    pub file: XdemFile,
    /// Handles in circuit order (instruction order, then target order).
    pub handles: Vec<Handle>,
    /// Every traced physical single fault, handles included, in circuit order.
    pub faults: Vec<FaultLine>,
    ix: Index,
}

/// Sparse views of the axes, built once per model.
#[derive(Debug, Clone, Default)]
struct Index {
    /// Outcome columns of each axis image, ascending.
    img_off: Vec<u32>,
    img_cols: Vec<u32>,
    /// Gauge vector of each axis as `(word, mask)` pairs, ascending in word. Gauge bits are
    /// renumbered by the first outcome column that can involve them, so that the vectors met
    /// while outcomes are revealed in order stay within a short window of words.
    k_off: Vec<u32>,
    k_words: Vec<(u32, u64)>,
    /// Lowest outcome column of each axis image (`NONE` when the image is empty).
    min_col: Vec<u32>,
    /// Nonzeros of the sparsified gauge matrix (diagnostic).
    k_nnz: usize,
    /// Noise lines grouped by probability: `(1 / ln(1 - p), p, start in group_lines)`.
    groups: Vec<(f64, f64, u32)>,
    group_lines: Vec<u32>,
}

const NONE: u32 = u32::MAX;

impl Index {
    fn set_groups(&mut self, by_p: &[(u64, u32)]) {
        self.groups.clear();
        self.group_lines.clear();
        for (i, &(bits, l)) in by_p.iter().enumerate() {
            if i == 0 || by_p[i - 1].0 != bits {
                let p = f64::from_bits(bits);
                self.groups.push((1.0 / (-p).ln_1p(), p, i as u32));
            }
            self.group_lines.push(l);
        }
    }

    fn build(f: &XdemFile) -> Self {
        let mut ix = Index::default();
        ix.img_off.push(0);
        ix.k_off.push(0);
        // Gauge matrix K (axes x gauge bits) by columns. Only the column space of the odd rows
        // enters the law, so K may be multiplied by any invertible matrix on the right: add
        // column j into column i whenever that makes column i lighter. This undoes the
        // cumulative structure of the compiler's gauge basis.
        let mut cols: Vec<Vec<u32>> = vec![Vec::new(); f.r];
        let mut k0: Vec<Vec<u32>> = Vec::with_capacity(f.axes.len());
        for (a, ax) in f.axes.iter().enumerate() {
            let mut row = Vec::new();
            for (w, &word) in ax.k.iter().enumerate() {
                let mut y = word;
                while y != 0 {
                    let g = w * 64 + y.trailing_zeros() as usize;
                    y &= y - 1;
                    cols[g].push(a as u32);
                    row.push(g as u32);
                }
            }
            k0.push(row);
        }
        let sym = |x: &[u32], y: &[u32], out: &mut Vec<u32>| {
            out.clear();
            let (mut i, mut j) = (0, 0);
            while i < x.len() && j < y.len() {
                match x[i].cmp(&y[j]) {
                    std::cmp::Ordering::Less => {
                        out.push(x[i]);
                        i += 1;
                    }
                    std::cmp::Ordering::Greater => {
                        out.push(y[j]);
                        j += 1;
                    }
                    std::cmp::Ordering::Equal => {
                        i += 1;
                        j += 1;
                    }
                }
            }
            out.extend_from_slice(&x[i..]);
            out.extend_from_slice(&y[j..]);
        };
        let (mut cand, mut tmp, mut best) = (Vec::new(), Vec::new(), Vec::new());
        for _pass in 0..3 {
            let mut changed = false;
            for i in 0..f.r {
                if cols[i].is_empty() {
                    continue;
                }
                // Candidates: gauge bits sharing an axis with column i (a few sample axes).
                cand.clear();
                let c = &cols[i];
                for t in 0..4 {
                    cand.extend_from_slice(&k0[c[(c.len() - 1) * t / 3] as usize]);
                }
                cand.sort_unstable();
                cand.dedup();
                let mut best_w = cols[i].len();
                best.clear();
                for &j in &cand {
                    if j as usize == i {
                        continue;
                    }
                    sym(&cols[i], &cols[j as usize], &mut tmp);
                    if !tmp.is_empty() && tmp.len() < best_w {
                        best_w = tmp.len();
                        std::mem::swap(&mut best, &mut tmp);
                    }
                }
                if best_w < cols[i].len() {
                    std::mem::swap(&mut cols[i], &mut best);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut krow: Vec<Vec<u32>> = vec![Vec::new(); f.axes.len()];
        for (g, c) in cols.iter().enumerate() {
            for &a in c {
                krow[a as usize].push(g as u32);
            }
        }
        // First column of each gauge bit, then its rank in that order.
        let mut first = vec![u32::MAX; f.r];
        for (a, ax) in f.axes.iter().enumerate() {
            let Some(c) = ax.img.w.iter().enumerate().find(|(_, &x)| x != 0) else { continue };
            let c = (c.0 * 64) as u32 + c.1.trailing_zeros();
            for &g in &krow[a] {
                first[g as usize] = first[g as usize].min(c);
            }
        }
        let mut order: Vec<u32> = (0..f.r as u32).collect();
        order.sort_by_key(|&g| (first[g as usize], g));
        let mut rank = vec![0u32; f.r];
        for (i, &g) in order.iter().enumerate() {
            rank[g as usize] = i as u32;
        }
        let mut ks: Vec<u32> = Vec::new();
        for (a, ax) in f.axes.iter().enumerate() {
            let before = ix.img_cols.len();
            for (w, &word) in ax.img.w.iter().enumerate() {
                let mut y = word;
                while y != 0 {
                    ix.img_cols.push((w * 64) as u32 + y.trailing_zeros());
                    y &= y - 1;
                }
            }
            ix.min_col.push(if ix.img_cols.len() > before { ix.img_cols[before] } else { NONE });
            ix.img_off.push(ix.img_cols.len() as u32);
            ks.clear();
            ks.extend(krow[a].iter().map(|&g| rank[g as usize]));
            ks.sort_unstable();
            for &g in &ks {
                let (w, m) = (g >> 6, 1u64 << (g & 63));
                let start = *ix.k_off.last().unwrap() as usize;
                match ix.k_words[start..].last_mut() {
                    Some(last) if last.0 == w => last.1 |= m,
                    _ => ix.k_words.push((w, m)),
                }
            }
            ix.k_off.push(ix.k_words.len() as u32);
        }
        ix.k_nnz = krow.iter().map(|r| r.len()).sum();
        // Noise lines grouped by probability, for skip sampling.
        let mut by_p: Vec<(u64, u32)> = f
            .p
            .iter()
            .enumerate()
            .filter(|(_, &p)| p > 0.0)
            .map(|(l, &p)| (p.to_bits(), l as u32))
            .collect();
        by_p.sort_unstable();
        ix.set_groups(&by_p);
        ix
    }
}

impl CausalModel {
    /// Compile `stim_text`; every `X_ERROR` / `Y_ERROR` / `Z_ERROR` with probability exactly
    /// [`HANDLE_P`] is a handle site (one handle per target).
    pub fn compile(stim_text: &str, opts: CompileOptions) -> Result<Self> {
        // Which noise sites are handle sites (site index = order of noise instructions).
        let parsed = parse_stim_circuit(stim_text)?;
        let mut site_is_handle: Vec<bool> = Vec::new();
        for ins in &parsed.circuit.stream {
            if let InstrKind::Noise(nd) = ins {
                let single = matches!(
                    nd.channel,
                    NoiseChannel::XError | NoiseChannel::YError | NoiseChannel::ZError
                );
                let tagged = nd.probs.len() == 1 && nd.probs[0] == HANDLE_P;
                if tagged && !single {
                    return Err(XtimError::InvalidArg(format!(
                        "causal: probability {HANDLE_P} is reserved for X/Y/Z_ERROR handles; \
                         found it on {}",
                        nd.channel.name()
                    )));
                }
                site_is_handle.push(single && tagged);
            }
        }
        drop(parsed);

        let (res, pb) = compile_stim_to_xdem_traced(stim_text, opts, true)?;
        let mut file = res.file;
        let mut handles = Vec::new();
        let mut faults = Vec::with_capacity(pb.traced.len());
        let mut handle_count = vec![0u32; file.num_lines()];
        for t in &pb.traced {
            let (site, is_handle) = match t.site {
                TracedSite::Noise { site, slot } => {
                    let h = *site_is_handle.get(site).ok_or_else(|| {
                        XtimError::Internal("causal: traced noise site out of range".into())
                    })?;
                    (FaultSite::Noise { site, slot }, h)
                }
                TracedSite::Readout { record } => (FaultSite::Readout { record }, false),
            };
            if is_handle {
                if t.pauli.len() != 1 {
                    return Err(XtimError::Internal(
                        "causal: a handle traced to a multi-qubit fault".into(),
                    ));
                }
                handles.push(Handle {
                    qubit: t.pauli[0].0,
                    basis: t.pauli[0].1,
                    line: t.line,
                });
                if let Some(l) = t.line {
                    handle_count[l] += 1;
                }
            }
            faults.push(FaultLine {
                site,
                pauli: t.pauli.clone(),
                line: t.line,
                is_handle,
            });
        }
        // Remove each handle's contribution p -> (p - h) / (1 - 2h) from its line (the inverse of
        // the independent-fault merge p (+) h = p (1 - h) + h (1 - p)).
        for (l, &k) in handle_count.iter().enumerate() {
            let mut p = file.p[l];
            for _ in 0..k {
                p = (p - HANDLE_P) / (1.0 - 2.0 * HANDLE_P);
            }
            if k > 0 {
                if !(-1e-9..=1.0 + 1e-9).contains(&p) {
                    return Err(XtimError::Internal(format!(
                        "causal: line {l} has probability {} after removing {k} handle(s); the \
                         handle did not merge as an independent fault",
                        p
                    )));
                }
                if p < 1e-12 {
                    p = 0.0;
                }
                file.p[l] = p;
            }
        }
        let ix = Index::build(&file);
        Ok(Self {
            file,
            handles,
            faults,
            ix,
        })
    }

    /// Rebuild a model from saved parts, skipping compilation: `file` is the `file` of a compiled
    /// model (noise probabilities with handles already removed, e.g. `xdem::parse` of
    /// `xdem::emit(&model.file)`), `handles` its handle list. `faults` may be empty; sampling and
    /// `begin` do not use it.
    pub fn from_parts(file: XdemFile, handles: Vec<Handle>, faults: Vec<FaultLine>) -> Result<Self> {
        for h in &handles {
            if let Some(l) = h.line {
                if l >= file.num_lines() {
                    return Err(XtimError::InvalidArg(format!(
                        "causal: handle line {l} out of range ({} lines)",
                        file.num_lines()
                    )));
                }
            }
        }
        let ix = Index::build(&file);
        Ok(Self {
            file,
            handles,
            faults,
            ix,
        })
    }

    pub fn num_detectors(&self) -> usize {
        self.file.d
    }

    pub fn num_observables(&self) -> usize {
        self.file.o
    }

    /// Draw the noise lines of one shot (each line independently with its noise probability),
    /// ascending. Lines of equal probability are drawn together by geometric skips.
    pub fn sample_noise(&self, rng_pos: &mut u64, out: &mut Vec<i32>) {
        out.clear();
        let ix = &self.ix;
        for (gi, &(inv_ln, p, start)) in ix.groups.iter().enumerate() {
            let end = ix.groups.get(gi + 1).map_or(ix.group_lines.len(), |g| g.2 as usize);
            let lines = &ix.group_lines[start as usize..end];
            if p >= 1.0 {
                out.extend(lines.iter().map(|&l| l as i32));
                continue;
            }
            let mut i = 0usize;
            loop {
                // Number of failures before the next success: floor(ln(u) / ln(1 - p)).
                let skip = rng::next_u01_open0(rng_pos).ln() * inv_ln;
                if skip >= (lines.len() - i) as f64 {
                    break;
                }
                i += skip as usize;
                out.push(lines[i] as i32);
                i += 1;
                if i >= lines.len() {
                    break;
                }
            }
        }
        out.sort_unstable();
    }

    /// Replace the noise probability of every line (handles are unaffected).
    pub fn set_noise_probabilities(&mut self, p: &[f64]) -> Result<()> {
        if p.len() != self.file.num_lines() || p.iter().any(|&x| !(0.0..=1.0).contains(&x)) {
            return Err(XtimError::InvalidArg("causal: bad noise probability vector".into()));
        }
        self.file.p.copy_from_slice(p);
        let mut by_p: Vec<(u64, u32)> = p
            .iter()
            .enumerate()
            .filter(|(_, &p)| p > 0.0)
            .map(|(l, &p)| (p.to_bits(), l as u32))
            .collect();
        by_p.sort_unstable();
        self.ix.set_groups(&by_p);
        Ok(())
    }

    /// Nonzeros of the gauge matrix after sparsification (diagnostic).
    pub fn gauge_nnz(&self) -> usize {
        self.ix.k_nnz
    }

    /// Start a shot whose noise is the given line ids.
    pub fn begin<'a>(&'a self, noise_lines: &[i32]) -> CausalShot<'a> {
        let f = &self.file;
        let n = f.d + f.o;
        let a_cnt = f.axes.len();
        let aw = words_for(f.r).max(1);
        let gw = 8;
        let mut shot = CausalShot {
            model: self,
            present: vec![false; f.num_lines()],
            fired: Vec::new(),
            ax: vec![AX0; a_cnt],
            defer: false,
            touched_axes: Vec::new(),
            ents: Vec::new(),
            base: vec![0; words_for(n)],
            bucket_head: vec![NONE; n],
            bucket: Vec::new(),
            n_aslots: 0,
            eps: vec![0; gw],
            aw,
            gw,
            rows_a: Vec::new(),
            rows_g: Vec::new(),
            row_v: Vec::new(),
            row_ext: Vec::new(),
            row_piv: Vec::new(),
            piv_row: vec![NONE; f.r],
            pm: vec![0; aw],
            cur_a: vec![0; aw],
            cur_g: vec![0; gw],
            revealed: vec![0; words_for(n)],
            cur: 0,
            log2_prob: 0,
            prefix_dirty: false,
            spent: false,
            rebuilds: 0,
            rng_word: 0,
            rng_left: 0,
            stats: [0; 7],
        };
        shot.load_noise(noise_lines);
        shot
    }
}

/// Per-axis state of a shot, kept together so one axis costs one cache line.
#[derive(Clone, Copy)]
struct Ax {
    /// Rotation exponent mod 4.
    eta: u8,
    /// Its image columns are in the buckets.
    reg: bool,

    /// Present rotation entries and present sign (`tau`) entries, as lists in `ents`.
    head_rot: u32,
    head_tau: u32,
    /// Compact slot in the `g` vectors.
    slot: u32,
}

const AX0: Ax = Ax { eta: 0, reg: false, head_rot: NONE, head_tau: NONE, slot: NONE };

/// One present rotation or sign entry of an axis. The list of an axis is sorted by line,
/// latest first; `par` is the parity of the number of entries from this one to the end.
#[derive(Clone, Copy)]
struct Ent {
    next: u32,
    line: u32,
    par: bool,
}

/// One shot in progress.
///
/// The outcome law of a set of fired lines is `y = base + Img^T s + h` (SPEC §1.3): `s` is
/// uniform on the column space of the odd axes' gauge vectors, and `h` is fixed by
/// `phi . h = wt(g)/2 + eps . g (mod 2)` for every outcome functional `phi` whose axis pattern
/// `g = Img phi` is orthogonal to that space. The shot reveals outcome bits in order: bit `j` is a
/// fresh coin when its gauge vector is independent of the earlier ones, and otherwise follows
/// from them by the relation above. A fired line changes only axes whose images lie in the
/// unrevealed part (it acts later in the circuit), so the elimination built so far stays valid
/// and one shot costs one elimination. When a fired line does touch the revealed part, the
/// elimination is rebuilt from the revealed bits, which also checks them against the new law.
pub struct CausalShot<'a> {
    model: &'a CausalModel,
    // Composition of the fired lines (SPEC §1.2), maintained under toggles.
    present: Vec<bool>,
    /// Every line toggled so far (repeats cancel).
    fired: Vec<i32>,
    ax: Vec<Ax>,
    /// Loading the noise: bucket registration waits until all noise lines are composed.
    defer: bool,
    touched_axes: Vec<u32>,
    ents: Vec<Ent>,
    /// Flips of the fired lines. (Axes with exponent 2 add their images; that is done per
    /// column when the column is decided.)
    base: Vec<u64>,
    // Per outcome column: the axes whose exponent was nonzero at some point (each at most once).
    bucket_head: Vec<u32>,
    bucket: Vec<(u32, u32)>,
    n_aslots: usize,
    /// Per axis slot: the sign bit `[eta = 3] xor b` of an odd axis.
    eps: Vec<u64>,
    // Echelon rows: gauge vector (`aw` words), axis pattern (`gw` words), value `phi.(y+base)`.
    aw: usize,
    gw: usize,
    rows_a: Vec<u64>,
    rows_g: Vec<u64>,
    row_v: Vec<bool>,
    /// Nonzero word window of each row: end in `rows_a` (it starts at the pivot word), and
    /// `[start, end)` in `rows_g`. Rows are local in time, so the windows are short.
    row_ext: Vec<(u32, u32, u32)>,
    row_piv: Vec<u32>,
    piv_row: Vec<u32>,
    pm: Vec<u64>,
    cur_a: Vec<u64>,
    cur_g: Vec<u64>,
    /// Revealed outcome bits (detectors, then observables), reference-relative.
    revealed: Vec<u64>,
    cur: usize,
    /// `-log2` of the probability of the revealed outcomes given the noise and decisions.
    log2_prob: u32,
    /// A line fired since the last rebuild touched the revealed part.
    prefix_dirty: bool,
    spent: bool,
    rebuilds: u32,
    rng_word: u64,
    rng_left: u32,
    /// Work counters since the shot object was created (diagnostic): row XORs, gauge words,
    /// axis words, bucket entries, rows, gauge slots, axis slots.
    pub stats: [u64; 7],
}

impl<'a> CausalShot<'a> {
    /// Start another shot in the same buffers.
    pub fn restart(&mut self, noise_lines: &[i32]) {
        for &l in &self.fired {
            self.present[l as usize] = false;
        }
        self.fired.clear();
        for &a in &self.touched_axes {
            self.ax[a as usize] = AX0;
        }
        self.touched_axes.clear();
        self.ents.clear();
        self.base.fill(0);
        self.bucket_head.fill(NONE);
        self.bucket.clear();
        self.stats[4] += self.row_v.len() as u64;
        self.stats[6] += self.n_aslots as u64;
        self.n_aslots = 0;
        self.eps.fill(0);
        self.clear_rows();
        self.revealed.fill(0);
        self.cur = 0;
        self.log2_prob = 0;
        self.prefix_dirty = false;
        self.spent = false;
        self.rebuilds = 0;
        self.rng_left = 0;
        self.load_noise(noise_lines);
    }

    fn load_noise(&mut self, noise_lines: &[i32]) {
        self.defer = true;
        if noise_lines.windows(2).all(|w| w[0] < w[1]) {
            // Ascending and distinct: when a line is added, every present line is earlier, so its
            // rotations see the parity of the sign entries so far and its sign entries see no
            // later rotation. No list is searched.
            for &l in noise_lines {
                self.append_line(l as usize);
            }
        } else {
            for &l in noise_lines {
                self.toggle_line(l as usize);
            }
        }
        self.defer = false;
        for i in 0..self.touched_axes.len() {
            let a = self.touched_axes[i] as usize;
            if self.ax[a].eta != 0 {
                self.register(a);
            }
        }
    }

    /// Put the image columns of axis `a` in the buckets (once per shot).
    #[inline]
    fn register(&mut self, a: usize) {
        if self.ax[a].reg {
            return;
        }
        self.ax[a].reg = true;
        let ix = &self.model.ix;
        for &j in &ix.img_cols[ix.img_off[a] as usize..ix.img_off[a + 1] as usize] {
            self.bucket.push((self.bucket_head[j as usize], a as u32));
            self.bucket_head[j as usize] = (self.bucket.len() - 1) as u32;
        }
    }

    fn clear_rows(&mut self) {
        for &p in &self.row_piv {
            self.piv_row[p as usize] = NONE;
        }
        self.pm.fill(0);
        self.row_piv.clear();
        self.row_v.clear();
        self.row_ext.clear();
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
        bit_at(&self.revealed, j)
    }

    /// Number of fair coins drawn so far: the revealed outcomes had probability `2^-coins`.
    pub fn coins(&self) -> u32 {
        self.log2_prob
    }

    /// How often a fired line touched the revealed part and forced a rebuild (diagnostic).
    pub fn rebuilds(&self) -> u32 {
        self.rebuilds
    }

    /// Apply handles (by index into [`CausalModel::handles`]). They act at their circuit
    /// locations, which must lie after every detector revealed so far.
    pub fn fire(&mut self, handle_ids: &[usize]) -> Result<()> {
        for &h in handle_ids {
            let hd = self.model.handles.get(h).ok_or_else(|| {
                XtimError::InvalidArg(format!(
                    "causal: handle {h} out of range ({} handles)",
                    self.model.handles.len()
                ))
            })?;
            if let Some(l) = hd.line {
                self.toggle_line(l);
            }
        }
        Ok(())
    }

    /// Fire raw file lines (for tests and for decoders that name lines directly).
    pub fn fire_lines(&mut self, line_ids: &[i32]) {
        for &l in line_ids {
            self.toggle_line(l as usize);
        }
    }

    /// Parity of the entries of list `head`.
    #[inline]
    fn par(ents: &[Ent], head: u32) -> bool {
        head != NONE && ents[head as usize].par
    }

    /// Insert an entry of `line` into the sorted list at `head`.
    #[inline]
    fn insert(ents: &mut Vec<Ent>, head: &mut u32, line: u32) {
        let (mut prev, mut e) = (NONE, *head);
        while e != NONE && ents[e as usize].line > line {
            ents[e as usize].par ^= true;
            prev = e;
            e = ents[e as usize].next;
        }
        let par = !Self::par(ents, e);
        ents.push(Ent { next: e, line, par });
        let id = (ents.len() - 1) as u32;
        if prev == NONE {
            *head = id;
        } else {
            ents[prev as usize].next = id;
        }
    }

    /// Remove one entry of `line` from the sorted list at `head`.
    #[inline]
    fn remove(ents: &mut [Ent], head: &mut u32, line: u32) {
        let (mut prev, mut e) = (NONE, *head);
        while e != NONE && ents[e as usize].line > line {
            ents[e as usize].par ^= true;
            prev = e;
            e = ents[e as usize].next;
        }
        assert!(e != NONE && ents[e as usize].line == line, "causal: entry of a present line not found");
        let next = ents[e as usize].next;
        if prev == NONE {
            *head = next;
        } else {
            ents[prev as usize].next = next;
        }
    }

    #[inline]
    fn touch(&mut self, a: usize) {
        let x = &self.ax[a];
        if x.head_rot == NONE && x.head_tau == NONE && x.eta == 0 && !x.reg {
            self.touched_axes.push(a as u32);
        }
    }

    /// Add line `l`, which is absent and later than every present line.
    fn append_line(&mut self, l: usize) {
        let model = self.model;
        let f = &model.file;
        assert!(l < f.num_lines(), "causal: line id {l} out of range");
        let lid = l as u32;
        let rots = f.rot[f.rot_off[l] as usize..f.rot_off[l + 1] as usize]
            .iter()
            .chain(&f.late[f.late_off[l] as usize..f.late_off[l + 1] as usize]);
        for r in rots {
            let a = r.axis as usize;
            self.touch(a);
            let x = self.ax[a];
            let c = if Self::par(&self.ents, x.head_tau) { 4 - r.e } else { r.e };
            let par = !Self::par(&self.ents, x.head_rot);
            self.ents.push(Ent { next: x.head_rot, line: lid, par });
            self.ax[a].head_rot = (self.ents.len() - 1) as u32;
            self.set_eta(a, (x.eta + c) & 3);
        }
        for &a in &f.tau_ax[f.tau_off[l] as usize..f.tau_off[l + 1] as usize] {
            let a = a as usize;
            self.touch(a);
            let head = self.ax[a].head_tau;
            let par = !Self::par(&self.ents, head);
            self.ents.push(Ent { next: head, line: lid, par });
            self.ax[a].head_tau = (self.ents.len() - 1) as u32;
        }
        for &j in &f.flip_cols[f.flip_off[l] as usize..f.flip_off[l + 1] as usize] {
            let j = j as usize;
            self.base[j >> 6] ^= 1u64 << (j & 63);
        }
        self.present[l] = true;
        self.fired.push(l as i32);
    }

    /// Add line `l` to the composition, or remove it when present (`M^2 = I`).
    fn toggle_line(&mut self, l: usize) {
        let model = self.model;
        let f = &model.file;
        assert!(l < f.num_lines(), "causal: line id {l} out of range");
        let removing = self.present[l];
        let lid = l as u32;
        let rots = f.rot[f.rot_off[l] as usize..f.rot_off[l + 1] as usize]
            .iter()
            .chain(&f.late[f.late_off[l] as usize..f.late_off[l + 1] as usize]);
        let taus = &f.tau_ax[f.tau_off[l] as usize..f.tau_off[l + 1] as usize];
        // A rotation is negated by every present sign entry of an earlier line on its axis.
        for r in rots.clone() {
            let a = r.axis as usize;
            let mut e = self.ax[a].head_tau;
            while e != NONE && self.ents[e as usize].line >= lid {
                e = self.ents[e as usize].next;
            }
            let c = if Self::par(&self.ents, e) { 4 - r.e } else { r.e };
            let new = (self.ax[a].eta + if removing { 4 - c } else { c }) & 3;
            self.touch(a);
            self.set_eta(a, new);
        }
        // A sign entry negates every present rotation of a later line on its axis.
        for &a in taus {
            let a = a as usize;
            let mut odd = false;
            let mut e = self.ax[a].head_rot;
            while e != NONE && self.ents[e as usize].line > lid {
                odd ^= true;
                e = self.ents[e as usize].next;
            }
            if odd {
                let new = self.ax[a].eta ^ 2;
                self.touch(a);
                self.set_eta(a, new);
            }
        }
        if removing {
            for r in rots {
                Self::remove(&mut self.ents, &mut self.ax[r.axis as usize].head_rot, lid);
            }
            for &a in taus {
                Self::remove(&mut self.ents, &mut self.ax[a as usize].head_tau, lid);
            }
        } else {
            for r in rots {
                let a = r.axis as usize;
                self.touch(a);
                Self::insert(&mut self.ents, &mut self.ax[a].head_rot, lid);
            }
            for &a in taus {
                let a = a as usize;
                self.touch(a);
                Self::insert(&mut self.ents, &mut self.ax[a].head_tau, lid);
            }
        }
        for &j in &f.flip_cols[f.flip_off[l] as usize..f.flip_off[l + 1] as usize] {
            let j = j as usize;
            self.base[j >> 6] ^= 1u64 << (j & 63);
            self.prefix_dirty |= j < self.cur;
        }
        self.present[l] = !removing;
        self.fired.push(l as i32);
    }

    fn set_eta(&mut self, a: usize, new: u8) {
        let old = self.ax[a].eta;
        if old == new {
            return;
        }
        self.ax[a].eta = new;
        let ix = &self.model.ix;
        if !self.defer {
            self.register(a);
        }
        let s = self.ax[a].slot;
        if s != NONE {
            let bit = new & 1 != 0 && ((new == 3) != (self.model.file.axes[a].b != 0));
            let (w, m) = ((s >> 6) as usize, 1u64 << (s & 63));
            self.eps[w] = (self.eps[w] & !m) | if bit { m } else { 0 };
        }
        self.prefix_dirty |= (ix.min_col[a] as usize) < self.cur;
    }

    #[inline]
    fn coin(&mut self, rng_pos: &mut u64) -> bool {
        if self.rng_left == 0 {
            self.rng_word = rng::next_word(rng_pos);
            self.rng_left = 64;
        }
        self.rng_left -= 1;
        (self.rng_word >> self.rng_left) & 1 != 0
    }

    fn grow_g(&mut self) {
        let (old, new) = (self.gw, self.gw * 2);
        let rows = self.row_v.len();
        let mut g = vec![0u64; (self.rows_g.len() / old).max(rows) * new];
        for i in 0..rows {
            let (lo, hi) = (self.row_ext[i].1 as usize, self.row_ext[i].2 as usize);
            g[i * new + lo..i * new + hi].copy_from_slice(&self.rows_g[i * old + lo..i * old + hi]);
        }
        self.rows_g = g;
        self.cur_g.resize(new, 0);
        self.eps.resize(new, 0);
        self.gw = new;
    }

    /// Decide outcome bit `j`. Returns `(free, value)`: a free bit takes `forced` or a coin; a
    /// determined bit returns the value the earlier bits imply (and ignores `forced`).
    fn step(&mut self, j: usize, forced: Option<bool>, rng_pos: &mut u64) -> Result<(bool, bool)> {
        let model = self.model;
        let ix = &model.ix;
        // Word windows of the vector being reduced.
        let (mut alo, mut ahi, mut glo, mut ghi) = (usize::MAX, 0usize, usize::MAX, 0usize);
        let mut v = bit_at(&self.base, j);
        let mut e = self.bucket_head[j];
        while e != NONE {
            let (next, a) = self.bucket[e as usize];
            e = next;
            self.stats[3] += 1;
            let a = a as usize;
            let Ax { eta, slot, .. } = self.ax[a];
            if eta & 1 == 0 {
                v ^= eta == 2;
                continue;
            }
            let mut s = slot;
            if s == NONE {
                if self.n_aslots == self.gw * 64 {
                    self.grow_g();
                }
                s = self.n_aslots as u32;
                self.n_aslots += 1;
                self.ax[a].slot = s;
                if (eta == 3) != (model.file.axes[a].b != 0) {
                    self.eps[(s >> 6) as usize] |= 1u64 << (s & 63);
                }
            }
            self.cur_g[(s >> 6) as usize] ^= 1u64 << (s & 63);
            glo = glo.min((s >> 6) as usize);
            ghi = ghi.max((s >> 6) as usize + 1);
            let kw = &ix.k_words[ix.k_off[a] as usize..ix.k_off[a + 1] as usize];
            if let (Some(lo), Some(hi)) = (kw.first(), kw.last()) {
                for &(w, m) in kw {
                    self.cur_a[w as usize] ^= m;
                }
                alo = alo.min(lo.0 as usize);
                ahi = ahi.max(hi.0 as usize + 1);
            }
        }
        let (aw, gw) = (self.aw, self.gw);
        let mut pivot = None;
        let mut w = alo.min(ahi);
        while w < ahi {
            loop {
                let y = self.cur_a[w] & self.pm[w];
                if y == 0 {
                    break;
                }
                let row = self.piv_row[w * 64 + y.trailing_zeros() as usize] as usize;
                let (ea, gs, ge) = self.row_ext[row];
                let (ea, gs, ge) = (ea as usize, gs as usize, ge as usize);
                let ra = &self.rows_a[row * aw + w..row * aw + ea];
                for (x, &r) in self.cur_a[w..ea].iter_mut().zip(ra) {
                    *x ^= r;
                }
                ahi = ahi.max(ea);
                let rg = &self.rows_g[row * gw + gs..row * gw + ge];
                for (x, &r) in self.cur_g[gs..ge].iter_mut().zip(rg) {
                    *x ^= r;
                }
                glo = glo.min(gs);
                ghi = ghi.max(ge);
                v ^= self.row_v[row];
                self.stats[0] += 1;
                self.stats[1] += (ea - w) as u64;
                self.stats[2] += (ge - gs) as u64;
            }
            if self.cur_a[w] != 0 {
                pivot = Some(w * 64 + self.cur_a[w].trailing_zeros() as usize);
                break;
            }
            w += 1;
        }
        let glo = glo.min(ghi);
        let out = match pivot {
            None => {
                let (mut wt, mut ep) = (0u32, 0u32);
                for w in glo..ghi {
                    wt += self.cur_g[w].count_ones();
                    ep ^= (self.cur_g[w] & self.eps[w]).count_ones();
                    self.cur_g[w] = 0;
                }
                if wt & 1 != 0 {
                    return Err(XtimError::Internal(
                        "causal: odd phase on a dependent outcome (the file's k vectors admit an \
                         odd dependency)"
                            .to_string(),
                    ));
                }
                (false, v ^ ((wt >> 1) & 1 != 0) ^ (ep & 1 != 0))
            }
            Some(p) => {
                let y = match forced {
                    Some(b) => b,
                    None => self.coin(rng_pos),
                };
                let row = self.row_v.len();
                if self.rows_a.len() < (row + 1) * aw {
                    self.rows_a.resize((row + 1) * aw, 0);
                }
                if self.rows_g.len() < (row + 1) * gw {
                    self.rows_g.resize((row + 1) * gw, 0);
                }
                // Trim the windows to the nonzero words (words below `w` are already zero).
                while ahi > w + 1 && self.cur_a[ahi - 1] == 0 {
                    ahi -= 1;
                }
                let (mut gs, mut ge) = (glo, ghi);
                while ge > gs && self.cur_g[ge - 1] == 0 {
                    ge -= 1;
                }
                while gs < ge && self.cur_g[gs] == 0 {
                    gs += 1;
                }
                self.rows_a[row * aw + w..row * aw + ahi].copy_from_slice(&self.cur_a[w..ahi]);
                self.rows_g[row * gw + gs..row * gw + ge].copy_from_slice(&self.cur_g[gs..ge]);
                self.cur_a[w..ahi].fill(0);
                self.cur_g[gs..ge].fill(0);
                self.row_v.push(v ^ y);
                self.row_ext.push((ahi as u32, gs as u32, ge as u32));
                self.row_piv.push(p as u32);
                self.piv_row[p] = row as u32;
                self.pm[p >> 6] |= 1u64 << (p & 63);
                (true, y)
            }
        };
        Ok(out)
    }

    /// Rebuild the elimination from the revealed bits under the current lines, checking that
    /// every revealed bit the current law determines has the revealed value.
    fn rebuild(&mut self, rng_pos: &mut u64) -> Result<()> {
        self.clear_rows();
        self.rebuilds += 1;
        for j in 0..self.cur {
            let want = bit_at(&self.revealed, j);
            let (free, got) = self.step(j, Some(want), rng_pos)?;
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

    /// Reveal outcome bits `cur..upto` from their conditional law given the revealed prefix.
    /// `upto` may run past the detectors into the observables (`d + o` reveals everything).
    pub fn advance(&mut self, upto: usize, rng_pos: &mut u64) -> Result<()> {
        let n = self.model.file.d + self.model.file.o;
        if upto > n || upto < self.cur || self.spent {
            return Err(XtimError::InvalidArg(format!(
                "causal: advance({upto}) with {} revealed of {n}{}",
                self.cur,
                if self.spent { " (shot already scored)" } else { "" }
            )));
        }
        if self.prefix_dirty {
            self.rebuild(rng_pos)?;
        }
        for j in self.cur..upto {
            let (free, y) = self.step(j, None, rng_pos)?;
            self.log2_prob += u32::from(free);
            if y {
                set_bit(&mut self.revealed, j);
            }
        }
        self.cur = upto;
        Ok(())
    }

    /// Exact probability that every observable reads 0, given the detectors (all of which must be
    /// revealed), the noise and the fired handles: `0` or `2^-k`. One minus this is the shot's
    /// exact infidelity when the observables are the checks of the target state. Ends the shot.
    pub fn observables_zero_probability(&mut self, rng_pos: &mut u64) -> Result<f64> {
        let f = &self.model.file;
        let (d, n) = (f.d, f.d + f.o);
        if self.cur != d || self.spent {
            return Err(XtimError::InvalidArg(format!(
                "causal: observables_zero_probability needs exactly the {d} detectors revealed, \
                 found {}",
                self.cur
            )));
        }
        if self.prefix_dirty {
            self.rebuild(rng_pos)?;
        }
        self.spent = true;
        let mut k = 0i32;
        for j in d..n {
            let (free, y) = self.step(j, Some(false), rng_pos)?;
            if y {
                return Ok(0.0);
            }
            k += i32::from(free);
        }
        Ok(0.5f64.powi(k))
    }

    /// Reveal everything that is left (remaining detectors and all observables).
    pub fn finish(&mut self, rng_pos: &mut u64) -> Result<()> {
        let n = self.model.file.d + self.model.file.o;
        self.advance(n, rng_pos)
    }

    /// Slow cross-check of a finished shot against the reference law (`compose` + `law_into`) of
    /// all fired lines: the revealed outcome must lie in its support, and the number of coins
    /// drawn must equal its rank (by causality the chain of conditionals multiplies to it).
    pub fn check_against_law(&self) -> Result<()> {
        let f = &self.model.file;
        let n = f.d + f.o;
        if self.cur != n {
            return Err(XtimError::InvalidArg("causal: check_against_law needs a finished shot".into()));
        }
        let nw = words_for(n);
        let c = compose(f, &self.fired)?;
        let mut s = LawScratch::default();
        law_into(f.d, f.o, f.r, &AxisView { base: &f.axes, extra: &[] }, &c, &mut s)?;
        let mut t: Vec<u64> = self.revealed.iter().zip(&s.off).map(|(a, b)| a ^ b).collect();
        // Coins are in reduced echelon form with distinct highest bits.
        for i in 0..s.rank {
            let coin = &s.coins[i * nw..(i + 1) * nw];
            let p = (0..nw).rev().find(|&w| coin[w] != 0).map(|w| w * 64 + 63 - coin[w].leading_zeros() as usize);
            if let Some(p) = p {
                if bit_at(&t, p) {
                    for w in 0..nw {
                        t[w] ^= coin[w];
                    }
                }
            }
        }
        if t.iter().any(|&w| w != 0) {
            return Err(XtimError::Internal("causal: sampled outcome outside the reference law's support".into()));
        }
        if s.rank as u32 != self.log2_prob {
            return Err(XtimError::Internal(format!(
                "causal: {} coins drawn, reference law has rank {}",
                self.log2_prob, s.rank
            )));
        }
        Ok(())
    }
}
